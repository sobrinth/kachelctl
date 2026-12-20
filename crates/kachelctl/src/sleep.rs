//! `kachelctl sleep`: put the running model to sleep now instead of waiting for the idle timer.
//!
//! Sleeping means the model is unloaded (VRAM free) while the server stays up; the next request
//! loads it again. llama-server enters that state only from its idle timer (`sleep-idle-seconds`,
//! PR #18228) — a single-model server has no unload endpoint (upstream issue #24153). Router mode
//! does (`POST /models/unload`), so there the model sleeps in place and the server keeps answering
//! `/health`. A single-model server frees the VRAM the only other way: its background unit stops;
//! `kachelctl start` brings the model back.
//!
//! Like `stop`, sleep is idempotent: already asleep (or nothing running) is a success.

use std::process::{Command, ExitCode};
use std::time::Duration;

use config::Config;
use serde_json::{Value, json};

use crate::client::Client;
use crate::{Error, Result};

pub async fn sleep(cfg: &Config, json_out: bool) -> Result<ExitCode> {
    let client = Client::new(cfg)?;
    let health = client.get("/health").timeout(Duration::from_secs(3)).send().await;
    let state = match &health {
        Ok(r) if r.status().is_success() => "up",
        Ok(r) if r.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE => "loading",
        _ => "down",
    };
    if state == "down" {
        return done(
            json_out,
            "already",
            Value::Null,
            format!("already asleep: no server answering on {}", client.base),
        );
    }
    if state == "loading" {
        return Err(Error::Refused(format!(
            "the server on {} is still loading the model (HTTP 503): sleep again once \
             `kachelctl status` shows it up",
            client.base
        )));
    }
    let Some(props) = client.json("/props").await else {
        return Err(Error::Refused(format!(
            "no /props on {} (is it a llama-server?)",
            client.base
        )));
    };
    if props["is_sleeping"] == json!(true) {
        return done(json_out, "already", Value::Null, "already asleep".into());
    }
    // A running request dies with the model (single mode) or refuses the unload (router):
    // /metrics is exempt from the idle timer, so reading it cannot keep the model awake.
    if let Some(metrics) = client.text("/metrics").await {
        let busy = crate::status::parse_metrics(&metrics)
            .get("requests_processing")
            .copied()
            .unwrap_or(0.0);
        if busy > 0.0 {
            return Err(Error::Refused(format!(
                "{busy} request{} processing: sleep waits for idle requests (kachelctl status)",
                if busy > 1.0 { "s are" } else { " is" }
            )));
        }
    }
    // The router's /props has no model_path (slot.rs uses the same test).
    if props["model_path"].as_str().is_none() {
        router_sleep(&client, json_out).await
    } else {
        single_sleep(json_out)
    }
}

/// Router mode: unload every loaded model in place; the server stays up and the next request
/// reloads the model it names.
async fn router_sleep(client: &Client, json_out: bool) -> Result<ExitCode> {
    let Some(models) = client.json("/models").await else {
        return Err(Error::Refused(format!(
            "no /models on {} (router mode?)",
            client.base
        )));
    };
    let loaded = loaded_models(&models);
    if loaded.is_empty() {
        return done(
            json_out,
            "already",
            Value::Null,
            "already asleep: no model loaded".into(),
        );
    }
    for id in &loaded {
        // ?wait=1: the answer comes once the model's process has exited, so the VRAM is free
        // when this returns.
        let url = format!("{}/models/unload?wait=1", client.base);
        let response = client
            .post("/models/unload?wait=1")
            .json(&json!({ "model": id }))
            .timeout(Duration::from_secs(60))
            .send()
            .await
            .map_err(|source| Error::Http {
                url: url.clone(),
                source,
            })?;
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(Error::Refused(format!("{url}: HTTP {status}: {text}")));
        }
    }
    done(
        json_out,
        "unloaded",
        json!(loaded),
        format!(
            "asleep: unloaded {}; the next request loads it again",
            loaded.join(", ")
        ),
    )
}

/// Single-model mode: no unload endpoint, so the background unit stops — the only way to free the
/// VRAM now. The message says so rather than pretending the model slept in place.
fn single_sleep(json_out: bool) -> Result<ExitCode> {
    let state = crate::background::unit_state();
    if !matches!(
        state.as_str(),
        "active" | "activating" | "reloading" | "deactivating"
    ) {
        return Err(Error::Refused(
            "the server is up but not the background unit (a foreground `kachelctl serve`?): \
             Ctrl+C in its terminal, or let sleep-idle-seconds put the model to sleep"
                .into(),
        ));
    }
    let status = Command::new("systemctl")
        .args(["--user", "stop", crate::background::UNIT])
        .status()
        .map_err(|source| Error::Io {
            context: "running systemctl".into(),
            source,
        })?;
    if !status.success() {
        return Err(Error::Refused(format!(
            "systemctl --user stop {} failed",
            crate::background::UNIT
        )));
    }
    done(
        json_out,
        "stopped",
        Value::Null,
        "asleep: a single-model server has no unload endpoint (llama-server sleeps only on its \
         idle timer), so the unit stopped; `kachelctl start` brings the model back"
            .into(),
    )
}

/// The ids of the models the router lists as `loaded` (its `/models` shape:
/// `data[].id`, `data[].status.value`; sleeping and unloaded ones are left alone).
fn loaded_models(models: &Value) -> Vec<String> {
    models["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m["status"]["value"] == json!("loaded"))
        .filter_map(|m| m["id"].as_str().map(str::to_owned))
        .collect()
}

fn done(json_out: bool, action: &str, models: Value, message: String) -> Result<ExitCode> {
    if json_out {
        let out = json!({ "asleep": true, "action": action, "models": models, "message": message });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(ExitCode::SUCCESS);
    }
    println!("{}{message}", crate::style::pick("💤 ", ""));
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_loaded_models_are_unloaded() {
        let models = json!({ "data": [
            { "id": "a", "status": { "value": "loaded" } },
            { "id": "b", "status": { "value": "sleeping" } },
            { "id": "c", "status": { "value": "unloaded" } },
            { "id": "d", "status": { "value": "loading" } },
            { "id": "e" },
        ] });
        assert_eq!(loaded_models(&models), vec!["a".to_owned()]);
        // Missing or malformed listings yield nothing: sleep then reports "already asleep".
        assert!(loaded_models(&json!({})).is_empty());
        assert!(loaded_models(&json!({ "data": "not a list" })).is_empty());
    }
}
