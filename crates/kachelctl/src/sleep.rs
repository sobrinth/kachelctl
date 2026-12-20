//! `kachelctl sleep`: put the running model to sleep now instead of waiting for the idle timer.
//!
//! Sleeping means the model is unloaded (VRAM free) while the server stays up; the next request
//! loads it again — the same state `sleep-idle-seconds` produces, just without the wait.
//!
//! llama-server enters that state only from its idle-timer loop; a single-model server has no way
//! to be told otherwise (upstream issue #24153). A build with the kachelctl patch (harness.toml
//! `[builds.X] patches`, e.g. `sleep.patch`) answers `POST /sleep`: the queue's one-shot flag puts
//! the model to sleep as soon as no request is in flight, and the wake-up resumes the idle timer.
//! An unpatched build answers 404 — sleep then says so rather than stopping the server. Router mode
//! needs no patch: it unloads in place through `POST /models/unload`.
//!
//! Like `stop`, sleep is idempotent: already asleep (or nothing running) is a success.

use std::process::ExitCode;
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
    // A running request keeps the server awake until it finishes (the queue honours that even for a
    // requested sleep): refuse instead, so sleep is deterministic. /metrics is exempt from the idle
    // timer, so reading it cannot keep the model awake.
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
        in_place_sleep(&client, &props, json_out).await
    }
}

/// Single-model mode: `POST /sleep` (the kachelctl build patch) requests the sleep; the queue enters
/// it as soon as no request is in flight, and the model is unloaded exactly as an idle sleep would.
async fn in_place_sleep(client: &Client, props: &Value, json_out: bool) -> Result<ExitCode> {
    let model = props["model_alias"].as_str().unwrap_or("the model");
    let url = format!("{}/sleep", client.base);
    let response = client
        .post("/sleep")
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|source| Error::Http {
            url: url.clone(),
            source,
        })?;
    let status = response.status();
    if missing_route(status) {
        let text = response.text().await.unwrap_or_default();
        return Err(Error::Refused(format!(
            "{url}: HTTP {status}: {text} — this build has no POST /sleep. Build llama.cpp with a \
             patch for it (harness.toml [builds.X] patches, e.g. sleep.patch for issue #24153), then \
             restart the server; until then a single-model server only sleeps on its idle timer \
             (sleep-idle-seconds)"
        )));
    }
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(Error::Refused(format!("{url}: HTTP {status}: {text}")));
    }
    // The idle loop checks every second and unloads right after; /props is exempt from the idle
    // timer, so polling it cannot interfere. A request that slipped in keeps the model awake, hence
    // the bounded wait with an honest error rather than a hang.
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_secs(1)).await;
        if let Some(props) = client.json("/props").await
            && props["is_sleeping"] == json!(true)
        {
            return done(
                json_out,
                "slept",
                json!(model),
                format!("asleep: {model}; the next request loads it again"),
            );
        }
    }
    Err(Error::Refused(
        "the server did not sleep within 30 s (a request in flight?): kachelctl status".into(),
    ))
}

/// Router mode: unload every loaded model in place; the server stays up and the next request
/// reloads the model it names. (`POST /models/sleep` from the same patch would report `sleeping`
/// instead of `unloaded`; unloading frees the VRAM just as well and needs no patch.)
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

/// The id of a route this llama-server does not know (or refuses): 404, or 501 where the server
/// answers unsupported for unknown methods.
fn missing_route(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::NOT_FOUND || status == reqwest::StatusCode::NOT_IMPLEMENTED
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

    #[test]
    fn a_missing_sleep_endpoint_is_recognised() {
        assert!(missing_route(reqwest::StatusCode::NOT_FOUND));
        assert!(missing_route(reqwest::StatusCode::NOT_IMPLEMENTED));
        assert!(!missing_route(reqwest::StatusCode::OK));
        assert!(!missing_route(reqwest::StatusCode::SERVICE_UNAVAILABLE));
    }
}
