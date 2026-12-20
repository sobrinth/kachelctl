//! `kachelctl status`: is the server up, what does it serve, how busy and how fast has it been, VRAM.

use std::collections::HashMap;
use std::process::ExitCode;

use config::Config;
use serde_json::{Value, json};

use crate::Result;
use crate::client::Client;

pub async fn status(cfg: &Config, json_out: bool) -> Result<ExitCode> {
    let client = Client::new(cfg)?;
    let health = client
        .get("/health")
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await;
    let up = matches!(&health, Ok(r) if r.status().is_success());
    let loading = matches!(&health, Ok(r) if r.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE);

    let mut out = serde_json::Map::new();
    out.insert("url".into(), json!(client.base));
    out.insert(
        "state".into(),
        json!(if up {
            "up"
        } else if loading {
            "loading"
        } else {
            "down"
        }),
    );

    if up {
        let props = client.json("/props").await;
        if let Some(props) = &props {
            out.insert("model".into(), props["model_alias"].clone());
            out.insert("model_path".into(), props["model_path"].clone());
            out.insert("build".into(), props["build_info"].clone());
            out.insert(
                "n_ctx".into(),
                props["default_generation_settings"]["n_ctx"].clone(),
            );
            out.insert("sleeping".into(), props["is_sleeping"].clone());
        }
        // Router mode lists several models with their state.
        if let Some(models) = client.json("/models").await
            && let Some(list) = models["data"].as_array()
            && list.iter().any(|m| m.get("status").is_some())
        {
            let rows: Vec<Value> = list
                .iter()
                .map(|m| json!({ "id": m["id"], "status": m["status"]["value"] }))
                .collect();
            out.insert("models".into(), json!(rows));
        }
        // Not /slots: llama-server counts it as activity, so polling status would keep the model from sleeping.
        if let Some(metrics) = client.text("/metrics").await {
            let metrics = parse_metrics(&metrics);
            if let Some(total) = props.as_ref().and_then(|p| p["total_slots"].as_u64()) {
                let busy = metrics.get("requests_processing").copied().unwrap_or(0.0);
                out.insert("slots".into(), json!({ "total": total, "busy": busy as u64 }));
            }
            out.insert("metrics".into(), summarize(&metrics));
        }
        // The admission coordinator's own endpoint: answered without touching llama-server,
        // so polling status cannot wake a sleeping model either. Absent when the proxy is off.
        if let Some(admission) = client.json("/admission").await {
            out.insert("admission".into(), admission);
        }
    }
    let unit = crate::background::unit_state();
    if unit != "inactive" {
        out.insert(
            "background".into(),
            json!({ "unit": crate::background::UNIT, "state": unit, "runs": crate::background::unit_description() }),
        );
    }
    if let Ok(gpu) = crate::gpu::probe() {
        out.insert("gpu".into(), json!(gpu.devices));
    }

    if json_out {
        println!("{}", serde_json::to_string_pretty(&Value::Object(out))?);
    } else {
        print_human(cfg, &out);
    }
    Ok(if up { ExitCode::SUCCESS } else { ExitCode::from(3) })
}

fn print_human(cfg: &Config, o: &serde_json::Map<String, Value>) {
    use crate::style;
    let s = |k: &str| o.get(k).and_then(Value::as_str).unwrap_or("?").to_owned();
    // Row labels: `server   ` plain; `🟢 server   ` styled (the emoji is two cells wide).
    let label = |emoji: &str, word: &str| {
        if style::out() {
            format!("{emoji} {} ", style::bold(format!("{word:8}")))
        } else {
            format!("{word:8} ")
        }
    };
    let cont = style::pick("            ", "         ");
    let asleep = o.get("sleeping") == Some(&json!(true));
    let sleeping = if asleep {
        style::dim(" (sleeping: model unloaded after idle, the next request loads it again)")
    } else {
        String::new()
    };
    let state = s("state");
    let (server_emoji, state_text) = match state.as_str() {
        "up" if asleep => ("💤", style::warn(&state)),
        "up" => ("🟢", style::good(&state)),
        _ => ("🔴", style::bad(&state)),
    };
    println!(
        "{}{} {state_text}{sleeping}",
        label(server_emoji, "server"),
        style::accent(s("url"))
    );
    if let Some(bg) = o.get("background") {
        let runs = bg["runs"].as_str().unwrap_or("?");
        println!(
            "{cont}background unit: {} ({runs}); {}",
            bg["state"].as_str().unwrap_or("?"),
            style::dim("kachelctl logs | stop")
        );
    }
    if o.get("state") == Some(&json!("up")) {
        if let Some(models) = o.get("models").and_then(Value::as_array) {
            let list: Vec<String> = models
                .iter()
                .map(|m| {
                    format!(
                        "{} ({})",
                        m["id"].as_str().unwrap_or("?"),
                        m["status"].as_str().unwrap_or("?")
                    )
                })
                .collect();
            println!("{}{}", label("🧠", "models"), list.join(", "));
        } else {
            let model = s("model");
            let pinned = o
                .get("model_path")
                .and_then(Value::as_str)
                .map(|p| match cfg.file_state(std::path::Path::new(p)) {
                    config::FileState::Pinned => "pinned",
                    _ => "not pinned",
                })
                .unwrap_or("?");
            let ctx = o.get("n_ctx").map(Value::to_string).unwrap_or_default();
            let pinned = if pinned == "pinned" {
                style::good(pinned)
            } else {
                style::warn(pinned)
            };
            println!(
                "{}{}, context {}, {pinned}, llama.cpp {}",
                label("🧠", "model"),
                style::name(model),
                style::bold(ctx),
                s("build")
            );
        }
        if let Some(slots) = o.get("slots") {
            let busy = slots["busy"].as_u64().unwrap_or(0);
            let busy_text = if busy > 0 {
                style::warn(busy.to_string())
            } else {
                busy.to_string()
            };
            println!("{}{busy_text} busy of {}", label("🧵", "slots"), slots["total"]);
        }
        if let Some(adm) = o.get("admission") {
            let g = |k: &str| adm.get(k).and_then(Value::as_u64).unwrap_or(0);
            let c = |k: &str| {
                adm.get("counters")
                    .and_then(|c| c.get(k))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            };
            println!(
                "{}on (hold {}s): {} waiting, {} in flight ({} tokens reserved); since start: {} admitted ({} after hold, {} clamped), {} 429, {} overflow, {} fail-open",
                label("🚦", "admission"),
                g("hold_secs"),
                g("queue"),
                g("active"),
                g("active_tokens"),
                c("admitted"),
                c("admitted_after_hold"),
                c("clamped"),
                c("retry_429"),
                c("overflow_400"),
                c("fail_open"),
            );
            // Pool numbers come from the last admission pass (the queue never waited: nothing
            // read /slots, so they are absent or old — say how old rather than hiding them).
            if let (Some(pool), Some(used), Some(idle)) = (
                adm.get("pool").and_then(Value::as_u64),
                adm.get("used").and_then(Value::as_u64),
                adm.get("idle_cache").and_then(Value::as_u64),
            ) {
                println!(
                    "{cont}pool {pool}: {used} used (processing), {idle} idle cache (evictable), snapshot {}s ago",
                    adm.get("snapshot_age_secs").and_then(Value::as_u64).unwrap_or(0)
                );
            }
        }
        if let Some(m) = o.get("metrics") {
            let f = |k: &str| m.get(k).and_then(Value::as_f64);
            let prompt = f("prompt_tokens").unwrap_or(0.0);
            let cached = f("prompt_tokens_cached").unwrap_or(0.0);
            // The cached counter can exceed the processed one (it also counts tokens reused across
            // slots/sessions): a ratio over 100% is meaningless, so show nothing then.
            let hits = if prompt > 0.0 && cached <= prompt {
                format!(", {:.0}% hits", cached * 100.0 / prompt)
            } else {
                String::new()
            };
            let mut parts = vec![format!(
                "{} prompt tokens ({} cached{hits}), {} generated",
                prompt,
                cached,
                f("generated_tokens").unwrap_or(0.0)
            )];
            if let Some(pp) = f("prompt_tok_s") {
                parts.push(format!("prompt {} tok/s", style::bold(format!("{pp:.0}"))));
            }
            if let Some(tg) = f("generation_tok_s") {
                parts.push(format!("generation {} tok/s", style::bold(format!("{tg:.1}"))));
            }
            if let Some(acc) = f("draft_acceptance") {
                parts.push(format!("drafts accepted {:.0}%", acc * 100.0));
            }
            println!("{}{}", label("⚡", "served"), parts.join(", "));
        }
    }
    if let Some(devices) = o.get("gpu").and_then(Value::as_array) {
        for d in devices {
            let total = d["total_mib"].as_u64().unwrap_or(0);
            let free = d["free_mib"].as_u64().unwrap_or(0);
            let procs: Vec<String> = d["processes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|p| p["name"].as_str().is_some_and(|n| n.starts_with("llama")))
                .map(|p| format!("{} {} MiB", p["name"].as_str().unwrap_or("?"), p["used_mib"]))
                .collect();
            let used = total.saturating_sub(free);
            let bar = style::bar(used, total, 12);
            println!(
                "{}{}: {}{} of {total} MiB used{}",
                label("🎮", "gpu"),
                d["name"].as_str().unwrap_or("?"),
                if bar.is_empty() {
                    String::new()
                } else {
                    format!("{bar} ")
                },
                style::bold(used.to_string()),
                if procs.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", procs.join(", "))
                }
            );
        }
    }
}

/// Prometheus text format: `name value` lines, `#` comments.
pub(crate) fn parse_metrics(text: &str) -> HashMap<String, f64> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let (name, value) = l.rsplit_once(' ')?;
            Some((
                name.trim_start_matches("llamacpp:").to_owned(),
                value.parse().ok()?,
            ))
        })
        .collect()
}

fn summarize(m: &HashMap<String, f64>) -> Value {
    let get = |k: &str| m.get(k).copied().unwrap_or(0.0);
    let ratio = |a: f64, b: f64| (b > 0.0).then_some(a / b);
    json!({
        "prompt_tokens": get("prompt_tokens_total"),
        "prompt_tokens_cached": get("prompt_tokens_cached_total"),
        "prompt_cache_hit_ratio": ratio(get("prompt_tokens_cached_total"), get("prompt_tokens_total")),
        "generated_tokens": get("tokens_predicted_total"),
        "prompt_tok_s": ratio(get("prompt_tokens_total"), get("prompt_seconds_total")),
        "generation_tok_s": ratio(get("tokens_predicted_total"), get("tokens_predicted_seconds_total")),
        "draft_acceptance": ratio(get("spec_decode_num_accepted_tokens_total"), get("spec_decode_num_draft_tokens_total")),
        "requests_processing": get("requests_processing"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics() {
        let m = parse_metrics(
            "# HELP x\nllamacpp:prompt_tokens_total 64\nllamacpp:prompt_seconds_total 2\n\
             llamacpp:spec_decode_num_draft_tokens_total 12\nllamacpp:spec_decode_num_accepted_tokens_total 9\n",
        );
        let s = summarize(&m);
        assert_eq!(s["prompt_tok_s"], json!(32.0));
        assert_eq!(s["draft_acceptance"], json!(0.75));
        assert_eq!(s["generation_tok_s"], Value::Null);
    }
}
