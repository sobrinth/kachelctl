//! `kachelctl stats`: how much the server has served — this session and all-time.
//!
//! llama-server's `/metrics` counters reset with every server start, and the admission proxy's
//! counters with every proxy start. `serve` samples both every [`SAMPLE_EVERY`] and accumulates
//! the deltas into `stats.json` in the state dir (`~/.local/state/kachelctl/`), so `stats` shows
//! totals across restarts and crashes. A restart seen between two samples loses the work that
//! ran and finished in between — at most one interval, never more (the file is written
//! atomically, so a crash mid-sample cannot corrupt it).
//!
//! Router mode is not sampled: the router does not aggregate `/metrics` from its model children.
//! Single-model `serve` is; the command still shows whatever is in the file plus a live session.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use config::Config;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::task::JoinHandle;
use tracing::warn;

use crate::Result;
use crate::client::Client;
use crate::status::parse_metrics;

const VERSION: u32 = 1;
const SAMPLE_EVERY: Duration = Duration::from_secs(60);

/// Monotonic `/metrics` counters (after [`parse_metrics`] strips the `llamacpp:` prefix).
const TRACKED: &[&str] = &[
    "prompt_tokens_total",
    "prompt_tokens_cached_total",
    "prompt_seconds_total",
    "tokens_predicted_total",
    "tokens_predicted_seconds_total",
    "n_decode_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "moe_cache_hits_total",
    "moe_cache_misses_total",
    "moe_cache_uploaded_bytes_total",
];

/// The admission proxy's decision counters (the `counters` object of `/admission`).
const TRACKED_ADMISSION: &[&str] = &[
    "admitted",
    "admitted_after_hold",
    "clamped",
    "retry_429",
    "overflow_400",
    "fail_open",
];

pub fn path() -> PathBuf {
    crate::verified::state_dir().join("stats.json")
}

/// The accumulated state: everything counted so far, plus the baseline the next sample diffs
/// against. Timestamps are [`crate::machine::now_utc`] strings, empty when never set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    pub version: u32,
    pub all_time: Domain,
    pub baseline: Domain,
    pub sampled_at: String,
    pub first_seen: String,
    pub last_restart: String,
    /// Server restarts observed between two samples.
    pub restarts: u64,
}

/// One side of the state: the llama-server counters and the admission proxy's counters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Domain {
    pub metrics: BTreeMap<String, f64>,
    pub admission: BTreeMap<String, f64>,
}

impl Stats {
    /// The stored state; a missing file is an empty state (nothing sampled yet).
    pub fn load(path: &Path) -> Result<Self> {
        match fs::read_to_string(path) {
            Ok(text) => Ok(serde_json::from_str(&text)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(source) => Err(crate::Error::Io {
                context: format!("reading {}", path.display()),
                source,
            }),
        }
    }

    /// Writes atomically (temp file + rename): a crash mid-write leaves the previous state.
    pub fn save(&self, path: &Path) -> Result<Self> {
        let text = serde_json::to_string_pretty(self)?;
        let tmp = path.with_file_name(format!(
            "{}.tmp",
            path.file_name().unwrap_or_default().to_string_lossy()
        ));
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|source| crate::Error::Io {
                context: format!("creating {}", dir.display()),
                source,
            })?;
        }
        fs::write(&tmp, text).map_err(|source| crate::Error::Io {
            context: format!("writing {}", tmp.display()),
            source,
        })?;
        fs::rename(&tmp, path).map_err(|source| crate::Error::Io {
            context: format!("moving {} to {}", tmp.display(), path.display()),
            source,
        })?;
        Ok(self.clone())
    }
}

/// One sample over the baseline: `(restarted, deltas)`.
///
/// A counter that went backwards means the server restarted between samples: the baseline is
/// dropped (returned as empty deltas), so the new server's work counts from its next sample;
/// whatever ran and finished between the last sample and the restart was never observed — at
/// most one sampling interval. A counter the baseline does not know yet (new in this llama.cpp
/// or first seen now) counts from zero, which is exact: it was never counted before.
fn accumulate(
    base: &Domain,
    metrics: &HashMap<String, f64>,
    admission: Option<&HashMap<String, f64>>,
) -> (bool, Domain) {
    let went_back = |cur: f64, old: f64| cur < old;
    let mut restarted = false;
    for key in TRACKED {
        if let Some(&cur) = metrics.get(*key)
            && went_back(cur, base.metrics.get(*key).copied().unwrap_or(0.0))
        {
            restarted = true;
            break;
        }
    }
    // The admission counters live in the proxy (the same process as `serve`, but they can be
    // absent when the proxy is off); only a present domain can say it restarted.
    if !restarted && let Some(adm) = admission {
        for key in TRACKED_ADMISSION {
            if let Some(&cur) = adm.get(*key)
                && went_back(cur, base.admission.get(*key).copied().unwrap_or(0.0))
            {
                restarted = true;
                break;
            }
        }
    }
    if restarted {
        return (true, Domain::default());
    }
    let mut deltas = Domain::default();
    for key in TRACKED {
        if let Some(&cur) = metrics.get(*key) {
            let old = base.metrics.get(*key).copied().unwrap_or(0.0);
            deltas.metrics.insert((*key).into(), (cur - old).max(0.0));
        }
    }
    if let Some(adm) = admission {
        for key in TRACKED_ADMISSION {
            if let Some(&cur) = adm.get(*key) {
                let old = base.admission.get(*key).copied().unwrap_or(0.0);
                deltas.admission.insert((*key).into(), (cur - old).max(0.0));
            }
        }
    }
    (false, deltas)
}

fn add(mut total: Domain, deltas: Domain) -> Domain {
    for (k, v) in deltas.metrics {
        *total.metrics.entry(k).or_default() += v;
    }
    for (k, v) in deltas.admission {
        *total.admission.entry(k).or_default() += v;
    }
    total
}

/// The tracked subset of a counter map (what becomes the new baseline).
fn tracked(m: &HashMap<String, f64>, keys: &[&str]) -> BTreeMap<String, f64> {
    keys.iter()
        .filter_map(|k| m.get(*k).map(|v| ((*k).to_owned(), *v)))
        .collect()
}

/// The `counters` object of a `/admission` answer as a counter map.
fn counters_of(admission: &Value) -> HashMap<String, f64> {
    admission
        .get("counters")
        .and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f)))
                .collect()
        })
        .unwrap_or_default()
}

async fn sample_once(client: &Client, path: &Path) -> Result<()> {
    // None: the server is down or still loading — nothing to sample, keep the baseline.
    let Some(text) = client.text("/metrics").await else {
        return Ok(());
    };
    let metrics = parse_metrics(&text);
    let admission = client.json("/admission").await.map(|v| counters_of(&v));
    let mut stats = Stats::load(path)?;
    let (restarted, deltas) = accumulate(&stats.baseline, &metrics, admission.as_ref());
    stats.all_time = add(stats.all_time, deltas);
    stats.baseline.metrics = tracked(&metrics, TRACKED);
    if let Some(adm) = &admission {
        stats.baseline.admission = tracked(adm, TRACKED_ADMISSION);
    }
    if restarted {
        stats.restarts += 1;
        stats.last_restart = crate::machine::now_utc();
    }
    if stats.first_seen.is_empty() {
        stats.first_seen = crate::machine::now_utc();
    }
    stats.sampled_at = crate::machine::now_utc();
    stats.version = VERSION;
    stats.save(path)?;
    Ok(())
}

/// The accumulation loop `serve` runs alongside the server until it is aborted (the loss on a
/// stop or crash is then bounded by [`SAMPLE_EVERY`]).
pub fn spawn_sampler(client: Client, path: PathBuf) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(SAMPLE_EVERY);
        // After a suspend, sample once, not once per missed tick.
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            if let Err(e) = sample_once(&client, &path).await {
                warn!("stats sampling: {e:#}");
            }
        }
    })
}

// --------------------------------------------------------------------------- the command

pub async fn stats(cfg: &Config, json_out: bool) -> Result<ExitCode> {
    let client = Client::new(cfg)?;
    let health = client.get("/health").timeout(Duration::from_secs(3)).send().await;
    let up = matches!(&health, Ok(r) if r.status().is_success());
    let loading = matches!(&health, Ok(r) if r.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE);
    let state = if up {
        "up"
    } else if loading {
        "loading"
    } else {
        "down"
    };

    let stored = Stats::load(&path())?;
    let live_metrics = if up { client.text("/metrics").await } else { None };
    let live_admission = if up { client.json("/admission").await } else { None };
    let live = live_metrics.is_some();

    // All-time = what was counted + the uncounted remainder of the live session (deltas over the
    // stored baseline). After a restart the baseline is gone, so the remainder is empty until the
    // next sample — the stored numbers, which is exactly what was counted.
    let mut all_time = stored.all_time.clone();
    if let Some(text) = &live_metrics {
        let metrics = parse_metrics(text);
        let admission = live_admission.as_ref().map(counters_of);
        let (_, deltas) = accumulate(&stored.baseline, &metrics, admission.as_ref());
        all_time = add(all_time, deltas);
    }

    let mut out = serde_json::Map::new();
    out.insert("url".into(), json!(client.base));
    out.insert("state".into(), json!(state));
    out.insert("live".into(), json!(live));
    out.insert("first_seen".into(), json!(stored.first_seen));
    out.insert("last_restart".into(), json!(stored.last_restart));
    out.insert("sampled_at".into(), json!(stored.sampled_at));
    out.insert("restarts".into(), json!(stored.restarts));
    if up && let Some(text) = &live_metrics {
        out.insert("session".into(), session_view(&parse_metrics(text)));
    }
    out.insert(
        "all_time".into(),
        json!({ "metrics": all_time.metrics, "admission": all_time.admission }),
    );

    if json_out {
        println!("{}", serde_json::to_string_pretty(&Value::Object(out))?);
    } else {
        print_human(&out);
    }
    Ok(ExitCode::SUCCESS)
}

/// The live session summary (since the current server start), as `--json` shows it.
fn session_view(m: &HashMap<String, f64>) -> Value {
    let get = |k: &str| m.get(k).copied().unwrap_or(0.0);
    let ratio = |a: f64, b: f64| (b > 0.0).then_some(a / b);
    json!({
        "prompt_tokens": get("prompt_tokens_total"),
        "prompt_tokens_cached": get("prompt_tokens_cached_total"),
        "prompt_cache_hit_ratio": ratio(get("prompt_tokens_cached_total"), get("prompt_tokens_total")),
        "generated_tokens": get("tokens_predicted_total"),
        "prompt_tok_s": ratio(get("prompt_tokens_total"), get("prompt_seconds_total")),
        "generation_tok_s": ratio(get("tokens_predicted_total"), get("tokens_predicted_seconds_total")),
        "prompt_seconds": get("prompt_seconds_total"),
        "generation_seconds": get("tokens_predicted_seconds_total"),
        "n_decode": get("n_decode_total"),
        "n_tokens_max": get("n_tokens_max"),
        "moe_cache_hit_ratio": ratio(get("moe_cache_hits_total"), get("moe_cache_hits_total") + get("moe_cache_misses_total")),
        "moe_cache_uploaded_bytes": get("moe_cache_uploaded_bytes_total"),
        "spec_draft_acceptance": ratio(get("spec_decode_num_accepted_tokens_total"), get("spec_decode_num_draft_tokens_total")),
        "requests_processing": get("requests_processing"),
        "requests_deferred": get("requests_deferred"),
    })
}

fn print_human(o: &serde_json::Map<String, Value>) {
    use crate::style;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let at = |key: &str| {
        o.get(key)
            .and_then(Value::as_str)
            .and_then(crate::machine::parse_utc)
    };
    let label = |emoji: &str, word: &str| {
        if style::out() {
            format!("{emoji} {} ", style::bold(format!("{word:9}")))
        } else {
            format!("{word:9} ")
        }
    };
    let cont = style::pick("             ", "          ");

    let metrics = o
        .get("all_time")
        .and_then(|a| a.get("metrics"))
        .cloned()
        .unwrap_or_default();
    let admission = o
        .get("all_time")
        .and_then(|a| a.get("admission"))
        .cloned()
        .unwrap_or_default();
    let g = |m: &Value, k: &str| m.get(k).and_then(Value::as_f64).unwrap_or(0.0);

    // All-time block.
    let first_seen = o.get("first_seen").and_then(Value::as_str).unwrap_or("");
    if first_seen.is_empty() {
        println!(
            "{}none yet: totals accumulate while `kachelctl serve` runs",
            label("📈", "stats")
        );
    } else {
        let since = age(now.saturating_sub(at("first_seen").unwrap_or(now)));
        let restarts = o.get("restarts").and_then(Value::as_u64).unwrap_or(0);
        let mut head = format!(
            "since {} ({since}), {restarts} server start{}",
            &first_seen[..first_seen.len().min(10)],
            if restarts == 1 { "" } else { "s" }
        );
        if o.get("live") != Some(&json!(true))
            && let Some(sampled) = at("sampled_at")
        {
            head.push_str(&format!(", last sample {} ago", age(now.saturating_sub(sampled))));
        }
        println!("{}{}", label("📈", "stats"), style::dim(&head));
        let prompt = g(&metrics, "prompt_tokens_total");
        let cached = g(&metrics, "prompt_tokens_cached_total");
        let generated = g(&metrics, "tokens_predicted_total");
        let mut line = format!(
            "{} prompt tokens{}",
            human(prompt),
            if cached > 0.0 {
                // The cached counter can exceed the processed one (tokens reused across slots):
                // a ratio over 100% is meaningless, so show nothing then (as in `status`).
                let hits = if cached <= prompt && prompt > 0.0 {
                    format!(", {:.0}% hits", cached * 100.0 / prompt)
                } else {
                    String::new()
                };
                format!(" ({} cached{hits})", human(cached))
            } else {
                String::new()
            }
        );
        line.push_str(&format!(", {} generated", human(generated)));
        println!("{cont}{line}");
        let prompt_secs = g(&metrics, "prompt_seconds_total");
        let gen_secs = g(&metrics, "tokens_predicted_seconds_total");
        let avg = |toks: f64, secs: f64| (secs > 0.0).then(|| rate(toks / secs));
        let mut speeds = Vec::new();
        if let Some(pp) = avg(prompt, prompt_secs) {
            speeds.push(format!("prompt {pp} tok/s"));
        }
        if let Some(tg) = avg(generated, gen_secs) {
            speeds.push(format!("generation {tg} tok/s"));
        }
        if !speeds.is_empty() || prompt_secs > 0.0 {
            let mut l = format!(
                "{} s prompt, {} s generation",
                human(prompt_secs),
                human(gen_secs)
            );
            if !speeds.is_empty() {
                l.push_str(&format!(" — avg {}", speeds.join(", ")));
            }
            println!("{cont}{l}");
        }
        let hits = g(&metrics, "moe_cache_hits_total");
        let misses = g(&metrics, "moe_cache_misses_total");
        if hits + misses > 0.0 {
            println!(
                "{cont}MoE cache {:.0}% hits ({} hits, {} misses), {} uploaded",
                hits * 100.0 / (hits + misses),
                human(hits),
                human(misses),
                human_bytes(g(&metrics, "moe_cache_uploaded_bytes_total"))
            );
        }
        let drafts = g(&metrics, "spec_decode_num_draft_tokens_total");
        if drafts > 0.0 {
            let accepted = g(&metrics, "spec_decode_num_accepted_tokens_total");
            println!("{cont}drafts accepted {:.0}%", accepted * 100.0 / drafts);
        }
        let admitted = g(&admission, "admitted");
        if admitted > 0.0 {
            let extras: Vec<String> = ["clamped", "overflow_400", "retry_429", "fail_open"]
                .iter()
                .filter_map(|k| {
                    let n = g(&admission, k);
                    (n > 0.0).then(|| format!("{n} {k}"))
                })
                .collect();
            let mut l = format!("{} requests admitted", human(admitted));
            if !extras.is_empty() {
                l.push_str(&format!(" ({})", extras.join(", ")));
            }
            println!("{cont}{l}");
        }
    }

    // Session block (the current server start).
    if let Some(session) = o.get("session") {
        let prompt = session["prompt_tokens"].as_f64().unwrap_or(0.0);
        let cached = session["prompt_tokens_cached"].as_f64().unwrap_or(0.0);
        let generated = session["generated_tokens"].as_f64().unwrap_or(0.0);
        let hits = if cached <= prompt && prompt > 0.0 {
            format!(", {:.0}% cached", cached * 100.0 / prompt)
        } else {
            String::new()
        };
        let speed = session["generation_tok_s"]
            .as_f64()
            .map(|t| format!(", {} tok/s generation", rate(t)))
            .unwrap_or_default();
        let since = ["last_restart", "first_seen"]
            .iter()
            .find_map(|k| o.get(*k).and_then(Value::as_str).filter(|s| !s.is_empty()))
            .and_then(crate::machine::parse_utc)
            .map(|t| format!("~{} old", age(now.saturating_sub(t))))
            .unwrap_or_default();
        println!(
            "{}{}{} prompt tokens{}, {} generated{speed}",
            label("⚡", "session"),
            if since.is_empty() {
                String::new()
            } else {
                format!("{since}: ")
            },
            human(prompt),
            hits,
            human(generated)
        );
    } else if o.get("state") != Some(&json!("up")) {
        println!("{}session: server {}", label("⚡", "session"), s(o.get("state")));
    }
}

fn s(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).unwrap_or("?").to_owned()
}

/// Short number: `438`, `43.8k`, `2.34M`, … (one decimal below 100 with a suffix).
fn human(n: f64) -> String {
    const UNITS: [&str; 6] = ["", "k", "M", "G", "T", "P"];
    let mut v = n.abs();
    let mut u = 0;
    while v >= 1000.0 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    if u == 0 {
        format!("{}", v as u64)
    } else if v >= 100.0 {
        format!("{v:.0}{}", UNITS[u])
    } else {
        format!("{v:.1}{}", UNITS[u])
    }
}

/// A rate: one decimal below 1000 (`92.8`), then [`human`].
fn rate(n: f64) -> String {
    if n < 1000.0 { format!("{n:.1}") } else { human(n) }
}

fn human_bytes(n: f64) -> String {
    const UNITS: [&str; 6] = ["B", "kB", "MB", "GB", "TB", "PB"];
    let mut v = n;
    let mut u = 0;
    while v >= 1000.0 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    if u == 0 {
        format!("{v:.0} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

/// Elapsed time in short form: `42 s`, `13 min`, `2 h 10 min`, `6 d`.
fn age(secs: u64) -> String {
    if secs < 90 {
        format!("{secs} s")
    } else if secs < 5400 {
        format!("{} min", secs / 60)
    } else if secs < 172_800 {
        format!("{} h {} min", secs / 3600, secs % 3600 / 60)
    } else {
        format!("{} d", secs / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hm(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
    }

    fn domain(metrics: &[(&str, f64)]) -> Domain {
        Domain {
            metrics: hm(metrics).into_iter().collect(),
            ..Default::default()
        }
    }

    #[test]
    fn deltas_accumulate_and_new_counters_count_from_zero() {
        let base = domain(&[("prompt_tokens_total", 100.0), ("tokens_predicted_total", 50.0)]);
        let cur = hm(&[
            ("prompt_tokens_total", 150.0),
            ("tokens_predicted_total", 80.0),
            // New since the baseline (new llama.cpp or first seen): counts from zero, which is
            // exact because it was never counted before.
            ("moe_cache_hits_total", 7.0),
        ]);
        let (restarted, d) = accumulate(&base, &cur, None);
        assert!(!restarted);
        assert_eq!(d.metrics["prompt_tokens_total"], 50.0);
        assert_eq!(d.metrics["tokens_predicted_total"], 30.0);
        assert_eq!(d.metrics["moe_cache_hits_total"], 7.0);
        // Gauges and untracked keys are ignored.
        assert!(!d.metrics.contains_key("requests_processing"));
    }

    #[test]
    fn a_counter_going_backwards_is_a_restart() {
        let base = domain(&[("prompt_tokens_total", 100.0)]);
        let cur = hm(&[("prompt_tokens_total", 10.0)]);
        let (restarted, d) = accumulate(&base, &cur, None);
        assert!(restarted);
        assert!(d.metrics.is_empty());
        // The admission domain alone can report it too.
        let base = Domain {
            admission: hm(&[("admitted", 10.0)]).into_iter().collect(),
            ..Default::default()
        };
        let (restarted, _) = accumulate(&base, &HashMap::new(), Some(&hm(&[("admitted", 3.0)])));
        assert!(restarted);
    }

    #[test]
    fn the_admission_domain_is_only_touched_when_present() {
        let base = Domain {
            admission: hm(&[("admitted", 10.0)]).into_iter().collect(),
            ..Default::default()
        };
        // Proxy off (no /admission): no deltas, no restart, the baseline stays.
        let (restarted, d) = accumulate(&base, &HashMap::new(), None);
        assert!(!restarted);
        assert!(d.admission.is_empty());
        // Proxy on again: the delta is over the old baseline.
        let (restarted, d) = accumulate(&base, &HashMap::new(), Some(&hm(&[("admitted", 15.0)])));
        assert!(!restarted);
        assert_eq!(d.admission["admitted"], 5.0);
    }

    #[test]
    fn the_state_file_roundtrips_and_a_missing_one_is_empty()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("kachel-stats-test-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("stats.json");
        let empty = Stats::load(&path)?;
        assert_eq!(empty, Stats::default());

        let stats = Stats {
            version: VERSION,
            all_time: domain(&[("prompt_tokens_total", 42.0)]),
            baseline: domain(&[("prompt_tokens_total", 40.0)]),
            sampled_at: "2026-12-20T21:00:00Z".into(),
            first_seen: "2026-12-14T18:00:00Z".into(),
            last_restart: String::new(),
            restarts: 3,
        };
        stats.save(&path)?;
        assert_eq!(Stats::load(&path)?, stats);
        // A newer file with unknown fields still parses (forward compatible).
        let text = fs::read_to_string(&path)?;
        let mut v: Value = serde_json::from_str(&text)?;
        v["future_field"] = json!(1);
        fs::write(&path, serde_json::to_string(&v)?)?;
        assert_eq!(Stats::load(&path)?.restarts, 3);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn numbers_are_short_and_rates_readable() {
        assert_eq!(human(0.0), "0");
        assert_eq!(human(438.0), "438");
        assert_eq!(human(438_075.0), "438k");
        assert_eq!(human(23_383_300.0), "23.4M");
        assert_eq!(human(1_797_330_000.0), "1.8G");
        assert_eq!(rate(92.84), "92.8");
        assert_eq!(rate(2188.6), "2.2k");
        assert_eq!(human_bytes(1.78133e13), "17.8 TB");
        assert_eq!(human_bytes(512.0), "512 B");
        assert_eq!(age(42), "42 s");
        assert_eq!(age(800), "13 min");
        assert_eq!(age(8200), "2 h 16 min");
        assert_eq!(age(600_000), "6 d");
    }
}
