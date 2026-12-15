//! `kachelctl bench`: speed of a model as `serve` would run it, measured on a real llama-server.
//!
//! Not llama-bench: it cannot run MTP, and its split rankings disagreed with the server (autotune runs
//! 2026-12-14). Each variant starts a server, measures fixed workloads (prompts/quality.toml), and is appended to
//! `bench/<model>.jsonl` with build, args and machine context. A crash under load counts as a failed variant.

use std::process::ExitCode;
use std::time::Duration;

use backend::{ServerLaunch, Tool};
use config::Config;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::{info, warn};

use crate::client::Client;
use crate::history::{self, RunInfo};
use crate::prompts::Prompts;
use crate::server::Background;
use crate::{Error, Result, launch};

/// Results within this fraction of each other count as a tie (run-to-run noise is a few percent).
const TIE: f64 = 0.03;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(1200);

#[derive(Debug, clap::Args)]
pub struct BenchArgs {
    /// Model id from models.toml [default: default_model from harness.toml]
    #[arg(add = crate::complete::models())]
    model: Option<String>,
    /// Override an arg for every variant: KEY=VALUE (KEY= removes it)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    sets: Vec<String>,
    /// Try several values: KEY=V1,V2,… or KEY=A..B[:STEP] (an empty value removes the arg); repeat for a matrix.
    /// The model as configured is measured first, as the baseline.
    #[arg(long = "sweep", value_name = "KEY=VALUES")]
    sweeps: Vec<String>,
    /// Repetitions of each speed workload
    #[arg(long, default_value_t = 3)]
    reps: u32,
    /// Write the sweep winner into models.toml (only if it beats the baseline by more than 3%)
    #[arg(long, requires = "sweeps")]
    apply: bool,
    /// Show the stored history instead of measuring
    #[arg(long, conflicts_with_all = ["sweeps", "apply"])]
    history: bool,
    /// Do not append the results to bench/<model>.jsonl
    #[arg(long)]
    no_save: bool,
    /// Run even if another llama process holds VRAM
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeedRecord {
    pub kind: String,
    #[serde(flatten)]
    pub run: RunInfo,
    pub prompts_sha: String,
    pub reps: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Speed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Speed {
    /// Generation tok/s, prose (mean of reps).
    pub tg: f64,
    pub tg_stdev: f64,
    /// Generation tok/s, code (MTP drafts are accepted more often in code).
    pub tg_code: f64,
    pub tg_code_stdev: f64,
    /// Prompt processing tok/s on the long prompt.
    pub pp_long: f64,
    pub long_prompt_tokens: u64,
    /// Tokens served from the prompt cache when the long prompt is sent again.
    pub long_cached_tokens: u64,
    pub mtp_accept: Option<f64>,
    pub load_secs: f64,
    /// VRAM used by llama-server after the measurement (buffers are allocated lazily).
    pub vram_mib: Option<u64>,
}

impl Speed {
    /// The number variants are ranked by: mean of prose and code generation.
    pub fn score(&self) -> f64 {
        (self.tg + self.tg_code) / 2.0
    }
}

pub async fn bench(cfg: &Config, args: BenchArgs, json_out: bool) -> Result<ExitCode> {
    let id = args
        .model
        .clone()
        .unwrap_or_else(|| cfg.harness.default_model.clone());
    cfg.model(&id)?;
    if args.history {
        return print_history(cfg, &id, json_out);
    }
    let prompts = Prompts::load(cfg)?;
    let variants = variants(&args.sets, &args.sweeps)?;
    // Resolve every variant up front: a typo should fail before the first 10-minute measurement.
    let mut resolved = Vec::new();
    for variant in &variants {
        let p = launch::prepare(cfg, &id, Tool::Server, false, variant)?;
        if resolved
            .iter()
            .any(|(_, q): &(Vec<String>, launch::Prepared)| q.args == p.args)
        {
            info!("skipping {}: same args as an earlier variant", label(variant));
            continue;
        }
        resolved.push((variant.clone(), p));
    }
    gpu_guard(args.force).await?;

    let mut results: Vec<SpeedRecord> = Vec::new();
    let total = resolved.len();
    for (n, (variant, p)) in resolved.iter().enumerate() {
        info!("[{}/{total}] {id} {}", n + 1, label(variant));
        let machine = crate::machine::probe(cfg);
        let run = RunInfo::new(cfg, &p.model, variant, &p.args, machine);
        let outcome = tokio::select! {
            r = measure_variant(cfg, &id, p, &prompts, args.reps) => r,
            _ = tokio::signal::ctrl_c() => return Err(Error::Refused("interrupted (the server was stopped)".into())),
        };
        let (result, failed) = match outcome {
            Ok(speed) => (Some(speed), None),
            Err(Failure(reason)) => {
                warn!("{}: {reason}", label(variant));
                (None, Some(reason))
            }
        };
        let record = SpeedRecord {
            kind: "speed".into(),
            run,
            prompts_sha: prompts.speed_sha(),
            reps: args.reps,
            result,
            failed,
        };
        report_one(cfg, &record);
        if !args.no_save {
            history::append(cfg, &id, &record)?;
        }
        results.push(record);
        if n + 1 < total {
            wait_gpu_free().await;
        }
    }

    if json_out {
        println!("{}", serde_json::to_string_pretty(&results)?);
    }
    if results.len() > 1 {
        print_table(&results);
    }
    let winner = pick(&results);
    if let Some(w) = winner.as_ref().filter(|_| results.len() > 1) {
        println!(
            "\nbest: {} ({:.1} tok/s, baseline {:.1})",
            label(&w.variant),
            w.score,
            w.baseline
        );
    }
    if args.apply {
        match &winner {
            Some(w) if w.beats_baseline => {
                crate::apply::apply(cfg, &id, &sweep_part(&w.variant, &args.sets))?
            }
            Some(_) => println!(
                "--apply: no variant beats the baseline by more than {:.0}%, models.toml unchanged",
                TIE * 100.0
            ),
            None => println!("--apply: no successful variant"),
        }
    }
    Ok(if results.iter().any(|r| r.result.is_some()) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

struct Failure(String);

async fn measure_variant(
    cfg: &Config,
    id: &str,
    p: &launch::Prepared,
    prompts: &Prompts,
    reps: u32,
) -> std::result::Result<Speed, Failure> {
    let fail = |e: Error| Failure(e.to_string());
    let server = &cfg.harness.server;
    let launch = ServerLaunch {
        model: &p.model.files[0],
        mmproj: p.model.mmproj.as_deref(),
        alias: id,
        host: crate::serve::health_host(&server.host),
        port: server.port,
        api_key_file: server.api_key_file.as_deref(),
    };
    let rendered = p
        .backend
        .render_server(&launch, &p.args, p.known.as_ref(), &[])
        .map_err(|e| fail(e.into()))?;
    let log = crate::verified::state_dir()
        .join("bench")
        .join(id)
        .join(format!("{}.log", crate::machine::now_utc().replace(':', "")));
    let mut srv = Background::start(&rendered.program, &rendered.argv, &log, launch.host, server.port)
        .await
        .map_err(fail)?;
    let load = srv
        .wait_ready(Duration::from_secs(server.health_timeout_secs))
        .await
        .map_err(|e| Failure(e.to_string()))?;
    info!("ready after {:.0?} (log {})", load, log.display());

    let client = Client::new(cfg).map_err(fail)?;
    let measured = workloads(&client, prompts, reps).await;
    if measured.is_err() {
        tokio::time::sleep(Duration::from_secs(2)).await; // let a crashing server finish exiting
    }
    // A crash under load (lazily allocated CUDA buffers) shows up as a failed request or a dead process.
    if let Some(status) = srv.exited() {
        return Err(Failure(format!(
            "llama-server crashed under load ({status}): {}",
            srv.log_tail(2)
        )));
    }
    let mut speed = measured.map_err(fail)?;
    speed.load_secs = load.as_secs_f64();
    speed.vram_mib = srv.pid().and_then(vram_of);
    srv.stop(Duration::from_secs(server.shutdown_grace_secs)).await;
    Ok(speed)
}

async fn workloads(client: &Client, prompts: &Prompts, reps: u32) -> Result<Speed> {
    let request = |text: &str, max_tokens: u32| {
        let mut body = json!({
            "messages": [{ "role": "user", "content": text }],
            "temperature": 0,
            "max_tokens": max_tokens,
        });
        if let Some(kwargs) = crate::ask::thinking_kwargs(Some(false), None) {
            body["chat_template_kwargs"] = kwargs;
        }
        body
    };
    client.chat(&request("Hi", 16), REQUEST_TIMEOUT).await?; // warm-up
    let mut speed = Speed::default();
    let (mut drafted, mut accepted) = (0u64, 0u64);
    for (fixed, code) in [(&prompts.speed, false), (&prompts.speed_code, true)] {
        let mut values = Vec::new();
        for _ in 0..reps {
            let t = timings(
                &client
                    .chat(&request(&fixed.text, fixed.max_tokens), REQUEST_TIMEOUT)
                    .await?,
            );
            values.push(num(&t, "predicted_per_second"));
            drafted += t["draft_n"].as_u64().unwrap_or(0);
            accepted += t["draft_n_accepted"].as_u64().unwrap_or(0);
        }
        let (mean, stdev) = mean_stdev(&values);
        if code {
            (speed.tg_code, speed.tg_code_stdev) = (mean, stdev);
        } else {
            (speed.tg, speed.tg_stdev) = (mean, stdev);
        }
    }
    speed.mtp_accept = (drafted > 0).then_some(accepted as f64 / drafted as f64);
    let long = format!("{}{}", prompts.long_text, prompts.long.suffix);
    let first = timings(
        &client
            .chat(&request(&long, prompts.long.max_tokens), REQUEST_TIMEOUT)
            .await?,
    );
    let second = timings(
        &client
            .chat(&request(&long, prompts.long.max_tokens), REQUEST_TIMEOUT)
            .await?,
    );
    speed.pp_long = num(&first, "prompt_per_second");
    speed.long_prompt_tokens =
        first["prompt_n"].as_u64().unwrap_or(0) + first["cache_n"].as_u64().unwrap_or(0);
    speed.long_cached_tokens = second["cache_n"].as_u64().unwrap_or(0);
    Ok(speed)
}

fn timings(response: &Value) -> Value {
    response["timings"].clone()
}

fn num(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap_or(0.0)
}

fn mean_stdev(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

fn vram_of(pid: u32) -> Option<u64> {
    let gpu = crate::gpu::probe().ok()?;
    gpu.devices
        .iter()
        .flat_map(|d| &d.processes)
        .find(|p| p.pid == pid)
        .and_then(|p| p.used_mib)
}

/// Refuses to measure next to another llama process: it skews speed and causes out-of-memory failures.
pub async fn gpu_guard(force: bool) -> Result<()> {
    let Ok(gpu) = crate::gpu::probe() else {
        return Ok(());
    };
    let busy: Vec<String> = gpu
        .devices
        .iter()
        .flat_map(|d| &d.processes)
        .filter(|p| p.name.starts_with("llama"))
        .map(|p| format!("{} (pid {})", p.name, p.pid))
        .collect();
    if busy.is_empty() {
        return Ok(());
    }
    let message = format!("{} holds VRAM: stop it first (or --force)", busy.join(", "));
    if force {
        warn!("{message}");
        Ok(())
    } else {
        Err(Error::Refused(message))
    }
}

/// After a server stops, the driver needs a moment to release its memory.
pub async fn wait_gpu_free() {
    for _ in 0..60 {
        let busy = crate::gpu::probe()
            .map(|g| {
                g.devices
                    .iter()
                    .flat_map(|d| &d.processes)
                    .any(|p| p.name.starts_with("llama"))
            })
            .unwrap_or(false);
        if !busy {
            return;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// The variants to run: the base `--set`s alone (baseline) when sweeping, then every sweep combination.
fn variants(sets: &[String], sweeps: &[String]) -> Result<Vec<Vec<String>>> {
    if sweeps.is_empty() {
        return Ok(vec![sets.to_vec()]);
    }
    let mut combos: Vec<Vec<String>> = vec![Vec::new()];
    for sweep in sweeps {
        let (key, values) = parse_sweep(sweep)?;
        combos = combos
            .iter()
            .flat_map(|c| {
                let key = &key;
                values.iter().map(move |v| {
                    let mut next = c.clone();
                    next.push(format!("{key}={v}"));
                    next
                })
            })
            .collect();
    }
    let mut out = vec![sets.to_vec()];
    out.extend(
        combos
            .into_iter()
            .map(|c| sets.iter().cloned().chain(c).collect()),
    );
    Ok(out)
}

/// `KEY=V1,V2` or `KEY=A..B[:STEP]` (integers, descending if A > B); values can be mixed: `n-cpu-moe=,28..32:2`.
fn parse_sweep(sweep: &str) -> Result<(String, Vec<String>)> {
    let bad = |why: &str| Error::Refused(format!("--sweep {sweep}: {why}"));
    let (key, spec) = sweep.split_once('=').ok_or_else(|| bad("expected KEY=VALUES"))?;
    let key = key.trim_start_matches('-');
    if key.is_empty() {
        return Err(bad("empty key"));
    }
    let mut values = Vec::new();
    for part in spec.split(',') {
        let Some((from, rest)) = part.split_once("..") else {
            values.push(part.to_owned());
            continue;
        };
        let (to, step) = rest.split_once(':').unwrap_or((rest, "1"));
        let parse = |s: &str| s.trim().parse::<i64>().map_err(|_| bad("ranges need integers"));
        let (from, to, step) = (parse(from)?, parse(to)?, parse(step)?);
        if step <= 0 {
            return Err(bad("the step must be positive"));
        }
        let mut v = from;
        while (from <= to && v <= to) || (from > to && v >= to) {
            values.push(v.to_string());
            v = if from <= to { v + step } else { v - step };
        }
    }
    if values.is_empty() {
        return Err(bad("no values"));
    }
    Ok((key.to_owned(), values))
}

fn label(variant: &[String]) -> String {
    if variant.is_empty() {
        "(as configured)".into()
    } else {
        variant.join(" ")
    }
}

/// The sweep's own settings of a variant (without the base `--set`s every variant shares).
fn sweep_part(variant: &[String], sets: &[String]) -> Vec<String> {
    variant.iter().skip(sets.len()).cloned().collect()
}

struct Winner {
    variant: Vec<String>,
    score: f64,
    baseline: f64,
    beats_baseline: bool,
}

fn pick(results: &[SpeedRecord]) -> Option<Winner> {
    let baseline = results.first()?.result.as_ref().map(Speed::score).unwrap_or(0.0);
    let best = results
        .iter()
        .filter_map(|r| r.result.as_ref().map(|s| (r, s.score())))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let is_baseline = std::ptr::eq(best.0, &results[0]);
    Some(Winner {
        variant: best.0.run.variant.clone(),
        score: best.1,
        baseline,
        beats_baseline: !is_baseline && best.1 > baseline * (1.0 + TIE),
    })
}

/// One result, compared with the last comparable run (same model, variant and workload).
fn report_one(cfg: &Config, record: &SpeedRecord) {
    let Some(s) = &record.result else {
        println!(
            "{}: FAILED {}",
            label(&record.run.variant),
            record.failed.as_deref().unwrap_or("")
        );
        return;
    };
    let previous = history::read::<SpeedRecord>(cfg, &record.run.model, "speed")
        .into_iter()
        .rev()
        .find(|r| {
            r.run.variant == record.run.variant && r.prompts_sha == record.prompts_sha && r.result.is_some()
        });
    let prev = previous.as_ref().and_then(|p| p.result.as_ref());
    let delta = |new: f64, old: Option<f64>| match old {
        Some(old) if old > 0.0 => format!(" ({:+.1}%)", (new / old - 1.0) * 100.0),
        _ => String::new(),
    };
    println!(
        "{}: prose {:.1} ±{:.1}{}, code {:.1} ±{:.1}{}, prompt {:.0}{} tok/s, MTP {}, load {:.0} s, VRAM {}",
        label(&record.run.variant),
        s.tg,
        s.tg_stdev,
        delta(s.tg, prev.map(|p| p.tg)),
        s.tg_code,
        s.tg_code_stdev,
        delta(s.tg_code, prev.map(|p| p.tg_code)),
        s.pp_long,
        delta(s.pp_long, prev.map(|p| p.pp_long)),
        s.mtp_accept
            .map(|a| format!("{:.0}%", a * 100.0))
            .unwrap_or_else(|| "off".into()),
        s.load_secs,
        s.vram_mib
            .map(|m| format!("{m} MiB"))
            .unwrap_or_else(|| "?".into()),
    );
    if s.long_cached_tokens == 0 {
        warn!("the repeated long prompt was not served from the prompt cache");
    }
    if let Some(p) = &previous {
        let changes = record.run.changes_since(&p.run);
        println!(
            "    vs {} ({}): {}",
            &p.run.date[..10],
            history::short(&p.run.build.commit),
            if changes.is_empty() {
                "nothing changed (noise)".into()
            } else {
                changes.join(", ")
            }
        );
    }
}

fn print_table(results: &[SpeedRecord]) {
    println!(
        "\n{:<36} {:>7} {:>7} {:>7} {:>5} {:>7}",
        "variant", "prose", "code", "prompt", "MTP", "VRAM"
    );
    for r in results {
        match &r.result {
            Some(s) => println!(
                "{:<36} {:>7.1} {:>7.1} {:>7.0} {:>5} {:>7}",
                label(&r.run.variant),
                s.tg,
                s.tg_code,
                s.pp_long,
                s.mtp_accept
                    .map(|a| format!("{:.0}%", a * 100.0))
                    .unwrap_or_else(|| "-".into()),
                s.vram_mib.map(|m| m.to_string()).unwrap_or_else(|| "?".into())
            ),
            None => println!(
                "{:<36} failed: {}",
                label(&r.run.variant),
                r.failed.as_deref().unwrap_or("")
            ),
        }
    }
}

fn print_history(cfg: &Config, id: &str, json_out: bool) -> Result<ExitCode> {
    let records = history::read::<SpeedRecord>(cfg, id, "speed");
    if json_out {
        println!("{}", serde_json::to_string_pretty(&records)?);
        return Ok(ExitCode::SUCCESS);
    }
    if records.is_empty() {
        println!("no speed history for {id} (kachelctl bench {id})");
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "{:<17} {:<9} {:<30} {:>6} {:>6} {:>6} {:>5} {:>6}",
        "date", "llama.cpp", "variant", "prose", "code", "prompt", "MTP", "VRAM"
    );
    for r in &records {
        let date = r.run.date.get(..16).unwrap_or(&r.run.date).replace('T', " ");
        let commit = history::short(&r.run.build.commit);
        match &r.result {
            Some(s) => println!(
                "{date:<17} {commit:<9} {:<30} {:>6.1} {:>6.1} {:>6.0} {:>5} {:>6}",
                label(&r.run.variant),
                s.tg,
                s.tg_code,
                s.pp_long,
                s.mtp_accept
                    .map(|a| format!("{:.0}%", a * 100.0))
                    .unwrap_or_else(|| "-".into()),
                s.vram_mib.map(|m| m.to_string()).unwrap_or_else(|| "?".into())
            ),
            None => println!("{date:<17} {commit:<9} {:<30} failed", label(&r.run.variant)),
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweeps() -> std::result::Result<(), Box<dyn std::error::Error>> {
        assert_eq!(parse_sweep("n-cpu-moe=,28..32:2")?.1, ["", "28", "30", "32"]);
        assert_eq!(parse_sweep("n-cpu-moe=33..31")?.1, ["33", "32", "31"]);
        assert_eq!(parse_sweep("cache-type-k=f16,q8_0")?.1, ["f16", "q8_0"]);
        assert!(parse_sweep("n-cpu-moe=1..3:0").is_err());
        let v = variants(&["threads=8".into()], &["a=1,2".into(), "b=x".into()])?;
        assert_eq!(
            v,
            [
                vec!["threads=8"],
                vec!["threads=8", "a=1", "b=x"],
                vec!["threads=8", "a=2", "b=x"]
            ]
        );
        assert_eq!(sweep_part(&v[1], &["threads=8".into()]), ["a=1", "b=x"]);
        Ok(())
    }

    #[test]
    fn stats() {
        let (m, s) = mean_stdev(&[60.0, 62.0, 64.0]);
        assert!((m - 62.0).abs() < 1e-9 && (s - 2.0).abs() < 1e-9);
    }
}
