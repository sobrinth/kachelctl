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
    /// What to measure: `speed` (generation and prompt tok/s) or `cache` (tokens re-processed in multi-turn,
    /// regenerate, edit and conversation-switch requests)
    #[arg(long, value_enum, default_value_t = Scenario::Speed)]
    scenario: Scenario,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Scenario {
    Speed,
    Cache,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheRecord {
    pub kind: String,
    #[serde(flatten)]
    pub run: RunInfo,
    pub prompts_sha: String,
    #[serde(default)]
    pub steps: Vec<CacheStep>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheStep {
    pub step: String,
    /// Tokens of the request.
    pub prompt_tokens: u64,
    /// Of these, processed again (the rest came from the slot or the RAM prompt cache).
    pub processed: u64,
    pub prompt_ms: f64,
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
    /// Generation tok/s, returning an edited file (output repeats the input: n-gram drafting).
    pub tg_edit: f64,
    pub tg_edit_stdev: f64,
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
    /// The number variants are ranked by: mean generation speed of the workloads (older records lack `edit`).
    pub fn score(&self) -> f64 {
        if self.tg_edit > 0.0 {
            (self.tg + self.tg_code + self.tg_edit) / 3.0
        } else {
            (self.tg + self.tg_code) / 2.0
        }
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
    if args.apply && args.scenario != Scenario::Speed {
        return Err(Error::Refused(
            "--apply ranks by speed: use it with --scenario speed".into(),
        ));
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
    if resolved.len() > 1 {
        let list: Vec<String> = resolved.iter().map(|(v, _)| label(v)).collect();
        info!("{} variants: {}", list.len(), list.join(" | "));
    }

    let mut results: Vec<SpeedRecord> = Vec::new();
    let mut cache_results: Vec<CacheRecord> = Vec::new();
    let total = resolved.len();
    for (n, (variant, p)) in resolved.iter().enumerate() {
        info!("[{}/{total}] {id} {}", n + 1, label(variant));
        let machine = crate::machine::probe(cfg);
        let run = RunInfo::new(cfg, &p.model, variant, &p.args, machine);
        let outcome = tokio::select! {
            r = measure_variant(cfg, &id, p, &prompts, args.reps, args.scenario) => r,
            _ = tokio::signal::ctrl_c() => return Err(Error::Refused("interrupted (the server was stopped)".into())),
        };
        if let Err(Failure(reason)) = &outcome {
            warn!("{}: {reason}", label(variant));
        }
        if args.scenario == Scenario::Cache {
            let (steps, failed) = match outcome {
                Ok(Measured::Cache(steps)) => (steps, None),
                Ok(Measured::Speed(_)) => (Vec::new(), Some("wrong scenario".into())),
                Err(Failure(reason)) => (Vec::new(), Some(reason)),
            };
            let record = CacheRecord {
                kind: "cache".into(),
                run,
                prompts_sha: prompts.cache_sha(),
                steps,
                failed,
            };
            report_cache(cfg, &record);
            if !args.no_save {
                history::append(cfg, &id, &record)?;
            }
            cache_results.push(record);
            if n + 1 < total {
                wait_gpu_free().await;
            }
            continue;
        }
        let (result, failed) = match outcome {
            Ok(Measured::Speed(speed)) => (Some(speed), None),
            Ok(Measured::Cache(_)) => (None, Some("wrong scenario".into())),
            Err(Failure(reason)) => (None, Some(reason)),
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

    if args.scenario == Scenario::Cache {
        if json_out {
            println!("{}", serde_json::to_string_pretty(&cache_results)?);
        }
        if cache_results.len() > 1 {
            print_cache_table(&cache_results);
        }
        return Ok(if cache_results.iter().any(|r| r.failed.is_none()) {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        });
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
            "\n{}best: {} ({} tok/s, baseline {:.1})",
            crate::style::pick("🏆 ", ""),
            crate::style::name(label(&w.variant)),
            crate::style::bold(format!("{:.1}", w.score)),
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

enum Measured {
    Speed(Speed),
    Cache(Vec<CacheStep>),
}

async fn measure_variant(
    cfg: &Config,
    id: &str,
    p: &launch::Prepared,
    prompts: &Prompts,
    reps: u32,
    scenario: Scenario,
) -> std::result::Result<Measured, Failure> {
    let fail = |e: Error| Failure(e.to_string());
    let server = &cfg.harness.server;
    let launch = ServerLaunch {
        model: &p.model.files[0],
        mmproj: p.model.mmproj.as_deref(),
        alias: id,
        host: crate::serve::health_host(&server.host),
        port: server.port,
        api_key_file: server.api_key_file.as_deref(),
        slot_save_path: None,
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
    let measured = match scenario {
        Scenario::Speed => workloads(&client, prompts, reps).await.map(Measured::Speed),
        Scenario::Cache => cache_steps(&client, prompts).await.map(Measured::Cache),
    };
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
    let mut measured = measured.map_err(fail)?;
    if let Measured::Speed(speed) = &mut measured {
        speed.load_secs = load.as_secs_f64();
        speed.vram_mib = srv.pid().and_then(vram_of);
    }
    srv.stop(Duration::from_secs(server.shutdown_grace_secs)).await;
    Ok(measured)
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
    for (n, fixed) in [&prompts.speed, &prompts.speed_code, &prompts.speed_edit]
        .into_iter()
        .enumerate()
    {
        let mut values = Vec::new();
        for rep in 0..reps as usize {
            let text = fixed.prompt(rep);
            let t = timings(
                &client
                    .chat(&request(&text, fixed.max_tokens), REQUEST_TIMEOUT)
                    .await?,
            );
            values.push(num(&t, "predicted_per_second"));
            drafted += t["draft_n"].as_u64().unwrap_or(0);
            accepted += t["draft_n_accepted"].as_u64().unwrap_or(0);
        }
        let (mean, stdev) = mean_stdev(&values);
        match n {
            0 => (speed.tg, speed.tg_stdev) = (mean, stdev),
            1 => (speed.tg_code, speed.tg_code_stdev) = (mean, stdev),
            _ => (speed.tg_edit, speed.tg_edit_stdev) = (mean, stdev),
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

/// The cache scenario: what a chat client or agent sends, and how much of it the server processes again.
async fn cache_steps(client: &Client, prompts: &Prompts) -> Result<Vec<CacheStep>> {
    let c = &prompts.cache;
    let body = |messages: Value| {
        let mut body = json!({ "messages": messages, "temperature": 0, "max_tokens": c.max_tokens });
        if let Some(kwargs) = crate::ask::thinking_kwargs(Some(false), None) {
            body["chat_template_kwargs"] = kwargs;
        }
        body
    };
    let user = |text: String| json!({ "role": "user", "content": text });
    let first_a = user(format!("{}\n\n{}", c.text_a, c.question));
    let mut steps = Vec::new();
    client
        .chat(&body(json!([user("Hi".into())])), REQUEST_TIMEOUT)
        .await?; // warm-up, not counted
    let answer = cache_step(client, &mut steps, "cold document", body(json!([first_a]))).await?;
    let answer = answer["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let turn_two = json!([first_a, { "role": "assistant", "content": answer }, user(c.follow_up.clone())]);
    cache_step(client, &mut steps, "next turn", body(turn_two.clone())).await?;
    cache_step(client, &mut steps, "regenerate", body(turn_two.clone())).await?;
    let edited = json!([user(format!("{}\n\n{}", c.text_a, c.question_edited))]);
    cache_step(client, &mut steps, "edit first message", body(edited)).await?;
    let other = json!([user(format!("{}\n\n{}", c.text_b, c.question))]);
    cache_step(client, &mut steps, "other conversation", body(other)).await?;
    cache_step(client, &mut steps, "back to the first", body(turn_two)).await?;
    Ok(steps)
}

async fn cache_step(client: &Client, steps: &mut Vec<CacheStep>, name: &str, body: Value) -> Result<Value> {
    let response = client.chat(&body, REQUEST_TIMEOUT).await?;
    let t = timings(&response);
    let processed = t["prompt_n"].as_u64().unwrap_or(0);
    steps.push(CacheStep {
        step: name.to_owned(),
        prompt_tokens: processed + t["cache_n"].as_u64().unwrap_or(0),
        processed,
        prompt_ms: num(&t, "prompt_ms"),
    });
    Ok(response)
}

fn report_cache(cfg: &Config, record: &CacheRecord) {
    if let Some(reason) = &record.failed {
        println!(
            "{}{}: {}",
            crate::style::pick("❌ ", ""),
            crate::style::name(label(&record.run.variant)),
            crate::style::bad(format!("FAILED {reason}"))
        );
        return;
    }
    let previous = history::read::<CacheRecord>(cfg, &record.run.model, "cache")
        .into_iter()
        .rev()
        .find(|r| {
            r.run.variant == record.run.variant && r.prompts_sha == record.prompts_sha && r.failed.is_none()
        });
    println!("{}:", crate::style::name(label(&record.run.variant)));
    for s in &record.steps {
        let before = previous
            .as_ref()
            .and_then(|p| p.steps.iter().find(|o| o.step == s.step))
            .map(|o| format!("  (before: {})", o.processed))
            .unwrap_or_default();
        println!(
            "  {:<20} {:>6} of {:>6} tokens processed, {:>6.0} ms{before}",
            s.step, s.processed, s.prompt_tokens, s.prompt_ms
        );
    }
}

fn print_cache_table(results: &[CacheRecord]) {
    let Some(first) = results.iter().find(|r| r.failed.is_none()) else {
        return;
    };
    let mut header = format!("\n{:<36}", "tokens processed");
    for s in &first.steps {
        header.push_str(&format!(" {:>9}", s.step.split_whitespace().next().unwrap_or("")));
    }
    println!("{}", crate::style::bold(header));
    for r in results {
        let mut line = format!("{:<36}", label(&r.run.variant));
        if r.failed.is_some() {
            line.push_str(&crate::style::bad(" failed"));
        }
        for s in &r.steps {
            line.push_str(&format!(" {:>9}", s.processed));
        }
        println!("{line}");
    }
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
    // `|` separates values when a value itself contains commas (`spec-type=draft-mtp|draft-mtp,ngram-mod`).
    let separator = if spec.contains('|') { '|' } else { ',' };
    if separator == ',' && spec.contains(',') && !spec.contains("..") && spec.chars().any(char::is_alphabetic)
    {
        warn!(
            "--sweep {sweep}: values split at commas; for one value containing commas use `|` (e.g. `{key}=a,b|`)"
        );
    }
    let mut values = Vec::new();
    for part in spec.split(separator) {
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

/// The best variant that does not make any workload slower than the baseline by more than [`REGRESSION`]:
/// a large gain on one workload (n-gram drafting on edits) must not buy a loss on the others.
fn pick(results: &[SpeedRecord]) -> Option<Winner> {
    let base = results.first()?.result.as_ref();
    let baseline = base.map(Speed::score).unwrap_or(0.0);
    let acceptable = |s: &Speed| base.is_none_or(|b| regressions(b, s).is_empty());
    let best = results
        .iter()
        .filter_map(|r| {
            r.result
                .as_ref()
                .filter(|s| acceptable(s))
                .map(|s| (r, s.score()))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    for r in &results[1..] {
        if let (Some(b), Some(s)) = (base, &r.result) {
            let lost = regressions(b, s);
            if !lost.is_empty() {
                println!(
                    "{}{}: {}",
                    crate::style::pick("🐢 ", ""),
                    crate::style::name(label(&r.run.variant)),
                    crate::style::warn(format!("not eligible, slower on {}", lost.join(", ")))
                );
            }
        }
    }
    let is_baseline = std::ptr::eq(best.0, &results[0]);
    Some(Winner {
        variant: best.0.run.variant.clone(),
        score: best.1,
        baseline,
        beats_baseline: !is_baseline && best.1 > baseline * (1.0 + TIE),
    })
}

/// A workload counts as slower beyond run-to-run noise (a few percent).
const REGRESSION: f64 = 0.05;

fn regressions(base: &Speed, s: &Speed) -> Vec<String> {
    [
        ("prose", base.tg, s.tg),
        ("code", base.tg_code, s.tg_code),
        ("edit", base.tg_edit, s.tg_edit),
        ("prompt", base.pp_long, s.pp_long),
    ]
    .into_iter()
    .filter(|(_, b, n)| *b > 0.0 && *n < b * (1.0 - REGRESSION))
    .map(|(name, b, n)| format!("{name} {:+.0}%", (n / b - 1.0) * 100.0))
    .collect()
}

/// One result, compared with the last comparable run (same model, variant and workload).
fn report_one(cfg: &Config, record: &SpeedRecord) {
    let Some(s) = &record.result else {
        println!(
            "{}{}: {}",
            crate::style::pick("❌ ", ""),
            crate::style::name(label(&record.run.variant)),
            crate::style::bad(format!("FAILED {}", record.failed.as_deref().unwrap_or("")))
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
    // Coloured against run-to-run noise (~2%): green faster, red slower, dim the same.
    let delta = |new: f64, old: Option<f64>| match old {
        Some(old) if old > 0.0 => {
            let change = new / old - 1.0;
            crate::style::delta(change, 0.02, true, format!(" ({:+.1}%)", change * 100.0))
        }
        _ => String::new(),
    };
    let b = |v: f64| crate::style::bold(format!("{v:.1}"));
    println!(
        "{}{}: prose {} ±{:.1}{}, code {} ±{:.1}{}, edit {} ±{:.1}{}, prompt {:.0}{} tok/s, MTP {}, load {:.0} s, VRAM {}",
        crate::style::pick("📊 ", ""),
        crate::style::name(label(&record.run.variant)),
        b(s.tg),
        s.tg_stdev,
        delta(s.tg, prev.map(|p| p.tg)),
        b(s.tg_code),
        s.tg_code_stdev,
        delta(s.tg_code, prev.map(|p| p.tg_code)),
        b(s.tg_edit),
        s.tg_edit_stdev,
        delta(s.tg_edit, prev.map(|p| p.tg_edit)),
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
            "    {}",
            crate::style::dim(format!(
                "vs {} ({}): {}",
                &p.run.date[..10],
                history::short(&p.run.build.commit),
                if changes.is_empty() {
                    "nothing changed (noise)".into()
                } else {
                    changes.join(", ")
                }
            ))
        );
    }
}

fn print_table(results: &[SpeedRecord]) {
    println!(
        "\n{}",
        crate::style::bold(format!(
            "{:<36} {:>7} {:>7} {:>7} {:>7} {:>5} {:>7}",
            "variant", "prose", "code", "edit", "prompt", "MTP", "VRAM"
        ))
    );
    for r in results {
        match &r.result {
            Some(s) => println!(
                "{:<36} {:>7.1} {:>7.1} {:>7.1} {:>7.0} {:>5} {:>7}",
                label(&r.run.variant),
                s.tg,
                s.tg_code,
                s.tg_edit,
                s.pp_long,
                s.mtp_accept
                    .map(|a| format!("{:.0}%", a * 100.0))
                    .unwrap_or_else(|| "-".into()),
                s.vram_mib.map(|m| m.to_string()).unwrap_or_else(|| "?".into())
            ),
            None => println!(
                "{:<36} {}",
                label(&r.run.variant),
                crate::style::bad(format!("failed: {}", r.failed.as_deref().unwrap_or("")))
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
        "{}",
        crate::style::bold(format!(
            "{:<17} {:<9} {:<30} {:>6} {:>6} {:>6} {:>6} {:>5} {:>6}",
            "date", "llama.cpp", "variant", "prose", "code", "edit", "prompt", "MTP", "VRAM"
        ))
    );
    for r in &records {
        let date = r.run.date.get(..16).unwrap_or(&r.run.date).replace('T', " ");
        let commit = history::short(&r.run.build.commit);
        match &r.result {
            Some(s) => println!(
                "{date:<17} {commit:<9} {:<30} {:>6.1} {:>6.1} {:>6.1} {:>6.0} {:>5} {:>6}",
                label(&r.run.variant),
                s.tg,
                s.tg_code,
                s.tg_edit,
                s.pp_long,
                s.mtp_accept
                    .map(|a| format!("{:.0}%", a * 100.0))
                    .unwrap_or_else(|| "-".into()),
                s.vram_mib.map(|m| m.to_string()).unwrap_or_else(|| "?".into())
            ),
            None => println!(
                "{date:<17} {commit:<9} {:<30} {}",
                label(&r.run.variant),
                crate::style::bad("failed")
            ),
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
        assert_eq!(
            parse_sweep("spec-type=draft-mtp|draft-mtp,ngram-mod|")?.1,
            ["draft-mtp", "draft-mtp,ngram-mod", ""]
        );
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
