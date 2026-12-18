//! `kachelctl quality`: does the model still predict and answer like before?
//!
//! - **KL divergence** (llama-perplexity): the model's token distributions over a fixed corpus against stored
//!   reference logits. A control run (the model as configured) is always included: on the build that made the
//!   reference it is the noise floor, on a newer build it is the drift the update caused. `--set` adds a variant
//!   (e.g. a KV type), `--reference` takes the logits of another model (e.g. a bigger quant).
//! - **Prompt suite** (prompts/quality.toml): fixed prompts on a real server, graded by regex / JSON where possible.
//!
//! Both are appended to `bench/<model>.jsonl` (`kld`, `prompts`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use backend::{ServerLaunch, Tool};
use config::Config;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{info, warn};

use crate::client::Client;
use crate::history::{self, RunInfo};
use crate::prompts::{Prompts, SuitePrompt};
use crate::server::Background;
use crate::{Error, Result, launch};

/// Args llama-perplexity gets from `quality` itself, or that only matter to a server.
const PERPLEXITY_OWN: &[&str] = &["ctx-size", "batch-size", "parallel"];

#[derive(Debug, clap::Args)]
pub struct QualityArgs {
    /// Model id from models.toml [default: default_model from harness.toml]
    #[arg(add = crate::complete::models())]
    model: Option<String>,
    /// A variant to check next to the control: KEY=VALUE (KEY= removes it)
    #[arg(long = "set", value_name = "KEY=VALUE")]
    sets: Vec<String>,
    /// Only the KL divergence check
    #[arg(long, conflicts_with = "prompts")]
    kld: bool,
    /// Only the prompt suite
    #[arg(long)]
    prompts: bool,
    /// Model whose logits are the reference [default: the model itself]
    #[arg(long, add = crate::complete::models())]
    reference: Option<String>,
    /// Compute the reference again on the current build
    #[arg(long)]
    new_reference: bool,
    /// Tokens per chunk (KL divergence; quantized-KV errors grow with depth)
    #[arg(long, default_value_t = 8192)]
    chunk: u32,
    /// Chunks of the corpus to score
    #[arg(long, default_value_t = 4)]
    chunks: u32,
    /// Do not append the results to bench/<model>.jsonl
    #[arg(long)]
    no_save: bool,
    /// Run even if another llama process holds VRAM
    #[arg(long)]
    force: bool,
}

pub async fn quality(cfg: &Config, args: QualityArgs, json_out: bool) -> Result<ExitCode> {
    let id = args
        .model
        .clone()
        .unwrap_or_else(|| cfg.harness.default_model.clone());
    cfg.model(&id)?;
    crate::bench::gpu_guard(args.force).await?;
    let mut out = Vec::new();
    let both = !args.kld && !args.prompts;
    let work = async {
        if args.kld || both {
            out.extend(
                kld(cfg, &id, &args)
                    .await?
                    .into_iter()
                    .map(|r| serde_json::to_value(r).unwrap_or_default()),
            );
        }
        if args.prompts || both {
            if !out.is_empty() {
                crate::bench::wait_gpu_free().await;
            }
            out.push(serde_json::to_value(prompt_suite(cfg, &id, &args).await?)?);
        }
        Ok::<_, Error>(())
    };
    tokio::select! {
        r = work => r?,
        _ = tokio::signal::ctrl_c() => return Err(Error::Refused("interrupted (child processes were stopped)".into())),
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&out)?);
    }
    Ok(ExitCode::SUCCESS)
}

// ---- KL divergence ------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Reference {
    pub model: String,
    pub file_sha256: String,
    pub corpus_sha: String,
    pub chunk: u32,
    pub chunks: u32,
    pub build_commit: String,
    pub created: String,
    /// The logits file, relative to the KLD cache dir.
    pub logits: String,
    pub argv: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KldRecord {
    pub kind: String,
    #[serde(flatten)]
    pub run: RunInfo,
    pub reference: Reference,
    pub result: Kld,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Kld {
    pub kld_mean: f64,
    pub kld_99: f64,
    pub kld_max: f64,
    /// Percent of tokens where the most likely token is the same as in the reference.
    pub same_top: f64,
    pub ppl: f64,
    pub ppl_ratio: f64,
}

async fn kld(cfg: &Config, id: &str, args: &QualityArgs) -> Result<Vec<KldRecord>> {
    let dir = config::expand_home(&cfg.harness.models_dir).join(".cache/kld");
    std::fs::create_dir_all(&dir).map_err(|source| Error::Io {
        context: format!("creating {}", dir.display()),
        source,
    })?;
    let corpus = corpus(cfg, &dir)?;
    let corpus_sha = hub::sha256_file(&corpus).map_err(Error::Hub)?[..12].to_owned();
    let logs = crate::verified::state_dir()
        .join("quality")
        .join(id)
        .join(crate::machine::now_utc().replace(':', ""));
    let common = |base: &Path| {
        vec![
            "-f".to_owned(),
            corpus.display().to_string(),
            "-c".into(),
            args.chunk.to_string(),
            "-b".into(),
            args.chunk.to_string(),
            "--chunks".into(),
            args.chunks.to_string(),
            "--kl-divergence-base".into(),
            base.display().to_string(),
        ]
    };

    let ref_id = args.reference.clone().unwrap_or_else(|| id.to_owned());
    let reference = match find_reference(cfg, &dir, &ref_id, &corpus_sha, args)? {
        Some(r) => r,
        None => {
            let p = launch::prepare(cfg, &ref_id, Tool::Perplexity, false, &[])?;
            let file_sha256 = file_sha(cfg, &p.model.files[0]);
            let commit = RunInfo::new(cfg, &p.model, &[], &p.args, Default::default())
                .build
                .commit;
            let name = format!(
                "{ref_id}-{corpus_sha}-c{}-n{}-{}.logits",
                args.chunk,
                args.chunks,
                history::short(&commit)
            );
            let rendered = render(&p, common(&dir.join(&name)))?;
            info!(
                "reference: {ref_id} on llama.cpp {} -> {}",
                history::short(&commit),
                dir.join(&name).display()
            );
            run_logged(&rendered.program, &rendered.argv, &logs.join("reference.log")).await?;
            let r = Reference {
                model: ref_id.clone(),
                file_sha256,
                corpus_sha: corpus_sha.clone(),
                chunk: args.chunk,
                chunks: args.chunks,
                build_commit: commit,
                created: crate::machine::now_utc(),
                logits: name.clone(),
                argv: rendered.argv.clone(),
            };
            let meta = dir.join(name.replace(".logits", ".toml"));
            let text = toml::to_string(&r).map_err(|e| Error::Refused(format!("reference metadata: {e}")))?;
            std::fs::write(&meta, text).map_err(|source| Error::Io {
                context: format!("writing {}", meta.display()),
                source,
            })?;
            r
        }
    };
    let base = dir.join(&reference.logits);

    let mut variants: Vec<Vec<String>> = vec![Vec::new()];
    if !args.sets.is_empty() {
        variants.push(args.sets.clone());
    }
    let mut records = Vec::new();
    for variant in variants {
        let p = launch::prepare(cfg, id, Tool::Perplexity, false, &variant)?;
        let mut extra = common(&base);
        extra.push("--kl-divergence".into());
        let rendered = render(&p, extra)?;
        let name = if variant.is_empty() {
            "control".to_owned()
        } else {
            variant.join("_").replace(['/', '='], "-")
        };
        info!("{id} {}: KL divergence vs {}", label(&variant), reference.logits);
        let log = logs.join(format!("{name}.log"));
        run_logged(&rendered.program, &rendered.argv, &log).await?;
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        let result =
            parse_kld(&text).ok_or_else(|| Error::Refused(format!("no KLD summary in {}", log.display())))?;
        let run = RunInfo::new(cfg, &p.model, &variant, &p.args, crate::machine::probe(cfg));
        let record = KldRecord {
            kind: "kld".into(),
            run,
            reference: reference.clone(),
            result,
        };
        report_kld(cfg, &record);
        if !args.no_save {
            history::append(cfg, id, &record)?;
        }
        records.push(record);
    }
    println!(
        "  Read: KLD < 0.005 and same top > 98%: no practical difference. 0.01–0.05: noticeable in long \
         generations (code, other languages first). The 4-bit weight quantization itself is a few hundredths."
    );
    Ok(records)
}

fn render(p: &launch::Prepared, extra: Vec<String>) -> Result<backend::Rendered> {
    let mut args = p.args.clone();
    for key in PERPLEXITY_OWN {
        args.remove(*key);
    }
    // Args llama-perplexity does not know (server-only, MTP, sampling of the chat template) are dropped quietly.
    Ok(p.backend.render_tool(
        Tool::Perplexity,
        &p.model.files[0],
        None,
        &args,
        p.known.as_ref(),
        &extra,
    )?)
}

fn file_sha(cfg: &Config, path: &Path) -> String {
    cfg.locked_file(path)
        .map(|f| f.sha256.clone())
        .unwrap_or_else(|| format!("unpinned:{}", path.display()))
}

/// A stored reference for this model file, corpus and chunking: preferably from the current build.
fn find_reference(
    cfg: &Config,
    dir: &Path,
    ref_id: &str,
    corpus_sha: &str,
    args: &QualityArgs,
) -> Result<Option<Reference>> {
    if args.new_reference {
        return Ok(None);
    }
    let model = cfg.model(ref_id)?;
    let sha = file_sha(cfg, &model.files[0]);
    let commit = RunInfo::new(cfg, &model, &[], &Default::default(), Default::default())
        .build
        .commit;
    let mut found: Vec<Reference> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "toml"))
        .filter_map(|p| toml::from_str::<Reference>(&std::fs::read_to_string(&p).ok()?).ok())
        .filter(|r| {
            r.file_sha256 == sha
                && r.corpus_sha == corpus_sha
                && r.chunk == args.chunk
                && r.chunks == args.chunks
                && dir.join(&r.logits).is_file()
        })
        .collect();
    found.sort_by(|a, b| (a.build_commit == commit, &a.created).cmp(&(b.build_commit == commit, &b.created)));
    let pick = found.pop();
    if let Some(r) = &pick {
        if r.build_commit == commit {
            info!(
                "reference {} (this build: the control run is the noise floor)",
                r.logits
            );
        } else {
            info!(
                "reference {} from llama.cpp {}: the control run shows what the build change did (--new-reference to start over)",
                r.logits,
                history::short(&r.build_commit)
            );
        }
    }
    Ok(pick)
}

/// The fixed corpus: built once from the built-in docs and llama.cpp's code (prose and code, what the model is used for), then
/// kept as is, so results stay comparable even when the sources change.
fn corpus(cfg: &Config, dir: &Path) -> Result<PathBuf> {
    let path = dir.join("corpus.txt");
    if path.is_file() {
        return Ok(path);
    }
    // Prose: the built-in document prompts (architecture docs and the setup guide). Code: llama.cpp's own sources.
    let mut text: String = ["cache-a.md", "cache-b.md", "long.md"]
        .into_iter()
        .filter_map(crate::prompts::builtin)
        .collect();
    let src = config::expand_home(&cfg.harness.llama_cpp.src);
    for rel in [
        "docs/build.md",
        "tools/server/README.md",
        "src/llama-context.cpp",
        "common/fit.cpp",
    ] {
        let source = src.join(rel);
        match std::fs::read_to_string(&source) {
            Ok(t) => text.push_str(&t),
            Err(e) => warn!("corpus: skipping {}: {e}", source.display()),
        }
    }
    std::fs::write(&path, text).map_err(|source| Error::Io {
        context: format!("writing {}", path.display()),
        source,
    })?;
    info!("corpus built: {}", path.display());
    Ok(path)
}

async fn run_logged(program: &Path, argv: &[String], log: &Path) -> Result<()> {
    let io = |context: String| move |source| Error::Io { context, source };
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir).map_err(io(format!("creating {}", dir.display())))?;
    }
    let file = std::fs::File::create(log).map_err(io(format!("creating {}", log.display())))?;
    let err = file
        .try_clone()
        .map_err(io(format!("opening {}", log.display())))?;
    let started = Instant::now();
    let status = tokio::process::Command::new(program)
        .args(argv)
        .process_group(0)
        .stdin(std::process::Stdio::null())
        .stdout(file)
        .stderr(err)
        .kill_on_drop(true)
        .status()
        .await
        .map_err(io(format!("running {}", program.display())))?;
    if !status.success() {
        let text = std::fs::read_to_string(log).unwrap_or_default();
        let tail: Vec<&str> = text.lines().rev().take(3).collect();
        return Err(Error::Refused(format!(
            "{} failed ({status}): {} (log {})",
            program.display(),
            tail.into_iter().rev().collect::<Vec<_>>().join(" | "),
            log.display()
        )));
    }
    info!("done in {:.0?} (log {})", started.elapsed(), log.display());
    Ok(())
}

/// The summary block llama-perplexity prints at the end of a `--kl-divergence` run.
fn parse_kld(text: &str) -> Option<Kld> {
    let start = text.find("====== Perplexity statistics")?;
    let mut kld = Kld::default();
    let mut seen = 0;
    for line in text[start..].lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.split_whitespace().collect::<Vec<_>>().join(" ");
        let Some(value) = value
            .split_whitespace()
            .next()
            .and_then(|v| v.trim_end_matches('%').parse::<f64>().ok())
        else {
            continue;
        };
        let slot = match key.as_str() {
            "Mean KLD" => &mut kld.kld_mean,
            "99.0% KLD" => &mut kld.kld_99,
            "Maximum KLD" => &mut kld.kld_max,
            "Same top p" => &mut kld.same_top,
            "Mean PPL(Q)" => &mut kld.ppl,
            "Mean PPL(Q)/PPL(base)" => &mut kld.ppl_ratio,
            _ => continue,
        };
        *slot = value;
        seen += 1;
    }
    (seen >= 4).then_some(kld)
}

fn label(variant: &[String]) -> String {
    if variant.is_empty() {
        "control (as configured)".into()
    } else {
        variant.join(" ")
    }
}

fn report_kld(cfg: &Config, record: &KldRecord) {
    let r = &record.result;
    println!(
        "{}{}: KLD {} (99%: {:.3}), same top {:.1}%, PPL ×{:.4}",
        crate::style::pick("🔬 ", ""),
        crate::style::name(label(&record.run.variant)),
        // Thresholds from the "Read:" note printed after the KLD runs.
        {
            let kld = r.kld_mean.max(0.0); // tiny negative values are float noise
            let text = format!("{kld:.4}");
            if kld < 0.005 {
                crate::style::good(text)
            } else if kld < 0.05 {
                crate::style::warn(text)
            } else {
                crate::style::bad(text)
            }
        },
        r.kld_99,
        r.same_top,
        r.ppl_ratio
    );
    let previous = history::read::<KldRecord>(cfg, &record.run.model, "kld")
        .into_iter()
        .rev()
        .find(|p| p.run.variant == record.run.variant && p.reference.logits == record.reference.logits);
    if let Some(p) = previous {
        let changes = record.run.changes_since(&p.run);
        println!(
            "    vs {} ({}): KLD {:.4} -> {:.4}, same top {:.1}% -> {:.1}%{}",
            &p.run.date[..10],
            history::short(&p.run.build.commit),
            p.result.kld_mean,
            r.kld_mean,
            p.result.same_top,
            r.same_top,
            if changes.is_empty() {
                String::new()
            } else {
                format!(" [{}]", changes.join(", "))
            }
        );
    }
}

// ---- prompt suite ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptsRecord {
    pub kind: String,
    #[serde(flatten)]
    pub run: RunInfo,
    pub answers_dir: String,
    pub results: Vec<PromptResult>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptResult {
    pub id: String,
    /// pass | fail | manual
    pub verdict: String,
    pub note: String,
    pub output_tokens: u64,
    pub thinking_chars: usize,
    pub tok_s: f64,
}

async fn prompt_suite(cfg: &Config, id: &str, args: &QualityArgs) -> Result<PromptsRecord> {
    let prompts = Prompts::load(cfg)?;
    let p = launch::prepare(cfg, id, Tool::Server, false, &args.sets)?;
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
    let rendered = p.backend.render_server(&launch, &p.args, p.known.as_ref(), &[])?;
    let stamp = crate::machine::now_utc().replace(':', "");
    let answers = crate::verified::state_dir().join("quality").join(id).join(&stamp);
    let mut srv = Background::start(
        &rendered.program,
        &rendered.argv,
        &answers.join("server.log"),
        launch.host,
        server.port,
    )
    .await?;
    let load = srv
        .wait_ready(Duration::from_secs(server.health_timeout_secs))
        .await
        .map_err(|e| Error::Refused(e.to_string()))?;
    info!(
        "{id} {}: prompt suite ({} prompts), server ready after {load:.0?}",
        label(&args.sets),
        prompts.suite.len()
    );
    let client = Client::new(cfg)?;
    let mut results = Vec::new();
    for prompt in &prompts.suite {
        let result = ask_one(&client, prompt, &answers).await?;
        let verdict = format!("{:<6}", result.verdict);
        let verdict = match result.verdict.as_str() {
            "pass" => format!("{}{}", crate::style::pick("✅ ", ""), crate::style::good(verdict)),
            "fail" => format!("{}{}", crate::style::pick("❌ ", ""), crate::style::bad(verdict)),
            _ => format!("{}{}", crate::style::pick("👀 ", ""), crate::style::warn(verdict)),
        };
        println!(
            "  {:<20} {verdict} {}",
            result.id,
            crate::style::dim(&result.note)
        );
        results.push(result);
    }
    srv.stop(Duration::from_secs(server.shutdown_grace_secs)).await;
    let run = RunInfo::new(cfg, &p.model, &args.sets, &p.args, crate::machine::probe(cfg));
    let record = PromptsRecord {
        kind: "prompts".into(),
        run,
        answers_dir: answers.display().to_string(),
        results,
    };
    report_prompts(cfg, &record);
    if !args.no_save {
        history::append(cfg, id, &record)?;
    }
    Ok(record)
}

async fn ask_one(client: &Client, prompt: &SuitePrompt, answers: &Path) -> Result<PromptResult> {
    let mut body = json!({ "messages": [{ "role": "user", "content": prompt.text }] });
    if let Some(tools) = &prompt.tools_json {
        body["tools"] = tools.clone();
        body["parallel_tool_calls"] = json!(true);
    }
    if let Some(kwargs) = crate::ask::thinking_kwargs(prompt.think, None) {
        body["chat_template_kwargs"] = kwargs;
    }
    let response = client.chat(&body, Duration::from_secs(1800)).await?;
    let message = &response["choices"][0]["message"];
    let answer = message["content"].as_str().unwrap_or_default();
    let thinking = message["reasoning_content"].as_str().unwrap_or_default();
    let timings = &response["timings"];
    let calls: Vec<(String, String)> = message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| {
            let f = &c["function"];
            (
                f["name"].as_str().unwrap_or_default().to_owned(),
                f["arguments"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    let (verdict, note) = if prompt.check.tool_calls.is_empty() {
        grade(prompt, answer)
    } else {
        grade_calls(prompt, &calls)
    };
    let answer = &if calls.is_empty() {
        answer.to_owned()
    } else {
        let list: Vec<String> = calls.iter().map(|(n, a)| format!("- `{n}` `{a}`")).collect();
        format!("{answer}\n\nTool calls:\n{}", list.join("\n"))
    };
    let result = PromptResult {
        id: prompt.id.clone(),
        verdict: verdict.into(),
        note,
        output_tokens: timings["predicted_n"].as_u64().unwrap_or(0),
        thinking_chars: thinking.chars().count(),
        tok_s: timings["predicted_per_second"].as_f64().unwrap_or(0.0),
    };
    let md = format!(
        "# {}\n\n**Prompt:** {}\n\n**Verdict:** {} {}\n\n{} output tokens @ {:.1} tok/s, {} thinking chars\n\n\
         ## Answer\n\n{answer}\n\n<details><summary>Thinking</summary>\n\n{thinking}\n\n</details>\n",
        result.id,
        prompt.text,
        result.verdict,
        result.note,
        result.output_tokens,
        result.tok_s,
        result.thinking_chars
    );
    let path = answers.join(format!("{}.md", prompt.id));
    std::fs::write(&path, md).map_err(|source| Error::Io {
        context: format!("writing {}", path.display()),
        source,
    })?;
    Ok(result)
}

/// Tool calls: arguments must be JSON objects, and each pattern must match one call (`name {args}`).
fn grade_calls(prompt: &SuitePrompt, calls: &[(String, String)]) -> (&'static str, String) {
    if calls.is_empty() {
        return ("fail", "no tool call".into());
    }
    let bad: Vec<&str> = calls
        .iter()
        .filter(|(_, args)| !serde_json::from_str::<serde_json::Value>(args).is_ok_and(|v| v.is_object()))
        .map(|(name, _)| name.as_str())
        .collect();
    if !bad.is_empty() {
        return ("fail", format!("invalid arguments: {}", bad.join(", ")));
    }
    let lines: Vec<String> = calls.iter().map(|(n, a)| format!("{n} {a}")).collect();
    let missing: Vec<&str> = prompt
        .check
        .tool_calls
        .iter()
        .filter(|rx| !lines.iter().any(|l| regex_matches(rx, l)))
        .map(String::as_str)
        .collect();
    if missing.is_empty() {
        ("pass", format!("{} calls", calls.len()))
    } else {
        (
            "fail",
            format!("missing: {} (got {})", missing.join(", "), lines.join("; ")),
        )
    }
}

fn grade(prompt: &SuitePrompt, answer: &str) -> (&'static str, String) {
    let check = &prompt.check;
    if !check.regex.is_empty() {
        let missing: Vec<&str> = check
            .regex
            .iter()
            .filter(|rx| !regex_matches(rx, answer))
            .map(String::as_str)
            .collect();
        return if missing.is_empty() {
            ("pass", String::new())
        } else {
            ("fail", format!("missing: {}", missing.join(", ")))
        };
    }
    if check.json {
        let text = answer.trim();
        let fenced = text.starts_with("```");
        let inner = if fenced {
            text.trim_start_matches("```json")
                .trim_start_matches("```")
                .trim_end_matches("```")
                .trim()
        } else {
            text
        };
        return match serde_json::from_str::<serde_json::Value>(inner) {
            Ok(_) => (
                "pass",
                if fenced {
                    "wrapped in a code fence".into()
                } else {
                    String::new()
                },
            ),
            Err(e) => ("fail", format!("invalid JSON: {e}")),
        };
    }
    ("manual", String::new())
}

/// Case-insensitive; an invalid pattern counts as not matching (and says so).
fn regex_matches(pattern: &str, text: &str) -> bool {
    match regex::RegexBuilder::new(pattern).case_insensitive(true).build() {
        Ok(re) => re.is_match(text),
        Err(e) => {
            warn!("prompts/quality.toml: invalid regex {pattern}: {e}");
            false
        }
    }
}

fn report_prompts(cfg: &Config, record: &PromptsRecord) {
    let count = |r: &[PromptResult], v: &str| r.iter().filter(|x| x.verdict == v).count();
    let graded = record.results.len() - count(&record.results, "manual");
    println!(
        "  {} of {graded} graded prompts passed; answers in {}",
        count(&record.results, "pass"),
        record.answers_dir
    );
    let previous = history::read::<PromptsRecord>(cfg, &record.run.model, "prompts")
        .into_iter()
        .rev()
        .find(|p| p.run.variant == record.run.variant);
    if let Some(p) = previous {
        let flipped: Vec<String> = record
            .results
            .iter()
            .filter_map(|r| {
                let old = p.results.iter().find(|o| o.id == r.id)?;
                (old.verdict != r.verdict).then(|| format!("{} {} -> {}", r.id, old.verdict, r.verdict))
            })
            .collect();
        println!(
            "  vs {} ({}): {}",
            &p.run.date[..10],
            history::short(&p.run.build.commit),
            if flipped.is_empty() {
                "same verdicts".into()
            } else {
                flipped.join(", ")
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::Check;

    #[test]
    fn parses_kld_summary() {
        let log = "chunk PPL\n====== Perplexity statistics ======\nMean PPL(Q)                   :   2.415225 ±   0.040310\n\
                   Mean PPL(base)                :   2.391934 ±   0.039088\nCor(ln(PPL(Q)), ln(PPL(base))):  98.34%\n\
                   Mean PPL(Q)/PPL(base)         :   1.009737 ±   0.003060\n====== KL divergence statistics ======\n\
                   Mean    KLD:   0.032106 ±   0.000942\nMaximum KLD:   5.617926\n99.0%   KLD:   0.508585\n\
                   Same top p: 95.641 ± 0.160 %\n";
        let k = parse_kld(log);
        assert_eq!(
            k,
            Some(Kld {
                kld_mean: 0.032106,
                kld_99: 0.508585,
                kld_max: 5.617926,
                same_top: 95.641,
                ppl: 2.415225,
                ppl_ratio: 1.009737
            })
        );
        assert_eq!(parse_kld("no summary"), None);
    }

    #[test]
    fn tool_call_grading() {
        let prompt = SuitePrompt {
            id: "t".into(),
            think: None,
            text: String::new(),
            tools: None,
            check: Check {
                tool_calls: vec![r"^read .*a\.rs".into(), r"^read .*b\.rs".into()],
                ..Check::default()
            },
            tools_json: None,
        };
        let call = |n: &str, a: &str| (n.to_owned(), a.to_owned());
        let ok = [
            call("read", r#"{"path":"a.rs"}"#),
            call("read", r#"{"path":"b.rs"}"#),
        ];
        assert_eq!(grade_calls(&prompt, &ok).0, "pass");
        assert_eq!(grade_calls(&prompt, &ok[..1]).0, "fail");
        assert_eq!(grade_calls(&prompt, &[]).0, "fail");
        let broken = [
            call("read", r#"{"path":"a.rs""#),
            call("read", r#"{"path":"b.rs"}"#),
        ];
        assert!(grade_calls(&prompt, &broken).1.contains("invalid arguments"));
    }

    #[test]
    fn suite_regexes() {
        let matches = |p: &str, t: &str| regex_matches(p, t);
        assert!(matches(r"\b300\b", "the answer is 300."));
        assert!(!matches(r"\b300\b", "it is 3000"));
        assert!(matches("graub(ü|u)nden|grisons", "Graubünden and Ticino"));
        assert!(matches("valais|wallis", "wallis"));
        assert!(!matches("ticino|tessin", "valais"));
    }
}
