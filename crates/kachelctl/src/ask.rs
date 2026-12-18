//! `kachelctl ask "…"`: one prompt to the running server, streamed: thinking, answer, speed, MTP acceptance.
//!
//! On a terminal the thinking is shown dimmed above the answer. When stdout is piped, stdout gets only the
//! answer; thinking and statistics go to stderr.

use std::io::{Read, Write};
use std::process::ExitCode;

use config::Config;
use serde_json::{Value, json};

use crate::client::Client;
use crate::{Error, Result};

#[derive(Debug, clap::Args)]
pub struct AskArgs {
    /// The prompt; `-` reads it from stdin
    prompt: String,
    /// System message
    #[arg(long, short)]
    system: Option<String>,
    /// Model id (router mode; a single-model server ignores it)
    #[arg(long, short, add = crate::complete::models())]
    model: Option<String>,
    /// Thinking on or off for this request (chat_template_kwargs.enable_thinking)
    #[arg(long, value_parser = ["on", "off"])]
    think: Option<String>,
    /// Thinking effort, template-specific (Qwen4: low | high | xhigh | off)
    #[arg(long)]
    effort: Option<String>,
    #[arg(long)]
    temp: Option<f64>,
    #[arg(long)]
    top_p: Option<f64>,
    #[arg(long)]
    top_k: Option<u32>,
    #[arg(long)]
    min_p: Option<f64>,
    #[arg(long)]
    presence_penalty: Option<f64>,
    #[arg(long)]
    max_tokens: Option<u32>,
}

pub async fn ask(cfg: &Config, args: AskArgs, json_out: bool) -> Result<ExitCode> {
    let prompt = if args.prompt == "-" {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|source| Error::Io {
                context: "reading the prompt from stdin".into(),
                source,
            })?;
        text
    } else {
        args.prompt.clone()
    };
    let body = request_body(&args, &prompt, !json_out);
    let client = Client::new(cfg)?;
    let url = format!("{}/v1/chat/completions", client.base);
    let response = client
        .post("/v1/chat/completions")
        .json(&body)
        .send()
        .await
        .map_err(|source| Error::Http {
            url: url.clone(),
            source,
        })?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(Error::Refused(format!("{url}: HTTP {status}: {text}")));
    }
    if json_out {
        let value: Value = response
            .json()
            .await
            .map_err(|source| Error::Http { url, source })?;
        println!("{}", serde_json::to_string_pretty(&value)?);
        return Ok(ExitCode::SUCCESS);
    }
    stream(response, &url).await
}

fn request_body(args: &AskArgs, prompt: &str, stream: bool) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = &args.system {
        messages.push(json!({ "role": "system", "content": system }));
    }
    messages.push(json!({ "role": "user", "content": prompt }));
    let mut body = json!({ "messages": messages, "stream": stream });
    let fields: [(&str, Option<Value>); 7] = [
        ("model", args.model.as_ref().map(|m| json!(m))),
        ("temperature", args.temp.map(|v| json!(v))),
        ("top_p", args.top_p.map(|v| json!(v))),
        ("top_k", args.top_k.map(|v| json!(v))),
        ("min_p", args.min_p.map(|v| json!(v))),
        ("presence_penalty", args.presence_penalty.map(|v| json!(v))),
        ("max_tokens", args.max_tokens.map(|v| json!(v))),
    ];
    for (key, value) in fields {
        if let Some(value) = value {
            body[key] = value;
        }
    }
    if let Some(kwargs) = thinking_kwargs(args.think.as_deref().map(|t| t == "on"), args.effort.as_deref()) {
        body["chat_template_kwargs"] = kwargs;
    }
    body
}

/// `chat_template_kwargs` for thinking on/off and effort. Templates like Qwen4's reject thinking off together
/// with an effort level, and the server may set a default effort (reasoning-effort). So thinking off unsets the
/// effort (null), and effort "off" turns thinking off.
pub fn thinking_kwargs(think: Option<bool>, effort: Option<&str>) -> Option<Value> {
    let mut kwargs = serde_json::Map::new();
    if think == Some(false) || effort == Some("off") {
        kwargs.insert("enable_thinking".into(), json!(false));
        kwargs.insert(
            "reasoning_effort".into(),
            effort.map_or(Value::Null, |e| json!(e)),
        );
    } else {
        if think == Some(true) {
            kwargs.insert("enable_thinking".into(), json!(true));
        }
        if let Some(effort) = effort {
            kwargs.insert("reasoning_effort".into(), json!(effort));
        }
    }
    (!kwargs.is_empty()).then_some(Value::Object(kwargs))
}

/// Prints the SSE stream of a chat completion (`data: {...}` events, `data: [DONE]` at the end).
async fn stream(mut response: reqwest::Response, url: &str) -> Result<ExitCode> {
    let tty = crate::style::out();
    let mut out = Printer {
        tty,
        phase: Phase::Start,
    };
    let mut buf = String::new();
    let mut timings = Value::Null;
    let mut finish = Value::Null;
    while let Some(chunk) = response.chunk().await.map_err(|source| Error::Http {
        url: url.to_owned(),
        source,
    })? {
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(end) = buf.find('\n') {
            let line: String = buf.drain(..=end).collect();
            let Some(data) = line.trim_end().strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let Ok(event) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let choice = &event["choices"][0];
            if let Some(text) = choice["delta"]["reasoning_content"].as_str() {
                out.thinking(text);
            }
            if let Some(text) = choice["delta"]["content"].as_str() {
                out.answer(text);
            }
            if !choice["finish_reason"].is_null() {
                finish = choice["finish_reason"].clone();
            }
            if !event["timings"].is_null() {
                timings = event["timings"].clone();
            }
        }
    }
    out.end();
    let t = &timings;
    let mut stats = vec![
        format!(
            "prompt {} tok @ {:.0} tok/s{}",
            t["prompt_n"],
            t["prompt_per_second"].as_f64().unwrap_or(0.0),
            t["cache_n"]
                .as_u64()
                .filter(|n| *n > 0)
                .map(|n| format!(" ({n} cached)"))
                .unwrap_or_default()
        ),
        format!(
            "output {} tok @ {:.1} tok/s",
            t["predicted_n"],
            t["predicted_per_second"].as_f64().unwrap_or(0.0)
        ),
    ];
    if let (Some(n), Some(acc)) = (t["draft_n"].as_u64(), t["draft_n_accepted"].as_u64())
        && n > 0
    {
        stats.push(format!(
            "MTP drafts accepted {acc}/{n} ({:.0}%)",
            acc as f64 * 100.0 / n as f64
        ));
    }
    if finish == json!("length") {
        stats.push("cut off at max_tokens".into());
    }
    let marker = if crate::style::err() { "⚡ " } else { "" };
    eprintln!("{marker}{}[{}]{}", dim(tty), stats.join(" | "), reset(tty));
    Ok(ExitCode::SUCCESS)
}

#[derive(PartialEq)]
enum Phase {
    Start,
    Thinking,
    Answer,
}

struct Printer {
    tty: bool,
    phase: Phase,
}

impl Printer {
    fn thinking(&mut self, text: &str) {
        if self.tty {
            let mut stdout = std::io::stdout();
            if self.phase == Phase::Start {
                let _ = write!(stdout, "🧠 \x1b[2m");
            }
            let _ = write!(stdout, "{text}");
            let _ = stdout.flush();
        } else {
            let mut stderr = std::io::stderr();
            let _ = write!(stderr, "{text}");
            let _ = stderr.flush();
        }
        self.phase = Phase::Thinking;
    }

    fn answer(&mut self, text: &str) {
        if self.phase == Phase::Thinking {
            if self.tty {
                print!("\x1b[0m\n\n");
            } else {
                eprintln!();
            }
        }
        self.phase = Phase::Answer;
        print!("{text}");
        let _ = std::io::stdout().flush();
    }

    fn end(&mut self) {
        if self.tty && self.phase == Phase::Thinking {
            print!("\x1b[0m");
        }
        println!();
    }
}

fn dim(tty: bool) -> &'static str {
    if tty { "\x1b[2m" } else { "" }
}

fn reset(tty: bool) -> &'static str {
    if tty { "\x1b[0m" } else { "" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Wrap {
        #[command(flatten)]
        ask: AskArgs,
    }

    fn kwargs(argv: &[&str]) -> Value {
        let wrap = Wrap::parse_from(std::iter::once("ask").chain(argv.iter().copied()));
        request_body(&wrap.ask, "hi", true)["chat_template_kwargs"].clone()
    }

    #[test]
    fn thinking_kwargs() {
        assert_eq!(kwargs(&["p"]), Value::Null);
        assert_eq!(
            kwargs(&["p", "--think", "off"]),
            json!({"enable_thinking": false, "reasoning_effort": null})
        );
        assert_eq!(
            kwargs(&["p", "--effort", "off"]),
            json!({"enable_thinking": false, "reasoning_effort": "off"})
        );
        assert_eq!(
            kwargs(&["p", "--effort", "high"]),
            json!({"reasoning_effort": "high"})
        );
        assert_eq!(kwargs(&["p", "--think", "on"]), json!({"enable_thinking": true}));
    }
}
