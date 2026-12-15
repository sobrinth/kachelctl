//! What `serve` and `run` share: resolve a model, check its files, layer its args, load the build's flags.

use backend::{KnownFlags, LlamaCpp, Rendered, Tool};
use config::{Config, FileState, Level, Model};
use toml::{Table, Value};
use tracing::warn;

use crate::{Error, Result};

pub struct Prepared {
    pub model: Model,
    pub family: Option<String>,
    pub args: Table,
    pub backend: LlamaCpp,
    /// Flags of the target binary (`None` only in a dry run without a build).
    pub known: Option<KnownFlags>,
}

/// Problems that stop a real start only warn in a dry run, so it can still show the command.
pub fn prepare(cfg: &Config, id: &str, tool: Tool, dry_run: bool, sets: &[String]) -> Result<Prepared> {
    let mut model = cfg.model(id)?;
    let mut overrides = Vec::new();
    for set in sets {
        let (key, value) = parse_set(set)?;
        if key == "ctx-size" {
            model.capabilities.context = value.as_ref().and_then(Value::as_integer);
        } else {
            overrides.push((key, value));
        }
    }
    let soft = |message: String| -> Result<()> {
        if !dry_run {
            return Err(Error::Refused(message));
        }
        warn!("{message}");
        Ok(())
    };
    for path in model.local_files() {
        match cfg.file_state(path) {
            FileState::Missing => soft(format!(
                "model file missing: {} (kachelctl pull {id})",
                path.display()
            ))?,
            FileState::SizeMismatch { locked, actual } => soft(format!(
                "{}: {actual} bytes, {} says {locked} (kachelctl pull {id} restores it)",
                path.display(),
                config::LOCK_FILE
            ))?,
            FileState::Unpinned => warn!("{} is not pinned (kachelctl pull {id})", path.display()),
            FileState::Pinned => {}
        }
    }
    let family = match crate::family(&model) {
        Ok(family) => Some(family),
        Err(e) => {
            soft(format!("cannot read the model family: {e}"))?;
            None
        }
    };
    let (mut args, issues) = cfg.launch_args_with(&model, family.as_deref(), &overrides);
    // The draft file only serves draft-* speculation types: `--set spec-type=ngram-mod` runs without it.
    let wants_draft = args
        .get("spec-type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.contains("draft-"));
    if let Some(draft) = &model.draft
        && wants_draft
        && matches!(tool, Tool::Server | Tool::Cli)
    {
        if args.contains_key("spec-draft-model") {
            soft(format!(
                "{id}: both `draft` and args.spec-draft-model are set: keep one"
            ))?;
        } else {
            args.insert(
                "spec-draft-model".into(),
                Value::String(draft.display().to_string()),
            );
        }
    }
    if matches!(tool, Tool::Server | Tool::Cli) && !model.effort_aliases.is_empty() {
        if args.contains_key("chat-template-file") || args.contains_key("chat-template") {
            warn!("{id}: effort_aliases ignored, the args set their own chat template");
        } else {
            match aliased_template(id, &model) {
                Ok(path) => {
                    args.insert(
                        "chat-template-file".into(),
                        Value::String(path.display().to_string()),
                    );
                }
                Err(e) => soft(format!("{id}: effort_aliases: {e}"))?,
            }
        }
    }
    for issue in &issues {
        match issue.level {
            Level::Warning => warn!("[{}] {}", issue.id, issue.message),
            Level::Error => soft(format!("[{}] {}", issue.id, issue.message))?,
        }
    }
    let backend = LlamaCpp::new(cfg.build_location(&model.build)?.bin());
    let known = match backend.known_flags(tool) {
        Ok(known) => Some(known),
        Err(e) if dry_run => {
            warn!("{e}; flags not validated");
            None
        }
        Err(e) => return Err(e.into()),
    };
    Ok(Prepared {
        model,
        family,
        args,
        backend,
        known,
    })
}

/// The GGUF's chat template with `effort_aliases` prepended, written to the state dir. Derived on every start,
/// so a template update in the GGUF is picked up without a copy in the repo to keep in sync.
fn aliased_template(id: &str, model: &Model) -> std::result::Result<std::path::PathBuf, String> {
    let file = model.files.first().ok_or("no model file")?;
    let template = gguf::Reader::open(file)
        .and_then(|mut r| r.find("tokenizer.chat_template"))
        .map_err(|e| format!("reading {}: {e}", file.display()))?
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| format!("{} has no chat template", file.display()))?;
    let path = crate::verified::state_dir()
        .join("templates")
        .join(format!("{id}.jinja"));
    let content = format!("{}{template}", alias_prefix(&model.effort_aliases)?);
    if std::fs::read_to_string(&path).ok().as_deref() != Some(content.as_str()) {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        }
        std::fs::write(&path, content).map_err(|e| format!("writing {}: {e}", path.display()))?;
    }
    Ok(path)
}

/// Jinja that rewrites `reasoning_effort` before the template validates it.
fn alias_prefix(aliases: &std::collections::BTreeMap<String, String>) -> std::result::Result<String, String> {
    let plain = |s: &str| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    };
    let mut out = String::from("{#- kachelctl effort_aliases (models.toml) -#}\n");
    out.push_str("{%- if reasoning_effort is defined and reasoning_effort is not none -%}\n");
    for (i, (from, to)) in aliases.iter().enumerate() {
        if !plain(from) || !plain(to) {
            return Err(format!("`{from}` = `{to}`: use letters, digits, - and _"));
        }
        let kw = if i == 0 { "if" } else { "elif" };
        out.push_str(&format!(
            "{{%- {kw} reasoning_effort == '{from}' -%}}{{%- set reasoning_effort = '{to}' -%}}\n"
        ));
    }
    out.push_str("{%- endif -%}\n{%- endif -%}\n");
    Ok(out)
}

/// `--set KEY=VALUE`: integers, floats and true/false are typed, anything else is a string; `KEY=` removes.
pub fn parse_set(set: &str) -> Result<(String, Option<Value>)> {
    let Some((key, value)) = set.split_once('=') else {
        return Err(Error::Refused(format!(
            "--set {set}: expected KEY=VALUE (KEY= removes the key)"
        )));
    };
    let key = key.trim_start_matches('-').to_owned();
    if key.is_empty() {
        return Err(Error::Refused(format!("--set {set}: empty key")));
    }
    if config::RESERVED_ARGS.contains(&key.trim()) {
        return Err(Error::Refused(format!(
            "--set {set}: kachelctl sets `{}` itself (harness.toml)",
            key.trim()
        )));
    }
    let value = if value.is_empty() {
        None
    } else if let Ok(i) = value.parse::<i64>() {
        Some(Value::Integer(i))
    } else if let Ok(f) = value.parse::<f64>() {
        Some(Value::Float(f))
    } else if let Ok(b) = value.parse::<bool>() {
        Some(Value::Boolean(b))
    } else {
        Some(Value::String(value.to_owned()))
    };
    Ok((key, value))
}

/// `--dry-run` output: the command line, or with `--json` the full rendering.
pub fn print_dry_run(p: &Prepared, rendered: &Rendered, json: bool) -> Result<()> {
    if json {
        let out = serde_json::json!({
            "model": p.model.id,
            "family": p.family,
            "build": p.model.build,
            "files": p.model.files,
            "program": rendered.program,
            "argv": rendered.argv,
            "args": p.args,
            "dropped": rendered.dropped,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("{}", crate::shell_line(&rendered.program, &rendered.argv));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_alias_prefix() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let aliases = [
            ("medium".to_owned(), "low".to_owned()),
            ("max".to_owned(), "xhigh".to_owned()),
        ]
        .into();
        let prefix = alias_prefix(&aliases)?;
        assert!(
            prefix.contains("{%- if reasoning_effort == 'max' -%}{%- set reasoning_effort = 'xhigh' -%}")
        );
        assert!(
            prefix.contains("{%- elif reasoning_effort == 'medium' -%}{%- set reasoning_effort = 'low' -%}")
        );
        assert_eq!(prefix.matches("endif").count(), 2);
        let quoted = [("x' or 1".to_owned(), "low".to_owned())].into();
        assert!(alias_prefix(&quoted).is_err());
        Ok(())
    }

    #[test]
    fn sets() -> std::result::Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            parse_set("n-cpu-moe=31")?,
            ("n-cpu-moe".into(), Some(Value::Integer(31)))
        );
        assert_eq!(parse_set("--temp=0.5")?, ("temp".into(), Some(Value::Float(0.5))));
        assert_eq!(
            parse_set("jinja=false")?,
            ("jinja".into(), Some(Value::Boolean(false)))
        );
        assert_eq!(
            parse_set("cache-type-k=q8_0")?,
            ("cache-type-k".into(), Some(Value::String("q8_0".into())))
        );
        assert_eq!(parse_set("n-cpu-moe=")?, ("n-cpu-moe".into(), None));
        assert!(parse_set("n-cpu-moe").is_err());
        Ok(())
    }
}
