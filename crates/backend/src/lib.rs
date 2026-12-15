//! The inference engine behind kachelctl. For now only llama.cpp, integrated through its binaries.

pub mod build;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use toml::{Table, Value};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{} not found or not executable (build llama.cpp first)", path.display())]
    MissingBinary { path: PathBuf },
    #[error("running {} --help: {source}", path.display())]
    Spawn {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{} --help printed no flags", path.display())]
    NoFlags { path: PathBuf },
    #[error("arg `{key}`: {reason}")]
    BadValue { key: String, reason: &'static str },
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{what} failed: {detail}")]
    Failed { what: String, detail: String },
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    Server,
    Cli,
    Perplexity,
}

impl Tool {
    pub fn binary_name(self) -> &'static str {
        match self {
            Tool::Server => "llama-server",
            Tool::Cli => "llama-cli",
            Tool::Perplexity => "llama-perplexity",
        }
    }
}

/// A llama.cpp build: a directory with its binaries.
#[derive(Debug, Clone)]
pub struct LlamaCpp {
    bin_dir: PathBuf,
}

/// Long flag names a binary accepts, without the leading `--` (`ctx-size`, `no-mmap`, ...).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KnownFlags(BTreeSet<String>);

impl KnownFlags {
    pub fn contains(&self, flag: &str) -> bool {
        self.0.contains(flag)
    }

    /// Whether `key` from an args table can be rendered: as itself, or (for `false`) as `no-<key>`.
    pub fn accepts(&self, key: &str, value: &Value) -> bool {
        match value {
            Value::Boolean(false) => self.contains(&format!("no-{key}")),
            _ => self.contains(key),
        }
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Parses `--help` output. Option lines start with `-`, e.g. `-c,    --ctx-size N    size ...`,
    /// `-kvo,  --kv-offload, -nkvo, --no-kv-offload` or `--fit [on|off]    whether ...`. The flag part
    /// ends at the first double space that does not follow a comma (the short-flag column is padded).
    /// (`--completion-bash` is not used: it omits the `--no-*` forms.)
    pub fn parse_help(help: &str) -> Self {
        let mut flags = BTreeSet::new();
        for line in help.lines().filter(|l| l.starts_with('-')) {
            let spec = match line
                .match_indices("  ")
                .find(|&(i, _)| !line[..i].ends_with([',', ' ']))
            {
                Some((end, _)) => &line[..end],
                None => line,
            };
            for part in spec.split(',') {
                let Some(name) = part.split_whitespace().next().and_then(|w| w.strip_prefix("--")) else {
                    continue;
                };
                let valid = name.starts_with(|c: char| c.is_ascii_alphanumeric())
                    && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
                if valid {
                    flags.insert(name.to_owned());
                }
            }
        }
        KnownFlags(flags)
    }
}

/// Parsed `--version` output: `version: 1.1.1-dev (build 13314, commit 1c67757a4)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Version {
    pub build: Option<u64>,
    /// Short commit as printed (a prefix of the full id).
    pub commit: Option<String>,
}

impl Version {
    pub fn parse(text: &str) -> Self {
        let field = |name: &str| {
            text.split([',', '(', ')'])
                .map(str::trim)
                .find_map(|part| part.strip_prefix(name))
                .map(|v| v.trim().to_owned())
        };
        Version {
            build: field("build ").and_then(|b| b.parse().ok()),
            commit: field("commit "),
        }
    }

    /// Whether this binary was built from `commit` (full id).
    pub fn matches(&self, commit: &str) -> bool {
        self.commit
            .as_deref()
            .is_some_and(|short| !short.is_empty() && commit.starts_with(short))
    }
}

/// What kachelctl sets itself for llama-server, outside the args table.
#[derive(Debug, Clone)]
pub struct ServerLaunch<'a> {
    pub model: &'a Path,
    pub mmproj: Option<&'a Path>,
    pub alias: &'a str,
    pub host: &'a str,
    pub port: u16,
    pub api_key_file: Option<&'a Path>,
    /// Directory for `/slots?action=save|restore` (`--slot-save-path`).
    pub slot_save_path: Option<&'a Path>,
}

/// A rendered command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Rendered {
    pub program: PathBuf,
    pub argv: Vec<String>,
    /// Args the binary does not know, left out.
    pub dropped: Vec<String>,
}

impl LlamaCpp {
    pub fn new(bin_dir: impl Into<PathBuf>) -> Self {
        LlamaCpp {
            bin_dir: bin_dir.into(),
        }
    }

    pub fn binary(&self, tool: Tool) -> PathBuf {
        self.bin_dir.join(tool.binary_name())
    }

    /// Checks that the binary exists, returning its path.
    pub fn require(&self, tool: Tool) -> Result<PathBuf> {
        let path = self.binary(tool);
        if path.is_file() {
            Ok(path)
        } else {
            Err(Error::MissingBinary { path })
        }
    }

    /// The flags the binary accepts, from its `--help` (takes ~30 ms, no GPU init).
    pub fn known_flags(&self, tool: Tool) -> Result<KnownFlags> {
        let path = self.require(tool)?;
        let out = Command::new(&path)
            .arg("--help")
            .output()
            .map_err(|source| Error::Spawn {
                path: path.clone(),
                source,
            })?;
        let flags = KnownFlags::parse_help(&String::from_utf8_lossy(&out.stdout));
        if flags.is_empty() {
            return Err(Error::NoFlags { path });
        }
        Ok(flags)
    }

    /// `llama-server --version`: build number and short commit.
    pub fn version(&self) -> Result<Version> {
        let path = self.require(Tool::Server)?;
        let out = Command::new(&path)
            .arg("--version")
            .output()
            .map_err(|source| Error::Spawn {
                path: path.clone(),
                source,
            })?;
        // llama.cpp prints the version on stderr.
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(Version::parse(&text))
    }

    /// `llama-server --list-devices`: one line per device, e.g.
    /// `CUDA0: NVIDIA GeForce RTX 5070 Ti (15879 MiB, 13955 MiB free)`.
    pub fn list_devices(&self) -> Result<Vec<String>> {
        let path = self.require(Tool::Server)?;
        let out = Command::new(&path)
            .arg("--list-devices")
            .output()
            .map_err(|source| Error::Spawn {
                path: path.clone(),
                source,
            })?;
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(text
            .lines()
            .skip_while(|l| !l.starts_with("Available devices"))
            .skip(1)
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }

    /// Shared libraries of a binary that the loader cannot find (`ldd` "not found").
    pub fn missing_libs(&self, tool: Tool) -> Result<Vec<String>> {
        let path = self.require(tool)?;
        let out = Command::new("ldd")
            .arg(&path)
            .output()
            .map_err(|source| Error::Io {
                context: "running ldd".into(),
                source,
            })?;
        Ok(String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| l.contains("not found"))
            .filter_map(|l| l.split_whitespace().next())
            .map(str::to_owned)
            .collect())
    }

    /// Renders the llama-server command. Args unknown to `known` are dropped and reported;
    /// with `known = None` everything is rendered. `extra` is appended verbatim.
    pub fn render_server(
        &self,
        launch: &ServerLaunch<'_>,
        args: &Table,
        known: Option<&KnownFlags>,
        extra: &[String],
    ) -> Result<Rendered> {
        let mut argv = vec!["--model".to_owned(), path_arg(launch.model)];
        if let Some(mmproj) = launch.mmproj {
            argv.extend(["--mmproj".to_owned(), path_arg(mmproj)]);
        }
        argv.extend([
            "--alias".to_owned(),
            launch.alias.to_owned(),
            "--host".to_owned(),
            launch.host.to_owned(),
            "--port".to_owned(),
            launch.port.to_string(),
        ]);
        if let Some(file) = launch.api_key_file {
            argv.extend(["--api-key-file".to_owned(), path_arg(file)]);
        }
        if let Some(dir) = launch.slot_save_path {
            argv.extend(["--slot-save-path".to_owned(), path_arg(dir)]);
        }
        let dropped = render_args(args, known, &mut argv)?;
        argv.extend(extra.iter().cloned());
        Ok(Rendered {
            program: self.binary(Tool::Server),
            argv,
            dropped,
        })
    }
}

impl LlamaCpp {
    /// Renders the llama-cli command (interactive chat). Same rules as [`LlamaCpp::render_server`].
    pub fn render_cli(
        &self,
        model: &Path,
        mmproj: Option<&Path>,
        args: &Table,
        known: Option<&KnownFlags>,
        extra: &[String],
    ) -> Result<Rendered> {
        self.render_tool(Tool::Cli, model, mmproj, args, known, extra)
    }

    /// Renders a model-loading tool other than the server (llama-cli, llama-perplexity): `--model`, optional
    /// `--mmproj`, the args the binary knows (the rest is reported in `dropped`), then `extra`.
    pub fn render_tool(
        &self,
        tool: Tool,
        model: &Path,
        mmproj: Option<&Path>,
        args: &Table,
        known: Option<&KnownFlags>,
        extra: &[String],
    ) -> Result<Rendered> {
        let mut argv = vec!["--model".to_owned(), path_arg(model)];
        if let Some(mmproj) = mmproj {
            argv.extend(["--mmproj".to_owned(), path_arg(mmproj)]);
        }
        let dropped = render_args(args, known, &mut argv)?;
        argv.extend(extra.iter().cloned());
        Ok(Rendered {
            program: self.binary(tool),
            argv,
            dropped,
        })
    }
}

/// One model section of a router preset.
#[derive(Debug, Clone)]
pub struct PresetModel<'a> {
    pub id: &'a str,
    pub model: &'a Path,
    pub mmproj: Option<&'a Path>,
    pub args: &'a Table,
    pub load_on_startup: bool,
}

/// What the router process itself gets (model instances inherit its command line, so nothing else).
#[derive(Debug, Clone)]
pub struct RouterLaunch<'a> {
    pub preset: &'a Path,
    pub host: &'a str,
    pub port: u16,
    pub api_key_file: Option<&'a Path>,
    pub models_max: u32,
    pub memory_margin_mib: Option<u32>,
}

impl LlamaCpp {
    /// Renders a router preset INI (`--models-preset`). Keys are long flag names; unknown keys would make
    /// llama-server abort, so args the binary does not know are dropped and reported as `(model, key)`.
    /// `false` renders as `no-<key> = true`, arrays are joined with commas.
    pub fn render_preset(
        models: &[PresetModel<'_>],
        known: Option<&KnownFlags>,
    ) -> Result<(String, Vec<(String, String)>)> {
        let mut ini = String::from("; Generated by kachelctl from models.toml. Do not edit.\nversion = 1\n");
        let mut dropped = Vec::new();
        for m in models {
            ini.push_str(&format!("\n[{}]\n", m.id));
            ini.push_str(&format!("model = {}\n", path_arg(m.model)));
            if let Some(mmproj) = m.mmproj {
                ini.push_str(&format!("mmproj = {}\n", path_arg(mmproj)));
            }
            if m.load_on_startup {
                ini.push_str("load-on-startup = true\n");
            }
            for (key, value) in m.args {
                if let Some(known) = known
                    && !known.accepts(key, value)
                {
                    dropped.push((m.id.to_owned(), key.clone()));
                    continue;
                }
                let line = match value {
                    Value::Boolean(true) => format!("{key} = true"),
                    Value::Boolean(false) => format!("no-{key} = true"),
                    Value::Array(items) => {
                        let parts: Result<Vec<String>> = items.iter().map(|i| scalar(key, i)).collect();
                        format!("{key} = {}", parts?.join(","))
                    }
                    other => format!("{key} = {}", scalar(key, other)?),
                };
                if line.contains('\n') {
                    return Err(Error::BadValue {
                        key: key.clone(),
                        reason: "newlines are not allowed in the router preset",
                    });
                }
                ini.push_str(&line);
                ini.push('\n');
            }
        }
        Ok((ini, dropped))
    }

    /// The router command line.
    pub fn render_router(&self, launch: &RouterLaunch<'_>) -> Rendered {
        let mut argv = vec![
            "--models-preset".to_owned(),
            path_arg(launch.preset),
            "--models-max".to_owned(),
            launch.models_max.to_string(),
            "--host".to_owned(),
            launch.host.to_owned(),
            "--port".to_owned(),
            launch.port.to_string(),
        ];
        if let Some(margin) = launch.memory_margin_mib {
            argv.extend(["--models-memory-margin".to_owned(), margin.to_string()]);
        }
        if let Some(file) = launch.api_key_file {
            argv.extend(["--api-key-file".to_owned(), path_arg(file)]);
        }
        Rendered {
            program: self.binary(Tool::Server),
            argv,
            dropped: Vec::new(),
        }
    }
}

/// `key = value` → `--key value`; `true` → `--key`; `false` → `--no-key`; arrays repeat the flag.
fn render_args(args: &Table, known: Option<&KnownFlags>, argv: &mut Vec<String>) -> Result<Vec<String>> {
    let mut dropped = Vec::new();
    for (key, value) in args {
        if let Some(known) = known
            && !known.accepts(key, value)
        {
            dropped.push(key.clone());
            continue;
        }
        match value {
            Value::Boolean(true) => argv.push(format!("--{key}")),
            Value::Boolean(false) => argv.push(format!("--no-{key}")),
            Value::Array(items) => {
                for item in items {
                    argv.extend([format!("--{key}"), scalar(key, item)?]);
                }
            }
            other => argv.extend([format!("--{key}"), scalar(key, other)?]),
        }
    }
    Ok(dropped)
}

fn scalar(key: &str, value: &Value) -> Result<String> {
    let bad = |reason| Error::BadValue {
        key: key.to_owned(),
        reason,
    };
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::Integer(i) => Ok(i.to_string()),
        Value::Float(f) => Ok(f.to_string()),
        Value::Boolean(_) => Err(bad("booleans are only allowed as the whole value")),
        Value::Datetime(_) => Err(bad("datetimes are not llama.cpp args")),
        Value::Array(_) => Err(bad("nested arrays are not allowed")),
        Value::Table(_) => Err(bad("tables are not allowed")),
    }
}

fn path_arg(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELP: &str = "\
----- common params -----

-h,    --help, --usage                  print usage and exit
-c,    --ctx-size N                     size of the prompt context (default: 4096)
-kvo,  --kv-offload, -nkvo, --no-kv-offload
                                        whether to enable KV cache offloading
-fit,  --fit [on|off]                   whether to adjust unset arguments
--jinja, --no-jinja                     whether to use jinja template engine for chat
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft N
                                        max. number of draft model layers, see
                                        --no-mmproj
-ot,   --override-tensor <tensor name pattern>=<buffer type>,...
";

    #[test]
    fn parses_help() {
        let flags = KnownFlags::parse_help(HELP);
        let names: Vec<&str> = flags.0.iter().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "ctx-size",
                "fit",
                "gpu-layers-draft",
                "help",
                "jinja",
                "kv-offload",
                "n-gpu-layers-draft",
                "no-jinja",
                "no-kv-offload",
                "override-tensor",
                "spec-draft-ngl",
                "usage",
            ]
        );
    }

    #[test]
    fn renders_and_drops() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let args: Table = toml::from_str(
            r#"
            ctx-size = 131072
            temp = 0.7
            jinja = true
            kv-offload = false
            fit = "off"
            override-tensor = ["a=CPU", "b=CPU"]
            typo-flag = 1
            "#,
        )?;
        let known = KnownFlags::parse_help(HELP);
        let launch = ServerLaunch {
            model: Path::new("/m/a.gguf"),
            mmproj: None,
            alias: "a",
            host: "127.0.0.1",
            port: 8642,
            api_key_file: None,
            slot_save_path: None,
        };
        let backend = LlamaCpp::new("/bin");
        let out = backend.render_server(&launch, &args, Some(&known), &["--verbose".to_owned()])?;
        assert_eq!(out.dropped, ["temp", "typo-flag"]);
        assert_eq!(
            out.argv.join(" "),
            "--model /m/a.gguf --alias a --host 127.0.0.1 --port 8642 --ctx-size 131072 --jinja \
             --no-kv-offload --fit off --override-tensor a=CPU --override-tensor b=CPU --verbose"
        );
        Ok(())
    }

    #[test]
    fn parses_version() {
        let v = Version::parse("version: 1.1.1-dev (build 13314, commit 1c67757a4)\nbuilt with GNU 16.2.1\n");
        assert_eq!(v.build, Some(13314));
        assert_eq!(v.commit.as_deref(), Some("1c67757a4"));
        assert!(v.matches("1c67757a4997c0942977c612328d8d9118549994"));
        assert!(!v.matches("2c67757a4997c0942977c612328d8d9118549994"));
        assert!(!Version::default().matches("1c67"));
    }

    #[test]
    fn renders_preset() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let args: Table = toml::from_str(
            r#"
            ctx-size = 131072
            jinja = true
            kv-offload = false
            override-tensor = ["a=CPU", "b=CPU"]
            temp = 0.7
            "#,
        )?;
        let known = KnownFlags::parse_help(HELP);
        let models = [PresetModel {
            id: "qwen4",
            model: Path::new("/m/a.gguf"),
            mmproj: None,
            args: &args,
            load_on_startup: true,
        }];
        let (ini, dropped) = LlamaCpp::render_preset(&models, Some(&known))?;
        assert_eq!(dropped, [("qwen4".to_owned(), "temp".to_owned())]);
        assert!(
            ini.contains(
                "\n[qwen4]\nmodel = /m/a.gguf\nload-on-startup = true\nctx-size = 131072\njinja = true\n\
                             no-kv-offload = true\noverride-tensor = a=CPU,b=CPU\n"
            ),
            "{ini}"
        );
        Ok(())
    }

    #[test]
    fn rejects_tables() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let args: Table = toml::from_str("x = { y = 1 }")?;
        let mut argv = Vec::new();
        assert!(matches!(
            render_args(&args, None, &mut argv),
            Err(Error::BadValue { .. })
        ));
        Ok(())
    }
}
