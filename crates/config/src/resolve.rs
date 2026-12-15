//! Resolving a model: the `inherits` chain, the arg layers and the launch policies.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use toml::{Table, Value};

use crate::registry::{Capabilities, Provenance, Source};
use crate::{Config, Error, Result, expand_home};

/// Args kachelctl sets itself from `harness.toml` and the model entry. Not allowed in `args`.
pub const RESERVED_ARGS: &[&str] = &[
    "model",
    "alias",
    "host",
    "port",
    "api-key",
    "api-key-file",
    "mmproj",
    "slot-save-path",
];

const DEFAULT_BUILD: &str = "stable";

/// A model with its `inherits` chain applied. Args contain only the model layers (chain + entry).
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub id: String,
    /// The entry first, then its ancestors.
    pub chain: Vec<String>,
    pub description: Option<String>,
    pub source: Option<Source>,
    /// Absolute paths. The first is passed as `--model`.
    pub files: Vec<PathBuf>,
    pub mmproj: Option<PathBuf>,
    /// Speculative-decoding head file (`--spec-draft-model`).
    pub draft: Option<PathBuf>,
    /// Family set explicitly in the registry (otherwise read from the GGUF by the caller).
    pub family: Option<String>,
    pub build: String,
    pub provenance: Provenance,
    pub capabilities: Capabilities,
    /// Unknown reasoning-effort name -> one the chat template accepts (inherited, merged).
    pub effort_aliases: BTreeMap<String, String>,
    pub args: Table,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Warning,
    Error,
}

/// A configuration finding with a stable id (e.g. `capabilities.context-mismatch`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Issue {
    pub level: Level,
    pub id: &'static str,
    pub message: String,
}

impl Issue {
    pub fn error(id: &'static str, message: impl Into<String>) -> Self {
        Issue {
            level: Level::Error,
            id,
            message: message.into(),
        }
    }

    pub fn warning(id: &'static str, message: impl Into<String>) -> Self {
        Issue {
            level: Level::Warning,
            id,
            message: message.into(),
        }
    }
}

impl Model {
    /// Every local file the model needs: `files`, `mmproj`, `draft`.
    pub fn local_files(&self) -> impl Iterator<Item = &PathBuf> {
        self.files
            .iter()
            .chain(self.mmproj.iter())
            .chain(self.draft.iter())
    }
}

impl Config {
    /// Resolves a model entry with its `inherits` chain.
    pub fn model(&self, id: &str) -> Result<Model> {
        let models = &self.registry.models;
        let mut chain: Vec<String> = Vec::new();
        let mut current = id;
        loop {
            if chain.iter().any(|c| c == current) {
                chain.push(current.to_owned());
                return Err(Error::Cycle { chain });
            }
            let Some(entry) = models.get(current) else {
                return Err(match chain.last() {
                    None => Error::UnknownModel {
                        id: id.to_owned(),
                        known: models.keys().cloned().collect(),
                    },
                    Some(child) => Error::UnknownParent {
                        model: child.clone(),
                        parent: current.to_owned(),
                    },
                });
            };
            chain.push(current.to_owned());
            match &entry.inherits {
                Some(parent) => current = parent,
                None => break,
            }
        }

        // Apply from the root ancestor down to the entry.
        let mut description = None;
        let mut source = None;
        let mut files = None;
        let mut mmproj = None;
        let mut draft = None;
        let mut family = None;
        let mut build = None;
        let mut provenance = None;
        let mut capabilities = Capabilities::default();
        let mut args = Table::new();
        let mut effort_aliases = BTreeMap::new();
        for name in chain.iter().rev() {
            let Some(entry) = models.get(name) else { continue };
            description = entry.description.clone().or(description);
            source = entry.source.clone().or(source);
            files = entry.files.clone().or(files);
            mmproj = entry.mmproj.clone().or(mmproj);
            draft = entry.draft.clone().or(draft);
            family = entry.family.clone().or(family);
            build = entry.build.clone().or(build);
            provenance = entry.provenance.or(provenance);
            capabilities.overlay(&entry.capabilities);
            effort_aliases.extend(entry.effort_aliases.clone());
            overlay(&mut args, &entry.args);
        }

        let base = self.repo_dir(source.as_ref());
        let files: Vec<PathBuf> = files
            .unwrap_or_default()
            .iter()
            .map(|f| resolve_path(&base, f))
            .collect();
        if files.is_empty() {
            return Err(Error::NoFiles { model: id.to_owned() });
        }
        let build = build.unwrap_or_else(|| DEFAULT_BUILD.to_owned());
        if self.build(&build).is_none() {
            return Err(Error::UnknownBuild {
                model: id.to_owned(),
                build,
            });
        }
        Ok(Model {
            id: id.to_owned(),
            chain,
            description,
            source,
            files,
            mmproj: mmproj.map(|m| resolve_path(&base, &m)),
            draft: draft.map(|d| resolve_path(&base, &d)),
            family,
            build,
            provenance: provenance.unwrap_or_default(),
            capabilities,
            effort_aliases,
            args,
        })
    }

    /// The full llama.cpp args for a model: all layers plus the policies, and what they found.
    ///
    /// Policies:
    /// - context: `ctx-size` comes from `capabilities.context`; both set and different is an error.
    /// - split (fit ADR): with `n-cpu-moe`/`cpu-moe` the split is pinned (`fit = "off"`,
    ///   `n-gpu-layers = "all"`), otherwise `fit = "on"` with the harness `fit-target`.
    pub fn launch_args(&self, model: &Model, family: Option<&str>) -> (Table, Vec<Issue>) {
        self.launch_args_with(model, family, &[])
    }

    /// [`Config::launch_args`] with overrides on top of all layers, before the policies (so removing
    /// `n-cpu-moe` brings back `--fit`). `None` removes a key. Set `ctx-size` via `model.capabilities.context`.
    pub fn launch_args_with(
        &self,
        model: &Model,
        family: Option<&str>,
        overrides: &[(String, Option<Value>)],
    ) -> (Table, Vec<Issue>) {
        let mut issues = Vec::new();
        let mut args = self.harness.args.clone();
        overlay(&mut args, &self.registry.defaults.args);
        if let Some(layer) = family.and_then(|f| self.registry.families.get(f)) {
            overlay(&mut args, &layer.args);
        }
        overlay(&mut args, &model.args);
        for (key, value) in overrides {
            match value {
                Some(value) => args.insert(key.clone(), value.clone()),
                None => args.remove(key),
            };
        }

        match (
            args.get("ctx-size").map(Value::as_integer),
            model.capabilities.context,
        ) {
            (None, Some(context)) => {
                args.insert("ctx-size".into(), Value::Integer(context));
            }
            (Some(ctx), Some(context)) if ctx != Some(context) => issues.push(Issue::error(
                "capabilities.context-mismatch",
                format!(
                    "ctx-size {} differs from capabilities.context {context}",
                    show(args.get("ctx-size"))
                ),
            )),
            (None, None) => issues.push(Issue::warning(
                "model.context-unpinned",
                "no capabilities.context: --fit may shrink the context",
            )),
            _ => {}
        }

        if args.contains_key("n-cpu-moe") || args.contains_key("cpu-moe") {
            args.entry("fit").or_insert_with(|| "off".into());
            args.entry("n-gpu-layers").or_insert_with(|| "all".into());
        } else {
            args.entry("fit").or_insert_with(|| "on".into());
        }
        let fit_on = args.get("fit").and_then(Value::as_str) == Some("on");
        if fit_on {
            args.entry("fit-target")
                .or_insert_with(|| i64::from(self.harness.server.fit_target_mib).into());
            if args.contains_key("override-tensor") {
                issues.push(Issue::warning(
                    "args.override-tensor-with-fit",
                    "override-tensor makes --fit give up (common/fit.cpp); pin the split with n-cpu-moe",
                ));
            }
        }

        let caps = &model.capabilities;
        if caps.tools == Some(true) && args.get("jinja").and_then(Value::as_bool) == Some(false) {
            issues.push(Issue::error(
                "capabilities.tools-without-jinja",
                "tools = true needs jinja",
            ));
        }
        if caps.vision == Some(true) && model.mmproj.is_none() {
            issues.push(Issue::error(
                "capabilities.vision-without-mmproj",
                "vision = true needs mmproj",
            ));
        }
        if caps.reasoning == Some(true) && args.get("reasoning").and_then(Value::as_str) == Some("off") {
            issues.push(Issue::warning(
                "capabilities.reasoning-off",
                "capabilities.reasoning = true, but args turn reasoning off",
            ));
        }
        (args, issues)
    }

    /// `<models_dir>/<hf repo>` for models from Hugging Face, else `<models_dir>`.
    fn repo_dir(&self, source: Option<&Source>) -> PathBuf {
        match source {
            Some(source) => self.harness.models_dir.join(&source.hf),
            None => self.harness.models_dir.clone(),
        }
    }
}

/// Reserved keys used in an args table.
pub fn reserved_keys(args: &Table) -> Vec<&str> {
    args.keys()
        .map(String::as_str)
        .filter(|k| RESERVED_ARGS.contains(k))
        .collect()
}

fn overlay(lower: &mut Table, upper: &Table) {
    for (key, value) in upper {
        lower.insert(key.clone(), value.clone());
    }
}

fn resolve_path(base: &Path, file: &str) -> PathBuf {
    let path = expand_home(Path::new(file));
    if path.is_absolute() { path } else { base.join(path) }
}

fn show(value: Option<&Value>) -> String {
    value.map(Value::to_string).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Harness, Registry};

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    fn config(models: &str) -> std::result::Result<Config, toml::de::Error> {
        let harness: Harness = toml::from_str(
            r#"
            models_dir = "/models"
            default_model = "base"
            args = { threads = 16 }
            [builds.stable]
            bin = "/llama/bin"
            "#,
        )?;
        let registry: Registry = toml::from_str(models)?;
        Ok(Config {
            dir: PathBuf::from("/cfg"),
            harness,
            registry,
            lock: crate::Lock::default(),
        })
    }

    const MODELS: &str = r#"
        [defaults.args]
        jinja = true
        threads = 8

        [families.qwen4exp.args]
        temp = 1.0
        top-k = 20

        [models.base]
        source = { hf = "org/repo", include = ["Q4/*"] }
        files = ["Q4/m-00001-of-00002.gguf"]
        capabilities = { context = 131072, reasoning = true }
        args = { n-cpu-moe = 31, reasoning = "on" }

        [models.fast]
        inherits = "base"
        capabilities = { reasoning = false }
        args = { reasoning = "off", temp = 0.7 }

        [models.auto]
        inherits = "fast"
        files = ["/abs/other.gguf"]
        mmproj = "mmproj.gguf"
        capabilities = { vision = true }
    "#;

    #[test]
    fn inheritance_merges_args_and_capabilities() -> TestResult {
        let cfg = config(MODELS)?;
        let fast = cfg.model("fast")?;
        assert_eq!(fast.chain, ["fast", "base"]);
        assert_eq!(
            fast.files,
            [PathBuf::from("/models/org/repo/Q4/m-00001-of-00002.gguf")]
        );
        assert_eq!(fast.capabilities.context, Some(131072));
        assert_eq!(fast.capabilities.reasoning, Some(false));
        assert_eq!(fast.args.get("reasoning").and_then(Value::as_str), Some("off"));
        assert_eq!(fast.args.get("n-cpu-moe").and_then(Value::as_integer), Some(31));
        assert_eq!(fast.build, "stable");

        let auto = cfg.model("auto")?;
        assert_eq!(auto.files, [PathBuf::from("/abs/other.gguf")]);
        assert_eq!(auto.mmproj, Some(PathBuf::from("/models/org/repo/mmproj.gguf")));
        Ok(())
    }

    #[test]
    fn layers_and_pinned_split() -> TestResult {
        let cfg = config(MODELS)?;
        let (args, issues) = cfg.launch_args(&cfg.model("fast")?, Some("qwen4exp"));
        assert!(issues.is_empty(), "{issues:?}");
        let get = |k: &str| args.get(k).map(Value::to_string);
        assert_eq!(get("threads").as_deref(), Some("8")); // defaults beat harness
        assert_eq!(get("top-k").as_deref(), Some("20")); // family
        assert_eq!(get("temp").as_deref(), Some("0.7")); // model beats family
        assert_eq!(get("ctx-size").as_deref(), Some("131072")); // from capabilities
        assert_eq!(get("fit").as_deref(), Some("\"off\""));
        assert_eq!(get("n-gpu-layers").as_deref(), Some("\"all\""));
        assert_eq!(get("fit-target"), None);
        Ok(())
    }

    #[test]
    fn fit_policy_without_pinned_split() -> TestResult {
        let cfg = config(&MODELS.replace("n-cpu-moe = 31, ", ""))?;
        let (args, _) = cfg.launch_args(&cfg.model("base")?, None);
        assert_eq!(args.get("fit").and_then(Value::as_str), Some("on"));
        assert_eq!(args.get("fit-target").and_then(Value::as_integer), Some(1536));
        assert_eq!(args.get("temp"), None); // no family given
        Ok(())
    }

    #[test]
    fn consistency_issues() -> TestResult {
        let cfg = config(&MODELS.replace(
            "args = { reasoning = \"off\", temp = 0.7 }",
            "args = { ctx-size = 4096 }",
        ))?;
        let (_, issues) = cfg.launch_args(&cfg.model("fast")?, None);
        let ids: Vec<_> = issues.iter().map(|i| i.id).collect();
        assert_eq!(ids, ["capabilities.context-mismatch"]);

        let (_, issues) = cfg.launch_args(&cfg.model("base")?, None);
        assert!(issues.is_empty());
        Ok(())
    }

    #[test]
    fn resolution_errors() -> TestResult {
        let extra = "[models.loop1]\ninherits = \"loop2\"\n[models.loop2]\ninherits = \"loop1\"\n\
                     [models.orphan]\ninherits = \"nope\"\n";
        let cfg = config(&format!("{MODELS}\n{extra}"))?;
        assert!(matches!(cfg.model("loop1"), Err(Error::Cycle { .. })));
        assert!(matches!(cfg.model("orphan"), Err(Error::UnknownParent { .. })));
        assert!(matches!(cfg.model("missing"), Err(Error::UnknownModel { .. })));
        Ok(())
    }
}
