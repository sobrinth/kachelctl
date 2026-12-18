//! `models.toml`: the model registry.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registry {
    /// Config format version (`CONFIG_VERSION`); checked before parsing, `None` = 1.
    #[serde(default)]
    pub version: Option<u32>,
    #[serde(default)]
    pub defaults: Layer,
    /// Per model family, keyed by GGUF `general.architecture`.
    #[serde(default)]
    pub families: BTreeMap<String, Layer>,
    pub models: IndexMap<String, Entry>,
}

/// A table that only carries llama.cpp args.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    #[serde(default)]
    pub args: toml::Table,
}

/// A model entry as written. Every field is optional because it may come from `inherits`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub description: Option<String>,
    pub inherits: Option<String>,
    pub source: Option<Source>,
    /// Model files relative to the source repo (`<models_dir>/<hf repo>/`). For split GGUFs the first
    /// shard is enough: llama.cpp loads the others.
    pub files: Option<Vec<String>>,
    /// Vision projector, relative like `files`.
    pub mmproj: Option<String>,
    /// Separate speculative-decoding head (e.g. an MTP sidecar GGUF), relative like `files`: passed as
    /// `--spec-draft-model`.
    pub draft: Option<String>,
    /// Family override. Normally read from the GGUF (`general.architecture`).
    pub family: Option<String>,
    pub build: Option<String>,
    pub provenance: Option<Provenance>,
    #[serde(default)]
    pub capabilities: Capabilities,
    /// Reasoning-effort names the chat template does not know, mapped to ones it does (e.g. `medium =
    /// "high"`): agent harnesses send OpenAI levels, and an unknown level fails the request. kachelctl
    /// passes the GGUF's template with this mapping prepended (`--chat-template-file`).
    #[serde(default)]
    pub effort_aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub args: toml::Table,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Hugging Face repo, `org/name`.
    pub hf: String,
    /// Branch or tag `pull --update` follows (default `main`).
    pub revision: Option<String>,
    /// Globs of the files `pull` downloads.
    #[serde(default)]
    pub include: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Provenance {
    /// From the model's authors or an established quantizer.
    #[default]
    Official,
    /// Community modification (e.g. abliterated).
    Community,
}

/// What the model offers to clients. Merged field by field along `inherits`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    /// Context window in tokens. Rendered as `ctx-size` unless that is set explicitly.
    pub context: Option<i64>,
    pub tools: Option<bool>,
    pub reasoning: Option<bool>,
    pub vision: Option<bool>,
}

impl Capabilities {
    pub(crate) fn overlay(&mut self, upper: &Capabilities) {
        self.context = upper.context.or(self.context);
        self.tools = upper.tools.or(self.tools);
        self.reasoning = upper.reasoning.or(self.reasoning);
        self.vision = upper.vision.or(self.vision);
    }
}
