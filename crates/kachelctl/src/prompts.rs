//! The fixed prompt set (prompts/quality.toml): speed sections for `bench`, the suite for `quality --prompts`.

use std::path::PathBuf;

use config::Config;
use serde::Deserialize;

use crate::{Error, Result};

#[derive(Debug, Deserialize)]
pub struct Prompts {
    pub speed: Fixed,
    pub speed_code: Fixed,
    pub speed_edit: Fixed,
    pub long: Long,
    pub cache: Cache,
    #[serde(default, rename = "prompt")]
    pub suite: Vec<SuitePrompt>,
    #[serde(skip)]
    pub long_text: String,
}

#[derive(Debug, Deserialize)]
pub struct Fixed {
    /// One prompt, or `texts`: one per rep (cycled).
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub texts: Vec<String>,
    /// A code file appended to the text (relative to prompts/).
    pub file: Option<PathBuf>,
    pub max_tokens: u32,
    #[serde(skip)]
    pub file_text: String,
}

impl Fixed {
    /// The prompt of repetition `rep`.
    pub fn prompt(&self, rep: usize) -> String {
        let text = match (&self.text, self.texts.is_empty()) {
            (_, false) => self.texts[rep % self.texts.len()].as_str(),
            (Some(text), true) => text.as_str(),
            (None, true) => "",
        };
        if self.file.is_some() {
            format!("{text}\n\n```rust\n{}```", self.file_text)
        } else {
            text.to_owned()
        }
    }

    fn all_prompts(&self) -> String {
        (0..self.texts.len().max(1))
            .map(|i| self.prompt(i))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Debug, Deserialize)]
pub struct Cache {
    pub doc_a: PathBuf,
    pub doc_b: PathBuf,
    pub question: String,
    pub question_edited: String,
    pub follow_up: String,
    pub max_tokens: u32,
    #[serde(skip)]
    pub text_a: String,
    #[serde(skip)]
    pub text_b: String,
}

#[derive(Debug, Deserialize)]
pub struct Long {
    pub file: PathBuf,
    pub suffix: String,
    pub max_tokens: u32,
}

#[derive(Debug, Deserialize)]
pub struct SuitePrompt {
    pub id: String,
    pub think: Option<bool>,
    pub text: String,
    /// OpenAI tool definitions offered with the prompt (JSON file relative to prompts/).
    pub tools: Option<PathBuf>,
    #[serde(default)]
    pub check: Check,
    #[serde(skip)]
    pub tools_json: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
pub struct Check {
    /// Every pattern must match the answer (case-insensitive).
    #[serde(default)]
    pub regex: Vec<String>,
    /// The answer must be valid JSON (a code fence is allowed but noted).
    #[serde(default)]
    pub json: bool,
    /// Every pattern must match one tool call, written `name {arguments json}`; every call's arguments
    /// must be a JSON object.
    #[serde(default)]
    pub tool_calls: Vec<String>,
}

impl Prompts {
    pub fn load(cfg: &Config) -> Result<Self> {
        let dir = cfg.dir.join("prompts");
        let path = dir.join("quality.toml");
        let read = |p: &std::path::Path| {
            std::fs::read_to_string(p).map_err(|source| Error::Io {
                context: format!("reading {}", p.display()),
                source,
            })
        };
        let mut prompts: Prompts =
            toml::from_str(&read(&path)?).map_err(|e| Error::Refused(format!("{}: {e}", path.display())))?;
        prompts.long_text = read(&dir.join(&prompts.long.file))?;
        if let Some(file) = &prompts.speed_edit.file {
            prompts.speed_edit.file_text = read(&dir.join(file))?;
        }
        prompts.cache.text_a = read(&dir.join(&prompts.cache.doc_a))?;
        prompts.cache.text_b = read(&dir.join(&prompts.cache.doc_b))?;
        for prompt in &mut prompts.suite {
            if let Some(file) = &prompt.tools {
                let path = dir.join(file);
                let tools = serde_json::from_str(&read(&path)?)
                    .map_err(|e| Error::Refused(format!("{}: {e}", path.display())))?;
                prompt.tools_json = Some(tools);
            }
        }
        Ok(prompts)
    }

    /// Identifies the speed workload: results are only compared within the same value.
    pub fn speed_sha(&self) -> String {
        let mut text = String::new();
        for f in [&self.speed, &self.speed_code, &self.speed_edit] {
            text.push_str(&format!("{}\n{}\n", f.all_prompts(), f.max_tokens));
        }
        text.push_str(&format!(
            "{}{}\n{}",
            self.long_text, self.long.suffix, self.long.max_tokens
        ));
        hub::sha256_bytes(text.as_bytes())[..12].to_owned()
    }

    /// Identifies the cache scenario's texts.
    pub fn cache_sha(&self) -> String {
        let c = &self.cache;
        let text = [
            &c.text_a,
            &c.text_b,
            &c.question,
            &c.question_edited,
            &c.follow_up,
        ]
        .map(String::as_str)
        .join("\n");
        hub::sha256_bytes(format!("{text}\n{}", c.max_tokens).as_bytes())[..12].to_owned()
    }
}
