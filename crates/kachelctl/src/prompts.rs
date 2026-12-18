//! The fixed prompt set (prompts/quality.toml, built in): speed sections for `bench`, the suite for
//! `quality --prompts`.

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
    pub file: Option<String>,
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
    pub doc_a: String,
    pub doc_b: String,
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
    pub file: String,
    pub suffix: String,
    pub max_tokens: u32,
}

#[derive(Debug, Deserialize)]
pub struct SuitePrompt {
    pub id: String,
    pub think: Option<bool>,
    pub text: String,
    /// OpenAI tool definitions offered with the prompt (JSON file relative to prompts/).
    pub tools: Option<String>,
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

/// The default workload, built into the binary from the repo's `prompts/`, so every install measures the same
/// thing wherever its config lives. A `prompts/` directory in the config dir replaces it as a whole.
const BUILTIN: &[(&str, &str)] = &[
    ("quality.toml", include_str!("../../../prompts/quality.toml")),
    ("long.md", include_str!("../../../prompts/long.md")),
    ("edit.rs", include_str!("../../../prompts/edit.rs")),
    ("cache-a.md", include_str!("../../../prompts/cache-a.md")),
    ("cache-b.md", include_str!("../../../prompts/cache-b.md")),
    (
        "agent-tools.json",
        include_str!("../../../prompts/agent-tools.json"),
    ),
];

/// A built-in prompt file by name.
pub fn builtin(name: &str) -> Option<&'static str> {
    BUILTIN.iter().find(|(n, _)| *n == name).map(|(_, text)| *text)
}

impl Prompts {
    pub fn load(cfg: &Config) -> Result<Self> {
        let dir = cfg.dir.join("prompts");
        let custom = dir.is_dir();
        let name = |file: &str| {
            if custom {
                dir.join(file).display().to_string()
            } else {
                format!("built-in prompts/{file}")
            }
        };
        let read = |file: &str| -> Result<String> {
            if custom {
                let path = dir.join(file);
                std::fs::read_to_string(&path).map_err(|source| Error::Io {
                    context: format!("reading {}", path.display()),
                    source,
                })
            } else {
                builtin(file)
                    .map(str::to_owned)
                    .ok_or_else(|| Error::Refused(format!("{}: no such built-in file", name(file))))
            }
        };
        let mut prompts: Prompts = toml::from_str(&read("quality.toml")?)
            .map_err(|e| Error::Refused(format!("{}: {e}", name("quality.toml"))))?;
        prompts.long_text = read(&prompts.long.file)?;
        if let Some(file) = &prompts.speed_edit.file {
            prompts.speed_edit.file_text = read(file)?;
        }
        prompts.cache.text_a = read(&prompts.cache.doc_a)?;
        prompts.cache.text_b = read(&prompts.cache.doc_b)?;
        for prompt in &mut prompts.suite {
            if let Some(file) = &prompt.tools {
                let tools = serde_json::from_str(&read(file)?)
                    .map_err(|e| Error::Refused(format!("{}: {e}", name(file))))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_prompts_parse_and_reference_only_builtin_files()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let prompts: Prompts = toml::from_str(builtin("quality.toml").ok_or("no quality.toml")?)?;
        let mut files = vec![
            prompts.long.file.clone(),
            prompts.cache.doc_a.clone(),
            prompts.cache.doc_b.clone(),
        ];
        files.extend(prompts.speed_edit.file.clone());
        files.extend(prompts.suite.iter().filter_map(|p| p.tools.clone()));
        for file in files {
            assert!(builtin(&file).is_some(), "{file} is referenced but not built in");
        }
        Ok(())
    }
}
