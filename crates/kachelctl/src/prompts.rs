//! The fixed prompt set (prompts/quality.toml): speed sections for `bench`, the suite for `quality --prompts`.

use std::path::PathBuf;

use config::Config;
use serde::Deserialize;

use crate::{Error, Result};

#[derive(Debug, Deserialize)]
pub struct Prompts {
    pub speed: Fixed,
    pub speed_code: Fixed,
    pub long: Long,
    #[serde(default, rename = "prompt")]
    pub suite: Vec<SuitePrompt>,
    #[serde(skip)]
    pub long_text: String,
}

#[derive(Debug, Deserialize)]
pub struct Fixed {
    pub text: String,
    pub max_tokens: u32,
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
    #[serde(default)]
    pub check: Check,
}

#[derive(Debug, Default, Deserialize)]
pub struct Check {
    /// Every pattern must match the answer (case-insensitive).
    #[serde(default)]
    pub regex: Vec<String>,
    /// The answer must be valid JSON (a code fence is allowed but noted).
    #[serde(default)]
    pub json: bool,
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
        Ok(prompts)
    }

    /// Identifies the speed workload: results are only compared within the same value.
    pub fn speed_sha(&self) -> String {
        let mut text = String::new();
        for f in [&self.speed, &self.speed_code] {
            text.push_str(&format!("{}\n{}\n", f.text, f.max_tokens));
        }
        text.push_str(&format!(
            "{}{}\n{}",
            self.long_text, self.long.suffix, self.long.max_tokens
        ));
        hub::sha256_bytes(text.as_bytes())[..12].to_owned()
    }
}
