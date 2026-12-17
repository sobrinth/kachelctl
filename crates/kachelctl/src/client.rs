//! HTTP client for the running llama-server (status, ask).

use std::time::Duration;

use config::Config;

use crate::{Error, Result};

pub struct Client {
    pub base: String,
    http: reqwest::Client,
    key: Option<String>,
}

impl Client {
    pub fn new(cfg: &Config) -> Result<Self> {
        let server = &cfg.harness.server;
        let host = crate::serve::health_host(&server.host);
        let host = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.to_owned()
        };
        let key = match &server.api_key_file {
            Some(file) => first_key(file)?,
            None => None,
        };
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            // The server is on this machine: a system proxy must never take it.
            .no_proxy()
            .build()
            .map_err(|source| Error::Http {
                url: host.clone(),
                source,
            })?;
        Ok(Client {
            base: format!("http://{host}:{}", server.port),
            http,
            key,
        })
    }

    pub fn get(&self, path: &str) -> reqwest::RequestBuilder {
        self.auth(self.http.get(format!("{}{path}", self.base)))
    }

    pub fn post(&self, path: &str) -> reqwest::RequestBuilder {
        self.auth(self.http.post(format!("{}{path}", self.base)))
    }

    fn auth(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    /// GET returning JSON; `None` if the endpoint is missing or fails (optional endpoints).
    pub async fn json(&self, path: &str) -> Option<serde_json::Value> {
        let response = self.get(path).timeout(Duration::from_secs(5)).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.json().await.ok()
    }

    /// Non-streaming chat completion; the response JSON (with llama-server's `timings`).
    pub async fn chat(&self, body: &serde_json::Value, timeout: Duration) -> Result<serde_json::Value> {
        let url = format!("{}/v1/chat/completions", self.base);
        let http = |source| Error::Http {
            url: url.clone(),
            source,
        };
        let response = self
            .post("/v1/chat/completions")
            .json(body)
            .timeout(timeout)
            .send()
            .await
            .map_err(http)?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(Error::Refused(format!("{url}: HTTP {status}: {text}")));
        }
        response.json().await.map_err(http)
    }

    pub async fn text(&self, path: &str) -> Option<String> {
        let response = self.get(path).timeout(Duration::from_secs(5)).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.text().await.ok()
    }
}

/// First non-comment line of the API key file (llama-server's format: one key per line, `#` comments).
fn first_key(file: &std::path::Path) -> Result<Option<String>> {
    let text = std::fs::read_to_string(file).map_err(|source| Error::Io {
        context: format!("reading {}", file.display()),
        source,
    })?;
    Ok(text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned))
}
