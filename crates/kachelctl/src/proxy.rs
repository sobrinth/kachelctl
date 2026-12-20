//! The KV admission coordinator (ADR 2026_12_17_kv_admission_coordinator).
//!
//! `serve` renders llama-server on `server.proxy.internal_port` and runs this coordinator on
//! `server.port`, so clients are unchanged. Everything is forwarded transparently except the four
//! generation endpoints (POST `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
//! `/v1/messages`), which are admitted against the shared KV pool:
//!
//! - exact prompt tokens come from llama-server's own count endpoints (`/tokenize` for raw prompts),
//! - pool usage comes from `/slots` at admission time only (`used = Σ(n_prompt_tokens + n_decoded)`),
//!   capped by the coordinator's own in-flight reservations, so the forward-to-visible race cannot
//!   over-admit. `/slots` is only read while requests wait: an idle server still sleeps,
//! - a request that does not fit an empty pool gets the endpoint's native context-overflow error
//!   (clients compact, retrying cannot help); a request that fits an empty pool but not the busy one
//!   is held FIFO and forwarded when room frees, past `hold_secs` with a terminal 429 (+ small
//!   `Retry-After`, `x-should-retry`),
//! - anything uncertain (counting failed, `/slots` failing repeatedly, unparseable body) fails open:
//!   the request is forwarded uncounted, which is today's behaviour.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures_core::stream::Stream;
use http::request::Parts;
use http_body_util::{BodyExt, Limited, StreamBody};
use hyper::body::{Body as _, Bytes, Frame, Incoming};
use hyper::header::{
    AUTHORIZATION, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST, HeaderMap, HeaderName, HeaderValue,
    ORIGIN, PROXY_AUTHENTICATE, PROXY_AUTHORIZATION, RETRY_AFTER, TE, TRAILER, TRANSFER_ENCODING, UPGRADE,
};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc, oneshot};
use tracing::{debug, error, info, warn};

use crate::Error;
use crate::Result;
use config::{Proxy as ProxyCfg, Server as ServerCfg};

/// Request bodies above this are not buffered for counting (413). Chat bodies are JSON; 64 MiB is
/// far beyond any agent conversation. Non-gated requests are streamed and never buffered.
const MAX_BODY: usize = 64 * 1024 * 1024;
/// How often `/slots` is read while requests wait.
const POLL: Duration = Duration::from_millis(500);
/// Timeout for the coordinator's own calls to llama-server (counting, `/slots`).
const INTERNAL_TIMEOUT: Duration = Duration::from_secs(10);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// KV accounting slack: a clamped generation reserve stays this far below the pool edge.
const SLACK: u32 = 64;
/// A generation reserve below this means the prompt nearly fills the pool: overflow, not hold.
const MIN_RESERVE: u32 = 256;
/// After this many consecutive `/slots` failures (sleeping or dead server) the queue fails open.
const SLOTS_FAIL_OPEN: u32 = 3;

/// The http crate has no constant for this one.
const KEEP_ALIVE: HeaderName = HeaderName::from_static("keep-alive");

/// Header names never forwarded in either direction (hop-by-hop; `host` is rebuilt from the URL).
const SKIP_HEADERS: [HeaderName; 9] = [
    CONNECTION,
    KEEP_ALIVE,
    HOST,
    PROXY_AUTHENTICATE,
    PROXY_AUTHORIZATION,
    TE,
    TRAILER,
    TRANSFER_ENCODING,
    UPGRADE,
];

/// The API family of a gated request: which count endpoint and which error shapes to mirror.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Chat,
    Completions,
    Responses,
    Anthropic,
}

impl std::fmt::Display for Family {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Family::Chat => "chat",
            Family::Completions => "completions",
            Family::Responses => "responses",
            Family::Anthropic => "anthropic",
        };
        write!(f, "{name}")
    }
}

fn gated(method: &Method, path: &str) -> Option<Family> {
    if *method != Method::POST {
        return None;
    }
    Some(match path {
        "/v1/chat/completions" => Family::Chat,
        "/v1/completions" => Family::Completions,
        "/v1/responses" => Family::Responses,
        "/v1/messages" => Family::Anthropic,
        _ => return None,
    })
}

/// The admission decision for one waiter, as a pure function (unit-tested).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// Forward it; `rewrite` sets the forwarded `max_tokens` when the client's would overflow.
    Admit { need: u32, rewrite: Option<u32> },
    /// The prompt alone does not fit an empty pool (or leaves no room to generate): the client must
    /// compact, waiting cannot help.
    Overflow,
    /// The hold bound is exceeded: terminal 429. `need` is for the message.
    Retry { need: u32 },
    /// No room right now, but an empty pool would hold it: keep waiting (FIFO).
    Wait,
}

fn decide(prompt: u32, reserve: u32, pool: u32, free: u32, hold_expired: bool) -> Outcome {
    if prompt >= pool {
        return Outcome::Overflow;
    }
    let raw = prompt.saturating_add(reserve);
    let (need, rewrite) = if raw > pool {
        // Clamp the generation so prompt + generation cannot exceed the pool mid-decode.
        let clamped = pool.saturating_sub(prompt).saturating_sub(SLACK);
        if clamped < MIN_RESERVE {
            return Outcome::Overflow;
        }
        (prompt.saturating_add(clamped), Some(clamped))
    } else {
        (raw, None)
    };
    if hold_expired {
        return Outcome::Retry { need };
    }
    if need <= free {
        Outcome::Admit { need, rewrite }
    } else {
        Outcome::Wait
    }
}

/// `pool = n_ctx`, `used = Σ(n_prompt_tokens + n_decoded)` over `/slots`. A slot without a task yet
/// reports neither field and counts as 0; an empty or shapeless answer is `None` (fail open).
/// What one `/slots` read says about the pool. `used` is what processing slots pin; `idle_cache`
/// is what idle slots keep from their last task for cache hits — evictable, so not usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotUsage {
    pool: u32,
    used: u32,
    idle_cache: u32,
}

fn parse_slots(v: &Value) -> Option<SlotUsage> {
    let arr = v.as_array()?;
    let mut usage = SlotUsage {
        pool: 0,
        used: 0,
        idle_cache: 0,
    };
    let mut any = false;
    for slot in arr {
        any = true;
        let n_ctx = slot.get("n_ctx").and_then(Value::as_u64).unwrap_or(0);
        usage.pool = usage.pool.max(u32::try_from(n_ctx).unwrap_or(0));
        // An idle slot keeps its last task's tokens for cache hits (`is_processing: false`);
        // that state is evictable, so it is free space for admission, not usage. Only a
        // processing slot pins the pool. A missing flag counts as processing (conservative:
        // the real server always sends it). 2026-12-17: counting idle state made a held
        // request 429 forever after the request it waited for had finished.
        let processing = slot.get("is_processing").and_then(Value::as_bool).unwrap_or(true);
        let prompt = slot.get("n_prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
        let decoded = slot
            .get("next_token")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|t| t.get("n_decoded"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let tokens = u32::try_from(prompt).unwrap_or(0) + u32::try_from(decoded).unwrap_or(0);
        if processing {
            usage.used = usage.used.saturating_add(tokens);
        } else {
            usage.idle_cache = usage.idle_cache.saturating_add(tokens);
        }
    }
    (any && usage.pool > 0).then_some(usage)
}

/// The client's own generation bound, if it sent one (`max_completion_tokens` and
/// `max_output_tokens` count too).
fn client_max(body: &Value, family: Family) -> Option<u32> {
    let keys: &[&str] = match family {
        Family::Chat => &["max_completion_tokens", "max_tokens"],
        Family::Responses => &["max_output_tokens", "max_tokens"],
        Family::Completions | Family::Anthropic => &["max_tokens"],
    };
    for key in keys {
        if let Some(v) = body.get(*key).and_then(Value::as_u64) {
            return u32::try_from(v).ok();
        }
    }
    None
}

/// Set the forwarded request's generation bound to `value` (the clamped reserve).
fn set_max(body: &mut Value, family: Family, value: u32) {
    let key = match family {
        Family::Responses => "max_output_tokens",
        Family::Chat if body.get("max_completion_tokens").is_some() => "max_completion_tokens",
        _ => "max_tokens",
    };
    body[key] = json!(value);
}

/// Anthropic's `tool_reference` content parts (claude-code references WebSearch/WebFetch
/// results by name) are not a type llama.cpp's chat templates know: rendering raises, and
/// both the count endpoint and the completion answer 500 (live incident 2026-12-17: one
/// WebSearch result in a claude-code session history failed every request after it). Convert
/// such parts to text markers before counting and forwarding — the server could not render
/// the native reference anyway, so the model loses nothing it could have used. Returns
/// whether anything changed.
fn sanitize_tool_references(body: &mut Value) -> bool {
    let mut changed = false;
    match body {
        Value::Array(items) => {
            for item in items.iter_mut() {
                if item.get("type").and_then(Value::as_str) == Some("tool_reference") {
                    let name = item.get("tool_name").and_then(Value::as_str).unwrap_or("");
                    let text = if name.is_empty() {
                        "[tool reference]".to_owned()
                    } else {
                        format!("[tool reference: {name}]")
                    };
                    *item = json!({ "type": "text", "text": text });
                    changed = true;
                } else if sanitize_tool_references(item) {
                    changed = true;
                }
            }
        }
        Value::Object(map) => {
            for value in map.values_mut() {
                changed |= sanitize_tool_references(value);
            }
        }
        _ => {}
    }
    changed
}

/// The terminal error bodies, mirroring what the official endpoints send on their own API.
fn overflow_body(family: Family, prompt: u32, pool: u32) -> Value {
    match family {
        Family::Anthropic => json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": format!("prompt is too long: {prompt} tokens > {pool} maximum"),
            },
        }),
        _ => json!({
            "error": {
                "message": format!(
                    "This model's maximum context length is {pool} tokens. However, your request contains {prompt} prompt tokens. Please reduce the length of the messages."
                ),
                "type": "invalid_request_error",
                "param": Value::Null,
                "code": "context_length_exceeded",
            },
        }),
    }
}

fn retry_body(family: Family, pool: u32, free: u32, need: u32) -> Value {
    let used = pool.saturating_sub(free);
    let message = format!(
        "The server's KV pool is full: {used}/{pool} tokens in use, this request needs {need}. A running request will free space; retry then."
    );
    match family {
        Family::Anthropic => json!({
            "type": "error",
            "error": { "type": "rate_limit_error", "message": message },
        }),
        _ => json!({
            "error": {
                "message": message,
                "type": "tokens",
                "code": "rate_limit_exceeded",
            },
        }),
    }
}

fn unauthorized_body(family: Family) -> Value {
    match family {
        Family::Anthropic => json!({
            "type": "error",
            "error": { "type": "authentication_error", "message": "invalid API key" },
        }),
        _ => json!({
            "error": {
                "message": "Invalid API key",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            },
        }),
    }
}

/// A waiter in the admission queue.
struct Enroll {
    seq: u64,
    prompt: u32,
    reserve: u32,
    family: Family,
    arrived: Instant,
    /// Logged once when the waiter starts waiting.
    holding: bool,
    reply: oneshot::Sender<Decision>,
}

#[derive(Debug)]
enum Decision {
    Admit { rewrite: Option<u32> },
    Overflow { prompt: u32, pool: u32 },
    Retry { pool: u32, free: u32, need: u32 },
    FailOpen,
}

enum Cmd {
    Enroll(Enroll),
    Release(u64),
    /// `GET /admission` asks the loop (which owns the state) for a stats snapshot.
    Stats(oneshot::Sender<AdmissionStats>),
    Shutdown,
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
struct Counters {
    admitted: u64,
    admitted_after_hold: u64,
    clamped: u64,
    retry_429: u64,
    overflow_400: u64,
    fail_open: u64,
}

#[derive(Default)]
struct Admissions {
    /// Arrival order; the head is admitted first (FIFO). A genuinely oversized head is terminated
    /// rather than kept, so it cannot starve the queue.
    queue: Vec<Enroll>,
    /// (seq, need) of admitted requests: stands until `/slots` shows the request's KV, and after
    /// that until its response ends and the retained session is visible in `/slots` again.
    active: Vec<(u64, u32)>,
    slots_failures: u32,
    /// The last successful `/slots` read, for `GET /admission`.
    last_usage: Option<(Instant, SlotUsage)>,
    counters: Counters,
}

/// What `GET /admission` answers (`kachelctl status` shows it): live queue state, the last pool
/// snapshot and the decision counters since the server started.
#[derive(serde::Serialize)]
struct AdmissionStats {
    hold_secs: u64,
    reserve_tokens: u32,
    reserve_cap_tokens: u32,
    retry_after_secs: u64,
    queue: usize,
    active: usize,
    active_tokens: u32,
    /// `None` until the first successful `/slots` read (the queue has never waited);
    /// `snapshot_age_secs` says how old they are.
    pool: Option<u32>,
    used: Option<u32>,
    idle_cache: Option<u32>,
    snapshot_age_secs: Option<u64>,
    slots_failures: u32,
    counters: Counters,
}

fn admission_stats(state: &Admissions, coord: &Coordinator) -> AdmissionStats {
    let (pool, used, idle_cache, snapshot_age_secs) = match &state.last_usage {
        Some((at, usage)) => (
            Some(usage.pool),
            Some(usage.used),
            Some(usage.idle_cache),
            Some(at.elapsed().as_secs()),
        ),
        None => (None, None, None, None),
    };
    AdmissionStats {
        hold_secs: coord.hold.as_secs(),
        reserve_tokens: coord.reserve_tokens,
        reserve_cap_tokens: coord.reserve_cap_tokens,
        retry_after_secs: coord.retry_after.as_secs(),
        queue: state.queue.len(),
        active: state.active.len(),
        active_tokens: state.active.iter().map(|(_, need)| *need).sum(),
        pool,
        used,
        idle_cache,
        snapshot_age_secs,
        slots_failures: state.slots_failures,
        counters: state.counters,
    }
}

/// Response body type: a stream that releases the reservation when it ends or is dropped.
type RespBody = StreamBody<ReleasingStream>;

/// Streams an upstream response (or a fixed body) and sends `Release` when it ends, errors, or is
/// dropped (client gone), so the admission accounting never outlives the request.
struct ReleasingStream {
    inner: Inner,
    release: Option<(mpsc::UnboundedSender<Cmd>, u64)>,
    fired: bool,
}

enum Inner {
    Upstream(Pin<Box<dyn Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Send>>),
    Once(Option<Bytes>),
}

impl ReleasingStream {
    fn upstream(
        stream: impl Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Send + 'static,
        release: Option<(mpsc::UnboundedSender<Cmd>, u64)>,
    ) -> Self {
        Self {
            inner: Inner::Upstream(Box::pin(stream)),
            release,
            fired: false,
        }
    }

    fn once(bytes: Option<Bytes>) -> Self {
        Self {
            inner: Inner::Once(bytes),
            release: None,
            fired: false,
        }
    }

    fn fire(&mut self) {
        if !self.fired {
            self.fired = true;
            if let Some((tx, seq)) = self.release.take() {
                let _ = tx.send(Cmd::Release(seq));
            }
        }
    }
}

impl Stream for ReleasingStream {
    type Item = std::result::Result<Frame<Bytes>, reqwest::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        match &mut this.inner {
            Inner::Upstream(stream) => stream
                .as_mut()
                .poll_next(cx)
                .map(|item| item.map(|result| result.map(Frame::data))),
            Inner::Once(slot) => match slot.take() {
                Some(bytes) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
                None => {
                    this.fire();
                    Poll::Ready(None)
                }
            },
        }
    }
}

impl Drop for ReleasingStream {
    fn drop(&mut self) {
        self.fire();
    }
}

/// Streams a hyper request body for `reqwest::Body::wrap_stream` (non-gated forwarding never
/// buffers; the `TryStream` blanket impl covers `Stream<Item = Result<_, _>>`).
struct IncomingBody {
    inner: Pin<Box<Incoming>>,
}

impl IncomingBody {
    fn new(body: Incoming) -> Self {
        Self {
            inner: Box::pin(body),
        }
    }
}

impl Stream for IncomingBody {
    type Item = std::result::Result<Bytes, hyper::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            return match self.inner.as_mut().poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => match frame.into_data() {
                    Ok(data) => Poll::Ready(Some(Ok(data))),
                    Err(_) => continue, // trailer frame
                },
                Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            };
        }
    }
}

/// The coordinator's shared state: how to reach llama-server and the admission policy.
struct Coordinator {
    internal: String,
    http: reqwest::Client,
    /// API keys of llama-server (empty: none configured). Incoming requests must carry one.
    keys: Vec<String>,
    /// The key used for the coordinator's own internal calls.
    internal_key: Option<String>,
    hold: Duration,
    reserve_tokens: u32,
    reserve_cap_tokens: u32,
    retry_after: Duration,
    seq: AtomicU64,
    cmds: mpsc::UnboundedSender<Cmd>,
}

impl Coordinator {
    /// `GET /slots` -> what the pool looks like right now.
    async fn slots_snapshot(&self) -> Option<SlotUsage> {
        let request = self.internal_request(Method::GET, "/slots", None);
        let response = request.timeout(INTERNAL_TIMEOUT).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        let value: Value = response.json().await.ok()?;
        parse_slots(&value)
    }

    /// The exact prompt-token count of a gated body, through llama-server's own count endpoints.
    async fn count(&self, family: Family, body: &Value) -> Option<u32> {
        let (path, payload) = match family {
            Family::Chat => ("/v1/chat/completions/input_tokens", body.clone()),
            Family::Responses => ("/v1/responses/input_tokens", body.clone()),
            Family::Anthropic => ("/v1/messages/count_tokens", body.clone()),
            Family::Completions => {
                // Raw completions have no chat template; a prompt that is not a string (BPE array,
                // multimodal) cannot be counted exactly: fail open instead of guessing.
                let prompt = body.get("prompt")?.as_str()?;
                ("/tokenize", json!({ "content": prompt, "add_special": false }))
            }
        };
        let request = self
            .internal_request(Method::POST, path, Some(payload))
            .timeout(INTERNAL_TIMEOUT);
        let response = request.send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        let value: Value = response.json().await.ok()?;
        match family {
            Family::Completions => value
                .get("tokens")
                .and_then(Value::as_array)
                .map(|tokens| tokens.len() as u32),
            _ => value
                .get("input_tokens")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok()),
        }
    }

    fn internal_request(
        &self,
        method: Method,
        path: &str,
        payload: Option<Value>,
    ) -> reqwest::RequestBuilder {
        let url = format!("{}{path}", self.internal);
        let mut builder = self.http.request(method, url);
        if let Some(key) = &self.internal_key {
            builder = builder.bearer_auth(key);
        }
        if let Some(payload) = payload {
            builder = builder.json(&payload);
        }
        builder
    }
}

/// Runs the coordinator on `server.port` with llama-server on `server.proxy.internal_port`.
pub async fn spawn(server: &ServerCfg, model: &str) -> Result<Handle> {
    let proxy: &ProxyCfg = &server.proxy;
    let host = server.llama_host();
    let host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let internal = format!("http://{host}:{}", proxy.internal_port);
    let http = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        // llama-server is on this machine: a system proxy must never take it.
        .no_proxy()
        .build()
        .map_err(|source| Error::Http {
            url: internal.clone(),
            source,
        })?;
    let keys = match &server.api_key_file {
        Some(file) => read_keys(file)?,
        None => Vec::new(),
    };
    let (cmds, cmds_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, _) = broadcast::channel::<()>(1);
    // Internal calls authenticate with the first key; `keys` moves into the struct, so read it first.
    let internal_key = keys.first().cloned();
    let coord = Arc::new(Coordinator {
        internal,
        http,
        keys,
        internal_key,
        hold: Duration::from_secs(proxy.hold_secs),
        reserve_tokens: proxy.reserve_tokens,
        reserve_cap_tokens: proxy.reserve_cap_tokens,
        retry_after: Duration::from_secs(proxy.retry_after_secs),
        seq: AtomicU64::new(1),
        cmds,
    });
    let admission = tokio::spawn(admission_loop(coord.clone(), cmds_rx, shutdown_tx.subscribe()));
    let listener = TcpListener::bind((server.host.as_str(), server.port))
        .await
        .map_err(|source| Error::Io {
            context: format!("binding the coordinator on {}:{}", server.host, server.port),
            source,
        })?;
    let accept = tokio::spawn(accept_loop(coord.clone(), listener, shutdown_tx.subscribe()));
    info!(
        "admission coordinator on http://{}:{} (llama-server on internal port {}, model {model}): hold {}s, reserve {} tokens (cap {}), retry-after {}s",
        server.host,
        server.port,
        proxy.internal_port,
        proxy.hold_secs,
        proxy.reserve_tokens,
        proxy.reserve_cap_tokens,
        proxy.retry_after_secs
    );
    Ok(Handle {
        coord,
        shutdown: shutdown_tx,
        admission,
        accept,
    })
}

/// Stops the coordinator: no new connections, the wait queue fails open, tasks end.
pub struct Handle {
    coord: Arc<Coordinator>,
    shutdown: broadcast::Sender<()>,
    admission: tokio::task::JoinHandle<()>,
    accept: tokio::task::JoinHandle<()>,
}

impl Handle {
    pub async fn shutdown(self) {
        let _ = self.shutdown.send(());
        let _ = self.coord.cmds.send(Cmd::Shutdown);
        let _ = tokio::time::timeout(Duration::from_secs(2), self.admission).await;
        let _ = tokio::time::timeout(Duration::from_secs(2), self.accept).await;
        debug!("coordinator: stopped");
    }
}

async fn accept_loop(coord: Arc<Coordinator>, listener: TcpListener, mut shutdown: broadcast::Receiver<()>) {
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let Ok((stream, _peer)) = accepted else {
                    warn!("coordinator: accept failed, stopping");
                    break;
                };
                // Which address the client connected to: the same-origin rewrite needs it.
                let local = LocalLoopback(stream.local_addr().is_ok_and(|a| a.ip().is_loopback()));
                let coord = coord.clone();
                tokio::spawn(async move {
                    // hyper's service machinery wants `Result<Response, E>`; `handle` is
                    // infallible (errors become 5xx responses), so wrap in `Ok`.
                    let service = service_fn(move |mut req: Request<Incoming>| {
                        let coord = coord.clone();
                        req.extensions_mut().insert(local);
                        async move { Ok::<_, Error>(handle(coord, req).await) }
                    });
                    if let Err(e) = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await
                    {
                        debug!("coordinator: connection ended: {e}");
                    }
                });
            }
            _ = shutdown.recv() => break,
        }
    }
    debug!("coordinator: accept loop stopped");
}

async fn admission_loop(
    coord: Arc<Coordinator>,
    mut rx: mpsc::UnboundedReceiver<Cmd>,
    mut shutdown: broadcast::Receiver<()>,
) {
    let mut state = Admissions::default();
    let mut tick = tokio::time::interval(POLL);
    loop {
        tokio::select! {
            cmd = rx.recv() => match cmd {
                Some(Cmd::Enroll(waiter)) => {
                    state.queue.push(waiter);
                    try_pass(&mut state, &coord).await;
                }
                Some(Cmd::Release(seq)) => state.active.retain(|(s, _)| *s != seq),
                Some(Cmd::Stats(reply)) => {
                    let _ = reply.send(admission_stats(&state, &coord));
                }
                Some(Cmd::Shutdown) | None => break,
            },
            // Only while requests wait: an idle queue must not keep llama-server awake
            // (sleep-idle-seconds, docs/agents.md).
            _ = tick.tick(), if !state.queue.is_empty() => try_pass(&mut state, &coord).await,
            _ = shutdown.recv() => break,
        }
    }
    // Everything left fails open: the server is going down anyway.
    while let Ok(cmd) = rx.try_recv() {
        if let Cmd::Enroll(waiter) = cmd {
            let _ = waiter.reply.send(Decision::FailOpen);
            state.counters.fail_open += 1;
        }
    }
    for waiter in state.queue.drain(..) {
        let _ = waiter.reply.send(Decision::FailOpen);
        state.counters.fail_open += 1;
    }
    debug!("coordinator: admission loop stopped");
}

/// One admission pass: read `/slots` once, then walk the queue FIFO.
async fn try_pass(state: &mut Admissions, coord: &Arc<Coordinator>) {
    let Some(usage) = coord.slots_snapshot().await else {
        state.slots_failures += 1;
        if state.slots_failures >= SLOTS_FAIL_OPEN {
            warn!(
                "admission: /slots failed {} times in a row (sleeping or down?): failing open",
                state.slots_failures
            );
            state.slots_failures = 0;
            let queue = std::mem::take(&mut state.queue);
            for waiter in queue {
                let _ = waiter.reply.send(Decision::FailOpen);
                state.counters.fail_open += 1;
            }
        }
        return;
    };
    state.slots_failures = 0;
    state.last_usage = Some((Instant::now(), usage));
    let (pool, used) = (usage.pool, usage.used);
    let i = 0; // FIFO: removed waiters shift down into slot `i`, so it never moves
    while i < state.queue.len() {
        let (seq, prompt, reserve, family, arrived) = {
            let waiter = &state.queue[i];
            (
                waiter.seq,
                waiter.prompt,
                waiter.reserve,
                waiter.family,
                waiter.arrived,
            )
        };
        let slots_free = pool.saturating_sub(used);
        let tracked: u32 = state.active.iter().map(|(_, need)| *need).sum();
        // Never count a just-admitted request twice, but never under-count either: its reservation
        // stands until `/slots` shows it, and its release stands until the response ends.
        let free = slots_free.min(pool.saturating_sub(tracked));
        let held = arrived.elapsed();
        match decide(prompt, reserve, pool, free, held >= coord.hold) {
            Outcome::Wait => {
                if !state.queue[i].holding {
                    state.queue[i].holding = true;
                    debug!(
                        "admission: holding seq {seq} ({family}): prompt {prompt}, reserve {reserve}, free {free}/{pool}"
                    );
                }
                break; // FIFO: the head blocks the queue until it fits or expires
            }
            Outcome::Overflow => {
                let waiter = state.queue.remove(i);
                state.counters.overflow_400 += 1;
                info!(
                    "admission: seq {seq} ({family}) overflow: prompt {} >= pool {pool}",
                    waiter.prompt
                );
                let _ = waiter.reply.send(Decision::Overflow {
                    prompt: waiter.prompt,
                    pool,
                });
            }
            Outcome::Retry { need } => {
                let waiter = state.queue.remove(i);
                state.counters.retry_429 += 1;
                warn!(
                    "admission: seq {seq} ({family}) hold expired after {held:?}: prompt {prompt}, need {need}, free {free}/{pool}"
                );
                let _ = waiter.reply.send(Decision::Retry { pool, free, need });
            }
            Outcome::Admit { need, rewrite } => {
                let waiter = state.queue.remove(i);
                state.active.push((waiter.seq, need));
                state.counters.admitted += 1;
                if rewrite.is_some() {
                    state.counters.clamped += 1;
                }
                if waiter.holding {
                    // The wait ended well: worth an info line (the hold saved the request).
                    state.counters.admitted_after_hold += 1;
                    info!(
                        "admission: seq {seq} ({family}) admitted after {held:?} hold: need {need}, free {free}/{pool}{}",
                        rewrite
                            .map(|value| format!(", max_tokens clamped to {value}"))
                            .unwrap_or_default()
                    );
                } else {
                    debug!(
                        "admission: seq {seq} ({family}) admitted: need {need}, free {free}/{pool}{}",
                        rewrite
                            .map(|value| format!(", max_tokens clamped to {value}"))
                            .unwrap_or_default()
                    );
                }
                let _ = waiter.reply.send(Decision::Admit { rewrite });
            }
        }
    }
}

/// One incoming request: gate the generation endpoints, forward everything else.
async fn handle(coord: Arc<Coordinator>, req: Request<Incoming>) -> Response<RespBody> {
    let path = req.uri().path().to_owned();
    let query = req.uri().query().unwrap_or_default().to_owned();
    let family = gated(req.method(), &path);
    if !authorized(&coord, &req) {
        debug!("coordinator: 401 for {path} (no or wrong API key)");
        let family = family.unwrap_or(Family::Chat);
        return error_response(StatusCode::UNAUTHORIZED, unauthorized_body(family), None);
    }
    // The coordinator's own endpoint, never forwarded (llama-server has no `/admission`):
    // answered from the admission loop's state without touching llama-server, so polling
    // `kachelctl status` cannot wake a sleeping model.
    if *req.method() == Method::GET && path == "/admission" {
        return admission_stats_response(coord).await;
    }
    let Some(family) = family else {
        return forward_untouched(coord, req, path, query).await;
    };
    gated_request(coord, family, req, path, query).await
}

/// `GET /admission`: the admission loop owns the queue and counters and answers via `Cmd::Stats`.
/// If the loop is not running (shutting down), 503 — never forwarded, so no fallback exists.
async fn admission_stats_response(coord: Arc<Coordinator>) -> Response<RespBody> {
    let (tx, rx) = oneshot::channel();
    if coord.cmds.send(Cmd::Stats(tx)).is_err() {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "error": { "message": "the admission loop is not running", "type": "server_error", "code": Value::Null } }),
            None,
        );
    }
    // The loop answers between passes; every await inside a pass is bounded (INTERNAL_TIMEOUT),
    // so this cannot hang longer than one `/slots` read.
    match rx.await.ok().and_then(|stats| serde_json::to_value(stats).ok()) {
        Some(value) => error_response(StatusCode::OK, value, None),
        None => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "error": { "message": "the admission loop stopped answering", "type": "server_error", "code": Value::Null } }),
            None,
        ),
    }
}

fn authorized(coord: &Coordinator, req: &Request<Incoming>) -> bool {
    if coord.keys.is_empty() {
        return true;
    }
    req.headers()
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            let token = value.strip_prefix("Bearer ").unwrap_or(value);
            coord.keys.iter().any(|key| key == token)
        })
}

/// A gated generation request: count exactly, then admit, hold, or signal terminally.
async fn gated_request(
    coord: Arc<Coordinator>,
    family: Family,
    req: Request<Incoming>,
    path: String,
    query: String,
) -> Response<RespBody> {
    let (parts, body) = req.into_parts();
    let limited = Limited::new(body, MAX_BODY);
    let collected = match limited.collect().await {
        Ok(collected) => collected,
        Err(_) => {
            return error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                json!({ "error": { "message": format!("request body exceeds the {MAX_BODY} byte limit"), "type": "invalid_request_error", "code": Value::Null } }),
                None,
            );
        }
    };
    let mut bytes: Bytes = collected.to_bytes();
    let mut body_json: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => return forward_verbatim(&coord, parts, &path, &query, bytes, None).await,
    };
    // Content parts the chat template cannot render become text markers before counting, so
    // the count and the forwarded request see the same body (see sanitize_tool_references).
    if family == Family::Anthropic
        && sanitize_tool_references(&mut body_json)
        && let Ok(sanitized) = serde_json::to_vec(&body_json)
    {
        bytes = Bytes::from(sanitized);
    }
    let Some(prompt) = coord.count(family, &body_json).await else {
        warn!("admission: {family} count failed: failing open");
        return forward_verbatim(&coord, parts, &path, &query, bytes, None).await;
    };
    let reserve = client_max(&body_json, family)
        .unwrap_or(coord.reserve_tokens)
        .min(coord.reserve_cap_tokens);
    let seq = coord.seq.fetch_add(1, Ordering::Relaxed);
    let (reply_tx, reply_rx) = oneshot::channel();
    let enroll = Cmd::Enroll(Enroll {
        seq,
        prompt,
        reserve,
        family,
        arrived: Instant::now(),
        holding: false,
        reply: reply_tx,
    });
    if coord.cmds.send(enroll).is_err() {
        // The admission loop is gone: forward without admission.
        return forward_verbatim(&coord, parts, &path, &query, bytes, None).await;
    }
    // A dropped sender (coordinator stopped mid-hold) means fail open.
    let decision = reply_rx.await.unwrap_or(Decision::FailOpen);
    match decision {
        Decision::Admit { rewrite } => {
            let body = match rewrite {
                Some(value) => {
                    set_max(&mut body_json, family, value);
                    match serde_json::to_vec(&body_json) {
                        Ok(rewritten) => reqwest::Body::from(rewritten),
                        Err(_) => reqwest::Body::from(bytes),
                    }
                }
                None => reqwest::Body::from(bytes),
            };
            forward_upstream(
                &coord,
                parts,
                &path,
                &query,
                body,
                Some((coord.cmds.clone(), seq)),
            )
            .await
        }
        Decision::FailOpen => forward_verbatim(&coord, parts, &path, &query, bytes, None).await,
        Decision::Overflow { prompt, pool } => {
            error_response(StatusCode::BAD_REQUEST, overflow_body(family, prompt, pool), None)
        }
        Decision::Retry { pool, free, need } => {
            let retry_after = (coord.retry_after.as_secs() > 0)
                .then(|| (RETRY_AFTER, coord.retry_after.as_secs().to_string()));
            let mut response = error_response(
                StatusCode::TOO_MANY_REQUESTS,
                retry_body(family, pool, free, need),
                retry_after,
            );
            // opencode reads this header; a big `Retry-After` makes it hang silently (#57049),
            // so the bound stays small and the retry signal explicit.
            response
                .headers_mut()
                .insert("x-should-retry", HeaderValue::from_static("true"));
            response
        }
    }
}

/// Forwards a request whose body is already buffered (gated: counted, possibly rewritten).
async fn forward_verbatim(
    coord: &Arc<Coordinator>,
    parts: Parts,
    path: &str,
    query: &str,
    bytes: Bytes,
    release: Option<(mpsc::UnboundedSender<Cmd>, u64)>,
) -> Response<RespBody> {
    forward_upstream(coord, parts, path, query, reqwest::Body::from(bytes), release).await
}

/// Forwards a non-gated request, streaming its body through (never buffered).
async fn forward_untouched(
    coord: Arc<Coordinator>,
    req: Request<Incoming>,
    path: String,
    query: String,
) -> Response<RespBody> {
    let (parts, body) = req.into_parts();
    let body = reqwest::Body::wrap_stream(IncomingBody::new(body));
    forward_upstream(&coord, parts, &path, &query, body, None).await
}

/// Whether the client's connection reached the coordinator on a loopback address.
#[derive(Debug, Clone, Copy)]
struct LocalLoopback(bool);

/// llama-server's CSRF guard (`--cors-origins localhost`) accepts a browser request only when its
/// `Origin` matches its `Host`. The coordinator rebuilds `Host` as the internal address, so a
/// request that is same-origin for the browser (`Origin` = the `Host` it sent us) gets `Origin`
/// rewritten to the internal address and stays same-origin; any other `Origin` passes unchanged.
/// llama-server's DNS-rebinding guard only sees loopback connections from us, so it is mirrored
/// here: on a loopback connection, `Host` must be `localhost` or an IP address.
fn same_origin_rewrite(headers: &HeaderMap, local_loopback: bool, internal: &str) -> Option<HeaderValue> {
    let origin = headers.get(ORIGIN)?.to_str().ok()?;
    let host = headers.get(HOST)?.to_str().ok()?;
    let (_, authority) = origin.split_once("://")?;
    if host.is_empty() || !authority.eq_ignore_ascii_case(host) {
        return None;
    }
    if local_loopback {
        let name = match host.strip_prefix('[') {
            Some(rest) => rest.split(']').next().unwrap_or(""),
            None => host.split(':').next().unwrap_or(""),
        };
        if !name.eq_ignore_ascii_case("localhost") && name.parse::<std::net::IpAddr>().is_err() {
            return None;
        }
    }
    HeaderValue::from_str(internal).ok()
}

/// Sends one request to llama-server and streams the response back, releasing `seq` when done.
async fn forward_upstream(
    coord: &Arc<Coordinator>,
    parts: Parts,
    path: &str,
    query: &str,
    body: reqwest::Body,
    release: Option<(mpsc::UnboundedSender<Cmd>, u64)>,
) -> Response<RespBody> {
    let mut url = format!("{}{path}", coord.internal);
    if !query.is_empty() {
        url.push('?');
        url.push_str(query);
    }
    let mut builder = coord.http.request(parts.method.clone(), url);
    let loopback = parts.extensions.get::<LocalLoopback>().is_some_and(|l| l.0);
    let origin = same_origin_rewrite(&parts.headers, loopback, &coord.internal);
    for (name, value) in parts.headers.iter() {
        // `Content-Length` describes the *client's* body, which admission may rewrite;
        // reqwest sets the length of the forwarded body itself (chunked for the
        // untouched stream, which servers accept).
        if SKIP_HEADERS.contains(name) || *name == CONTENT_LENGTH {
            continue;
        }
        if *name == ORIGIN
            && let Some(origin) = &origin
        {
            builder = builder.header(ORIGIN, origin.clone());
            continue;
        }
        builder = builder.header(name.clone(), value.clone());
    }
    builder = builder.body(body);
    match builder.send().await {
        Ok(upstream) => {
            let status = upstream.status();
            // Clone before `bytes_stream()` consumes the response.
            let headers = upstream.headers().clone();
            let mut response = Response::new(StreamBody::new(ReleasingStream::upstream(
                upstream.bytes_stream(),
                release,
            )));
            *response.status_mut() = status;
            for (name, value) in headers.iter() {
                if SKIP_HEADERS.contains(name) {
                    continue;
                }
                response.headers_mut().insert(name.clone(), value.clone());
            }
            response
        }
        Err(e) => {
            error!("coordinator: {path} to llama-server failed: {e}");
            error_response(
                StatusCode::BAD_GATEWAY,
                json!({ "error": { "message": format!("llama-server did not answer: {e}"), "type": "server_error", "code": Value::Null } }),
                None,
            )
        }
    }
}

/// A fixed response (errors, 401s): one chunk, correct `Content-Length`.
fn error_response(
    status: StatusCode,
    body: Value,
    retry_after: Option<(hyper::header::HeaderName, String)>,
) -> Response<RespBody> {
    let bytes = Bytes::from(serde_json::to_vec(&body).unwrap_or_else(|_| br#"{"error":{}}"#.to_vec()));
    // The length is always ASCII digits; a value hyper would reject simply omits the header
    // (chunked encoding), which never happens in practice.
    let length = HeaderValue::try_from(bytes.len().to_string()).ok();
    let mut response = Response::new(StreamBody::new(ReleasingStream::once(Some(bytes))));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Some(length) = length {
        headers.insert(CONTENT_LENGTH, length);
    }
    if let Some((name, value)) = retry_after
        && let Ok(value) = HeaderValue::try_from(value)
    {
        headers.insert(name, value);
    }
    response
}

/// llama-server's key file: one key per line, `#` comments.
fn read_keys(file: &std::path::Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(file).map_err(|source| Error::Io {
        context: format!("reading {}", file.display()),
        source,
    })?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::to_owned)
        .collect())
}

#[cfg(test)]
mod tests;
