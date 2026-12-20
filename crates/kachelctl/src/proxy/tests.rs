//! Tests for the admission coordinator: the pure decision logic, and the whole proxy end to end
//! against a mock llama-server (mock: `/slots`, the count endpoints, the generation endpoints).

use super::*;

// ---------------------------------------------------------------- pure logic

#[test]
fn same_origin_requests_stay_same_origin_behind_the_coordinator() {
    let headers = |origin: &'static str, host: &'static str| {
        let mut h = HeaderMap::new();
        h.insert(ORIGIN, HeaderValue::from_static(origin));
        h.insert(HOST, HeaderValue::from_static(host));
        h
    };
    let rewritten = |o, h, lo| same_origin_rewrite(&headers(o, h), lo, "http://127.0.0.1:8643");
    let expect = Some(HeaderValue::from_static("http://127.0.0.1:8643"));
    // the UI opened locally and from the LAN
    assert_eq!(rewritten("http://127.0.0.1:8642", "127.0.0.1:8642", true), expect);
    assert_eq!(rewritten("http://localhost:8642", "localhost:8642", true), expect);
    assert_eq!(rewritten("http://[::1]:8642", "[::1]:8642", true), expect);
    assert_eq!(
        rewritten("http://192.168.0.10:8642", "192.168.0.10:8642", false),
        expect
    );
    assert_eq!(rewritten("http://mypc.lan:8642", "mypc.lan:8642", false), expect);
    // cross-origin stays untouched (llama-server rejects it)
    assert_eq!(rewritten("http://127.0.0.1:8645", "127.0.0.1:8642", true), None);
    assert_eq!(rewritten("http://evil.example", "192.168.0.10:8642", false), None);
    // DNS rebinding: a foreign name pointing at 127.0.0.1
    assert_eq!(
        rewritten("http://evil.example:8642", "evil.example:8642", true),
        None
    );
}

#[test]
fn decide_admits_when_room() {
    assert_eq!(
        decide(100, 50, 1000, 200, false),
        Outcome::Admit {
            need: 150,
            rewrite: None
        }
    );
}

#[test]
fn decide_waits_when_pool_busy() {
    // Fits an empty pool (150 <= 1000) but not the busy one (free 100).
    assert_eq!(decide(100, 50, 1000, 100, false), Outcome::Wait);
}

#[test]
fn decide_retries_when_hold_expired() {
    assert_eq!(decide(100, 50, 1000, 100, true), Outcome::Retry { need: 150 });
}

#[test]
fn decide_overflow_is_terminal_before_hold() {
    // The prompt alone exceeds the pool: waiting cannot help, even past the hold bound.
    assert_eq!(decide(1000, 50, 1000, 500, true), Outcome::Overflow);
    assert_eq!(decide(1001, 50, 1000, 1000, false), Outcome::Overflow);
}

#[test]
fn decide_clamps_generation_to_the_pool() {
    // prompt 9000 + client 5000 > pool 10000: clamp to 10000 - 9000 - SLACK = 936.
    assert_eq!(
        decide(9000, 5000, 10000, 10000, false),
        Outcome::Admit {
            need: 9936,
            rewrite: Some(936)
        }
    );
    // A prompt within SLACK + MIN_RESERVE of the pool leaves no room to generate: overflow.
    assert_eq!(decide(999, 50, 1000, 500, false), Outcome::Overflow);
}

#[test]
fn decide_clamped_request_still_waits_for_room() {
    assert_eq!(decide(9000, 5000, 10000, 500, false), Outcome::Wait);
    assert_eq!(
        decide(9000, 5000, 10000, 9936, true),
        Outcome::Retry { need: 9936 }
    );
}

#[test]
fn parse_slots_sums_prompt_and_generated() {
    let value = json!([
        { "n_ctx": 262144, "n_prompt_tokens": 100, "next_token": [{ "n_decoded": 5 }] },
        { "n_ctx": 262144 },
    ]);
    assert_eq!(
        parse_slots(&value),
        Some(SlotUsage {
            pool: 262144,
            used: 105,
            idle_cache: 0
        })
    );
}

#[test]
fn parse_slots_rejects_shapeless_answers() {
    assert_eq!(parse_slots(&json!([])), None);
    assert_eq!(parse_slots(&json!({})), None);
    // A slot without a task reports neither field: it counts as 0, but the pool is known.
    assert_eq!(
        parse_slots(&json!([{ "n_ctx": 4096, "is_processing": false }])),
        Some(SlotUsage {
            pool: 4096,
            used: 0,
            idle_cache: 0
        })
    );
}

#[test]
fn tool_reference_parts_become_text_markers() {
    // The 2026-12-17 claude-code incident: a `tool_reference` in a tool_result's content
    // made the chat template raise, so count and completion both 500'd.
    let mut body = json!({
        "messages": [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    { "type": "tool_reference", "tool_name": "WebSearch" },
                    { "type": "text", "text": "keep me" },
                ],
            }],
        }],
    });
    assert!(sanitize_tool_references(&mut body));
    assert_eq!(
        body["messages"][0]["content"][0]["content"][0],
        json!({ "type": "text", "text": "[tool reference: WebSearch]" })
    );
    assert_eq!(
        body["messages"][0]["content"][0]["content"][1],
        json!({ "type": "text", "text": "keep me" })
    );
    // A second pass finds nothing to change; a body without references is left alone.
    assert!(!sanitize_tool_references(&mut body));
    let mut plain = json!({ "messages": [{ "role": "user", "content": "hello" }] });
    assert!(!sanitize_tool_references(&mut plain));
    // A reference without a name still renders as a marker.
    let mut nameless = json!({ "content": [{ "type": "tool_reference" }] });
    assert!(sanitize_tool_references(&mut nameless));
    assert_eq!(
        nameless["content"][0],
        json!({ "type": "text", "text": "[tool reference]" })
    );
}

#[test]
fn idle_slots_keep_their_cache_but_do_not_count_as_usage() {
    // 2026-12-17 incident (first live run): an idle slot keeps its last task's tokens for
    // cache hits; counting that evictable state meant a held request 429'd forever after
    // the request it waited for had finished.
    assert_eq!(
        parse_slots(&json!([{
            "n_ctx": 262_144,
            "is_processing": false,
            "n_prompt_tokens": 200_000,
            "next_token": [{ "n_decoded": 50_000 }],
        }])),
        Some(SlotUsage {
            pool: 262144,
            used: 0,
            idle_cache: 250_000
        })
    );
    // A slot without the flag counts (conservative default; the real server always sends it).
    assert_eq!(
        parse_slots(&json!([{ "n_ctx": 4096, "n_prompt_tokens": 10 }])),
        Some(SlotUsage {
            pool: 4096,
            used: 10,
            idle_cache: 0
        })
    );
}

#[test]
fn client_and_forwarded_max_tokens_keys() {
    let chat = json!({ "max_completion_tokens": 10 });
    assert_eq!(client_max(&chat, Family::Chat), Some(10));
    let mut chat = chat;
    set_max(&mut chat, Family::Chat, 20);
    assert_eq!(chat["max_completion_tokens"], json!(20));

    let responses = json!({ "max_output_tokens": 10, "max_tokens": 99 });
    assert_eq!(client_max(&responses, Family::Responses), Some(10));
    let mut responses = responses;
    set_max(&mut responses, Family::Responses, 20);
    assert_eq!(responses["max_output_tokens"], json!(20));

    let anthropic = json!({ "max_tokens": 10 });
    assert_eq!(client_max(&anthropic, Family::Anthropic), Some(10));
    let mut anthropic = anthropic;
    set_max(&mut anthropic, Family::Anthropic, 20);
    assert_eq!(anthropic["max_tokens"], json!(20));

    // A chat body without either key gets the canonical one on clamp.
    let mut plain = json!({ "messages": [] });
    set_max(&mut plain, Family::Chat, 30);
    assert_eq!(plain["max_tokens"], json!(30));
}

#[test]
fn terminal_bodies_mirror_the_apis() {
    let openai = overflow_body(Family::Chat, 300, 256);
    assert_eq!(openai["error"]["code"], json!("context_length_exceeded"));
    assert_eq!(openai["error"]["type"], json!("invalid_request_error"));
    assert!(
        openai["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("300") && m.contains("256"))
    );

    let anthropic = overflow_body(Family::Anthropic, 300, 256);
    assert_eq!(
        anthropic["error"]["message"],
        json!("prompt is too long: 300 tokens > 256 maximum")
    );
    assert_eq!(anthropic["error"]["type"], json!("invalid_request_error"));

    let openai_429 = retry_body(Family::Chat, 1000, 10, 900);
    assert_eq!(openai_429["error"]["code"], json!("rate_limit_exceeded"));
    let anthropic_429 = retry_body(Family::Anthropic, 1000, 10, 900);
    assert_eq!(anthropic_429["error"]["type"], json!("rate_limit_error"));
}

#[test]
fn gated_matches_only_the_generation_endpoints() {
    assert_eq!(gated(&Method::POST, "/v1/chat/completions"), Some(Family::Chat));
    assert_eq!(gated(&Method::POST, "/v1/messages"), Some(Family::Anthropic));
    assert_eq!(gated(&Method::GET, "/v1/chat/completions"), None);
    assert_eq!(gated(&Method::POST, "/v1/embeddings"), None);
    assert_eq!(gated(&Method::POST, "/chat/completions"), None); // legacy: not gated (v1)
}

// ---------------------------------------------------------------- mock llama-server

#[derive(Default)]
struct Mock {
    pool: u32,
    used: u32,
    /// What the count endpoints report for any gated body.
    count: u32,
    /// `/slots` answers 500 instead of the state (sleeping / dead server).
    slots_down: bool,
    /// Tokens an idle slot keeps from its last task (evictable cache, real llama-server
    /// behaviour: `is_processing: false` with `n_prompt_tokens` still set).
    idle_held: u32,
    /// Bodies the generation endpoints received (to check clamping).
    bodies: Vec<Value>,
}

type MockState = Arc<tokio::sync::Mutex<Mock>>;

async fn mock_route(state: MockState, req: Request<Incoming>) -> Response<RespBody> {
    let path = req.uri().path().to_owned();
    let method = req.method().clone();
    let mut mock = state.lock().await;
    let reply = |value: Value| error_response(StatusCode::OK, value, None);
    if method == Method::GET && path == "/slots" {
        if mock.slots_down {
            return error_response(StatusCode::INTERNAL_SERVER_ERROR, json!({}), None);
        }
        return reply(json!([{
            "id": 0,
            "n_ctx": mock.pool,
            "is_processing": mock.used > 0,
            // Idle slots keep their last task's tokens (evictable cache); that is what
            // `idle_held` models.
            "n_prompt_tokens": if mock.used > 0 { mock.used } else { mock.idle_held },
            "next_token": [{ "n_decoded": 0 }],
        }]));
    }
    if method == Method::GET && path == "/props" {
        return reply(json!({ "ok": true }));
    }
    if method != Method::POST {
        return error_response(StatusCode::NOT_FOUND, json!({}), None);
    }
    match path.as_str() {
        "/v1/chat/completions/input_tokens" | "/v1/responses/input_tokens" | "/v1/messages/count_tokens" => {
            reply(json!({ "input_tokens": mock.count }))
        }
        "/tokenize" => {
            let body: Value = match collect_body(req).await {
                Some(body) => body,
                None => return error_response(StatusCode::BAD_REQUEST, json!({}), None),
            };
            let _ = body;
            reply(json!({ "tokens": vec![0u32; mock.count as usize] }))
        }
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages" => {
            if let Some(body) = collect_body(req).await {
                mock.bodies.push(body);
            }
            reply(json!({ "ok": true }))
        }
        _ => error_response(StatusCode::NOT_FOUND, json!({}), None),
    }
}

async fn collect_body(req: Request<Incoming>) -> Option<Value> {
    let collected = req.into_body().collect().await.ok()?;
    serde_json::from_slice(&collected.to_bytes()).ok()
}

/// A mock llama-server on an ephemeral port; the test drives it through `state`.
async fn spawn_mock(state: MockState) -> std::result::Result<String, Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let state = state.clone();
            tokio::spawn(async move {
                let service = service_fn(move |req: Request<Incoming>| {
                    let state = state.clone();
                    // hyper wants `Result<Response, E>`; the mock is infallible.
                    async move { Ok::<_, Error>(mock_route(state, req).await) }
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    Ok(format!("http://127.0.0.1:{port}"))
}

/// The coordinator (admission + accept loops) against `internal`, on an ephemeral port.
/// Returns the shutdown sender too: the tests must keep it alive, or the loops see
/// `Closed` and stop before the first request (production keeps it in the `Handle`).
async fn spawn_proxy(
    coord: Arc<Coordinator>,
) -> std::result::Result<(String, broadcast::Sender<()>), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let (shutdown_tx, _) = broadcast::channel::<()>(1);
    tokio::spawn(accept_loop(coord, listener, shutdown_tx.subscribe()));
    Ok((format!("http://127.0.0.1:{port}"), shutdown_tx))
}

fn test_coord(internal: &str, hold_secs: u64) -> (Arc<Coordinator>, broadcast::Sender<()>) {
    let (cmds, cmds_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, _) = broadcast::channel::<()>(1);
    let coord = Arc::new(Coordinator {
        internal: internal.to_owned(),
        http: reqwest::Client::new(),
        keys: Vec::new(),
        internal_key: None,
        hold: Duration::from_secs(hold_secs),
        reserve_tokens: 4096,
        reserve_cap_tokens: 65536,
        retry_after: Duration::from_secs(10),
        seq: AtomicU64::new(1),
        cmds,
    });
    tokio::spawn(admission_loop(coord.clone(), cmds_rx, shutdown_tx.subscribe()));
    (coord, shutdown_tx)
}

fn chat_body(max_tokens: u32) -> Value {
    json!({
        "model": "test",
        "messages": [{ "role": "user", "content": "hello" }],
        "max_tokens": max_tokens,
        "stream": false,
    })
}

// ---------------------------------------------------------------- end to end

#[tokio::test]
async fn forwards_non_gated_endpoints() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock::default()));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::get(format!("{base}/props")).await?;
    assert_eq!(response.status(), 200);
    let value: Value = response.json().await?;
    assert_eq!(value, json!({ "ok": true }));
    Ok(())
}

#[tokio::test]
async fn admits_and_forwards_the_body_unchanged() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 100_000,
        count: 100,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(500))
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    let value: Value = response.json().await?;
    assert_eq!(value, json!({ "ok": true }));
    let mock = state.lock().await;
    assert_eq!(mock.bodies.len(), 1);
    assert_eq!(mock.bodies[0]["max_tokens"], json!(500)); // no clamp: 100 + 500 fits
    Ok(())
}

#[tokio::test]
async fn genuine_overflow_gets_the_openai_error() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 100_000,
        count: 200_000, // prompt alone exceeds the pool
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(500))
        .send()
        .await?;
    assert_eq!(response.status(), 400);
    let value: Value = response.json().await?;
    assert_eq!(value["error"]["code"], json!("context_length_exceeded"));
    Ok(())
}

#[tokio::test]
async fn genuine_overflow_gets_the_anthropic_error() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 100_000,
        count: 200_000,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "test",
            "max_tokens": 500,
            "messages": [{ "role": "user", "content": "hello" }],
        }))
        .send()
        .await?;
    assert_eq!(response.status(), 400);
    let value: Value = response.json().await?;
    assert_eq!(value["error"]["type"], json!("invalid_request_error"));
    assert!(
        value["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("prompt is too long"))
    );
    Ok(())
}

#[tokio::test]
async fn an_anthropic_request_with_tool_reference_is_sanitized()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 100_000,
        count: 100,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "test",
            "max_tokens": 500,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{ "type": "tool_reference", "tool_name": "WebSearch" }],
                }],
            }],
        }))
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    // The generation endpoint must see the sanitized body (what the template can render).
    let mock = state.lock().await;
    let body = mock.bodies.last().ok_or("the generation endpoint saw no body")?;
    let text = body.to_string();
    if !text.contains("[tool reference: WebSearch]") || text.contains("tool_reference") {
        return Err(format!("body not sanitized: {text}").into());
    }
    Ok(())
}

#[tokio::test]
async fn clamps_max_tokens_so_generation_cannot_overflow()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 10_000,
        count: 9_000,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    // 9000 + 5000 > 10000: the forwarded max_tokens must be clamped to 10000 - 9000 - 64 = 936.
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(5_000))
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    let mock = state.lock().await;
    assert_eq!(mock.bodies.len(), 1);
    assert_eq!(mock.bodies[0]["max_tokens"], json!(936));
    Ok(())
}

#[tokio::test]
async fn the_admission_endpoint_reports_stats() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 100_000,
        count: 100,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    // One gated request: admitted (the pool is empty) and served.
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(500))
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    let value: Value = response.json().await?;
    assert_eq!(value, json!({ "ok": true }));

    // The coordinator answers `/admission` itself (never forwarded): live counters and the
    // pool snapshot from the admission pass.
    let response = reqwest::get(format!("{base}/admission")).await?;
    assert_eq!(response.status(), 200);
    let stats: Value = response.json().await?;
    assert_eq!(stats["counters"]["admitted"], json!(1));
    assert_eq!(stats["queue"], json!(0));
    assert_eq!(stats["pool"], json!(100_000));
    assert_eq!(stats["hold_secs"], json!(120));
    Ok(())
}

#[tokio::test]
async fn holds_a_request_until_the_pool_frees() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 10_000,
        used: 9_990, // free 10 < the 90 the request needs
        count: 50,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let client = reqwest::Client::new();
    let url = format!("{base}/v1/chat/completions");
    let body = chat_body(40);
    let started = Instant::now();
    let pending = {
        let (client, url, body) = (client.clone(), url, body);
        tokio::spawn(async move { client.post(url).json(&body).send().await })
    };
    // Let it be held, then free the pool: the next admission pass must forward it.
    tokio::time::sleep(Duration::from_millis(700)).await;
    state.lock().await.used = 0;
    // Both errors convert into the test's Box<dyn Error> via `?`.
    let response = pending.await??;
    assert_eq!(response.status(), 200);
    assert!(
        started.elapsed() >= Duration::from_millis(500),
        "the request should have been held, not forwarded immediately"
    );
    Ok(())
}

#[tokio::test]
async fn an_idle_slots_cached_state_does_not_block_admission()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    // 2026-12-17 incident: after the request a held one waited for finished, its slot kept
    // reporting the tokens (is_processing: false, n_prompt_tokens: 138k) and the pool never
    // looked free again — the held request 429'd and only a server restart helped. The idle
    // state is evictable cache and must not count as usage.
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 262_144,
        idle_held: 262_000, // nearly full, but idle: free would be 144 if it counted
        count: 100,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 1); // hold bound: 1 s
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let started = Instant::now();
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(500)) // needs 600 > the 144 a counted idle state would leave
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    assert!(
        started.elapsed() < Duration::from_millis(900),
        "must be admitted at once, not held until the 1 s bound"
    );
    let mock = state.lock().await;
    assert_eq!(mock.bodies.len(), 1);
    Ok(())
}

#[tokio::test]
async fn hold_expiry_is_a_terminal_429() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 10_000,
        used: 10_000, // full and never freed
        count: 50,
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 1); // hold bound: 1 s
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let started = Instant::now();
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(40))
        .send()
        .await?;
    assert_eq!(response.status(), 429);
    assert!(started.elapsed() >= Duration::from_millis(900));
    assert!(response.headers().contains_key(RETRY_AFTER));
    assert_eq!(
        response
            .headers()
            .get("x-should-retry")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let value: Value = response.json().await?;
    assert_eq!(value["error"]["code"], json!("rate_limit_exceeded"));
    Ok(())
}

#[tokio::test]
async fn fails_open_when_slots_is_unreachable() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 10_000,
        count: 100,
        slots_down: true, // sleeping or dead: /slots answers 500 forever
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body(500))
        .send()
        .await?;
    // After SLOTS_FAIL_OPEN consecutive failures the request is forwarded uncounted.
    assert_eq!(response.status(), 200);
    Ok(())
}

#[tokio::test]
async fn raw_completions_are_counted_via_tokenize() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state: MockState = Arc::new(tokio::sync::Mutex::new(Mock {
        pool: 10_000,
        count: 4, // /tokenize answers 4 tokens
        ..Default::default()
    }));
    let internal = spawn_mock(state.clone()).await?;
    let (coord, _keepalive) = test_coord(&internal, 120);
    let (base, _keepalive) = spawn_proxy(coord).await?;

    let response = reqwest::Client::new()
        .post(format!("{base}/v1/completions"))
        .json(&json!({ "model": "test", "prompt": "hello", "max_tokens": 10 }))
        .send()
        .await?;
    assert_eq!(response.status(), 200);
    let mock = state.lock().await;
    assert_eq!(mock.bodies.len(), 1);
    assert_eq!(mock.bodies[0]["prompt"], json!("hello"));
    Ok(())
}
