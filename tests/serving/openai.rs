#![deny(warnings)]
use axum::{
    Router,
    body::{Body, to_bytes},
    http::Request,
    response::Response,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use hdlab_serve::{
    Gateway, MOCK_MODEL,
    vision::{Bounds, preprocess},
};
use serde_json::{Value, json};
use std::{io::Cursor, path::Path};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const TEXT: &str = "/v1/completions";
const STATS: &str = "/v1/admin/kv/stats";
const PIN: &str = "/v1/admin/kv/pin";
const DROP: &str = "/v1/admin/kv/drop";
const RESET: &str = "/v1/admin/kv/reset";
fn router() -> Router {
    Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first", "second"],
        1,
        1,
        Bounds::default(),
    )
    .unwrap()
    .router()
}
fn ram_router() -> Router {
    Gateway::mock_with_mode(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first", "second"],
        1,
        1,
        Bounds::default(),
        hdlab_core::planner::PrefixCacheMode::Ram,
    )
    .unwrap()
    .router()
}
async fn send(app: &Router, path: &str, key: &str, data: Value) -> Response {
    let method = if data.is_null() { "GET" } else { "POST" };
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {key}"))
        .body(Body::from(data.to_string()))
        .unwrap();
    app.clone().oneshot(req).await.unwrap()
}
async fn raw(resp: Response, status: u16) -> String {
    let code = resp.status().as_u16();
    let text =
        String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
    assert_eq!(code, status, "{text}");
    text
}
async fn api(app: &Router, path: &str, key: &str, data: Value, status: u16) -> Value {
    let text = raw(send(app, path, key, data).await, status).await;
    serde_json::from_str(&text).unwrap()
}
async fn sse(app: &Router, path: &str, r: Value) -> Vec<Value> {
    let resp = send(app, path, "first", r).await;
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    let text = raw(resp, 200).await;
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    assert_eq!(text.matches("[DONE]").count(), 1);
    let events: Vec<Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|s| *s != "[DONE]")
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(
        events
            .iter()
            .filter(|e| e["choices"][0]["finish_reason"].is_string())
            .count(),
        1
    );
    assert!(events.iter().all(|e| e["id"] == events[0]["id"]));
    events
}
#[tokio::test]
async fn base_model_lists_no_loras_and_rejects_invalid_selections() {
    let app = router();
    let models = api(&app, "/v1/models", "first", Value::Null, 200).await;
    let adapters = api(&app, "/v1/loras", "first", Value::Null, 200).await;
    assert_eq!(adapters, json!([]));
    assert_eq!(models["data"][0]["capabilities"]["loras"], adapters);
    for mut body in [
        json!({"lora":"missing"}),
        json!({"lora_scale":2.1}),
        json!({"lora_scale":-0.1}),
    ] {
        body["model"] = json!(MOCK_MODEL);
        body["prompt"] = json!("hello");
        api(&app, "/v1/completions", "first", body, 400).await;
    }
}
#[tokio::test]
async fn allowlist_and_namespace() {
    let app = router();
    let v = api(&app, "/v1/models", "first", Value::Null, 200).await;
    assert_eq!(v["data"][0]["id"], MOCK_MODEL);
    assert_eq!(
        api(&app, "/health", "", Value::Null, 200).await["ready"],
        true
    );
    for endpoint in [
        "/v1/messages",
        "/messages",
        "/v1/embeddings",
        "/v1/responses",
        "/v1/admin/other",
    ] {
        for body in [Value::Null, json!({})] {
            raw(send(&app, endpoint, "first", body).await, 404).await;
        }
    }
    for path in [STATS, PIN, DROP, RESET] {
        let body = if path == STATS {
            Value::Null
        } else {
            json!({})
        };
        api(&app, path, "wrong", body, 401).await;
    }
    let result = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":"secret","logprobs":3}),
        200,
    )
    .await;
    assert_eq!(result["choices"][0]["text"], "secret");
    assert_eq!(
        result["choices"][0]["logprobs"]["tokens"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    let id = result["id"].clone();
    api(&app, PIN, "second", json!({"id":id}), 404).await;
    api(&app, PIN, "first", json!({"id":id,"ttl_seconds":5}), 200).await;
    assert_eq!(
        api(&app, STATS, "first", Value::Null, 200).await["pinned"],
        1
    );
    assert_eq!(
        api(&app, STATS, "second", Value::Null, 200).await["entries"],
        0
    );
    api(&app, DROP, "first", json!({"id":id}), 200).await;
    api(&app, RESET, "first", json!({}), 200).await;
    assert_eq!(
        api(&app, STATS, "first", Value::Null, 200).await["namespace_epoch"],
        3
    );
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(!metrics.contains("secret") && metrics.contains("hdlab_tokens_total 6"));
    let hbm: u64 = metrics
        .lines()
        .find_map(|line| line.strip_prefix("hdlab_hbm_bytes_total "))
        .unwrap()
        .parse()
        .unwrap();
    assert!(hbm > 0, "{metrics}");
}
#[tokio::test]
async fn accepts_proxy_and_chat_template_options() {
    let request = json!({
        "model": MOCK_MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "kv_transfer_params": {"policy": "ephemeral"},
        "chat_template_kwargs": {"enable_thinking": false}
    });
    api(&router(), CHAT, "first", request, 200).await;
}
#[tokio::test]
async fn validation_and_sampling() {
    let app = router();
    for r in [
        json!({"temperature":-1}),
        json!({"top_p":0}),
        json!({"max_tokens":70000}),
        json!({"stop":""}),
        json!({"logprobs":21}),
    ] {
        let mut invalid = r;
        invalid["model"] = json!(MOCK_MODEL);
        invalid["prompt"] = json!("hi");
        assert!(api(&app, TEXT, "first", invalid, 400).await["error"].is_object());
    }
    api(
        &app,
        TEXT,
        "first",
        json!({"model":"missing","prompt":"a"}),
        404,
    )
    .await;
    api(&app,CHAT,"first",json!({"model":MOCK_MODEL,"messages":[{"role":"user","content":"x"}],"tools":[{"type":"bad"}]}),400).await;
    for (options, expected, why) in [
        (json!({"max_tokens":2}), "ab", "length"),
        (json!({"ignore_eos":true,"max_tokens":5}), "abcab", "length"),
        (json!({"stop_token_ids":[98]}), "a", "stop"),
        (
            json!({"temperature":0.1,"seed":42,"top_k":1,"top_p":0.8,"min_p":0.5}),
            "abc",
            "stop",
        ),
    ] {
        let mut r = options;
        r["model"] = json!(MOCK_MODEL);
        r["prompt"] = json!("abc");
        let result = api(&app, TEXT, "first", r, 200).await;
        assert_eq!(result["choices"][0]["text"], expected);
        assert_eq!(result["choices"][0]["finish_reason"], why);
    }
}
#[tokio::test]
async fn streaming_stops_issue_exactly_the_required_worker_commands() {
    for (mut request, expected, draws) in [
        (json!({"stop":"bc"}), "a", 3),
        (json!({"stop_token_ids":[98]}), "a", 2),
        (json!({"max_tokens":2}), "ab", 2),
        (json!({}), "abcd", 4),
    ] {
        let app = router();
        request["model"] = json!(MOCK_MODEL);
        request["prompt"] = json!("abcd");
        request["stream"] = json!(true);
        request["stream_options"] = json!({"include_usage":true});
        let events = sse(&app, TEXT, request).await;
        let text: String = events
            .iter()
            .filter_map(|e| e["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, expected);
        assert_eq!(events.last().unwrap()["usage"]["completion_tokens"], draws);
        // A single lease makes the worker pass count independent of the
        // gateway's usage accounting. A discarded extra draw would fail here.
        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        assert!(
            metrics.contains(&format!(
                "hdlab_decode_steps_total{{replica=\"0\"}} {draws}\n"
            )),
            "{metrics}"
        );
        assert!(metrics.contains("hdlab_decode_collect_timeouts_total{replica=\"0\"} 0\n"));
    }
}

#[tokio::test]
async fn token_stop_after_deferred_utf8_keeps_logprob_offsets() {
    let app = router();
    let events = sse(
        &app,
        TEXT,
        json!({"model":MOCK_MODEL,"prompt":"가b!hidden","stream":true,
            "stop_token_ids":[33],"logprobs":2,"stream_options":{"include_usage":true}}),
    )
    .await;
    let text: Vec<_> = events
        .iter()
        .filter_map(|e| e["choices"][0]["text"].as_str())
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(text, ["가", "b"]);
    assert_eq!(
        events[0]["choices"][0]["logprobs"]["text_offset"],
        json!([0, 1, 2])
    );
    assert_eq!(
        events[1]["choices"][0]["logprobs"]["text_offset"],
        json!([3])
    );
    assert_eq!(events.last().unwrap()["usage"]["completion_tokens"], 5);
}

#[tokio::test]
async fn ordered_stops_and_usage() {
    let app = router();
    let events=sse(&app,CHAT,json!({"model":MOCK_MODEL,"messages":[{"role":"user","content":"가나다終!hidden"}],"stop":["終!"],"stream":true,"stream_options":{"include_usage":true},"logprobs":true,"top_logprobs":2})).await;
    assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "가나다");
    assert!(events.last().unwrap()["usage"].is_object());
    let events = sse(
        &app,
        TEXT,
        json!({"model":MOCK_MODEL,"prompt":"aSTOPb","stream":true,"stop":"STOP"}),
    )
    .await;
    assert_eq!(events.len(), 2);
    assert_eq!(events[1]["choices"][0]["finish_reason"], "stop");
    for field in [
        "ttft_ms",
        "decode_tok_per_s",
        "draft_accepted_tokens",
        "draft_proposed_tokens",
    ] {
        assert!(events[1]["timings"][field].is_number());
    }
    assert_eq!(events[0]["choices"][0]["text"], "a");
}
#[tokio::test]
async fn tools_and_schema() {
    let app = router();
    let schema = json!({"type":"object","properties":{"location":{"const":"서울"}},"required":["location"],"additionalProperties":false});
    let mut req = json!({"model":MOCK_MODEL,"messages":[{"role":"user","content":"weather"}],
        "tools":[{"type":"function","function":{"name":"weather","parameters":schema}}],"tool_choice":"required"});
    let v = api(&app, CHAT, "first", req.clone(), 200).await;
    let msg = &v["choices"][0]["message"];
    let call = &msg["tool_calls"][0];
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(call["function"]["name"], "weather");
    let follow = json!({"model":MOCK_MODEL,"messages":[msg,{"role":"tool","tool_call_id":call["id"],"content":"Sunny"}]});
    assert_eq!(
        api(&app, CHAT, "first", follow, 200).await["choices"][0]["message"]["content"],
        "Sunny"
    );
    req["stream"] = json!(true);
    let events = sse(&app, CHAT, req).await;
    assert!(events[1]["choices"][0]["delta"]["tool_calls"][0]["id"].is_string());
    let args: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        json!({"location":"서울"})
    );
    let json_req = json!({"model":MOCK_MODEL,"messages":[{"role":"user","content":"where"}],"response_format":{"type":"json_schema","json_schema":{"name":"result","schema":schema}}});
    assert_eq!(
        api(&app, CHAT, "first", json_req, 200).await["choices"][0]["message"]["content"],
        args
    );
}
#[tokio::test]
async fn pressure_disconnect_and_tombstone() {
    let app = router();
    let req = json!({"model":MOCK_MODEL,"stream":true,"prompt":"never replay"});
    let held = send(&app, TEXT, "first", req.clone()).await;
    api(&app, TEXT, "first", req.clone(), 429).await;
    drop(held);
    let live = send(&app, TEXT, "first", req.clone()).await;
    api(&app, RESET, "first", json!({}), 200).await;
    let text = raw(live, 200).await;
    assert!(text.contains("error") && !text.contains("[DONE]") && !text.contains("never replay"));
    sse(&app, TEXT, req).await;
}
#[tokio::test]
async fn bounded_images() {
    let app = router();
    let encode = |mime: &str, format| {
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(33, 2)
            .write_to(&mut buf, format)
            .unwrap();
        format!(
            "data:image/{mime};base64,{}",
            STANDARD.encode(buf.into_inner())
        )
    };
    let url = encode("png", image::ImageFormat::Png);
    let mut animated = Vec::new();
    image::codecs::gif::GifEncoder::new(&mut animated)
        .encode_frames([0, 255].map(|v| {
            image::Frame::new(image::RgbaImage::from_pixel(
                2,
                2,
                image::Rgba([v, 0, 0, 255]),
            ))
        }))
        .unwrap();
    let bounds = Bounds {
        max_pixels: 120,
        max_tiles: 4,
        ..Default::default()
    };
    assert!(preprocess(&[url.clone(), url.clone()], bounds).is_err());
    assert!(
        preprocess(
            std::slice::from_ref(&url),
            Bounds {
                max_tiles: 1,
                ..bounds
            }
        )
        .is_err()
    );
    let result = preprocess(std::slice::from_ref(&url), bounds);
    if cfg!(feature = "capability-vision") {
        let tiles = result.unwrap();
        assert_eq!(tiles[0].grid, [1, 2]);
        assert_eq!(tiles[0].rgb_bf16.len(), 6144);
    } else {
        assert!(result.is_err())
    }
    let success = if cfg!(feature = "capability-vision") {
        200
    } else {
        400
    };
    for (image_url, code) in [
        (
            url.replace(
                "data:image/png;base64,",
                "DATA:IMAGE/PNG;charset=utf-8;BASE64,\r\n ",
            ),
            success,
        ),
        (encode("webp", image::ImageFormat::WebP), success),
        (encode("gif", image::ImageFormat::Gif), success),
        (encode("jpg", image::ImageFormat::Jpeg), success),
        (
            format!("data:image/gif;base64,{}", STANDARD.encode(animated)),
            success,
        ),
        (url.replace("image/png", "image/svg+xml"), 400),
        (url.replace("image/png", "image/bmp"), success),
        (encode("x-ms-bmp", image::ImageFormat::Bmp), success),
        (
            url.replace("image/png", "application/octet-stream"),
            success,
        ),
        (url.replace("image/png", ""), success),
        ("file:///tmp/image.png".into(), 400),
        (url, success),
        ("https://invalid.local".into(), 400),
    ] {
        api(&app,CHAT,"first",json!({"model":MOCK_MODEL,"messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":image_url}}]}]}),code).await;
    }
}

#[tokio::test]
async fn fixed_checkpoint_suffix_and_revocation() {
    let app = router();
    let prefix = "A".repeat(4096);
    let request =
        |s: &str| json!({"model":MOCK_MODEL,"prompt":format!("{prefix}{s}"),"max_tokens":1});
    let initial = api(&app, TEXT, "first", request(""), 200).await;
    api(&app, PIN, "first", json!({"id":initial["id"]}), 200).await;
    api(&app, TEXT, "first", request("B"), 200).await;
    api(&app, TEXT, "second", request("B"), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"), "{metrics}");
    // 4096 cold + one suffix + 4097 cross-namespace + three decode rows
    assert!(
        metrics.contains("hdlab_admitted_rows_total 8197\n"),
        "{metrics}"
    );
    api(&app, RESET, "first", json!({}), 200).await;
    api(&app, TEXT, "first", request("B"), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"));
}

#[cfg(all(feature = "model-qwen38-fn", feature = "quant-fitq10"))]
fn profiled(text: &str) -> Router {
    let profile = hdlab_core::planner::Profile::load(text).unwrap();
    Gateway::mock_with_profile(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        &profile,
    )
    .unwrap()
    .router()
}

#[cfg(all(feature = "model-qwen38-fn", feature = "quant-fitq10"))]
#[tokio::test]
async fn glimmer_profile_advertises_and_reuses_short_prefixes() {
    let app = profiled(
        &include_str!("../../configs/glimmer15_bf16_tp1_e1.toml")
            .replace("muse-glimmer-1.5", "muse_glimmer15")
            .replace("boundary = 4096", "boundary = 1024"),
    );
    let models = api(&app, "/v1/models", "first", Value::Null, 200).await;
    assert_eq!(models["data"][0]["capabilities"]["prefix_cache"], true);
    let prefix = "A".repeat(1024);
    for suffix in ["B", "C"] {
        api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{prefix}{suffix}"),"max_tokens":1}),
            200,
        )
        .await;
    }
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"), "{metrics}");
}

#[cfg(all(feature = "model-qwen38-fn", feature = "quant-fitq10"))]
#[tokio::test]
async fn page_pressure_reserves_decode_headroom_and_releases_on_disconnect() {
    let app = profiled(
        &include_str!("../../configs/qwen38_fitq10_tp1_p1.toml")
            .replace("n_active = 16", "n_active = 2\nprefix_cache_mode = \"ram\"")
            .replace("pct_new = 20", "pct_new = 80"),
    );
    let short = json!({"model":MOCK_MODEL,"prompt":"abc"});
    // Reserve 768 of 2048 pages. A free slot remains, but short requests
    // cannot spend the long-context reserve.
    let long = json!({"model":MOCK_MODEL,"prompt":"x","max_tokens":49151,"stream":true});
    let held = send(&app, TEXT, "first", long).await;
    assert_eq!(held.status(), 200);
    api(&app, TEXT, "first", short.clone(), 429).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_kv_free_ratio{replica=\"0\"} 0.625\n"));
    let prompt = json!({"model":MOCK_MODEL,"prompt":"x".repeat(48_000),"max_tokens":1});
    let cold = api(&app, TEXT, "first", prompt.clone(), 200).await;
    assert_eq!(cold["usage"]["prompt_tokens"], 48_000);
    let restored = api(&app, TEXT, "first", prompt, 200).await;
    assert_eq!(cold["choices"], restored["choices"]);
    drop(held);
    api(&app, TEXT, "first", short, 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_kv_free_ratio{replica=\"0\"} 1\n"));
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"));
    assert!(metrics.contains("hdlab_draft_accepted_total 0\n"));
    assert!(metrics.contains("hdlab_faults_total 0\n"));
}

#[cfg(all(
    feature = "model-qwen38-fn",
    feature = "quant-fitq10",
    feature = "capability-drafter"
))]
#[tokio::test]
async fn draft_saturation_and_recovery_preserve_target_draws_and_stops() {
    let app = profiled(
        &include_str!("../../configs/qwen38_fitq10_tp1_p2_mtp.toml")
            .replace("n_active = 16", "n_active = 2")
            .replace("n_verify_cap = 4", "n_verify_cap = 1"),
    );
    let req = json!({"model":MOCK_MODEL,"prompt":"abcabcabc","ignore_eos":true,
        "temperature":0.1, "seed":37, "logprobs":2, "max_tokens":20});
    let held = send(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":"holding","stream":true}),
    )
    .await;
    let saturated = api(&app, TEXT, "first", req.clone(), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_draft_accepted_total 0\n"));
    drop(held);
    let low = api(&app, TEXT, "first", req, 200).await;
    assert_eq!(low["choices"], saturated["choices"]);
    assert_eq!(low["usage"], saturated["usage"]);
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        metrics
            .lines()
            .find_map(|s| s.strip_prefix("hdlab_draft_accepted_total "))
            .unwrap()
            .parse::<u32>()
            .unwrap()
            > 0
    );
    let events = sse(
        &app,
        TEXT,
        json!({"model":MOCK_MODEL, "prompt":"abababSTOPb",
        "stream":true,"stop":"STOP"}),
    )
    .await;
    let text: String = events
        .iter()
        .filter_map(|v| v["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, "ababab");
    for stops in [json!({"stop":"ca"}), json!({"stop_token_ids":[99]})] {
        let mut request = json!({"model":MOCK_MODEL,"prompt":"abcabcabc","max_tokens":9});
        request
            .as_object_mut()
            .unwrap()
            .extend(stops.as_object().unwrap().clone());
        let result = api(&app, TEXT, "first", request, 200).await;
        assert_eq!(result["choices"][0]["text"], "ab");
        assert_eq!(result["choices"][0]["finish_reason"], "stop");
        let proposed = result["timings"]["draft_proposed_tokens"].as_u64().unwrap();
        assert!(
            proposed > 0
                && proposed >= result["timings"]["draft_accepted_tokens"].as_u64().unwrap()
        );
    }
}

#[tokio::test]
async fn proxy_salts_status_tombstone_and_priority() {
    const STATUS: &str = "/v1/admin/kv/stats";
    const TOMBSTONE: &str = "/v1/admin/kv/reset";
    let app = router();
    let prefix = "x".repeat(4096);
    let make = |salt: &str, suffix: &str| {
        json!({
            "model":MOCK_MODEL,"prompt":format!("{prefix}{suffix}"),
            "cache_salt":salt,"priority":-10,"max_tokens":1,
        })
    };
    api(&app, TEXT, "first", make("raw:a", ""), 200).await;
    api(&app, TEXT, "first", make("ephemeral:b", "b"), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 0\n"));
    let a = json!({"cache_salt":"raw:a"});
    api(&app, PIN, "first", a.clone(), 200).await;
    api(&app, TEXT, "first", make("raw:a", "a"), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"));
    assert_eq!(
        api(
            &app,
            "/v1/admin/kv/stats?cache_salt=raw:a",
            "first",
            Value::Null,
            200
        )
        .await["pinned"],
        1
    );
    assert_eq!(
        api(&app, STATUS, "second", Value::Null, 200).await["entries"],
        0
    );
    api(&app, TOMBSTONE, "wrong", a.clone(), 401).await;
    let held = send(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"stream":true,"prompt":"hidden","cache_salt":"raw:a"}),
    )
    .await;
    let events = sse(
        &app,
        CHAT,
        json!({
            "model":MOCK_MODEL,"messages":[{"role":"user","content":"가😀"}],
            "cache_salt":"pm","priority":-10,"temperature":0,"max_completion_tokens":7,
            "stream":true,"stream_options":{"include_usage":true}
        }),
    )
    .await;
    let pieces: Vec<_> = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(pieces, ["가", "😀"]);
    assert_eq!(events.last().unwrap()["usage"]["completion_tokens"], 7);
    api(&app, TOMBSTONE, "first", a.clone(), 200).await;
    let interrupted = raw(held, 200).await;
    assert!(interrupted.contains("error") && !interrupted.contains("hidden"));
    assert_eq!(
        api(
            &app,
            "/v1/admin/kv/stats?cache_salt=raw:a",
            "first",
            Value::Null,
            200
        )
        .await["entries"],
        0
    );
    assert_eq!(
        api(
            &app,
            "/v1/admin/kv/stats?cache_salt=pm",
            "first",
            Value::Null,
            200
        )
        .await["entries"],
        1
    );
    api(&app, TEXT, "first", make("raw:a", "b"), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"));
    raw(
        send(&app, "/v1/messages", "first", json!({"priority":-10})).await,
        404,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_http_slots_share_steps_and_pm_leads() {
    use futures::future::join_all;
    use std::time::Duration;

    let app = Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        32,
        Bounds::default(),
    )
    .unwrap()
    .router();
    tokio::time::timeout(Duration::from_secs(10), async {
        // Hold the bodies until every stream has a lease. The PM request
        // arrives last and uses its own slot beyond ordinary capacity.
        let prompts: Vec<_> = (0..33)
            .map(|i| format!("stream{i:02}").repeat(10))
            .collect();
        let mut responses = join_all(prompts[..32].iter().enumerate().map(|(i, prompt)| {
            let mut body = json!({"model":MOCK_MODEL, "stream":true, "max_tokens":24,
                                  "cache_salt":format!("scope-{i}")});
            let path = if i % 2 == 0 {
                body["prompt"] = json!(prompt);
                TEXT
            } else {
                body["messages"] = json!([{"role":"user", "content":prompt}]);
                CHAT
            };
            if i % 3 == 0 {
                body["lang_guard"] = json!("latin");
            }
            send(&app, path, "first", body)
        }))
        .await;
        let mut last =
            json!({"model":MOCK_MODEL,"prompt":prompts[32],"stream":true,"max_tokens":24});
        raw(send(&app, TEXT, "first", last.clone()).await, 429).await;
        last["priority"] = json!(-10);
        responses.push(send(&app, TEXT, "first", last).await);
        for response in &responses {
            assert_eq!(response.status(), 200);
        }
        let outputs = join_all(responses.into_iter().map(|r| raw(r, 200))).await;
        for (text, prompt) in outputs.iter().zip(prompts) {
            assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
            let joined: String = text
                .lines()
                .filter_map(|s| s.strip_prefix("data: "))
                .filter(|s| *s != "[DONE]")
                .map(|s| serde_json::from_str::<Value>(s).unwrap())
                .filter_map(|v| {
                    let c = &v["choices"][0];
                    c["text"]
                        .as_str()
                        .or_else(|| c["delta"]["content"].as_str())
                        .map(str::to_owned)
                })
                .collect();
            assert_eq!(joined, prompt[..24]);
        }

        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        let peak = |key: &str| {
            metrics
                .lines()
                .find_map(|s| s.strip_prefix(&format!("hdlab_{key}{{replica=\"0\"}} ")))
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        let width = peak("max_decode_slots");
        assert!((8..=33).contains(&width), "{metrics}");
        assert_eq!(peak("max_decode_rows"), width);
        assert!(peak("max_pm_first_decode_slots") >= 2, "{metrics}");
        assert!(peak("max_prefill_slots") > 1, "{metrics}");
        assert!(peak("max_prefill_rows") > 80, "{metrics}");
        assert!(peak("decode_steps_total") < 33 * 24, "{metrics}");
        assert_eq!(peak("kv_effective_free_ratio"), 1);
        assert!(metrics.contains("hdlab_faults_total 0\n"), "{metrics}");
        assert!(metrics.contains("hdlab_tokens_total 792\n"), "{metrics}");
        println!("{metrics}");
    })
    .await
    .expect("concurrent streams stalled");
}

#[tokio::test]
async fn buffered_http_refills_between_chunks() {
    let app = Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        8,
        Bounds::default(),
    )
    .unwrap()
    .router();
    let run = async {
        // Mix multiple full prefill passes with short buffered decodes.
        let calls = (0..8).map(|i| {
            let app = &app;
            async move {
                let prefix = format!("request{i}");
                let text = prefix.repeat(if i % 2 == 0 { 520 } else { 4 });
                let r = json!({"model":MOCK_MODEL, "prompt":text, "max_tokens":32, "logprobs":2});
                let v = api(app, TEXT, "first", r, 200).await;
                assert_eq!(v["choices"][0]["text"], text[..32]);
                assert_eq!(v["usage"]["completion_tokens"], 32);
            }
        });
        futures::future::join_all(calls).await;
        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        let width = metrics
            .lines()
            .find_map(|s| s.strip_prefix("hdlab_max_decode_slots{replica=\"0\"} "))
            .unwrap()
            .parse::<u64>()
            .unwrap();
        assert!(width > 1, "{metrics}");
        assert!(metrics.contains("hdlab_kv_effective_free_ratio{replica=\"0\"} 1\n"));
    };
    tokio::time::timeout(std::time::Duration::from_secs(10), run)
        .await
        .unwrap();
}

#[tokio::test]
async fn full_64k_prompt_has_decode_headroom() {
    let app = Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        4,
        Bounds::default(),
    )
    .unwrap()
    .router();
    let req = json!({"model":MOCK_MODEL,"prompt":"x".repeat(65_536),"max_tokens":1});
    let response = api(&app, TEXT, "first", req, 200).await;
    assert_eq!(response["usage"]["prompt_tokens"], 65_536);
    assert_eq!(response["choices"][0]["text"], "x");
}

#[tokio::test]
async fn streamed_completion_counts_match_worker_draws_at_64() {
    let app = router();
    let mut counts = Vec::new();
    for text in ["a", "b", "c"] {
        let events = sse(
            &app,
            TEXT,
            json!({"model":MOCK_MODEL,"prompt":text.repeat(80),"stream":true,
                "max_tokens":64,"stream_options":{"include_usage":true}}),
        )
        .await;
        let output: String = events
            .iter()
            .filter_map(|e| e["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(output, text.repeat(64));
        counts.push(
            events.last().unwrap()["usage"]["completion_tokens"]
                .as_u64()
                .unwrap(),
        );
    }
    assert_eq!(counts, [64, 64, 64]);
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_decode_steps_total{replica=\"0\"} 192\n"));
}

#[tokio::test]
async fn api_spec_forward_compat_cors_metadata_and_string_errors() {
    let app = router();
    let v = api(
        &app,
        CHAT,
        "first",
        json!({
            "model": MOCK_MODEL,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {"role": "user", "content": "hi"}
            ],
            "parallel_tool_calls": true,
            "store": false,
            "reasoning_effort": "low",
            "metadata": {"app": "test"},
            "unknown_future_field": 123
        }),
        200,
    )
    .await;
    assert!(v["usage"]["prompt_tokens_details"]["cached_tokens"].is_u64());
    assert!(v["usage"]["completion_tokens_details"]["reasoning_tokens"].is_u64());
    assert!(v["timings"]["ttft_ms"].is_f64());

    let err404 = api(
        &app,
        TEXT,
        "first",
        json!({"model": "missing", "prompt": "a"}),
        404,
    )
    .await;
    assert_eq!(err404["error"]["code"], "model_not_found");
    let err400 = api(
        &app,
        TEXT,
        "first",
        json!({"model": MOCK_MODEL, "prompt": "hi", "max_tokens": 70000}),
        400,
    )
    .await;
    assert_eq!(err400["error"]["code"], "context_length_exceeded");

    let mods = api(&app, "/v1/models", "first", Value::Null, 200).await;
    assert!(mods["data"][0]["max_model_len"].as_u64().unwrap() > 0);
    assert!(mods["data"][0]["max_concurrency"].as_u64().unwrap() > 0);
    let caps = &mods["data"][0]["capabilities"];
    assert_eq!(caps["tools"], true);
    assert_eq!(caps["reasoning"], false);
    assert_eq!(caps["reasoning_efforts"], json!([]));
    assert_eq!(caps["prefix_cache"], true);

    let h = api(&app, "/health", "", Value::Null, 200).await;
    assert_eq!(h["ready"], true);
    assert!(h["free_slots"].is_u64());
    assert!(h["kv_free_ratio"].is_f64());

    let preflight = app
        .clone()
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri(CHAT)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(preflight.status(), 204);
    assert_eq!(preflight.headers()["access-control-allow-origin"], "*");
    assert!(preflight.headers().contains_key("x-request-id"));
}

#[tokio::test]
async fn draining_rejects_new_work_and_keeps_the_worker_alive() {
    let gateway = Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        1,
        Bounds::default(),
    )
    .unwrap();
    let app = gateway.clone().router();
    gateway.begin_drain();
    gateway.supervise();
    let health = api(&app, "/health", "", Value::Null, 200).await;
    assert_eq!(health["ready"], false);
    assert_eq!(health["replicas"][0]["ready"], true);
    let error = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":"drain"}),
        503,
    )
    .await;
    assert_eq!(error["error"]["code"], "worker_unavailable");
}

// Process-group signals, SIGSTOP and thread-local /proc child discovery.
#[cfg(unix)]
mod liveness {
    use super::*;
    use std::time::{Duration, Instant};

    // Gateway spawns synchronously on this test's own runtime thread.
    // Select only its new child, never another test's worker.
    fn fixture() -> (Gateway, Router, i32) {
        let children = || {
            std::fs::read_to_string("/proc/thread-self/children")
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse::<i32>().unwrap())
                .collect::<Vec<_>>()
        };
        let before = children();
        let gateway = Gateway::mock(
            Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
            &["first"],
            1,
            1,
            Bounds::default(),
        )
        .unwrap();
        let new: Vec<_> = children()
            .into_iter()
            .filter(|pid| !before.contains(pid))
            .collect();
        assert_eq!(new.len(), 1);
        (gateway.clone(), gateway.router(), new[0])
    }

    struct Paused(i32);
    impl Paused {
        fn new(pid: i32) -> Self {
            assert!(pid > 0);
            assert_eq!(unsafe { libc::kill(pid, libc::SIGSTOP) }, 0);
            let mut status = 0;
            assert_eq!(
                unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) },
                pid
            );
            assert!(libc::WIFSTOPPED(status));
            Self(pid)
        }
    }
    impl Drop for Paused {
        fn drop(&mut self) {
            unsafe {
                libc::kill(self.0, libc::SIGCONT);
            }
        }
    }

    #[tokio::test]
    async fn health_during_blocked_heartbeat() {
        let (gateway, app, pid) = fixture();
        let paused = Paused::new(pid);
        let (tx, rx) = tokio::sync::oneshot::channel();
        let monitor = tokio::task::spawn_blocking(move || {
            tx.send(()).unwrap();
            gateway.supervise();
        });
        rx.await.unwrap();
        // The CPU worker watchdog is only 90 ms.
        tokio::time::sleep(Duration::from_millis(5)).await;
        let start = Instant::now();
        let (health, ready) = tokio::join!(
            api(&app, "/health", "", Value::Null, 200),
            api(&app, "/health/ready", "", Value::Null, 200)
        );
        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        assert!(metrics.contains("hdlab_queue_depth 0\n"));
        assert!(start.elapsed() < Duration::from_millis(20));
        assert_eq!(health["ready"], true);
        assert_eq!(ready["ready"], true);
        assert!(!monitor.is_finished());
        drop(paused);
        monitor.await.unwrap();
    }

    #[tokio::test]
    async fn draining_worker_ignores_group_signals_and_is_not_replaced() {
        let (gateway, app, pid) = fixture();
        gateway.begin_drain();
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        let ignored = status
            .lines()
            .find_map(|line| line.strip_prefix("SigIgn:"))
            .unwrap();
        let ignored = u64::from_str_radix(ignored.trim(), 16).unwrap();
        assert_eq!(
            api(&app, "/health", "", Value::Null, 200).await["ready"],
            false
        );
        assert_eq!(
            api(&app, "/health/ready", "", Value::Null, 503).await["ready"],
            false
        );
        for sig in [libc::SIGINT, libc::SIGTERM] {
            assert_ne!(ignored & (1 << (sig - 1)), 0);
            assert_eq!(unsafe { libc::kill(pid, sig) }, 0);
            let error = api(
                &app,
                TEXT,
                "first",
                json!({"model":MOCK_MODEL,"prompt":"drain"}),
                503,
            )
            .await;
            assert_eq!(error["error"]["code"], "worker_unavailable");
            assert_eq!(
                api(&app, "/health", "", Value::Null, 200).await["replicas"][0]["ready"],
                true
            );
        }
        assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
        gateway.supervise();
        tokio::time::timeout(Duration::from_secs(1), async {
            while api(&app, "/health", "", Value::Null, 200).await["replicas"][0]["ready"] == true {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        gateway.supervise();
        assert_eq!(
            api(&app, "/health", "", Value::Null, 200).await["free_slots"],
            0
        );
        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        assert!(metrics.contains("hdlab_free_slots 0\n"));
    }

    #[tokio::test]
    async fn concurrent_monitors_replace_a_dead_generation_once() {
        let (gateway, app, pid) = fixture();
        let health = api(&app, "/health", "", Value::Null, 200).await;
        let generation = health["replicas"][0]["generation"].as_u64().unwrap();
        assert!(pid > 0);
        assert_eq!(unsafe { libc::getpgid(pid) }, pid);
        assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
        tokio::time::timeout(Duration::from_secs(1), async {
            while api(&app, "/health", "", Value::Null, 200).await["replicas"][0]["ready"] == true {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            api(&app, "/health", "", Value::Null, 200).await["free_slots"],
            0
        );
        let monitors: Vec<_> = (0..4)
            .map(|_| {
                let g = gateway.clone();
                tokio::task::spawn_blocking(move || g.supervise())
            })
            .collect();
        for monitor in monitors {
            monitor.await.unwrap();
        }
        let ready = api(&app, "/health/ready", "", Value::Null, 200).await;
        assert_eq!(ready["replicas"][0]["generation"], generation + 1);
        api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":"ok"}),
            200,
        )
        .await;
    }

    async fn tokens(app: &Router) -> usize {
        let metrics = raw(send(app, "/metrics", "", Value::Null).await, 200).await;
        metrics
            .lines()
            .find_map(|s| s.strip_prefix("hdlab_tokens_total "))
            .unwrap()
            .parse()
            .unwrap()
    }

    #[tokio::test]
    async fn buffered_disconnect_cancels_in_flight_decode() {
        let (_gateway, app, pid) = fixture();
        let request_app = app.clone();
        let task = tokio::spawn(async move {
            send(
                &request_app,
                TEXT,
                "first",
                json!({
                    "model":MOCK_MODEL,"prompt":"a","stream":false,
                    "max_tokens":49151,"ignore_eos":true
                }),
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while tokens(&app).await < 3 {
                assert!(!task.is_finished());
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let paused = Paused::new(pid);
        tokio::time::sleep(Duration::from_millis(3)).await;
        assert_eq!(
            api(&app, "/health", "", Value::Null, 200).await["active_requests"],
            1
        );
        assert_eq!(
            api(&app, "/health", "", Value::Null, 200).await["queue_depth"],
            0
        );
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let health = api(&app, "/health", "", Value::Null, 200).await;
        assert_eq!(health["active_requests"], 0);
        assert_eq!(health["queue_depth"], 0);
        // A draw completed before SIGSTOP may have been accounted while
        // aborting. No more tokens should be consumed after cancellation.
        let at_cancel = tokens(&app).await;
        drop(paused);
        tokio::time::timeout(Duration::from_secs(1), async {
            while api(&app, "/health", "", Value::Null, 200).await["kv_free_ratio"] != 1.0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(tokens(&app).await, at_cancel);
        let next = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":"ok"}),
            200,
        )
        .await;
        assert_eq!(next["choices"][0]["text"], "ok");
        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        assert!(metrics.contains("hdlab_finish_total{reason=\"abort\"} 1\n"));
        assert!(metrics.contains("hdlab_faults_total 0\n"));
    }
}

#[tokio::test]
async fn checkpoint_pressure_evicts_globally_across_tenants() {
    let app = ram_router();
    for (key, ch, cached) in [
        ("first", "A", 0),
        ("first", "B", 0),
        ("second", "C", 0),
        ("second", "C", 4096),
        ("first", "B", 4096),
        ("first", "A", 0),
    ] {
        let value = api(
            &app,
            TEXT,
            key,
            json!({"model":MOCK_MODEL,"prompt":format!("{}!",ch.repeat(4096)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(
            value["usage"]["prompt_tokens_details"]["cached_tokens"], cached,
            "{key} {ch}"
        );
    }
    let health = api(&app, "/health", "", Value::Null, 200).await;
    assert!(health["last_ok_epoch_ms"].as_u64().unwrap() > 0);
    assert_eq!(health["queue_depth"], 0);
    let error = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":"hi","top_k":257}),
        400,
    )
    .await;
    assert_eq!(
        error["error"]["message"],
        "top_k (257) exceeds vocabulary size (256)"
    );
}

async fn assert_plain_completion(app: &Router, mut req: Value, expected: &str, reason: &str) {
    let response = api(app, CHAT, "first", req.clone(), 200).await;
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], reason);
    assert_eq!(choice["message"]["content"], expected);
    assert!(choice["message"].get("tool_calls").is_none());
    req["stream"] = json!(true);
    let events = sse(app, CHAT, req).await;
    let mut text = String::new();
    for event in &events {
        assert!(event.get("error").is_none());
        let delta = &event["choices"][0]["delta"];
        assert!(delta.get("tool_calls").is_none());
        text.push_str(delta["content"].as_str().unwrap_or_default());
    }
    assert_eq!(text, expected);
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        reason
    );
}

#[tokio::test]
async fn structured_length_is_partial_content_in_buffered_and_streaming_responses() {
    let app = router();
    for mut req in [
        json!({"response_format":{"type":"json_object"}}),
        json!({"response_format":{"type":"json_schema","json_schema":{"name":"result","schema":{"type":"object"}}}}),
        json!({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"}),
        json!({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}}}),
    ] {
        req["model"] = json!(MOCK_MODEL);
        req["messages"] = json!([{"role":"user","content":"hi"}]);
        req["max_tokens"] = json!(1);
        assert_plain_completion(&app, req, "{", "length").await;
    }
}

#[tokio::test]
async fn incomplete_tools_remain_text_in_buffered_and_streaming_responses() {
    let app = router();
    for text in [
        "answer<tool_call>",
        "<tool_call><function=f><parameter=x>abc",
        "<tool_call><function=f><parameter=x>abc</parameter></tool_call>",
        "<tool_call><function=f><parameter=x>abc</function></tool_call>",
    ] {
        for (suffix, reason) in [("", "stop"), ("more", "length")] {
            let req = json!({"model":MOCK_MODEL,"messages":[{"role":"user","content":format!("{text}{suffix}")}],
                "tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto","max_tokens":text.len()});
            assert_plain_completion(&app, req, text, reason).await;
        }
    }
}

#[tokio::test]
async fn checkpoint_preserves_shared_and_pinned_roots_and_evicts_linear_ancestors_under_pressure() {
    // 1. Single-alias shared root is preserved on branching (Opus P1-A repro).
    {
        let app = ram_router();
        let root = "R".repeat(4096);
        let v1 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}!"),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(v1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        let b1 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}{}!", "X".repeat(4096)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(b1["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
        let b2 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}{}!", "Y".repeat(4096)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(b2["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
    }

    // 2. Under slot pressure (mock has 2 checkpoint slots), a linear ancestor is evicted first.
    {
        let app = ram_router();
        let p1 = "A".repeat(4096);
        let p2 = format!("{p1}{}", "B".repeat(4096));
        let p3 = format!("{p2}{}", "C".repeat(4096));
        let p4 = format!("{p2}{}", "D".repeat(4096));
        let pz = format!("{p1}{}", "Z".repeat(4096));
        for (prompt, cached) in [(p1, 0), (p2, 4096), (p3, 8192), (p4, 8192), (pz, 0)] {
            let value = api(
                &app,
                TEXT,
                "first",
                json!({"model":MOCK_MODEL,"prompt":format!("{prompt}!"),"max_tokens":1}),
                200,
            )
            .await;
            assert_eq!(
                value["usage"]["prompt_tokens_details"]["cached_tokens"],
                cached
            );
        }
    }

    // 3. Pinned ancestor checkpoint is never evicted under pressure.
    {
        let app = ram_router();
        let root = "P".repeat(4096);
        let v1 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}!"),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(v1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        api(
            &app,
            PIN,
            "first",
            json!({"id":v1["id"],"ttl_seconds":60}),
            200,
        )
        .await;
        let v2 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}{}!", "Q".repeat(4096)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(v2["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
        let v3 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}{}{}!", "Q".repeat(4096), "R".repeat(4096)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(v3["usage"]["prompt_tokens_details"]["cached_tokens"], 8192);
        let vz = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{root}{}!", "Z".repeat(4096)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(vz["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
    }
}

#[tokio::test]
async fn stage1_idle_ttl_reclaims_and_updates_metrics() {
    let gw = Gateway::mock_with_mode(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        4,
        Bounds::default(),
        hdlab_core::planner::PrefixCacheMode::Ram,
    )
    .unwrap();
    let app = gw.clone().router();
    let prompt = format!("{}!", "I".repeat(4096));
    let v1 = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":prompt,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(v1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let m_before = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        m_before.contains("hdlab_checkpoint_ttl_reclaims_total 0\n"),
        "{m_before}"
    );
    assert!(
        m_before.contains("hdlab_checkpoint_pressure_reclaims_total 0\n"),
        "{m_before}"
    );

    // Before TTL: nothing reclaimed.
    let now = std::time::Instant::now();
    let (ttl0, pr0) = gw.reclaim_checkpoints_with(
        now + std::time::Duration::from_secs(10),
        hdlab_worker::HostMemoryStatus::default(),
        Some(std::time::Duration::from_secs(300)),
        Some(std::time::Duration::from_secs(60)),
        0,
        0,
    );
    assert_eq!((ttl0, pr0), (0, 0));

    // After Idle TTL: unpinned tip checkpoint is reclaimed and backing bytes drop to 0.
    let (ttl1, pr1) = gw.reclaim_checkpoints_with(
        now + std::time::Duration::from_secs(301),
        hdlab_worker::HostMemoryStatus::default(),
        Some(std::time::Duration::from_secs(300)),
        Some(std::time::Duration::from_secs(60)),
        0,
        0,
    );
    assert_eq!((ttl1, pr1), (1, 0));
    let m_after = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        m_after.contains("hdlab_checkpoint_ttl_reclaims_total 1\n"),
        "{m_after}"
    );
    assert!(
        m_after.contains("hdlab_checkpoint_bytes{replica=\"0\"} 0\n"),
        "{m_after}"
    );

    // Follow-up misses because checkpoint was reclaimed.
    let v2 = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":prompt,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(v2["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
}

#[tokio::test]
async fn stage1_linear_ancestor_ttl_vs_shared_branch_root() {
    // Part A: Linear chain T1 -> T2 -> T3 reclaims T1 and T2 after ancestor_ttl, keeping tip T3.
    {
        let gw = Gateway::mock_with_mode(
            Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
            &["first"],
            1,
            4,
            Bounds::default(),
            hdlab_core::planner::PrefixCacheMode::Ram,
        )
        .unwrap();
        let app = gw.clone().router();
        let t1 = "A".repeat(4096);
        let t2 = format!("{t1}{}", "B".repeat(4096));
        let t3 = format!("{t2}{}", "C".repeat(4096));
        for (p, expected) in [(&t1, 0), (&t2, 4096), (&t3, 8192)] {
            let v = api(
                &app,
                TEXT,
                "first",
                json!({"model":MOCK_MODEL,"prompt":format!("{p}!"),"max_tokens":1}),
                200,
            )
            .await;
            assert_eq!(
                v["usage"]["prompt_tokens_details"]["cached_tokens"],
                expected
            );
        }
        let now = std::time::Instant::now();
        let (ttl, pr) = gw.reclaim_checkpoints_with(
            now + std::time::Duration::from_secs(65),
            hdlab_worker::HostMemoryStatus::default(),
            Some(std::time::Duration::from_secs(300)),
            Some(std::time::Duration::from_secs(60)),
            0,
            0,
        );
        // Both T1 and T2 are linear ancestors of T3 -> reclaimed; tip T3 stays!
        assert_eq!((ttl, pr), (2, 0));
        // Tip T3 still hits!
        let hit_t3 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{t3}{}", "D".repeat(16)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(
            hit_t3["usage"]["prompt_tokens_details"]["cached_tokens"],
            12288
        );
        // T1 was reclaimed so branching off T1 misses.
        let miss_t1 = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{t1}{}", "Z".repeat(64)),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(
            miss_t1["usage"]["prompt_tokens_details"]["cached_tokens"],
            0
        );
    }

    // Part B: Shared branching root (root -> root+X, root -> root+Y) is PROTECTED from ancestor_ttl.
    for y_len in [4096, 8192] {
        let gw = Gateway::mock_with_mode(
            Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
            &["first"],
            1,
            4,
            Bounds::default(),
            hdlab_core::planner::PrefixCacheMode::Ram,
        )
        .unwrap();
        let app = gw.clone().router();
        let root = "R".repeat(4096);
        let bx = format!("{root}{}", "X".repeat(4096));
        let by = format!("{root}{}", "Y".repeat(y_len));
        for (p, expected) in [(&root, 0), (&bx, 4096), (&by, 4096)] {
            let v = api(
                &app,
                TEXT,
                "first",
                json!({"model":MOCK_MODEL,"prompt":format!("{p}!"),"max_tokens":1}),
                200,
            )
            .await;
            assert_eq!(
                v["usage"]["prompt_tokens_details"]["cached_tokens"],
                expected
            );
        }
        let now = std::time::Instant::now();
        let (ttl, pr) = gw.reclaim_checkpoints_with(
            now + std::time::Duration::from_secs(65),
            hdlab_worker::HostMemoryStatus::default(),
            Some(std::time::Duration::from_secs(300)),
            Some(std::time::Duration::from_secs(60)),
            0,
            0,
        );
        assert_eq!((ttl, pr), (0, 0));
        // Root still hits for a new branch root+Z.
        let bz = format!("{root}{}", "Z".repeat(64));
        let hit_root = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{bz}!"),"max_tokens":1}),
            200,
        )
        .await;
        assert_eq!(
            hit_root["usage"]["prompt_tokens_details"]["cached_tokens"],
            4096
        );
    }
}

#[tokio::test]
async fn stage1_pressure_reclaims_unpinned_and_protects_pinned() {
    let gw = Gateway::mock_with_mode(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first", "second"],
        1,
        4,
        Bounds::default(),
        hdlab_core::planner::PrefixCacheMode::Ram,
    )
    .unwrap();
    let app = gw.clone().router();
    let p_pin = format!("{}!", "P".repeat(4096));
    let p_free = format!("{}!", "F".repeat(4096));
    let r_pin = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":p_pin,"max_tokens":1}),
        200,
    )
    .await;
    api(
        &app,
        PIN,
        "first",
        json!({"id":r_pin["id"],"ttl_seconds":600}),
        200,
    )
    .await;
    api(
        &app,
        TEXT,
        "second",
        json!({"model":MOCK_MODEL,"prompt":p_free,"max_tokens":1}),
        200,
    )
    .await;

    let gib = 1u64 << 30;
    // Host memory pressure (10 GiB free < 16 GiB floor) evicts seconds unpinned entry, preserves firsts pinned entry.
    let (ttl, pr) = gw.reclaim_checkpoints_with(
        std::time::Instant::now() + std::time::Duration::from_secs(1),
        hdlab_worker::HostMemoryStatus {
            host_available_bytes: Some(10 * gib),
            host_total_bytes: Some(64 * gib),
            cgroup_available_bytes: None,
            cgroup_limit_bytes: None,
        },
        Some(std::time::Duration::from_secs(300)),
        Some(std::time::Duration::from_secs(60)),
        16 * gib,
        15,
    );
    assert_eq!((ttl, pr), (0, 1));
    let m = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        m.contains("hdlab_checkpoint_pressure_reclaims_total 1\n"),
        "{m}"
    );

    // While sustained pressure is active, unpinned entry misses AND new saves are paused (no thrashing).
    let miss = api(
        &app,
        TEXT,
        "second",
        json!({"model":MOCK_MODEL,"prompt":p_free,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(miss["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let follow_during = api(
        &app,
        TEXT,
        "second",
        json!({"model":MOCK_MODEL,"prompt":p_free,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(
        follow_during["usage"]["prompt_tokens_details"]["cached_tokens"],
        0
    );
    let m_during = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    let skipped = m_during
        .lines()
        .find_map(|line| line.strip_prefix("hdlab_checkpoint_skipped_budget_total{replica=\"0\"} "))
        .unwrap()
        .parse::<u64>()
        .unwrap();
    assert!(skipped >= 1, "{m_during}");
    let hit = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":p_pin,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(hit["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);

    // Once pressure clears, checkpoint saves resume normally.
    let (ttl_clr, pr_clr) = gw.reclaim_checkpoints_with(
        std::time::Instant::now() + std::time::Duration::from_secs(2),
        hdlab_worker::HostMemoryStatus {
            host_available_bytes: Some(100 * gib),
            host_total_bytes: Some(256 * gib),
            cgroup_available_bytes: Some(14 * gib),
            cgroup_limit_bytes: Some(16 * gib),
        },
        Some(std::time::Duration::from_secs(300)),
        Some(std::time::Duration::from_secs(60)),
        16 * gib,
        15,
    );
    assert_eq!((ttl_clr, pr_clr), (0, 0));
    let _saved_after = api(
        &app,
        TEXT,
        "second",
        json!({"model":MOCK_MODEL,"prompt":p_free,"max_tokens":1}),
        200,
    )
    .await;
    let hit_after = api(
        &app,
        TEXT,
        "second",
        json!({"model":MOCK_MODEL,"prompt":p_free,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(
        hit_after["usage"]["prompt_tokens_details"]["cached_tokens"],
        4096
    );

    // Cgroup memory pressure triggers reclaim even when host RAM is abundant, still protecting pinned entry.
    let (ttl2, pr2) = gw.reclaim_checkpoints_with(
        std::time::Instant::now() + std::time::Duration::from_secs(3),
        hdlab_worker::HostMemoryStatus {
            host_available_bytes: Some(100 * gib),
            host_total_bytes: Some(256 * gib),
            cgroup_available_bytes: Some(1 * gib),
            cgroup_limit_bytes: Some(16 * gib),
        },
        Some(std::time::Duration::from_secs(300)),
        Some(std::time::Duration::from_secs(60)),
        16 * gib,
        15,
    );
    assert_eq!((ttl2, pr2), (0, 1));
    let m2 = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        m2.contains("hdlab_checkpoint_pressure_reclaims_total 2\n"),
        "{m2}"
    );
    let hit_pin_after_cg = api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":p_pin,"max_tokens":1}),
        200,
    )
    .await;
    assert_eq!(
        hit_pin_after_cg["usage"]["prompt_tokens_details"]["cached_tokens"],
        4096
    );
}

async fn checkpoint_prompt(app: &Router, tenant: &str, prefix: &str) -> Value {
    api(
        app,
        TEXT,
        tenant,
        json!({"model":MOCK_MODEL,"prompt":format!("{prefix}!"),"max_tokens":1}),
        200,
    )
    .await
}

#[tokio::test]
async fn ram_restore_rejection_is_a_miss_but_sticky_failure_fences() {
    // Give each mock worker its own backend behavior without mutating the
    // environment of any concurrent gateway tests.
    const MODE: &str = "HDLAB_MOCK_RAM_RESTORE";
    let Ok(mode) = std::env::var(MODE) else {
        for mode in ["single", "fatal"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "ram_restore_rejection_is_a_miss_but_sticky_failure_fences",
                ])
                .env(MODE, mode)
                .status()
                .unwrap();
            assert!(status.success(), "{mode}");
        }
        return;
    };
    let app = Gateway::mock_with_mode(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        3,
        Bounds::default(),
        hdlab_core::planner::PrefixCacheMode::Ram,
    )
    .unwrap()
    .router();
    let before = api(&app, "/health", "", Value::Null, 200).await;
    let a = "A".repeat(4096);
    let first = checkpoint_prompt(&app, "first", &a).await;
    assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    if mode == "fatal" {
        let error = api(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":format!("{a}!"),"max_tokens":1}),
            503,
        )
        .await;
        assert_eq!(error["error"]["code"], "worker_unavailable");
        let health = api(&app, "/health", "", Value::Null, 200).await;
        assert_eq!(health["replicas"][0]["ready"], false);
        return;
    }

    // Two aliases of A survive in the gateway when SAVE B evicts A in the driver.
    let hit = checkpoint_prompt(&app, "first", &a).await;
    assert_eq!(hit["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
    checkpoint_prompt(&app, "first", &"B".repeat(4096)).await;
    assert_eq!(
        api(&app, STATS, "first", Value::Null, 200).await["ram_entries"],
        3
    );
    let cold = checkpoint_prompt(&app, "first", &a).await;
    assert_eq!(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(cold["usage"]["completion_tokens"], 1);
    // Only B and the fresh save of A remain. Both old aliases were cleared.
    assert_eq!(
        api(&app, STATS, "first", Value::Null, 200).await["ram_entries"],
        2
    );
    let warm = checkpoint_prompt(&app, "first", &a).await;
    assert_eq!(
        warm["usage"]["prompt_tokens_details"]["cached_tokens"],
        4096
    );
    assert_eq!(warm["usage"]["completion_tokens"], 1);
    let after = api(&app, "/health/ready", "", Value::Null, 200).await;
    assert_eq!(
        after["replicas"][0]["generation"],
        before["replicas"][0]["generation"]
    );
    assert_eq!(after["active_requests"], 0);
    assert_eq!(after["kv_free_ratio"], before["kv_free_ratio"]);
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_faults_total 0\n"), "{metrics}");
}

#[tokio::test]
async fn stage1_ancestor_ttl_is_tenant_local_and_pins_protect_both_ttls() {
    use std::time::{Duration, Instant};
    let gw = Gateway::mock_with_mode(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first", "second"],
        1,
        4,
        Bounds::default(),
        hdlab_core::planner::PrefixCacheMode::Ram,
    )
    .unwrap();
    let app = gw.clone().router();
    let root = "R".repeat(4096);
    let tip = format!("{root}{}", "X".repeat(4096));
    let saved = checkpoint_prompt(&app, "first", &root).await;
    checkpoint_prompt(&app, "second", &tip).await;
    let ttl = Some(Duration::from_secs(60));
    let sweep = |idle, ancestor| {
        gw.reclaim_checkpoints_with(
            Instant::now() + Duration::from_secs(65),
            Default::default(),
            idle,
            ancestor,
            0,
            0,
        )
    };
    assert_eq!(sweep(None, ttl), (0, 0));
    api(
        &app,
        PIN,
        "first",
        json!({"id":saved["id"],"ttl_seconds":600}),
        200,
    )
    .await;
    let hit = checkpoint_prompt(&app, "first", &tip).await;
    assert_eq!(hit["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
    assert_eq!(sweep(None, ttl), (0, 0));
    assert_eq!(sweep(ttl, None), (2, 0));
    let hit = checkpoint_prompt(&app, "first", &root).await;
    assert_eq!(hit["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
}

#[tokio::test]
async fn stage1_pressure_stops_at_deficit_and_pauses_saves_until_recovery() {
    let gw = Gateway::mock_with_mode(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        4,
        Bounds::default(),
        hdlab_core::planner::PrefixCacheMode::Ram,
    )
    .unwrap();
    let app = gw.clone().router();
    let root = "R".repeat(4096);
    let tip = format!("{root}{}", "X".repeat(4096));
    checkpoint_prompt(&app, "first", &root).await;
    checkpoint_prompt(&app, "first", &tip).await;
    let gib = 1u64 << 30;
    let sweep = |free| {
        gw.reclaim_checkpoints_with(
            std::time::Instant::now(),
            hdlab_worker::HostMemoryStatus {
                host_available_bytes: Some(free),
                host_total_bytes: Some(64 * gib),
                ..Default::default()
            },
            None,
            None,
            16 * gib,
            0,
        )
    };
    assert_eq!(sweep(16 * gib - 1), (0, 1));
    assert_eq!(sweep(17 * gib), (0, 0));
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        metrics.contains("hdlab_checkpoint_pressure_paused 1\n"),
        "{metrics}"
    );
    let hit = checkpoint_prompt(&app, "first", &tip).await;
    assert_eq!(hit["usage"]["prompt_tokens_details"]["cached_tokens"], 8192);
    for _ in 0..2 {
        let miss = checkpoint_prompt(&app, "first", &root).await;
        assert_eq!(miss["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    }
    assert_eq!(sweep(19 * gib), (0, 0));
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(
        metrics.contains("hdlab_checkpoint_pressure_paused 0\n"),
        "{metrics}"
    );
    checkpoint_prompt(&app, "first", &root).await;
    let hit = checkpoint_prompt(&app, "first", &root).await;
    assert_eq!(hit["usage"]["prompt_tokens_details"]["cached_tokens"], 4096);
}

#[tokio::test]
async fn vram_turn_end_admin_and_metrics() {
    let app = router();
    let prompt = "z".repeat(65);
    let req = |text: &str| json!({"model":MOCK_MODEL,"prompt":text,"max_tokens":1,"cache_salt":"example"});
    let a = api(&app, TEXT, "first", req(&prompt), 200).await;
    let stats = api(&app, STATS, "first", Value::Null, 200).await;
    assert_eq!(stats["vram_entries"], 1);
    assert_eq!(stats["ram_entries"], 0);
    api(&app, PIN, "second", json!({"id":a["id"]}), 404).await;
    api(&app, PIN, "first", json!({"id":a["id"]}), 200).await;
    let follow = format!("{prompt}z!");
    let b = api(&app, TEXT, "first", req(&follow), 200).await;
    assert_eq!(b["usage"]["prompt_tokens_details"]["cached_tokens"], 66);
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    for line in [
        "hdlab_prefix_cache_mode{replica=\"0\",mode=\"vram\"} 1",
        "hdlab_vram_prefix_pages{replica=\"0\"} ",
        "hdlab_vram_prefix_entries{replica=\"0\"} ",
        "hdlab_vram_prefix_hits_total{replica=\"0\"} 1",
        "hdlab_vram_prefix_evictions_total{replica=\"0\"} 0",
        "hdlab_kv_effective_free_ratio{replica=\"0\"} ",
    ] {
        assert!(metrics.contains(line), "{metrics}");
    }
    api(&app, DROP, "first", json!({"cache_salt":"example"}), 200).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_vram_prefix_pages{replica=\"0\"} 0\n"));
    let cold = api(&app, TEXT, "first", req(&follow), 200).await;
    assert_eq!(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    api(&app, RESET, "first", json!({}), 200).await;
    let stats = api(&app, STATS, "first", Value::Null, 200).await;
    assert_eq!(stats["entries"], 0);
}

#[cfg(all(
    feature = "model-deepseek-v41-flash",
    feature = "capability-drafter",
    feature = "quant-fitq10"
))]
#[tokio::test]
async fn deepseek_tp3_mock_stream_draft_and_ram_prefix() {
    use hdlab_core::{launch::Launch, planner::Profile};
    let profile = Profile::load(include_str!(
        "../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))
    .unwrap();
    let launch = Launch::Profile {
        profile: Box::new(profile),
        checkpoint: None,
    };
    let manifest: Value = serde_json::from_slice(&launch.manifest().unwrap()).unwrap();
    assert_eq!(manifest["draft"], "native-dspark");
    assert_eq!(manifest["mock"], true);
    let app = Gateway::from_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        launch,
        Some("alias".into()),
    )
    .unwrap()
    .router();
    let completion = "abcabcabc</think>ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">7</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let mut req = json!({"model":"alias","messages":[{"role":"user","content":"p".repeat(600)},{"role":"assistant","content":"prior"},{"role":"user","content":completion}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"max_tokens":400});
    let result = api(&app, CHAT, "first", req.clone(), 200).await;
    let msg = &result["choices"][0]["message"];
    assert_eq!(msg["reasoning_content"], "abcabcabc");
    assert_eq!(msg["content"], "ok");
    assert_eq!(msg["tool_calls"][0]["function"]["arguments"], r#"{"n": 7}"#);
    assert_eq!(result["choices"][0]["finish_reason"], "tool_calls");
    let t = &result["timings"];
    let n = t["draft_proposed_tokens"].as_u64().unwrap();
    let a = t["draft_accepted_tokens"].as_u64().unwrap();
    assert!(n >= a && a > 0, "{t}");
    req["stream"] = json!(true);
    let events = sse(&app, CHAT, req).await;
    for key in ["reasoning_content", "content"] {
        assert_eq!(
            events
                .iter()
                .filter_map(|e| e["choices"][0]["delta"][key].as_str())
                .collect::<String>(),
            msg[key]
        );
    }
    assert!(
        events
            .iter()
            .any(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]
                == msg["tool_calls"][0]["function"])
    );
    assert!(
        events
            .iter()
            .any(|e| e["choices"][0]["finish_reason"] == "tool_calls")
    );
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_cache_hits_total 1\n"), "{metrics}");
    let sampled = api(
        &app,
        CHAT,
        "first",
        json!({"model":"alias","messages":[{"role":"user","content":"hello"}],
            "temperature":0.6,"top_p":0.95,"min_p":0.1,"repetition_penalty":1.1,
            "frequency_penalty":0.5,"presence_penalty":-0.5,"logprobs":true,
            "top_logprobs":2,"max_tokens":8,"thinking":false}),
        200,
    )
    .await;
    let score = &sampled["choices"][0]["logprobs"]["content"][0];
    assert!(score["logprob"].is_number(), "{sampled}");
    assert!(score["top_logprobs"][0]["logprob"].is_number(), "{sampled}");
    let text = api(
        &app,
        TEXT,
        "first",
        json!({"model":"alias","prompt":"hello","logprobs":2,"max_tokens":8,
            "min_p":0.1,"presence_penalty":0.5,"frequency_penalty":0.2,"repetition_penalty":1.1}),
        200,
    )
    .await;
    let logs = &text["choices"][0]["logprobs"];
    assert!(logs["token_logprobs"][0].is_number(), "{text}");
    assert!(logs["top_logprobs"][0].is_object(), "{text}");
}

#[tokio::test]
async fn queue_timeout_waits_for_slot_release_times_out_and_aborts_on_drain() {
    use std::time::{Duration, Instant};

    // 1. Timeout expires -> 429; slot released before timeout -> 200.
    let gw = Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        1,
        Bounds::default(),
    )
    .unwrap();
    gw.set_queue_timeout(Duration::from_millis(150));
    let app = gw.clone().router();
    let hold_req = json!({"model":MOCK_MODEL,"stream":true,"prompt":"hold slot"});
    let held = send(&app, TEXT, "first", hold_req.clone()).await;
    assert_eq!(held.status(), 200);

    let t0 = Instant::now();
    api(&app, TEXT, "first", json!({"model":MOCK_MODEL,"prompt":"timeout"}), 429).await;
    assert!(t0.elapsed() >= Duration::from_millis(120));

    gw.set_queue_timeout(Duration::from_secs(3));
    let app_wait = app.clone();
    let waiter = tokio::spawn(async move {
        api(&app_wait, TEXT, "first", json!({"model":MOCK_MODEL,"prompt":"after release"}), 200).await
    });
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(held);
    let body = waiter.await.unwrap();
    assert_eq!(body["choices"][0]["text"], "after release");

    // 2. Client disconnect while queued drops waiting_queue_depth back to 0.
    let held2 = send(&app, TEXT, "first", hold_req.clone()).await;
    assert_eq!(held2.status(), 200);
    let app_cancel = app.clone();
    let dropped = tokio::spawn(async move {
        let _ = send(&app_cancel, TEXT, "first", json!({"model":MOCK_MODEL,"prompt":"cancel me"})).await;
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    dropped.abort();
    let _ = dropped.await;
    tokio::time::sleep(Duration::from_millis(40)).await;
    let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
    assert!(metrics.contains("hdlab_queue_depth 0\n"), "{metrics}");

    // 3. Drain while queued aborts waiting request immediately with 503.
    let app_drain = app.clone();
    let t_drain = Instant::now();
    let drain_waiter = tokio::spawn(async move {
        send(&app_drain, TEXT, "first", json!({"model":MOCK_MODEL,"prompt":"drain me"})).await
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    gw.begin_drain();
    let resp = drain_waiter.await.unwrap();
    assert_eq!(resp.status(), 503);
    assert!(t_drain.elapsed() < Duration::from_secs(1));
    drop(held2);
}

#[test]
fn queue_timeout_does_not_starve_small_blocking_pool() {
    use std::time::Duration;

    // Deliberately tiny blocking pool (4 threads) with 12 concurrent waiters:
    // sleeping inside spawn_blocking would starve stream completion and slot release.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let gw = Gateway::mock(
            Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
            &["first"],
            1,
            1,
            Bounds::default(),
        )
        .unwrap();
        gw.set_queue_timeout(Duration::from_secs(5));
        let app = gw.router();
        let held = send(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"stream":true,"prompt":"occupy"}),
        )
        .await;
        assert_eq!(held.status(), 200);

        let mut waiters = Vec::new();
        for i in 0..12 {
            let app_i = app.clone();
            waiters.push(tokio::spawn(async move {
                api(
                    &app_i,
                    TEXT,
                    "first",
                    json!({"model":MOCK_MODEL,"prompt":format!("ok_{i}")}),
                    200,
                )
                .await
            }));
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        // Consume and finish the active stream while all 12 waiters are queued.
        let text = raw(held, 200).await;
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
        for (i, handle) in waiters.into_iter().enumerate() {
            let out = tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .expect("waiter stalled due to blocking-pool starvation")
                .unwrap();
            assert_eq!(out["choices"][0]["text"], format!("ok_{i}"));
        }
    });
}

#[test]
fn queue_timeout_bounds_wait_when_blocking_pool_saturated() {
    use std::time::{Duration, Instant};

    // Only 2 blocking threads, both saturated by slow/unread SSE streams whose
    // 16-frame mpsc channels fill up. A new request with a short queue_timeout
    // must still receive HTTP 429 within its deadline instead of hanging.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let gw = Gateway::mock(
            Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
            &["first"],
            2,
            1,
            Bounds::default(),
        )
        .unwrap();
        gw.set_queue_timeout(Duration::from_millis(150));
        let app = gw.router();

        use futures::StreamExt;

        // Start 2 streaming requests with >16 tokens, then poll 1 frame from each
        // lazy SseStream so both blocking producers actually launch, fill their
        // 16-frame mpsc channels, and saturate both blocking-pool threads.
        let prompt = "a b c d e f g h i j k l m n o p q r s t u v w x y z";
        let held1 = send(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"stream":true,"prompt":prompt,"max_tokens":64}),
        )
        .await;
        assert_eq!(held1.status(), 200);
        let held2 = send(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"stream":true,"prompt":prompt,"max_tokens":64}),
        )
        .await;
        assert_eq!(held2.status(), 200);

        let mut stream1 = held1.into_body().into_data_stream();
        let mut stream2 = held2.into_body().into_data_stream();
        let first1 = stream1.next().await.expect("stream1 first chunk").unwrap();
        let first2 = stream2.next().await.expect("stream2 first chunk").unwrap();

        // Confirm both blocking threads are genuinely saturated by the unread streams.
        let mut saturated = false;
        for _ in 0..20 {
            let mut probe = tokio::task::spawn_blocking(|| ());
            if tokio::time::timeout(Duration::from_millis(25), &mut probe)
                .await
                .is_err()
            {
                probe.abort();
                saturated = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(saturated, "blocking pool was not saturated by slow SSE streams");

        let started = Instant::now();
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            send(
                &app,
                TEXT,
                "first",
                json!({"model":MOCK_MODEL,"prompt":"must_timeout"}),
            ),
        )
        .await
        .expect("admission hung while blocking pool was saturated");
        assert_eq!(resp.status(), 429);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "429 took too long under blocking-pool saturation: {:?}",
            started.elapsed()
        );

        // Drain both slow streams and confirm clean recovery of FULL 2/2 capacity.
        let drain = |first: axum::body::Bytes,
                     mut s: axum::body::BodyDataStream| async move {
            let mut out = first.to_vec();
            while let Some(chunk) = s.next().await {
                out.extend_from_slice(&chunk.unwrap());
            }
            String::from_utf8(out).unwrap()
        };
        let text1 = drain(first1, stream1).await;
        let text2 = drain(first2, stream2).await;
        assert!(text1.ends_with("data: [DONE]\n\n"), "{text1}");
        assert!(text2.ends_with("data: [DONE]\n\n"), "{text2}");
        // Verify FULL configured capacity (2/2 concurrent slots) recovered cleanly.
        let rec1 = send(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"stream":true,"prompt":"rec_one"}),
        )
        .await;
        assert_eq!(rec1.status(), 200);
        let rec2 = send(
            &app,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"stream":true,"prompt":"rec_two"}),
        )
        .await;
        assert_eq!(rec2.status(), 200);
        let r1 = tokio::time::timeout(Duration::from_secs(5), raw(rec1, 200))
            .await
            .expect("replica 1 did not recover");
        let r2 = tokio::time::timeout(Duration::from_secs(5), raw(rec2, 200))
            .await
            .expect("replica 2 did not recover");
        let join_sse = |body: &str| -> String {
            body.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|&d| d != "[DONE]")
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter_map(|v| v["choices"][0]["text"].as_str().map(str::to_owned))
                .collect()
        };
        assert_eq!(join_sse(&r1), "rec_one");
        assert!(r1.ends_with("data: [DONE]\n\n"), "{r1}");
        assert_eq!(join_sse(&r2), "rec_two");
        assert!(r2.ends_with("data: [DONE]\n\n"), "{r2}");
    });
}

#[tokio::test]
async fn queue_saturation_and_cancel_notification_and_multi_tool_required() {
    use std::time::{Duration, Instant};

    // 1. Saturation beyond admit_queue capacity (16 for 1-slot gateway) fails fast with 429.
    let gw = Gateway::mock(
        Path::new(env!("CARGO_BIN_EXE_hdlab-serve")),
        &["first"],
        1,
        1,
        Bounds::default(),
    )
    .unwrap();
    gw.set_queue_timeout(Duration::from_secs(5));
    let app = gw.clone().router();
    let held = send(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"stream":true,"prompt":"hold"}),
    )
    .await;
    assert_eq!(held.status(), 200);

    let mut queued = Vec::new();
    for i in 0..16 {
        let app_i = app.clone();
        queued.push(tokio::spawn(async move {
            send(
                &app_i,
                TEXT,
                "first",
                json!({"model":MOCK_MODEL,"prompt":format!("q_{i}")}),
            )
            .await
        }));
    }
    // Wait briefly until all 16 queue permits are held.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let metrics = raw(send(&app, "/metrics", "", Value::Null).await, 200).await;
        if metrics.contains("hdlab_queue_depth 16\n") || Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let t_over = Instant::now();
    api(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"prompt":"overflow"}),
        429,
    )
    .await;
    assert!(
        t_over.elapsed() < Duration::from_millis(500),
        "queue overflow should fail fast"
    );
    for h in queued {
        h.abort();
        let _ = h.await;
    }
    drop(held);
    tokio::time::sleep(Duration::from_millis(60)).await;

    // 2. Normal completion (`publish`) and cancellation (`Generation::drop`) both wake
    // queued waiters via `admit_notify` without waiting for the 50ms polling fallback.
    gw.set_queue_timeout(Duration::from_millis(35));
    let held_done = send(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"stream":true,"prompt":"complete_me"}),
    )
    .await;
    assert_eq!(held_done.status(), 200);
    let app_done = app.clone();
    let waiter_done = tokio::spawn(async move {
        api(
            &app_done,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":"after_publish"}),
            200,
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(5)).await;
    let finished = raw(held_done, 200).await;
    assert!(finished.ends_with("data: [DONE]\n\n"), "{finished}");
    let body_done = waiter_done.await.unwrap();
    assert_eq!(body_done["choices"][0]["text"], "after_publish");

    gw.set_queue_timeout(Duration::from_millis(40));
    let held2 = send(
        &app,
        TEXT,
        "first",
        json!({"model":MOCK_MODEL,"stream":true,"prompt":"hold2"}),
    )
    .await;
    assert_eq!(held2.status(), 200);
    let app_w = app.clone();
    let waiter = tokio::spawn(async move {
        api(
            &app_w,
            TEXT,
            "first",
            json!({"model":MOCK_MODEL,"prompt":"woke_fast"}),
            200,
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(5)).await;
    drop(held2);
    let body = waiter.await.unwrap();
    assert_eq!(body["choices"][0]["text"], "woke_fast");

    // 3. Multi-tool `tool_choice: "required"` unwraps the discriminated envelope and
    // can emit the 2nd declared tool in both buffered and streaming responses.
    let two_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "lookup_box",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "book_flight",
                "parameters": {
                    "type": "object",
                    "properties": {"dest": {"type": "string"}},
                    "required": ["dest"],
                    "additionalProperties": false
                }
            }
        }
    ]);
    let envelope = r#"{"name":"book_flight","arguments":{"dest":"Seoul"}}"#;
    let buf = api(
        &app,
        CHAT,
        "first",
        json!({
            "model": MOCK_MODEL,
            "messages": [{"role": "user", "content": envelope}],
            "tools": two_tools,
            "tool_choice": "required",
            "max_tokens": 128
        }),
        200,
    )
    .await;
    assert_eq!(buf["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        buf["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "book_flight"
    );
    let args: Value = serde_json::from_str(
        buf["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args, json!({"dest": "Seoul"}));

    let sse = raw(
        send(
            &app,
            CHAT,
            "first",
            json!({
                "model": MOCK_MODEL,
                "messages": [{"role": "user", "content": envelope}],
                "tools": two_tools,
                "tool_choice": "required",
                "stream": true,
                "max_tokens": 128
            }),
        )
        .await,
        200,
    )
    .await;
    assert!(sse.contains("\"name\":\"book_flight\""), "{sse}");
    assert!(sse.contains("Seoul"), "{sse}");
    assert!(sse.contains("\"finish_reason\":\"tool_calls\""), "{sse}");
}
