#![deny(warnings)]
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{
    launch::{Launch, PrefixCacheMode},
    planner::{Profile, parse_kv_tokens, parse_vram_bytes},
    state::{ExecMode, Execution, KvFormat},
};
use hdlab_serve::{Gateway, vision::Bounds};
use std::{path::PathBuf, time::Duration};

struct Options {
    loras: Vec<String>,
    launch: Launch,
    model: Option<String>,
    keys: Vec<String>,
    replicas: usize,
    listen: String,
    env_overrides: Vec<(&'static str, Option<String>)>,
}
impl Options {
    fn usage() -> &'static str {
        "\
Usage: hdlab-serve --profile FILE --checkpoint DIR [OPTIONS]

Core & Sizing:
  --profile FILE                     Model profile TOML
  --checkpoint DIR                   Model checkpoint directory
  --max-vram SIZE                    GPU VRAM cap (e.g. 8g, 16g, 7190m, or max; alias: --vram)
  --context SIZE                     Total shared KV pool cap (e.g. 64k, 128k, 256k, 512k, 1m, or max; aliases: --ctx, --max-kv-tokens)
  --max-model-len SIZE               Per-request max context cap (e.g. 32k, 128k, 256k, 512k, 1m, or max; alias: --max-req-ctx)
  --slots N                          Concurrent active request slots (1..=256)
  --replicas N                       Worker replicas to launch (1..=16, default: 1)
  --exec-mode MODE                   strict | fast
  --kv-format FMT                    KV cache format (rht_int8_kv | bf16)
  --chunk-tokens N                   Prefill chunk size in tokens (multiple of 64, 64..=16384)
  --guard-bytes SIZE                 Reserved VRAM guard headroom (e.g. 512m, 1g)
  --min-free-kv-pct PCT              Min free KV % to admit new requests (0..=100)
  --min-free-kv-pct-long-ctx PCT     Min free KV % to admit long-context requests (0..=100)
  --long-context-tokens SIZE         Token threshold for long-context watermark (default: 30000)
  --mixed-prefill-budget-ms MS       Mixed prefill latency budget in ms (>= 1)
  --host-embed / --no-host-embed     Keep BF16 embedding table in host RAM vs GPU VRAM
  --graph / --no-graph               Enable or disable CUDA Graph decode & draft capture

Speculative Decoding (Drafter):
  --drafter DIR                      Drafter checkpoint directory (enables DFlash-2 on Glimmer)
  --no-draft                         Disable speculative decoding
  --draft-k N|auto                   Fixed draft depth (1..=15) or auto GPU-adaptive depth
  --draft-tree SPEC                  Draft tree layout (auto, ddtree, 4,2,1, 7,2,1,1, 11,2,1,1, linear)
  --draft-max-active N               Max active requests for drafting (0 = bypass, 1..=256)
  --draft-auto-gate / --no-draft-auto-gate  Enable/disable adaptive draft auto-gating
  --draft-verify-row-budget N        Max verification rows per batch (0 = unlimited)
  --draft-confidence F               Per-token draft confidence cutoff (0.0..=1.0)
  --draft-temp-scale F               Drafter sampling temperature scale (> 0.0)
  --draft-host-codebook / --no-draft-host-codebook  Keep DFlash-2 codebooks in host RAM vs GPU VRAM

Prefix Cache & Offload:
  --prefix-cache MODE                Prefix cache mode (off | vram | vram+ram | ram)
  --prefix-cache-budget SIZE         Host RAM prefix-cache budget (e.g. 8g, 16g, 0 to disable)
  --prefix-cache-step TOKENS         Intermediate VRAM checkpoint cadence (0/off or >= 64)
  --prefix-cache-idle-ttl SECS       Idle checkpoint TTL in seconds (0 = disabled)
  --prefix-cache-ancestor-ttl SECS   Linear ancestor checkpoint TTL in seconds (0 = disabled)
  --vram-state-offload / --no-vram-state-offload  Enable/disable host-RAM SWA state offload
  --max-pin-ttl SECS                 Max admin /v1/admin/kv/pin TTL in seconds (default: 3600)

Vision:
  --vision DIR                       Enable vision sidecar directory
  --no-vision                        Disable vision sidecar
  --vision-mode MODE                 auto | streaming | resident
  --max-image-tiles N                Max vision tiles per request
  --max-vision-pixels N              Max vision pixels per request
  --max-images N                     Max images per HTTP request (1..=256, default: 16)

Generation & Sampling Defaults (used when request omits field):
  --default-max-tokens N             Fallback max_tokens (0 = remaining context; default: 4096 live)
  --default-reasoning-effort MODE    off | low | medium | high | xhigh
  --thinking-budget N                Default thinking token cap (0 = unlimited)
  --default-temperature F            Fallback temperature (>= 0.0, default: 0.0)
  --default-top-p F                  Fallback top_p (0.0 < p <= 1.0, default: 1.0)
  --default-min-p F                  Fallback min_p (0.0..=1.0, default: 0.0)
  --default-top-k N                  Fallback top_k (default: 0)
  --default-repetition-penalty F     Fallback repetition_penalty (> 0.0, default: 1.0)
  --max-stops N                      Max stop strings per request (1..=64, default: 4)

Server, Security & Timeouts:
  --listen ADDR                      Bind address (default: 127.0.0.1:8080 or HDLAB_LISTEN)
  --model NAME                       Served OpenAI model alias
  --api-key KEY                      Bearer API key (repeatable; or HDLAB_API_KEY / HDLAB_API_KEYS)
  --cors-origin ORIGIN               CORS Access-Control-Allow-Origin (*, off, or explicit origin)
  --max-body-mib N                   Max HTTP JSON body size in MiB (1..=2048, default: 64)
  --queue-timeout SECS               Slot admission wait timeout in seconds (0..=3600, default: 2)
  --worker-timeout SECS              Live worker RPC timeout in seconds (5..=86400, default: 120)
  --boot-timeout SECS                Worker startup timeout in seconds (5..=86400, default: 900)
  --load-threads N                   Checkpoint loader CPU threads (1..=256)
  --lora SPEC                        LoRA adapter spec (repeatable)
  --mock                             Run offline mock worker (requires --api-key)
  --self-test                        Run two-replica mock smoke test
  -h, --help                         Show this help message"
    }
    fn wants_help(args: &[String]) -> bool {
        let mut iter = args.iter();
        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "-h" | "--help" => return true,
                "--mock"
                | "--self-test"
                | "--no-draft"
                | "--no-vision"
                | "--host-embed"
                | "--no-host-embed"
                | "--graph"
                | "--no-graph"
                | "--vram-state-offload"
                | "--no-vram-state-offload"
                | "--draft-auto-gate"
                | "--no-draft-auto-gate"
                | "--draft-host-codebook"
                | "--no-draft-host-codebook" => {}
                "--lora"
                | "--profile"
                | "--checkpoint"
                | "--context"
                | "--ctx"
                | "--max-kv-tokens"
                | "--max-model-len"
                | "--max-req-ctx"
                | "--max-vram"
                | "--vram"
                | "--slots"
                | "--replicas"
                | "--kv-format"
                | "--chunk-tokens"
                | "--guard-bytes"
                | "--min-free-kv-pct"
                | "--min-free-kv-pct-long-ctx"
                | "--long-context-tokens"
                | "--mixed-prefill-budget-ms"
                | "--drafter"
                | "--draft-k"
                | "--draft-tree"
                | "--draft-max-active"
                | "--draft-verify-row-budget"
                | "--draft-confidence"
                | "--draft-temp-scale"
                | "--prefix-cache"
                | "--prefix-cache-budget"
                | "--prefix-cache-step"
                | "--prefix-cache-idle-ttl"
                | "--prefix-cache-ancestor-ttl"
                | "--max-pin-ttl"
                | "--vision"
                | "--vision-mode"
                | "--max-image-tiles"
                | "--max-vision-pixels"
                | "--max-images"
                | "--default-max-tokens"
                | "--default-reasoning-effort"
                | "--thinking-budget"
                | "--default-temperature"
                | "--default-top-p"
                | "--default-min-p"
                | "--default-top-k"
                | "--default-repetition-penalty"
                | "--max-stops"
                | "--listen"
                | "--model"
                | "--api-key"
                | "--cors-origin"
                | "--max-body-mib"
                | "--queue-timeout"
                | "--worker-timeout"
                | "--boot-timeout"
                | "--load-threads"
                | "--exec-mode" => {
                    let _ = iter.next();
                }
                _ => {}
            }
        }
        false
    }
    fn parse(args: &[String]) -> Result<Self> {
        let mut loras = Vec::new();
        let mut mock = false;
        let mut profile = None;
        let mut checkpoint = None;
        let mut context = None;
        let mut max_model_len = None;
        let mut max_vram = None;
        let mut slots: Option<u32> = None;
        let mut replicas: usize = 1;
        let mut kv_format: Option<KvFormat> = None;
        let mut chunk_tokens: Option<u32> = None;
        let mut guard_bytes: Option<u64> = None;
        let mut min_free_kv_pct_new: Option<u8> = None;
        let mut min_free_kv_pct_long_ctx: Option<u8> = None;
        let mut long_context_tokens: Option<u64> = None;
        let mut drafter: Option<Option<String>> = None;
        let mut draft_k: Option<Option<u32>> = None;
        let mut draft_tree: Option<Option<String>> = None;
        let mut draft_max_active: Option<u32> = None;
        let mut draft_verify_row_budget: Option<u32> = None;
        let mut draft_confidence: Option<f32> = None;
        let mut prefix_cache: Option<PrefixCacheMode> = None;
        let mut prefix_cache_budget: Option<u64> = None;
        let mut prefix_cache_step: Option<u64> = None;
        let mut prefix_cache_idle_ttl: Option<u64> = None;
        let mut prefix_cache_ancestor_ttl: Option<u64> = None;
        let mut vision: Option<Option<String>> = None;
        let mut max_image_tiles: Option<u32> = None;
        let mut max_vision_pixels: Option<u32> = None;
        let mut host_embed: Option<bool> = None;
        let mut graph: Option<bool> = None;
        let mut model = None;
        let mut keys: Vec<String> = Vec::new();
        let mut listen =
            std::env::var("HDLAB_LISTEN").unwrap_or_else(|_| "127.0.0.1:8080".to_string());
        let mut mode = None;
        let mut env_overrides: Vec<(&'static str, Option<String>)> = Vec::new();
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--mock" => {
                    mock = true;
                    continue;
                }
                "--no-draft" => {
                    drafter = Some(None);
                    continue;
                }
                "--no-vision" => {
                    vision = Some(None);
                    continue;
                }
                "--host-embed" => {
                    host_embed = Some(true);
                    continue;
                }
                "--no-host-embed" => {
                    host_embed = Some(false);
                    continue;
                }
                "--graph" => {
                    graph = Some(true);
                    continue;
                }
                "--no-graph" => {
                    graph = Some(false);
                    continue;
                }
                "--vram-state-offload" => {
                    env_overrides.push(("HDLAB_VRAM_STATE_OFFLOAD", Some("1".into())));
                    continue;
                }
                "--no-vram-state-offload" => {
                    env_overrides.push(("HDLAB_VRAM_STATE_OFFLOAD", Some("0".into())));
                    continue;
                }
                "--draft-auto-gate" => {
                    env_overrides.push(("HDLAB_DRAFT_AUTO_GATE", Some("1".into())));
                    continue;
                }
                "--no-draft-auto-gate" => {
                    env_overrides.push(("HDLAB_DRAFT_AUTO_GATE", Some("0".into())));
                    continue;
                }
                "--draft-host-codebook" => {
                    env_overrides.push(("HDLAB_DFLASH2_HOST_CODEBOOK", Some("1".into())));
                    continue;
                }
                "--no-draft-host-codebook" => {
                    env_overrides.push(("HDLAB_DFLASH2_HOST_CODEBOOK", Some("0".into())));
                    continue;
                }
                _ => {}
            }
            let value = args
                .next()
                .with_context(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--lora" => {
                    ensure!(!value.contains(','));
                    loras.push(value.clone())
                }
                "--profile" => profile = Some(Profile::load(&std::fs::read_to_string(value)?)?),
                "--checkpoint" => checkpoint = Some(PathBuf::from(value)),
                "--context" | "--ctx" | "--max-kv-tokens" => {
                    context = Some(parse_kv_tokens(value)?);
                }
                "--max-model-len" | "--max-req-ctx" => {
                    max_model_len = Some(parse_kv_tokens(value)?);
                }
                "--max-vram" | "--vram" => {
                    max_vram = Some(parse_vram_bytes(value)?);
                }
                "--slots" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --slots {value:?}"))?;
                    ensure!((1..=256).contains(&n), "--slots must be between 1 and 256");
                    slots = Some(n);
                }
                "--replicas" => {
                    let n: usize = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --replicas {value:?}"))?;
                    ensure!(
                        (1..=16).contains(&n),
                        "--replicas must be between 1 and 16"
                    );
                    replicas = n;
                }
                "--kv-format" => {
                    let v = value.trim().to_ascii_lowercase();
                    kv_format = Some(match v.as_str() {
                        "rht_int8_kv" | "rhtint8kv" | "rht_int8" | "int8" => KvFormat::RhtInt8Kv,
                        "bf16" => KvFormat::Bf16,
                        _ => bail!("expected --kv-format rht_int8_kv|bf16"),
                    });
                }
                "--chunk-tokens" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --chunk-tokens {value:?}"))?;
                    ensure!(
                        (64..=16_384).contains(&n) && n.is_multiple_of(64),
                        "--chunk-tokens must be a multiple of 64 in 64..=16384"
                    );
                    chunk_tokens = Some(n);
                }
                "--guard-bytes" => {
                    let bytes = parse_vram_bytes(value)?;
                    guard_bytes = Some(bytes);
                }
                "--min-free-kv-pct" => {
                    let pct: u8 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --min-free-kv-pct {value:?}"))?;
                    ensure!(pct <= 100, "--min-free-kv-pct must be 0..=100");
                    min_free_kv_pct_new = Some(pct);
                }
                "--min-free-kv-pct-long-ctx" => {
                    let pct: u8 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --min-free-kv-pct-long-ctx {value:?}"))?;
                    ensure!(pct <= 100, "--min-free-kv-pct-long-ctx must be 0..=100");
                    min_free_kv_pct_long_ctx = Some(pct);
                }
                "--long-context-tokens" => {
                    let n = parse_kv_tokens(value)?;
                    ensure!(n >= 64, "--long-context-tokens must be >= 64");
                    long_context_tokens = Some(n);
                    env_overrides.push(("HDLAB_LONG_CONTEXT_TOKENS", Some(n.to_string())));
                }
                "--mixed-prefill-budget-ms" => {
                    let ms: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --mixed-prefill-budget-ms {value:?}"))?;
                    ensure!(ms >= 1, "--mixed-prefill-budget-ms must be >= 1");
                    env_overrides.push(("HDLAB_MIXED_PREFILL_BUDGET_MS", Some(ms.to_string())));
                }
                "--drafter" => {
                    ensure!(!value.trim().is_empty(), "empty --drafter path");
                    drafter = Some(Some(value.clone()));
                }
                "--draft-k" => {
                    let v = value.trim();
                    if v.eq_ignore_ascii_case("auto") {
                        draft_k = Some(None);
                    } else {
                        let k: u32 = v
                            .parse()
                            .with_context(|| format!("invalid --draft-k {value:?}"))?;
                        ensure!((1..=15).contains(&k), "--draft-k must be 1..=15 or auto");
                        draft_k = Some(Some(k));
                    }
                }
                "--draft-tree" => {
                    let v = value.trim();
                    if v.eq_ignore_ascii_case("auto") {
                        draft_tree = Some(None);
                    } else {
                        draft_tree = Some(Some(v.to_string()));
                    }
                }
                "--draft-max-active" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --draft-max-active {value:?}"))?;
                    ensure!(n <= 256, "--draft-max-active must be 0..=256");
                    draft_max_active = Some(n);
                }
                "--draft-verify-row-budget" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --draft-verify-row-budget {value:?}"))?;
                    draft_verify_row_budget = Some(n);
                    env_overrides.push(("HDLAB_DRAFT_VERIFY_ROW_BUDGET", Some(n.to_string())));
                }
                "--draft-confidence" => {
                    let c: f32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --draft-confidence {value:?}"))?;
                    ensure!(
                        c.is_finite() && (0.0..=1.0).contains(&c),
                        "--draft-confidence must be in 0.0..=1.0"
                    );
                    draft_confidence = Some(c);
                }
                "--draft-temp-scale" => {
                    let s: f32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --draft-temp-scale {value:?}"))?;
                    ensure!(
                        s.is_finite() && s > 0.0,
                        "--draft-temp-scale must be > 0.0"
                    );
                    env_overrides.push(("HDLAB_GLIMMER_DRAFT_TEMP_SCALE", Some(s.to_string())));
                }
                "--prefix-cache" => {
                    let v = value.trim().to_ascii_lowercase();
                    let parsed = match v.as_str() {
                        "off" | "none" | "0" => PrefixCacheMode::Off,
                        "vram" => PrefixCacheMode::Vram,
                        "vram+ram" | "vram_ram" => PrefixCacheMode::VramRam,
                        "ram" => PrefixCacheMode::Ram,
                        _ => bail!("expected --prefix-cache off|vram|vram+ram|ram"),
                    };
                    prefix_cache = Some(parsed);
                    env_overrides.push(("HDLAB_PREFIX_CACHE_MODE", Some(parsed.as_str().to_string())));
                }
                "--prefix-cache-budget" => {
                    let bytes = parse_vram_bytes(value)?;
                    prefix_cache_budget = Some(bytes);
                    let mib = bytes >> 20;
                    env_overrides.push(("HDLAB_CHECKPOINT_BUDGET_MIB", Some(mib.to_string())));
                }
                "--prefix-cache-step" => {
                    let v = value.trim().to_ascii_lowercase();
                    let step = if matches!(v.as_str(), "0" | "off" | "none") {
                        0
                    } else {
                        let n = parse_kv_tokens(&v)?;
                        ensure!(n >= 64, "--prefix-cache-step must be 0/off or >= 64");
                        n
                    };
                    prefix_cache_step = Some(step);
                    env_overrides.push(("HDLAB_PREFIX_CACHE_STEP", Some(step.to_string())));
                }
                "--prefix-cache-idle-ttl" => {
                    let secs: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --prefix-cache-idle-ttl {value:?}"))?;
                    prefix_cache_idle_ttl = Some(secs);
                    env_overrides.push(("HDLAB_CHECKPOINT_IDLE_TTL_SECS", Some(secs.to_string())));
                }
                "--prefix-cache-ancestor-ttl" => {
                    let secs: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --prefix-cache-ancestor-ttl {value:?}"))?;
                    prefix_cache_ancestor_ttl = Some(secs);
                    env_overrides.push((
                        "HDLAB_CHECKPOINT_ANCESTOR_TTL_SECS",
                        Some(secs.to_string()),
                    ));
                }
                "--max-pin-ttl" => {
                    let secs: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-pin-ttl {value:?}"))?;
                    ensure!(secs >= 1, "--max-pin-ttl must be >= 1");
                    env_overrides.push(("HDLAB_MAX_PIN_TTL_SECS", Some(secs.to_string())));
                }
                "--vision" => {
                    ensure!(!value.trim().is_empty(), "empty --vision path");
                    vision = Some(Some(value.clone()));
                }
                "--vision-mode" => {
                    let v = value.trim().to_ascii_lowercase();
                    ensure!(
                        matches!(v.as_str(), "auto" | "streaming" | "resident"),
                        "expected --vision-mode auto|streaming|resident"
                    );
                    env_overrides.push(("HDLAB_GLIMMER_VISION_MODE", Some(v)));
                }
                "--max-image-tiles" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-image-tiles {value:?}"))?;
                    max_image_tiles = Some(n);
                }
                "--max-vision-pixels" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-vision-pixels {value:?}"))?;
                    max_vision_pixels = Some(n);
                }
                "--max-images" => {
                    let n: usize = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-images {value:?}"))?;
                    ensure!((1..=256).contains(&n), "--max-images must be 1..=256");
                    env_overrides.push(("HDLAB_MAX_IMAGES", Some(n.to_string())));
                }
                "--max-stops" => {
                    let n: usize = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-stops {value:?}"))?;
                    ensure!((1..=64).contains(&n), "--max-stops must be 1..=64");
                    env_overrides.push(("HDLAB_MAX_STOP_SEQUENCES", Some(n.to_string())));
                }
                "--default-max-tokens" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --default-max-tokens {value:?}"))?;
                    env_overrides.push(("HDLAB_DEFAULT_MAX_TOKENS", Some(n.to_string())));
                }
                "--default-reasoning-effort" => {
                    let v = value.trim().to_ascii_lowercase();
                    ensure!(
                        matches!(v.as_str(), "off" | "low" | "medium" | "high" | "xhigh"),
                        "expected --default-reasoning-effort off|low|medium|high|xhigh"
                    );
                    env_overrides.push(("HDLAB_DEFAULT_REASONING_EFFORT", Some(v)));
                }
                "--thinking-budget" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --thinking-budget {value:?}"))?;
                    env_overrides.push(("HDLAB_THINKING_BUDGET", Some(n.to_string())));
                }
                "--default-temperature" => {
                    let t: f32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --default-temperature {value:?}"))?;
                    ensure!(
                        t.is_finite() && t >= 0.0,
                        "--default-temperature must be >= 0.0"
                    );
                    env_overrides.push(("HDLAB_DEFAULT_TEMPERATURE", Some(t.to_string())));
                }
                "--default-top-p" => {
                    let p: f32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --default-top-p {value:?}"))?;
                    ensure!(
                        p.is_finite() && p > 0.0 && p <= 1.0,
                        "--default-top-p must be in (0.0, 1.0]"
                    );
                    env_overrides.push(("HDLAB_DEFAULT_TOP_P", Some(p.to_string())));
                }
                "--default-min-p" => {
                    let p: f32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --default-min-p {value:?}"))?;
                    ensure!(
                        p.is_finite() && (0.0..=1.0).contains(&p),
                        "--default-min-p must be in 0.0..=1.0"
                    );
                    env_overrides.push(("HDLAB_DEFAULT_MIN_P", Some(p.to_string())));
                }
                "--default-top-k" => {
                    let k: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --default-top-k {value:?}"))?;
                    env_overrides.push(("HDLAB_DEFAULT_TOP_K", Some(k.to_string())));
                }
                "--default-repetition-penalty" => {
                    let p: f32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --default-repetition-penalty {value:?}"))?;
                    ensure!(
                        p.is_finite() && p > 0.0,
                        "--default-repetition-penalty must be > 0.0"
                    );
                    env_overrides.push(("HDLAB_DEFAULT_REPETITION_PENALTY", Some(p.to_string())));
                }
                "--cors-origin" => {
                    ensure!(!value.trim().is_empty(), "empty --cors-origin");
                    env_overrides.push(("HDLAB_CORS_ORIGIN", Some(value.trim().to_string())));
                }
                "--max-body-mib" => {
                    let n: usize = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-body-mib {value:?}"))?;
                    ensure!((1..=2048).contains(&n), "--max-body-mib must be 1..=2048");
                    env_overrides.push(("HDLAB_MAX_BODY_MIB", Some(n.to_string())));
                }
                "--queue-timeout" => {
                    let secs: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --queue-timeout {value:?}"))?;
                    ensure!(secs <= 3600, "--queue-timeout must be 0..=3600");
                    env_overrides.push(("HDLAB_QUEUE_TIMEOUT_SECS", Some(secs.to_string())));
                }
                "--worker-timeout" => {
                    let secs: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --worker-timeout {value:?}"))?;
                    ensure!(
                        (5..=86_400).contains(&secs),
                        "--worker-timeout must be 5..=86400"
                    );
                    env_overrides.push(("HDLAB_WORKER_TIMEOUT_SECS", Some(secs.to_string())));
                }
                "--boot-timeout" => {
                    let secs: u64 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --boot-timeout {value:?}"))?;
                    ensure!(
                        (5..=86_400).contains(&secs),
                        "--boot-timeout must be 5..=86400"
                    );
                    env_overrides.push(("HDLAB_BOOT_TIMEOUT_SECS", Some(secs.to_string())));
                }
                "--load-threads" => {
                    let n: usize = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --load-threads {value:?}"))?;
                    ensure!((1..=256).contains(&n), "--load-threads must be 1..=256");
                    env_overrides.push(("HDLAB_LOAD_THREADS", Some(n.to_string())));
                }
                "--listen" => listen = value.clone(),
                "--model" => model = Some(value.clone()),
                "--api-key" => keys.push(value.clone()),
                "--exec-mode" => {
                    mode = Some(match value.as_str() {
                        "strict" => ExecMode::Strict,
                        "fast" => ExecMode::Fast,
                        _ => bail!("expected --exec-mode strict|fast"),
                    })
                }
                _ => bail!("unknown option {flag}"),
            }
        }
        if keys.is_empty() {
            if let Ok(raw) = std::env::var("HDLAB_API_KEYS") {
                for part in raw.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        keys.push(trimmed.to_string());
                    }
                }
            }
            if keys.is_empty()
                && let Ok(single) = std::env::var("HDLAB_API_KEY")
            {
                keys.push(single);
            }
        }
        ensure!(
            !mock || checkpoint.is_none(),
            "--mock conflicts with --checkpoint"
        );
        ensure!(
            !mock
                || (context.is_none()
                    && max_model_len.is_none()
                    && max_vram.is_none()
                    && slots.is_none()
                    && drafter.is_none()
                    && vision.is_none()
                    && kv_format.is_none()
                    && chunk_tokens.is_none()
                    && guard_bytes.is_none()),
            "--mock conflicts with live profile sizing flags"
        );
        ensure!(
            mock || (checkpoint.is_some() && profile.is_some()),
            "supply --profile FILE --checkpoint DIR [--max-vram SIZE] [--context SIZE] [--max-model-len SIZE] [--slots N] [--listen ADDR], --mock or --self-test"
        );
        ensure!(
            !mock || !keys.is_empty(),
            "--mock requires --api-key or HDLAB_API_KEY"
        );
        ensure!(
            keys.iter().all(|k| !k.trim().is_empty()),
            "empty API key"
        );
        let mut launch = if let Some(mut profile) = profile {
            if let Some(mode) = mode {
                profile.execution.exec_mode = mode;
            }
            if let Some(fmt) = kv_format {
                profile.execution.kv_format = fmt;
                profile.execution.draft_kv_format = fmt;
                profile.execution.v_rot_enabled = fmt == KvFormat::RhtInt8Kv;
                if profile.glimmer() {
                    env_overrides.push((
                        "HDLAB_GLIMMER_KV_BF16",
                        if fmt == KvFormat::Bf16 {
                            Some("1".into())
                        } else {
                            None
                        },
                    ));
                }
            }
            if let Some(chunk) = chunk_tokens {
                profile.chunk_tokens = chunk;
                if chunk > 4096 {
                    env_overrides.push(("HDLAB_MAX_PREFILL_CHUNK", Some(chunk.to_string())));
                }
            }
            if let Some(g) = guard_bytes {
                profile.guard_bytes = g;
            }
            if let Some(pct) = min_free_kv_pct_new {
                profile.watermarks.min_free_kv_pct_new = pct;
                if min_free_kv_pct_long_ctx.is_none()
                    && profile.watermarks.min_free_kv_pct_long_ctx > pct
                {
                    profile.watermarks.min_free_kv_pct_long_ctx = pct;
                }
            }
            if let Some(pct) = min_free_kv_pct_long_ctx {
                profile.watermarks.min_free_kv_pct_long_ctx = pct;
            }
            if let Some(long_ctx) = long_context_tokens {
                profile.long_context_tokens = Some(long_ctx);
            }
            if let Some(budget) = prefix_cache_budget {
                profile.checkpoint_budget_bytes = Some(budget);
            }
            if let Some(step) = prefix_cache_step {
                profile.prefix_cache_step = Some(step);
            }
            if let Some(ttl) = prefix_cache_idle_ttl {
                profile.checkpoint_idle_ttl_secs = Some(ttl);
            }
            if let Some(ttl) = prefix_cache_ancestor_ttl {
                profile.checkpoint_ancestor_ttl_secs = Some(ttl);
            }
            if let Some(n) = slots {
                profile.n_active = n;
                profile.n_verify_cap = profile.n_verify_cap.min(n);
                profile.draft_auto_max_active = profile.draft_auto_max_active.min(n);
            }
            if let Some(choice) = drafter {
                match choice {
                    None => {
                        profile.draft = "off".into();
                        profile.drafter_path = None;
                        profile.draft_tree = None;
                        profile.n_verify_cap = 0;
                        profile.draft_verify_row_budget = 0;
                        env_overrides.push(("HDLAB_GLIMMER_DRAFT_DIR", None));
                    }
                    Some(dir) => {
                        if profile.draft == "off" && profile.glimmer() {
                            profile.draft = "dflash2".into();
                            if profile.n_verify_cap == 0 {
                                profile.n_verify_cap = profile.n_active.min(4);
                            }
                        }
                        profile.drafter_path = Some(dir.clone());
                        env_overrides.push(("HDLAB_GLIMMER_DRAFT_DIR", Some(dir)));
                    }
                }
            }
            if let Some(k_choice) = draft_k {
                match k_choice {
                    None => {
                        if profile.draft == "dflash2" {
                            profile.draft_max_k = 15;
                        }
                        env_overrides.push(("HDLAB_DRAFT_K_OVERRIDE", None));
                    }
                    Some(k) => {
                        profile.draft_max_k = k;
                        env_overrides.push(("HDLAB_DRAFT_K_OVERRIDE", Some(k.to_string())));
                    }
                }
            }
            if let Some(tree_choice) = draft_tree {
                match tree_choice {
                    None => {
                        profile.draft_tree = None;
                        env_overrides.push(("HDLAB_GLIMMER_TREE", None));
                    }
                    Some(spec) => {
                        profile.draft_tree = Some(spec.clone());
                        env_overrides.push(("HDLAB_GLIMMER_TREE", Some(spec)));
                    }
                }
            }
            if let Some(max_active) = draft_max_active {
                profile.draft_auto_max_active = max_active.min(profile.n_active);
                env_overrides.push(("HDLAB_DRAFT_MAX_ACTIVE", Some(max_active.to_string())));
            }
            if let Some(rows) = draft_verify_row_budget {
                profile.draft_verify_row_budget = rows;
            }
            if let Some(conf) = draft_confidence {
                profile.draft_confidence_threshold = conf;
            }
            if let Some(choice) = vision {
                match choice {
                    None => {
                        profile.vision = false;
                        profile.vision_path = None;
                        profile.max_vision_pixels = 0;
                        profile.max_image_tiles = 0;
                        env_overrides.push(("HDLAB_GLIMMER_VISION_DIR", None));
                    }
                    Some(dir) => {
                        profile.vision = true;
                        profile.vision_path = Some(dir.clone());
                        if profile.max_vision_pixels == 0 {
                            profile.max_vision_pixels = 16_777_216;
                        }
                        if profile.max_image_tiles == 0 {
                            profile.max_image_tiles = 4_096;
                        }
                        env_overrides.push(("HDLAB_GLIMMER_VISION_DIR", Some(dir)));
                    }
                }
            }
            if let Some(tiles) = max_image_tiles {
                profile.max_image_tiles = tiles;
            }
            if let Some(pixels) = max_vision_pixels {
                profile.max_vision_pixels = pixels;
            }
            if let Some(on) = host_embed {
                let flag = if on { "1" } else { "0" }.to_string();
                env_overrides.push(("HDLAB_GLIMMER_HOST_EMBED", Some(flag)));
            }
            if let Some(on) = graph {
                let flag = if on { "1" } else { "0" }.to_string();
                env_overrides.push(("HDLAB_GLIMMER_GRAPH", Some(flag.clone())));
                env_overrides.push(("HDLAB_GLIMMER_DRAFT_GRAPH", Some(flag.clone())));
                env_overrides.push(("HDLAB_GEMMA4_GRAPH", Some(flag.clone())));
            }
            ensure!(
                !profile.dspark() || checkpoint.is_some(),
                "DSpark requires --checkpoint"
            );
            Launch::Profile {
                profile: Box::new(profile),
                checkpoint,
            }
        } else {
            Launch::Mock(Execution {
                exec_mode: mode.unwrap_or_default(),
                ..Default::default()
            })
        };
        launch.resolve_env_with_full_overrides(context, max_model_len, max_vram)?;
        if let Some(pc_mode) = prefix_cache {
            launch.set_mode(pc_mode);
        }
        Ok(Self {
            launch,
            model,
            keys,
            replicas,
            listen,
            loras,
            env_overrides,
        })
    }
}

fn main() -> Result<()> {
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        // SAFETY: Startup is still single-threaded, before any worker or CUDA calls.
        unsafe { std::env::set_var("CUDA_MODULE_LOADING", "EAGER") };
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    let exe = std::env::current_exe()?;
    if args.first().map(String::as_str) == Some(hdlab_worker::CHILD_FLAG) {
        return hdlab_worker::child(&args[1..]);
    }
    if Options::wants_help(&args) {
        println!("{}", Options::usage());
        return Ok(());
    }
    match args.first().map(String::as_str) {
        Some("--self-test") => {
            let g = Gateway::mock(&exe, &["self-test"], 2, 2, Bounds::default())?;
            g.supervise();
            println!("two mock replicas ready");
            return Ok(());
        }
        _ => {}
    }
    let options = Options::parse(&args)?;
    for (k, v) in &options.env_overrides {
        // SAFETY: single-threaded startup before tracing, worker spawn, and Tokio.
        unsafe {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
    if !options.loras.is_empty() {
        let spec = options.loras.join(",");
        hdlab_serve::lora::registry(&spec)?;
        // SAFETY: single-threaded startup before tracing, worker spawn and Tokio.
        unsafe { std::env::set_var("HDLAB_LORA_REGISTRY", spec) }
    }
    let _trace = hdlab_worker::timetable::init(false)?;
    let keys = options.keys.iter().map(String::as_str).collect::<Vec<_>>();
    let gateway =
        Gateway::from_launch(&exe, &keys, options.replicas, options.launch, options.model)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let monitor = gateway.clone();
        let supervisor = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let g = monitor.clone();
                if tokio::task::spawn_blocking(move || g.supervise())
                    .await
                    .is_err()
                {
                    break;
                }
            }
        });
        let listener = tokio::net::TcpListener::bind(options.listen).await?;
        #[cfg(unix)]
        let terminate = {
            let mut term =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
            async move { term.recv().await }
        };
        #[cfg(windows)]
        let terminate = {
            let mut close = tokio::signal::windows::ctrl_close()?;
            let mut shutdown = tokio::signal::windows::ctrl_shutdown()?;
            async move {
                tokio::select! {
                    _ = close.recv() => {},
                    _ = shutdown.recv() => {},
                }
            }
        };
        axum::serve(listener, gateway.clone().router())
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = terminate => {},
                    _ = tokio::signal::ctrl_c() => {},
                    _ = async {
                        while !hdlab_worker::timetable::stopping() {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                        }
                    }, if hdlab_worker::timetable::enabled() => {},
                }
                gateway.begin_drain();
                supervisor.abort();
            })
            .await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn dspark_manifest_and_depth() -> Result<()> {
        let source = include_str!("../../../configs/qwen38_fitq10_tp1_p2_mtp.toml");
        for name in ["dspark", "block-tap"] {
            let source = source.replace("external-mtp", name);
            assert!(Profile::load(&source).is_err());
            let mut p = Profile::load(&format!("{source}\ndrafter_path = 'draft.fitq'"))?;
            let kv = hdlab_worker::profile::profile_kv(&p)?;
            assert_eq!(
                (kv.target, kv.draft, kv.separate_draft),
                (14016, 0, 18 * 4112 * 10560)
            );
            let limits = p.throttle(6).unwrap().limits;
            assert_eq!(
                (limits.depth(1, 0, false), limits.depth(16, 0, false)),
                (6, 0)
            );
            p.n_active = 1;
            p.n_verify_cap = 1;
            assert_eq!(p.throttle(6).unwrap().limits.depth(1, 0, false), 6);
            let launch = Launch::Profile {
                profile: Box::new(p),
                checkpoint: Some("target".into()),
            };
            let v: Value = serde_json::from_slice(&launch.manifest()?)?;
            assert_eq!(v["drafter"], "block-tap");
            assert_eq!(v["drafter_path"], "draft.fitq");
        }
        Ok(())
    }

    #[test]
    fn live_cli_manifest_is_independent_of_http_credentials_and_alias() {
        let profile = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/qwen38_fitq10_tp1_p2_mtp.toml"
        );
        let args = [
            "--profile",
            profile,
            "--checkpoint",
            "/tmp/model",
            "--model",
            "public-alias",
            "--api-key",
            "secret-token",
            "--listen",
            "127.0.0.1:9999",
            "--exec-mode",
            "strict",
        ]
        .map(String::from);
        let options = Options::parse(&args).unwrap();
        assert_eq!(options.model.as_deref(), Some("public-alias"));
        assert_eq!(options.keys, vec!["secret-token"]);
        assert_eq!(options.replicas, 1);
        assert_eq!(options.listen, "127.0.0.1:9999");
        let manifest = String::from_utf8(options.launch.manifest().unwrap()).unwrap();
        assert!(!manifest.contains("secret-token"));
        assert!(!manifest.contains("public-alias"));
        assert!(!manifest.contains("fast_math"));
        let decoded: Value = serde_json::from_str(&manifest).unwrap();
        assert_eq!(decoded["model"], "qwen38-fn");
        assert_eq!(decoded["checkpoint_dir"], "/tmp/model");
        assert_eq!(decoded["exec_mode"], "strict");
        assert_eq!(decoded["drafter"], "external-mtp");

        let public = Options::parse(
            &[
                "--profile",
                profile,
                "--checkpoint",
                "/tmp/model",
                "--model",
                "public-alias",
            ]
            .map(String::from),
        )
        .unwrap();
        assert!(public.keys.is_empty());

        let mock = Options::parse(&["--mock", "--api-key", "k"].map(String::from)).unwrap();
        assert!(!mock.launch.live());
        assert_eq!(mock.keys, vec!["k"]);
        assert!(Options::parse(&["--mock", "--api-key", " "].map(String::from)).is_err());
        assert!(Options::parse(&["--profile", profile].map(String::from)).is_err());
        assert!(
            Options::parse(
                &[
                    "--profile",
                    profile,
                    "--checkpoint",
                    "/tmp/model",
                    "--api-key",
                    " "
                ]
                .map(String::from)
            )
            .is_err()
        );
        assert!(Options::parse(&["--mock", "--checkpoint", "dir"].map(String::from)).is_err());
        assert!(
            Options::parse(&["--mock", "--api-key", "k", "--context", "64k"].map(String::from))
                .is_err()
        );
    }

    #[test]
    fn cli_sizing_flags_apply_to_profile() -> Result<()> {
        let a100 = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        );
        let opts = Options::parse(
            &[
                "--profile",
                a100,
                "--checkpoint",
                "/tmp/ckpt",
                "--slots",
                "4",
                "--max-vram",
                "20g",
                "--context",
                "128k",
            ]
            .map(String::from),
        )?;
        let p = opts.launch.profile().unwrap();
        assert_eq!(p.n_active, 4);
        assert_eq!(p.n_verify_cap, 4);
        assert_eq!(p.draft_auto_max_active, 4);
        assert_eq!(p.available_bytes, Some(20 << 30));
        assert_eq!(p.max_kv_tokens, Some(131_072));

        let alias_opts = Options::parse(
            &[
                "--profile",
                a100,
                "--checkpoint",
                "/tmp/ckpt",
                "--ctx",
                "max",
                "--vram",
                "max",
            ]
            .map(String::from),
        )?;
        let pa = alias_opts.launch.profile().unwrap();
        assert_eq!(pa.available_bytes, None);
        assert_eq!(pa.max_kv_tokens, Some(0));

        assert!(
            Options::parse(
                &[
                    "--profile",
                    a100,
                    "--checkpoint",
                    "/tmp/ckpt",
                    "--slots",
                    "4",
                    "--context",
                    "16k",
                ]
                .map(String::from)
            )
            .is_err()
        );
        assert!(
            Options::parse(&["--mock", "--api-key", "k", "--max-vram", "16g"].map(String::from))
                .is_err()
        );
        assert!(
            Options::parse(&["--mock", "--api-key", "k", "--slots", "4"].map(String::from))
                .is_err()
        );
        assert!(!Options::wants_help(&["--model", "-h"].map(String::from)));
        assert!(Options::wants_help(
            &["--model", "foo", "--help"].map(String::from)
        ));
        assert!(Options::wants_help(&["-h"].map(String::from)));
        Ok(())
    }

    #[test]
    fn cli_selectable_context_and_runtime_options() -> Result<()> {
        let a100 = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        );
        let opts = Options::parse(
            &[
                "--profile", a100,
                "--checkpoint", "/tmp/ckpt",
                "--context", "512k",
                "--max-model-len", "256k",
                "--slots", "4",
                "--replicas", "2",
                "--api-key", "k1",
                "--api-key", "k2",
                "--kv-format", "bf16",
                "--chunk-tokens", "2048",
                "--guard-bytes", "768m",
                "--min-free-kv-pct", "15",
                "--min-free-kv-pct-long-ctx", "3",
                "--long-context-tokens", "64k",
                "--mixed-prefill-budget-ms", "200",
                "--draft-k", "auto",
                "--draft-tree", "auto",
                "--draft-max-active", "1",
                "--draft-verify-row-budget", "32",
                "--draft-confidence", "0.25",
                "--draft-temp-scale", "0.8",
                "--no-draft-auto-gate",
                "--draft-host-codebook",
                "--prefix-cache", "vram",
                "--prefix-cache-budget", "16g",
                "--prefix-cache-step", "4k",
                "--prefix-cache-idle-ttl", "600",
                "--prefix-cache-ancestor-ttl", "120",
                "--no-vram-state-offload",
                "--max-pin-ttl", "7200",
                "--vision-mode", "streaming",
                "--max-image-tiles", "2048",
                "--max-vision-pixels", "4194304",
                "--max-images", "32",
                "--max-stops", "16",
                "--host-embed",
                "--graph",
                "--default-max-tokens", "16384",
                "--default-reasoning-effort", "medium",
                "--thinking-budget", "4096",
                "--default-temperature", "0.6",
                "--default-top-p", "0.95",
                "--default-min-p", "0.05",
                "--default-top-k", "40",
                "--default-repetition-penalty", "1.05",
                "--cors-origin", "https://example.com",
                "--max-body-mib", "256",
                "--queue-timeout", "30",
                "--worker-timeout", "600",
                "--boot-timeout", "1200",
                "--load-threads", "8",
            ]
            .map(String::from),
        )?;
        let p = opts.launch.profile().unwrap();
        assert_eq!(opts.replicas, 2);
        assert_eq!(opts.keys, vec!["k1", "k2"]);
        assert_eq!(p.max_kv_tokens, Some(524_288));
        assert_eq!(p.max_model_len, Some(262_144));
        assert_eq!(p.execution.kv_format, KvFormat::Bf16);
        assert!(!p.execution.v_rot_enabled);
        assert_eq!(p.chunk_tokens, 2048);
        assert_eq!(p.guard_bytes, 768 << 20);
        assert_eq!(p.watermarks.min_free_kv_pct_new, 15);
        assert_eq!(p.watermarks.min_free_kv_pct_long_ctx, 3);
        assert_eq!(p.long_context_tokens, Some(65_536));
        assert_eq!(p.draft_max_k, 15);
        assert_eq!(p.draft_tree, None);
        assert_eq!(p.draft_auto_max_active, 1);
        assert_eq!(p.draft_verify_row_budget, 32);
        assert!((p.draft_confidence_threshold - 0.25).abs() < 1e-6);
        assert_eq!(p.prefix_cache_mode, Some(PrefixCacheMode::Vram));
        assert_eq!(p.checkpoint_budget_bytes, Some(16 << 30));
        assert_eq!(p.prefix_cache_step, Some(4096));
        assert_eq!(p.checkpoint_idle_ttl_secs, Some(600));
        assert_eq!(p.checkpoint_ancestor_ttl_secs, Some(120));
        assert_eq!(p.max_image_tiles, 2048);
        assert_eq!(p.max_vision_pixels, 4_194_304);
        assert_eq!(p.table_mode, "ram");
        for (k, expected) in [
            ("HDLAB_DEFAULT_MAX_TOKENS", Some("16384")),
            ("HDLAB_DEFAULT_REASONING_EFFORT", Some("medium")),
            ("HDLAB_THINKING_BUDGET", Some("4096")),
            ("HDLAB_DEFAULT_TEMPERATURE", Some("0.6")),
            ("HDLAB_DEFAULT_TOP_P", Some("0.95")),
            ("HDLAB_DEFAULT_MIN_P", Some("0.05")),
            ("HDLAB_DEFAULT_TOP_K", Some("40")),
            ("HDLAB_DEFAULT_REPETITION_PENALTY", Some("1.05")),
            ("HDLAB_MAX_IMAGES", Some("32")),
            ("HDLAB_MAX_STOP_SEQUENCES", Some("16")),
            ("HDLAB_CORS_ORIGIN", Some("https://example.com")),
            ("HDLAB_MAX_BODY_MIB", Some("256")),
            ("HDLAB_QUEUE_TIMEOUT_SECS", Some("30")),
            ("HDLAB_WORKER_TIMEOUT_SECS", Some("600")),
            ("HDLAB_BOOT_TIMEOUT_SECS", Some("1200")),
            ("HDLAB_LOAD_THREADS", Some("8")),
            ("HDLAB_DRAFT_AUTO_GATE", Some("0")),
            ("HDLAB_DFLASH2_HOST_CODEBOOK", Some("1")),
            ("HDLAB_VRAM_STATE_OFFLOAD", Some("0")),
            ("HDLAB_GLIMMER_VISION_MODE", Some("streaming")),
            ("HDLAB_MAX_PIN_TTL_SECS", Some("7200")),
        ] {
            assert!(
                opts.env_overrides
                    .iter()
                    .any(|(ek, ev)| *ek == k && ev.as_deref() == expected),
                "missing env override {k}={expected:?}"
            );
        }

        let nodraft = Options::parse(
            &[
                "--profile", a100,
                "--checkpoint", "/tmp/ckpt",
                "--no-draft",
                "--no-vision",
                "--max-model-len", "max",
            ]
            .map(String::from),
        )?;
        let pn = nodraft.launch.profile().unwrap();
        assert_eq!(pn.draft, "off");
        assert_eq!(pn.n_verify_cap, 0);
        assert_eq!(pn.draft_verify_row_budget, 0);
        assert!(!pn.vision);
        assert_eq!(pn.max_model_len, Some(0));

        assert!(Options::parse(&["--profile", a100, "--checkpoint", "/tmp/ckpt", "--default-reasoning-effort", "bogus"].map(String::from)).is_err());
        assert!(Options::parse(&["--profile", a100, "--checkpoint", "/tmp/ckpt", "--draft-k", "16"].map(String::from)).is_err());
        assert!(Options::parse(&["--profile", a100, "--checkpoint", "/tmp/ckpt", "--max-model-len", "1k"].map(String::from)).is_err());
        let no_embed = Options::parse(
            &[
                "--profile",
                a100,
                "--checkpoint",
                "/tmp/ckpt",
                "--no-host-embed",
            ]
            .map(String::from),
        )?;
        assert_eq!(no_embed.launch.profile().unwrap().table_mode, "ram");
        assert!(
            no_embed
                .env_overrides
                .iter()
                .any(|(k, v)| *k == "HDLAB_GLIMMER_HOST_EMBED" && v.as_deref() == Some("0"))
        );
        assert!(Options::parse(&["--profile", a100, "--checkpoint", "/tmp/ckpt", "--replicas", "0"].map(String::from)).is_err());
        assert!(Options::parse(&["--profile", a100, "--checkpoint", "/tmp/ckpt", "--chunk-tokens", "100"].map(String::from)).is_err());
        assert!(Options::parse(&["--profile", a100, "--checkpoint", "/tmp/ckpt", "--worker-timeout", "2"].map(String::from)).is_err());
        Ok(())
    }
}
