#![deny(warnings)]
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{
    launch::{Launch, PrefixCacheMode},
    planner::{
        // @card model_deepseek_v41_flash
        DEEPSEEK_MAX_K,
        // @end
        DFLASH2_MAX_K, HYBRID_HOT_ERROR, MAX_CHUNK_TOKENS, Profile, parse_kv_tokens,
        parse_vram_bytes,
    },
    state::{ExecMode, Execution, KvFormat},
};
use hdlab_serve::{Gateway, vision::Bounds};
use std::{path::PathBuf, time::Duration};

fn parse_switch(name: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "yes" | "true" => Ok(true),
        "0" | "off" | "no" | "false" => Ok(false),
        _ => bail!("invalid {name} boolean {value:?}"),
    }
}

const SPEC_SWITCHES: &[&str] = &[
    "prompt-lookup",
    "suffix-draft",
    "token-recycle",
    "copy-verify",
    "varlen-verify-budget",
    "relax-thinking-only",
    "relax-auto-backoff",
    "draft-typical",
    "moe-renorm",
    "green-ctx",
    "dbo",
];
const TUNING_VALUES: &[&str] = &[
    "ced-mode",
    "n-verify-cap",
    "table-mode",
    "dead-row-tau",
    "draft-cum-conf",
    "draft-proposal-cost",
    "draft-verify-cost",
    "draft-min-accept-ema",
];
const SPEC_VALUES: &[&str] = &[
    "drafter-ko",
    "drafter-batch",
    "relax-topk",
    "relax-logit-delta",
    "draft-typical-eps",
    "draft-typical-alpha",
    "draft-fuzzy-js",
    "moe-mass-threshold",
    "moe-min-experts",
    "moe-relative-drop",
    "sere-threshold",
    "yoco-replay-tokens",
    "priority-sm-pct",
    "priority-sm-count",
    "dbo-min-rows",
    "cp-kv-degree",
];

fn spec_number<T: std::str::FromStr>(flag: &str, raw: &str) -> Result<T> {
    raw.parse().map_err(|_| anyhow::anyhow!("invalid --{flag} value {raw:?}"))
}

fn spec_switch(flag: &str) -> Option<(&str, &'static str)> {
    let flag = flag.strip_prefix("--")?;
    let (key, val) = flag.strip_prefix("no-").map_or((flag, "1"), |k| (k, "0"));
    SPEC_SWITCHES.contains(&key).then_some((key, val))
}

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
        concat!(
        "\
Usage: hdlab-serve --profile FILE --checkpoint DIR [OPTIONS]

Core & Sizing:
  --profile FILE                     Model profile TOML
  --checkpoint DIR                   Model checkpoint directory
  --tp N                             Tensor-parallel ranks (1..=4, HDLAB_TP)
  --quant MODE                       Quantization (HDLAB_QUANT)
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

",
        // @card model_deepseek_v41_flash
        "DeepSeek V4.1 Engine:\n\
  --attn-mode MODE                   auto | tp | dp (HDLAB_ATTN_MODE)\n\
  --moe-balance MODE                 auto | ep | sm_weighted | column_split (HDLAB_MOE_BALANCE)\n\
  --comm-mode MODE                   auto | direct | staged | push | ce_ring | host_mailbox (HDLAB_COMM_MODE)\n\
  --engram-dir PATH                  Engram tables directory (DSV41_ENGRAM_DIR)\n\
  --engram-prefetch / --no-engram-prefetch  Prefetch tables (HDLAB_ENGRAM_PREFETCH)\n\
  --ram-kv-offload / --no-ram-kv-offload    Offload KV to RAM (HDLAB_RAM_KV_OFFLOAD)\n\
  --ram-kv-budget SIZE               RAM KV offload budget, e.g. 8g (HDLAB_RAM_KV_BUDGET)\n\
  --tp-fused-ar / --no-tp-fused-ar   Fused tensor-parallel all-reduce (HDLAB_TP_FUSED_AR)\n\n",
        // @end
        // @card capability_drafter
        "Speculative Decoding (Drafter):\n\
  --drafter DIR|omit                 Drafter checkpoint directory or omit learned weights\n\
  --no-draft                         Disable speculative decoding\n\
  --draft-k N|auto                   Fixed draft depth or auto GPU-adaptive depth\n\
  --draft-tree SPEC                  Draft tree layout (auto, ddtree, 4,2,1, 7,2,1,1, 11,2,1,1, linear)\n\
  --draft-max-active N               Max active requests for drafting (0 = bypass, 1..=256)\n\
  --draft-auto-gate / --no-draft-auto-gate  Enable/disable adaptive draft auto-gating\n\
  --draft-verify-row-budget N        Max verify rows (0 = automatic for variable depth)\n\
  --draft-cum-conf F                 Cumulative draft confidence cutoff (0.0..=1.0)\n\
  --draft-proposal-cost F            Proposal cost in decode steps\n\
  --draft-verify-cost F              Verification cost in decode steps\n\
  --draft-min-accept-ema F           Override minimum mean accepted tokens\n\
  --draft-confidence F               Per-token draft confidence cutoff (0.0..=1.0)\n\
  --draft-temp-scale F               Drafter sampling temperature scale (> 0.0)\n\
  --draft-host-codebook / --no-draft-host-codebook  Keep drafter codebooks in host RAM vs GPU VRAM\n",
        // @end
        // @card model_deepseek_v41_flash
        "DeepSeek V4.1 speculation and execution (HDLAB_ + uppercase option with underscores)\n\
  --prompt-lookup / --no-prompt-lookup\n\
  --suffix-draft / --no-suffix-draft\n\
  --token-recycle / --no-token-recycle\n\
  --copy-verify / --no-copy-verify   Exact copy buckets of 31 or 63 tokens\n\
  --varlen-verify-budget / --no-varlen-verify-budget\n\
  --drafter-ko DIR                   Solo/priority DFlash-2\n\
  --drafter-batch DIR                Batched EAGLE-3\n\
  --relax-thinking-only / --no-relax-thinking-only\n\
  --relax-topk N                     Target alternatives (0 disables, maximum 20)\n\
  --relax-logit-delta F              Maximum gap to best logit\n\
  --relax-auto-backoff / --no-relax-auto-backoff\n\
  --draft-typical / --no-draft-typical\n\
  --draft-typical-eps F              Typical posterior probability cap\n\
  --draft-typical-alpha F            Typical posterior entropy scale\n\
  --draft-fuzzy-js F                 JS divergence limit (0 disables)\n\
  --moe-mass-threshold F             Expert probability mass\n\
  --moe-min-experts N                Minimum retained experts\n\
  --moe-relative-drop F              Relative expert weight cutoff\n\
  --moe-renorm / --no-moe-renorm\n\
  --sere-threshold F                 SERE threshold\n\
  --ced-mode off|exact|fast          DeepSeek prefill (default exact)\n\
  --yoco-replay-tokens N             Replay length\n\
  --green-ctx / --no-green-ctx       Priority GPU context\n\
  --priority-sm-pct F                Priority SM share in percent\n\
  --priority-sm-count N              Priority SM count (alias --green-priority-sms)\n\
  --dbo / --no-dbo                   Dual batch overlap\n\
  --dbo-min-rows N                   Minimum overlap batch\n\
  --cp-kv-degree N                   KV degree (1, 2 or 4)\n\
  --n-verify-cap N                   Concurrent verification slots (at most --slots)\n\
  --table-mode MODE                  ram | hybrid | nvme-cache\n\
  --dead-row-tau F                   DeepSeek verify survival cutoff (0 disables, default 0.05)\n",
        // @end
        "\n

Prefix Cache & Offload:
  --lpm-max-skips N                  FIFO priority after N bypasses (HDLAB_LPM_MAX_SKIPS, default 4)
  --lpm-max-wait-ms MS               FIFO priority after MS waiting (HDLAB_LPM_MAX_WAIT_MS, default 500)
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
  --max-tools N                      Max tool declarations per request (1..=2048, default: 256)

Server, Security & Timeouts:
  --listen ADDR                      Bind address (default: 127.0.0.1:8080 or HDLAB_LISTEN)
  --model NAME                       Served OpenAI model alias
  --api-key KEY                      Bearer API key (repeatable; or HDLAB_API_KEY / HDLAB_API_KEYS)
  --cors-origin ORIGIN               CORS Access-Control-Allow-Origin (*, off, or explicit origin)
  --max-body-mib N                   Max HTTP JSON body size in MiB (1..=2048, default: 64)
  --queue-timeout SECS               Slot admission wait timeout in seconds (0..=3600, default: 0)
  --worker-timeout SECS              Live worker RPC timeout in seconds (5..=86400, default: 120)
  --boot-timeout SECS                Worker startup timeout in seconds (5..=86400, default: 900)
  --load-threads N                   Checkpoint loader CPU threads (1..=256)
  --lora SPEC                        LoRA adapter spec (repeatable)
  --mock                             Run offline mock worker (requires --api-key)
  --self-test                        Run two-replica mock smoke test
  -h, --help                         Show this help message"
        )
    }
    fn wants_help(args: &[String]) -> bool {
        let mut iter = args.iter();
        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "-h" | "--help" => return true,
                f if f
                    .strip_prefix("--")
                    .is_some_and(|s| SPEC_VALUES.contains(&s) || TUNING_VALUES.contains(&s) || s == "green-priority-sms") =>
                {
                    let _ = iter.next();
                }
                "--mock"
                | "--self-test"
                | "--engram-prefetch"
                | "--no-engram-prefetch"
                | "--ram-kv-offload"
                | "--no-ram-kv-offload"
                // @card model_deepseek_v41_flash
                | "--tp-fused-ar"
                | "--no-tp-fused-ar"
                // @end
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
                | "--tp"
                | "--quant"
                | "--attn-mode"
                | "--moe-balance"
                | "--comm-mode"
                | "--engram-dir"
                | "--ram-kv-budget"
                | "--lpm-max-skips"
                | "--lpm-max-wait-ms"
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
                | "--max-tools"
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
        Self::parse_with_engine_env(args, |name| std::env::var(name).ok())
    }

    fn parse_with_engine_env(
        args: &[String],
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        Self::parse_with_env(args, env, |name| std::env::var(name).ok())
    }

    fn parse_with_env(
        args: &[String],
        env: impl Fn(&str) -> Option<String>,
        spec_env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let mut engine = std::collections::HashMap::new();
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
        let mut no_draft = false;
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
            if let Some((name, value)) = spec_switch(flag) {
                engine.insert(name, value);
                continue;
            }
            match flag.as_str() {
                "--engram-prefetch"
                | "--no-engram-prefetch"
                | "--ram-kv-offload"
                | "--no-ram-kv-offload"
                // @card model_deepseek_v41_flash
                | "--tp-fused-ar"
                | "--no-tp-fused-ar"
                // @end
                => {
                    let name = flag.trim_start_matches("--");
                    let (name, value) = name.strip_prefix("no-").map_or((name, "1"), |s| (s, "0"));
                    engine.insert(name, value);
                    continue;
                }
                "--mock" => {
                    mock = true;
                    continue;
                }
                "--no-draft" => {
                    no_draft = true;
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
                f if f
                    .strip_prefix("--")
                    .is_some_and(|s| SPEC_VALUES.contains(&s) || TUNING_VALUES.contains(&s) || s == "green-priority-sms") =>
                {
                    engine.insert(if f == "--green-priority-sms" { "priority-sm-count" } else { &f[2..] }, value.as_str());
                }
                "--tp" | "--quant" | "--attn-mode" | "--moe-balance" | "--comm-mode"
                | "--engram-dir" | "--ram-kv-budget" | "--lpm-max-skips" | "--lpm-max-wait-ms" => {
                    engine.insert(flag.trim_start_matches("--"), value.as_str());
                }
                "--lora" => {
                    ensure!(!value.contains(','));
                    loras.push(value.clone())
                }
                "--profile" => {
                    profile = Some(Profile::parse_for_overrides(&std::fs::read_to_string(
                        value,
                    )?)?)
                }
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
                        (64..=MAX_CHUNK_TOKENS).contains(&n) && n.is_multiple_of(64),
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
                    drafter = Some((value != "omit").then(|| value.clone()));
                }
                "--draft-k" => {
                    let v = value.trim();
                    if v.eq_ignore_ascii_case("auto") {
                        draft_k = Some(None);
                    } else {
                        let k: u32 = v
                            .parse()
                            .with_context(|| format!("invalid --draft-k {value:?}"))?;
                        // @card model_deepseek_v41_flash
                        ensure!((1..=DEEPSEEK_MAX_K).contains(&k), "invalid --draft-k");
                        // @end ensure!((1..=DFLASH2_MAX_K).contains(&k), "invalid --draft-k");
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
                "--max-tools" => {
                    let n: usize = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --max-tools {value:?}"))?;
                    ensure!((1..=2048).contains(&n), "--max-tools must be 1..=2048");
                    env_overrides.push(("HDLAB_MAX_TOOLS", Some(n.to_string())));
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
                    && engine.is_empty()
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
            // Resolve the winning source before parsing it, so an invalid shadowed
            // environment variable cannot override an explicit CLI value.
            let setting = |flag: &str, key: &str| {
                engine
                    .get(flag)
                    .map(|s| s.to_string())
                    .or_else(|| env(key).filter(|s| !s.trim().is_empty()))
            };
            let spec_setting = |flag: &str, key: &str| {
                engine
                    .get(flag)
                    .map(|s| s.to_string())
                    .or_else(|| spec_env(key).filter(|s| !s.trim().is_empty()))
            };
            if no_draft {
                drafter = Some(None);
            }
            let mut verify_cap = None;
            let had_history_draft = profile.no_learn();
            for &flag in SPEC_SWITCHES.iter().chain(SPEC_VALUES).chain(TUNING_VALUES) {
                if no_draft
                    && (flag.starts_with("draft")
                        || flag.starts_with("relax")
                        || matches!(
                            flag,
                            "prompt-lookup"
                                | "suffix-draft"
                                | "token-recycle"
                                | "copy-verify"
                                | "varlen-verify-budget"
                                | "dead-row-tau"
                                | "n-verify-cap"
                        ))
                {
                    continue;
                }
                let key = format!("HDLAB_{}", flag.replace('-', "_").to_ascii_uppercase());
                // @card model_deepseek_v41_flash
                let key = match flag {
                    "ced-mode" => "HDLAB_DSV41_CED_MODE".to_owned(),
                    _ => key,
                };
                // @end
                let Some(raw) = spec_setting(flag, &key).or_else(|| match flag {
                    "ced-mode" => spec_env("HDLAB_PREFILL_CED_MODE"),
                    _ => None,
                }) else {
                    continue;
                };
                let raw = raw.trim();
                match flag {
                    "prompt-lookup" => profile.prompt_lookup = parse_switch(&key, raw)?,
                    "suffix-draft" => profile.suffix_draft = parse_switch(&key, raw)?,
                    "token-recycle" => profile.token_recycle = parse_switch(&key, raw)?,
                    "copy-verify" => profile.copy_verify = parse_switch(&key, raw)?,
                    "varlen-verify-budget" => {
                        profile.varlen_verify_budget = parse_switch(&key, raw)?
                    }
                    "n-verify-cap" => verify_cap = Some(spec_number(flag, raw)?),
                    "table-mode" => {
                        ensure!(
                            matches!(raw, "ram" | "hybrid" | "nvme-cache"),
                            "invalid --table-mode"
                        );
                        profile.table_mode = raw.to_owned();
                    }
                    // @card model_deepseek_v41_flash
                    "dead-row-tau" => {
                        ensure!(
                            profile.deepseek_v41(),
                            "dead_row_tau requires DeepSeek V4.1"
                        );
                        profile.dead_row_tau = spec_number(flag, raw)?;
                        anyhow::ensure!((0.0..=1.0).contains(&profile.dead_row_tau), "invalid dead-row-tau");
                    }
                    // @end "dead-row-tau" => bail!("dead_row_tau unsupported"),
                    "draft-cum-conf" => {
                        profile.draft_cumulative_confidence_threshold = spec_number(flag, raw)?;
                        // The older worker override must not shadow the resolved setting.
                        env_overrides.push(("HDLAB_DRAFT_CONF_CUM", None));
                    }
                    "draft-proposal-cost" => {
                        profile.draft_proposal_cost = spec_number(flag, raw)?;
                        env_overrides.push(("HDLAB_DRAFT_PROPOSAL_COST", Some(raw.to_owned())));
                    }
                    "draft-verify-cost" => {
                        profile.draft_verify_cost = spec_number(flag, raw)?;
                        env_overrides.push(("HDLAB_DRAFT_VERIFY_COST", Some(raw.to_owned())));
                    }
                    "draft-min-accept-ema" => {
                        profile.draft_min_accept_ema = Some(spec_number(flag, raw)?)
                    }
                    "drafter-ko" => profile.drafter_ko = Some(raw.to_owned()),
                    "drafter-batch" => profile.drafter_batch = Some(raw.to_owned()),
                    "relax-thinking-only" => profile.relax_thinking_only = parse_switch(&key, raw)?,
                    "relax-topk" => profile.relax_topk = spec_number(flag, raw)?,
                    "relax-logit-delta" => profile.relax_logit_delta = spec_number(flag, raw)?,
                    "relax-auto-backoff" => profile.relax_auto_backoff = parse_switch(&key, raw)?,
                    "draft-typical" => profile.draft_typical = parse_switch(&key, raw)?,
                    "draft-typical-eps" => profile.draft_typical_eps = spec_number(flag, raw)?,
                    "draft-typical-alpha" => profile.draft_typical_alpha = spec_number(flag, raw)?,
                    "draft-fuzzy-js" => profile.draft_fuzzy_js = spec_number(flag, raw)?,
                    "moe-mass-threshold" => profile.moe_mass_threshold = spec_number(flag, raw)?,
                    "moe-min-experts" => profile.moe_min_experts = spec_number(flag, raw)?,
                    "moe-relative-drop" => profile.moe_relative_drop = spec_number(flag, raw)?,
                    "moe-renorm" => profile.moe_renorm = parse_switch(&key, raw)?,
                    "sere-threshold" => profile.sere_threshold = spec_number(flag, raw)?,
                    "ced-mode" => {
                        profile.prefill_ced_mode = Some(match raw {
                            "off" => hdlab_core::prefill::CedMode::Off,
                            "exact" => hdlab_core::prefill::CedMode::Exact,
                            "fast" => hdlab_core::prefill::CedMode::Fast,
                            _ => bail!("invalid CED mode"),
                        })
                    }
                    "yoco-replay-tokens" => profile.yoco_replay_tokens = spec_number(flag, raw)?,
                    "green-ctx" => profile.green_ctx = parse_switch(&key, raw)?,
                    "priority-sm-pct" => profile.priority_sm_pct = spec_number(flag, raw)?,
                    "priority-sm-count" => {
                        profile.priority_sm_count = spec_number(flag, raw)?
                    }
                    "dbo" => profile.dbo = parse_switch(&key, raw)?,
                    "dbo-min-rows" => profile.dbo_min_rows = spec_number(flag, raw)?,
                    "cp-kv-degree" => profile.execution.cp_kv_degree = spec_number(flag, raw)?,
                    _ => unreachable!(),
                }
            }
            if no_draft {
                draft_k = None;
                draft_max_active = None;
                draft_confidence = None;
                draft_verify_row_budget = None;
                draft_tree = None;
            // @card model_deepseek_v41_flash
            } else if profile.deepseek_v41()
                && draft_verify_row_budget.is_none()
                && let Some(raw) =
                    spec_setting("draft-verify-row-budget", "HDLAB_DRAFT_VERIFY_ROW_BUDGET")
            {
                draft_verify_row_budget = Some(
                    raw.trim()
                        .parse()
                        .context("invalid HDLAB_DRAFT_VERIFY_ROW_BUDGET")?,
                );
            // @end
            }
            if let Some(raw) = setting("tp", "HDLAB_TP") {
                profile.tp = raw.trim().parse().context("invalid --tp or HDLAB_TP")?;
                ensure!((1..=4).contains(&profile.tp), "--tp must be 1..=4");
            }
            if let Some(raw) = setting("quant", "HDLAB_QUANT") {
                profile.quant = raw.trim().to_ascii_lowercase();
            }
            if let Some(raw) = setting("attn-mode", "HDLAB_ATTN_MODE") {
                profile.attn_mode = raw.trim().to_ascii_lowercase();
            }
            if let Some(raw) = setting("moe-balance", "HDLAB_MOE_BALANCE") {
                profile.moe_balance = raw.trim().to_ascii_lowercase();
                ensure!(profile.moe_balance != "hybrid_hot", "{HYBRID_HOT_ERROR}");
            }
            // @card model_deepseek_v41_flash
            if let Some(raw) = setting("comm-mode", "HDLAB_COMM_MODE") {
                profile.comm_mode = raw.trim().to_ascii_lowercase();
            }
            if let Some(raw) = setting("engram-dir", "DSV41_ENGRAM_DIR") {
                profile.engram_dir = Some(raw);
            }
            if let Some(raw) = setting("engram-prefetch", "HDLAB_ENGRAM_PREFETCH") {
                profile.engram_prefetch = parse_switch("HDLAB_ENGRAM_PREFETCH", &raw)?;
            }
            if let Some(raw) = setting("ram-kv-offload", "HDLAB_RAM_KV_OFFLOAD") {
                profile.ram_kv_offload = parse_switch("HDLAB_RAM_KV_OFFLOAD", &raw)?;
            }
            if let Some(raw) = setting("ram-kv-budget", "HDLAB_RAM_KV_BUDGET") {
                profile.ram_kv_budget_bytes = Some(parse_vram_bytes(&raw)?);
            }
            if let Some(raw) = setting("tp-fused-ar", "HDLAB_TP_FUSED_AR") {
                profile.tp_fused_ar = parse_switch("HDLAB_TP_FUSED_AR", &raw)?;
            }
            // @end
            if let Some(raw) = setting("lpm-max-skips", "HDLAB_LPM_MAX_SKIPS") {
                profile.lpm_max_skips = raw.trim().parse().context("invalid --lpm-max-skips")?;
            }
            if let Some(raw) = setting("lpm-max-wait-ms", "HDLAB_LPM_MAX_WAIT_MS") {
                profile.lpm_max_wait_ms =
                    raw.trim().parse().context("invalid --lpm-max-wait-ms")?;
            }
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
                env_overrides.push(("HDLAB_CHUNK_EXPLICIT", Some("1".into())));
                if chunk > 4096 {
                    env_overrides.push(("HDLAB_MAX_PREFILL_CHUNK", Some(chunk.to_string())));
                }
            }
            if let Some(g) = guard_bytes {
                profile.guard_bytes = g;
                env_overrides.push(("HDLAB_GUARD_EXPLICIT", Some("1".into())));
            }
            if let Some(pct) = min_free_kv_pct_new {
                profile.watermarks.min_free_kv_pct_new = pct;
                env_overrides.push(("HDLAB_WATERMARKS_EXPLICIT", Some("1".into())));
                if min_free_kv_pct_long_ctx.is_none()
                    && profile.watermarks.min_free_kv_pct_long_ctx > pct
                {
                    profile.watermarks.min_free_kv_pct_long_ctx = pct;
                }
            }
            if let Some(pct) = min_free_kv_pct_long_ctx {
                profile.watermarks.min_free_kv_pct_long_ctx = pct;
                env_overrides.push(("HDLAB_WATERMARKS_EXPLICIT", Some("1".into())));
            }
            if let Some(long_ctx) = long_context_tokens {
                profile.long_context_tokens = Some(long_ctx);
                env_overrides.push(("HDLAB_LONG_CONTEXT_TOKENS", Some(long_ctx.to_string())));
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
                // @card model_deepseek_v41_flash
                if profile.deepseek_v41() && profile.graph_count == 2 {
                    profile.graph_rows[1] = profile.graph_rows[1].min(n);
                    if profile.graph_rows[0] == profile.graph_rows[1] {
                        profile.graph_count = 1;
                        profile.graph_rows[1] = 0;
                    }
                }
                // @end
                profile.n_verify_cap = profile.n_verify_cap.min(n);
                profile.draft_auto_max_active = profile.draft_auto_max_active.min(n);
                env_overrides.push(("HDLAB_SLOTS_EXPLICIT", Some("1".into())));
            }
            // @card capability_drafter
            if drafter.is_none() {
                profile.resolve_drafters();
            }
            // @end
            if let Some(choice) = drafter {
                match choice {
                    None => {
                        profile.draft = "off".into();
                        profile.drafter_ko = None;
                        profile.drafter_batch = None;
                        profile.drafter_path = None;
                        profile.draft_tree = None;
                        if no_draft {
                            profile.prompt_lookup = false;
                            profile.suffix_draft = false;
                            profile.token_recycle = false;
                            profile.copy_verify = false;
                            profile.varlen_verify_budget = false;
                            profile.draft_confidence_threshold = 0.;
                            profile.draft_cumulative_confidence_threshold = 0.;
                            profile.relax_topk = 0;
                            profile.relax_logit_delta = 0.;
                            profile.relax_thinking_only = false;
                            profile.relax_auto_backoff = false;
                            profile.draft_typical = false;
                            profile.draft_fuzzy_js = 0.;
                        }
                        if !profile.no_learn() {
                            profile.n_verify_cap = 0;
                            profile.draft_verify_row_budget = 0;
                        }
                        env_overrides.push(("HDLAB_GLIMMER_DRAFT_DIR", None));
                    }
                    Some(dir) => {
                        // @card capability_drafter
                        #[allow(unused_mut)]
                        let mut auto_dflash = profile.glimmer();
                        // @card model_deepseek_v41_flash
                        auto_dflash |= profile.deepseek_v41();
                        // @end
                        if profile.draft == "off" && auto_dflash {
                            profile.draft = "dflash2".into();
                            if profile.n_verify_cap == 0 {
                                profile.n_verify_cap = profile.n_active.min(8);
                            }
                        }
                        // @end
                        profile.drafter_path = Some(dir.clone());
                        if profile.glimmer() {
                            env_overrides.push(("HDLAB_GLIMMER_DRAFT_DIR", Some(dir)));
                        }
                    }
                }
            }
            if let Some(cap) = verify_cap {
                profile.n_verify_cap = cap;
            } else if had_history_draft && profile.draft == "off" && !profile.no_learn() {
                profile.n_verify_cap = 0;
            }
            profile.resolve_verification();
            if let Some(k_choice) = draft_k {
                match k_choice {
                    None => {
                        // @card capability_drafter
                        if profile.draft == "dflash2" && profile.glimmer() {
                            profile.draft_max_k = DFLASH2_MAX_K;
                        }
                        // @end
                        env_overrides.push(("HDLAB_DRAFT_K_OVERRIDE", None));
                    }
                    Some(k) => {
                        // @card model_deepseek_v41_flash
                        ensure!(
                            profile.deepseek_v41() || k <= DFLASH2_MAX_K,
                            "invalid --draft-k for model"
                        );
                        // @end ensure!(k <= DFLASH2_MAX_K, "invalid --draft-k for model");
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
            if profile.spec_planning() && profile.dspark() && draft_max_active.is_none() {
                draft_max_active = spec_env("HDLAB_DRAFT_MAX_ACTIVE")
                    .map(|s| s.parse::<u32>())
                    .transpose()
                    .context("invalid HDLAB_DRAFT_MAX_ACTIVE")?;
            }
            if let Some(max_active) = draft_max_active {
                // The native backend also reads this variable after the manifest.
                let max_active = profile.draft_max_active(Some(max_active));
                profile.draft_auto_max_active = if profile.spec_planning() {
                    max_active
                } else {
                    max_active.min(profile.n_active)
                };
                env_overrides.push(("HDLAB_DRAFT_MAX_ACTIVE", Some(max_active.to_string())));
            }
            if let Some(rows) = draft_verify_row_budget {
                profile.draft_verify_row_budget = rows;
                env_overrides.push(("HDLAB_DRAFT_VERIFY_ROW_BUDGET", Some(rows.to_string())));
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
            } else if profile.glimmer()
                && profile.vision
                && env("HDLAB_GLIMMER_VISION_DIR").is_none()
                && let Some(dir) = profile.vision_path.clone()
            {
                env_overrides.push(("HDLAB_GLIMMER_VISION_DIR", Some(dir)));
            }
            if let Some(tiles) = max_image_tiles {
                profile.max_image_tiles = tiles;
            }
            if let Some(pixels) = max_vision_pixels {
                profile.max_vision_pixels = pixels;
            }
            if let Some(on) = host_embed {
                let flag = if on { "1" } else { "0" }.to_string();
                env_overrides.push(("HDLAB_GLIMMER_HOST_EMBED", Some(flag.clone())));
                // @card model_deepseek_v41_flash
                env_overrides.push(("HDLAB_DSV41_HOST_EMBED", Some(flag)));
                // @end
            }
            // @card model_deepseek_v41_flash
            if profile.deepseek_v41()
                && (graph == Some(false) || profile.execution.exec_mode != ExecMode::Fast)
            {
                profile.graph_count = 0;
                profile.graph_rows = [0, 0];
            }
            // @end
            if let Some(on) = graph {
                let flag = if on { "1" } else { "0" }.to_string();
                env_overrides.push(("HDLAB_GLIMMER_GRAPH", Some(flag.clone())));
                env_overrides.push(("HDLAB_GLIMMER_DRAFT_GRAPH", Some(flag.clone())));
                // @card model_gemma4
                env_overrides.push(("HDLAB_GEMMA4_GRAPH", Some(flag.clone())));
                // @end
                // @card model_deepseek_v41_flash
                env_overrides.push(("HDLAB_DSV41_CUDA_GRAPH", Some(flag)));
                // @end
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
#[allow(unused_imports)]
mod tests {
    use super::*;
    use serde_json::Value;

    // @card model_deepseek_v41_flash
    // @card quant_fitq20
    #[allow(dead_code)]
    const TP2: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/deepseek_v41_fitq20_tp2.toml"
    );
    // @end
    // @end

    // @card model_deepseek_v41_flash
    // @card quant_fitq20
    // @card quant_fitq10
    #[test]
    fn engine_options_precedence_and_help() -> Result<()> {
        let base = [
            "--profile",
            TP2,
            "--checkpoint",
            "/weights",
            "--context",
            "1m",
        ]
        .map(String::from);
        let toml = Options::parse_with_engine_env(&base, |_| None)?;
        let p = toml.launch.profile().unwrap();
        assert_eq!(
            (p.tp, p.quant.as_str(), p.moe_balance.as_str()),
            (2, "fitq20", "column_split")
        );
        assert_eq!((p.lpm_max_skips, p.lpm_max_wait_ms), (4, 500));
        assert_eq!((p.max_model_len, p.max_kv_tokens), (None, Some(1_048_576)));
        for mode in ["auto", "sm_weighted", "column_split"] {
            let mut args = base.to_vec();
            args.extend(["--moe-balance".into(), mode.into()]);
            let options = Options::parse_with_engine_env(&args, |_| None)?;
            let manifest: Value = serde_json::from_slice(&options.launch.manifest()?)?;
            assert_eq!(manifest["moe_balance"], mode);
        }
        let env = |name: &str| {
            Some(
                match name {
                    "HDLAB_TP" => "4",
                    "HDLAB_QUANT" => "mxfp4_fp8",
                    "HDLAB_ATTN_MODE" => "dp",
                    "HDLAB_MOE_BALANCE" => "column_split",
                    "HDLAB_COMM_MODE" => "host_mailbox",
                    "DSV41_ENGRAM_DIR" => "/env",
                    "HDLAB_ENGRAM_PREFETCH" => "false",
                    "HDLAB_RAM_KV_OFFLOAD" => "0",
                    "HDLAB_RAM_KV_BUDGET" => "2g",
                    "HDLAB_TP_FUSED_AR" => "no",
                    "HDLAB_LPM_MAX_SKIPS" => "8",
                    "HDLAB_LPM_MAX_WAIT_MS" => "1000",
                    _ => return None,
                }
                .to_owned(),
            )
        };
        for (flag, value, valid) in [
            ("--moe-balance", "hybrid_hot", false),
            ("--chunk-tokens", "4096", true),
            ("--chunk-tokens", "8192", true),
            ("--chunk-tokens", "16384", true),
            ("--chunk-tokens", "16448", false),
        ] {
            let mut args = base.to_vec();
            args.extend([flag.into(), value.into()]);
            assert_eq!(Options::parse_with_engine_env(&args, |_| None).is_ok(), valid);
        }
        let from_env = Options::parse_with_engine_env(&base, env)?;
        let p = from_env.launch.profile().unwrap();
        assert_eq!((p.tp, p.quant.as_str()), (4, "mxfp4_fp8"));
        assert_eq!(
            (&*p.attn_mode, &*p.moe_balance, &*p.comm_mode),
            ("dp", "column_split", "host_mailbox")
        );
        assert_eq!(p.engram_dir.as_deref(), Some("/env"));
        assert!(!p.engram_prefetch && !p.ram_kv_offload && !p.tp_fused_ar);
        assert_eq!(p.ram_kv_budget_bytes, Some(2 << 30));
        assert_eq!((p.lpm_max_skips, p.lpm_max_wait_ms), (8, 1000));
        let mut args = base.to_vec();
        let flags = [
            "--tp",
            "3",
            "--quant",
            "fitq_hybrid",
            "--attn-mode",
            "tp",
            "--moe-balance",
            "ep",
            "--comm-mode",
            "ce_ring",
            "--engram-dir",
            "/cli",
            "--engram-prefetch",
            "--ram-kv-offload",
            "--ram-kv-budget",
            "512m",
            "--tp-fused-ar",
            "--lpm-max-skips",
            "0",
            "--lpm-max-wait-ms",
            "7",
        ];
        for flag in flags.iter().filter(|f| f.starts_with("--")) {
            assert!(Options::usage().contains(flag));
        }
        args.extend(flags.map(String::from));
        for o in [
            Options::parse_with_engine_env(&args, env)?,
            Options::parse_with_engine_env(&args, |_| Some("bad".into()))?,
        ] {
            let p = o.launch.profile().unwrap();
            assert_eq!((p.tp, p.quant.as_str()), (3, "fitq_hybrid"));
            assert_eq!(
                (&*p.attn_mode, &*p.moe_balance, &*p.comm_mode),
                ("tp", "ep", "ce_ring")
            );
            assert!(p.engram_prefetch && p.ram_kv_offload && p.tp_fused_ar);
            assert_eq!(p.ram_kv_budget_bytes, Some(512 << 20));
            assert_eq!((p.lpm_max_skips, p.lpm_max_wait_ms), (0, 7));
            let m: Value = serde_json::from_slice(&o.launch.manifest()?)?;
            assert_eq!(m["engram_dir"], "/cli");
        }
        assert!(!Options::wants_help(
            &["--engram-dir", "--help"].map(String::from)
        ));
        for flag in [
            "--no-engram-prefetch",
            "--no-ram-kv-offload",
            "--no-tp-fused-ar",
        ] {
            assert!(Options::wants_help(&[flag, "--help"].map(String::from)));
            args.push(flag.into());
        }
        let o = Options::parse_with_engine_env(&args, |_| None)?;
        let p = o.launch.profile().unwrap();
        assert!(!p.engram_prefetch && !p.ram_kv_offload && !p.tp_fused_ar);
        Ok(())
    }
    // @end
    // @end
    // @end

    // @card model_deepseek_v41_flash
    // @card quant_fitq20
    // @card capability_drafter
    #[test]
    fn deepseek_cli_draft_and_invalid_options() -> Result<()> {
        let parse = |extra: &[&str]| {
            let mut args = ["--profile", TP2, "--checkpoint", "/target"]
                .map(String::from)
                .to_vec();
            args.extend(extra.iter().map(|s| s.to_string()));
            Options::parse_with_engine_env(&args, |_| None)
        };
        for (slots, bounds) in [("1", [1, 0]), ("7", [1, 7]), ("34", [1, 34]), ("64", [1, 64])] {
            let o = parse(&["--slots", slots])?;
            assert_eq!(o.launch.profile().unwrap().graph_rows, bounds);
        }
        let off = parse(&["--no-graph"])?;
        assert_eq!(off.launch.profile().unwrap().graph_count, 0);
        let tuned = parse(&["--prompt-lookup", "--dead-row-tau", "0.125"])?;
        let m: Value = serde_json::from_slice(&tuned.launch.manifest()?)?;
        assert_eq!(m["dead_row_tau"], 0.125);
        let disabled = parse(&[
            "--no-prompt-lookup",
            "--no-suffix-draft",
            "--no-token-recycle",
        ])?;
        let p = disabled.launch.profile().unwrap();
        assert_eq!((p.n_verify_cap, p.dead_row_tau), (0, 0.));
        let o = parse(&["--drafter", "omit"])?;
        let p = o.launch.profile().unwrap();
        assert_eq!(p.draft, "off");
        assert!(p.drafter_path.is_none());
        let o = parse(&["--drafter", "omit", "--prompt-lookup", "--copy-verify"])?;
        let m: Value = serde_json::from_slice(&o.launch.manifest()?)?;
        assert_eq!(m["drafter"], "off");
        assert_eq!(m["target_verify"], true);
        assert!(o.launch.profile().unwrap().verify_slots() > 0);
        let o = parse(&["--drafter", "/draft", "--draft-k", "63"])?;
        let m: Value = serde_json::from_slice(&o.launch.manifest()?)?;
        assert_eq!(m["draft"], "dflash2");
        assert_eq!(m["draft_max_k"], 63);
        assert_eq!(m["drafter_path"], "/draft");
        for bad in [
            ["--dead-row-tau", "1.1"],
            ["--n-verify-cap", "65"],
            ["--table-mode", "page_cache"],
            ["--draft-cum-conf", "-0.1"],
            ["--draft-proposal-cost", "NaN"],
            ["--draft-verify-cost", "-1"],
            ["--draft-min-accept-ema", "inf"],
            ["--draft-k", "64"],
            ["--tp", "5"],
            ["--quant", "q4"],
            ["--attn-mode", "bad"],
            ["--comm-mode", "bad"],
            ["--moe-balance", "bad"],
            ["--engram-dir", " "],
            ["--ram-kv-budget", "bad"],
            ["--lpm-max-skips", "-1"],
            ["--lpm-max-wait-ms", "-1"],
            ["--slots", "129"],
        ] {
            assert!(parse(&bad).is_err(), "{bad:?}");
        }
        Ok(())
    }
    // @end
    // @end
    // @end

    #[test]
    fn deepseek_fitq20_tp2_launch() -> Result<()> {
        let mut args = [
            "--profile",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../configs/deepseek_v41_fitq20_tp2.toml"
            ),
            "--checkpoint",
            "/weights/flash",
            "--no-draft",
            "--tp",
            "2",
        ]
        .map(String::from);
        let launch = Options::parse(&args)?.launch;
        let profile = launch.profile().unwrap();
        assert_eq!((profile.tp, profile.n_verify_cap), (2, 0));
        assert_eq!(launch.prefix_cache_mode(), PrefixCacheMode::VramRam);
        let manifest: Value = serde_json::from_slice(&launch.manifest()?)?;
        assert_eq!(manifest["quant"], "fitq20");
        assert_eq!(manifest["drafter"], "off");
        assert_eq!(manifest["draft"], "off");
        assert!(manifest["engram_dir"].is_string());
        assert!(manifest.get("mock").is_none());
        *args.last_mut().unwrap() = "5".into();
        assert!(Options::parse(&args).is_err());
        Ok(())
    }

    #[test]
    fn engram_dir_cli_help_and_worker_env_propagation() -> Result<()> {
        assert!(Options::usage().contains("--engram-dir PATH"));
        assert!(!Options::wants_help(&["--engram-dir", "--help"].map(String::from)));
        assert!(Options::wants_help(
            &["--engram-dir", "/weights/engram", "--help"].map(String::from)
        ));
        let profile = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/deepseek_v41_fitq20_tp2.toml"
        );
        let opts = Options::parse(
            &[
                "--profile",
                profile,
                "--checkpoint",
                "/weights/flash",
                "--tp",
                "2",
                "--slots",
                "34",
                "--chunk-tokens",
                "8192",
                "--load-threads",
                "24",
                "--engram-dir",
                "/weights/engram",
            ]
            .map(String::from),
        )?;
        let profile_opts = opts.launch.profile().unwrap();
        assert_eq!(profile_opts.engram_dir.as_deref(), Some("/weights/engram"));
        assert_eq!((profile_opts.n_active, profile_opts.chunk_tokens), (34, 8192));
        let manifest: Value = serde_json::from_slice(&opts.launch.manifest()?)?;
        assert_eq!(manifest["engram_dir"], "/weights/engram");
        // Exercise the inherited worker environment without mutating parallel tests.
        if std::env::var_os("TEST_DSV41_CHILD").is_some() {
            assert_eq!(std::env::var("HDLAB_LOAD_THREADS")?, "24");
            return Ok(());
        }
        let mut child = std::process::Command::new(std::env::current_exe()?);
        child.args(["--exact", "tests::engram_dir_cli_help_and_worker_env_propagation"]);
        for (key, value) in &opts.env_overrides {
            if let Some(value) = value {
                child.env(key, value);
            }
        }
        assert!(child.env("TEST_DSV41_CHILD", "1").status()?.success());
        let absent = Options::parse(
            &["--profile", profile, "--checkpoint", "/weights/flash"].map(String::from),
        )?;
        assert_eq!(absent.launch.profile().unwrap().engram_dir, None);
        for bad in [
            vec!["--profile", profile, "--checkpoint", "/weights/flash", "--engram-dir", " "],
            vec!["--profile", profile, "--checkpoint", "/weights/flash", "--engram-dir"],
        ] {
            let bad: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(Options::parse(&bad).is_err());
        }
        Ok(())
    }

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
                "--max-tools", "512",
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
            ("HDLAB_MAX_TOOLS", Some("512")),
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

        // Validate dedicated 8 GB FITQ 2.0 DFlash-2 & NoDraft profiles.
        let p8_draft = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/glimmer15_fitq20_dflash2_tp1_8gb.toml"
        );
        let p8_nodraft = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/glimmer15_fitq20_tp1_8gb.toml"
        );
        let o8d = Options::parse(&["--profile", p8_draft, "--checkpoint", "/tmp/ckpt"].map(String::from))?;
        let d8 = o8d.launch.profile().unwrap();
        assert_eq!((d8.n_active, d8.n_pm, d8.chunk_tokens, d8.guard_bytes), (2, 0, 256, 320 << 20));
        assert_eq!((d8.watermarks.min_free_kv_pct_new, d8.watermarks.min_free_kv_pct_long_ctx), (5, 0));
        assert_eq!(d8.draft, "dflash2");
        let o8n = Options::parse(&["--profile", p8_nodraft, "--checkpoint", "/tmp/ckpt"].map(String::from))?;
        let n8 = o8n.launch.profile().unwrap();
        assert_eq!((n8.n_active, n8.n_pm, n8.chunk_tokens, n8.guard_bytes), (2, 0, 256, 256 << 20));
        assert_eq!(n8.draft, "off");
        Ok(())
    }
}

#[test]
fn ced_precedence_and_legacy_conflict() -> Result<()> {
    use hdlab_core::prefill::CedMode;
    let mut args = [
        "--profile",
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/deepseek_v41_fitq20_tp2.toml"
        ),
        "--checkpoint",
        "/weights",
    ]
    .map(String::from)
    .to_vec();
    let opts = Options::parse_with_env(&args, |_| None, |_| None)?;
    let p = opts.launch.profile().unwrap();
    assert_eq!(p.ced_mode(), CedMode::Exact);
    let env = |name: &str| match name {
        "HDLAB_DSV41_CED_MODE" => Some("fast".into()),
        _ => None,
    };
    let opts = Options::parse_with_env(&args, |_| None, env)?;
    let p = opts.launch.profile().unwrap();
    assert_eq!(p.ced_mode(), CedMode::Fast);
    assert_eq!(opts.launch.prefix_cache_mode(), PrefixCacheMode::Off);
    args.extend(["--ced-mode", "off"].map(String::from));
    let opts = Options::parse_with_env(&args, |_| None, env)?;
    let p = opts.launch.profile().unwrap();
    assert_eq!(p.ced_mode(), CedMode::Off);
    args.extend(["--yoco-replay-tokens", "512"].map(String::from));
    assert!(Options::parse_with_env(&args, |_| None, env).is_err());
    Ok(())
}

#[test]
fn spec_flags_env_toml_and_defaults() -> Result<()> {
    use serde_json::Value;
    let mut args = [
        "--profile",
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
        ),
        "--checkpoint",
        "/weights",
    ]
    .map(str::to_owned)
    .to_vec();
    let defaults = Options::parse_with_env(&args, |_| None, |_| None)?;
    let p = defaults.launch.profile().unwrap();
    assert!(!p.prompt_lookup && p.relax_auto_backoff && p.relax_thinking_only);
    assert_eq!(p.draft_verify_row_budget, 48);
    let env = |name: &str| {
        Some(
            match name {
                "HDLAB_PROMPT_LOOKUP" => "on",
                "HDLAB_RELAX_AUTO_BACKOFF" => "no",
                "HDLAB_DRAFT_VERIFY_ROW_BUDGET" => "256",
                "HDLAB_RELAX_TOPK" => "3",
                "HDLAB_DRAFTER_BATCH" => "/env",
                "HDLAB_CP_KV_DEGREE" => "2",
                _ => return None,
            }
            .to_owned(),
        )
    };
    assert!(Options::parse_with_env(&args, |_| None, env).is_err());
    args[1] = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/deepseek_v41_fitq20_tp2.toml"
    )
    .into();
    args.extend(["--drafter", "/general", "--draft-k", "5"].map(str::to_owned));
    let options = Options::parse_with_env(&args, |_| None, env)?;
    let p = options.launch.profile().unwrap();
    assert!(p.prompt_lookup && !p.relax_auto_backoff);
    assert_eq!(
        (
            p.draft_verify_row_budget,
            p.relax_topk,
            p.execution.cp_kv_degree
        ),
        (256, 3, 2)
    );
    assert_eq!(p.drafter_batch.as_deref(), Some("/env"));
    for &key in SPEC_SWITCHES.iter().chain(SPEC_VALUES) {
        assert!(Options::usage().contains(&format!("--{key}")), "{key}");
    }
    args.extend(
        [
            "--no-prompt-lookup",
            "--suffix-draft",
            "--token-recycle",
            "--copy-verify",
            "--varlen-verify-budget",
            "--draft-verify-row-budget",
            "320",
            "--drafter-ko",
            "/ko",
            "--drafter-batch",
            "/batch",
            "--no-relax-thinking-only",
            "--relax-topk",
            "4",
            "--relax-logit-delta",
            "0.5",
            "--relax-auto-backoff",
            "--draft-typical",
            "--draft-typical-eps",
            "0.12",
            "--draft-typical-alpha",
            "0.25",
            "--draft-fuzzy-js",
            "0.05",
            "--moe-mass-threshold",
            "0.95",
            "--moe-min-experts",
            "2",
            "--moe-relative-drop",
            "0.1",
            "--moe-renorm",
            "--sere-threshold",
            "0.8",
            "--yoco-replay-tokens",
            "32",
            "--green-ctx",
            "--priority-sm-pct",
            "25",
            "--priority-sm-count",
            "16",
            "--dbo",
            "--dbo-min-rows",
            "64",
            "--cp-kv-degree",
            "1",
        ]
        .map(str::to_owned),
    );
    let options = Options::parse_with_env(
        &args,
        |_| None,
        |name| {
            if name == "HDLAB_RELAX_TOPK" {
                Some("bad".into())
            } else {
                env(name)
            }
        },
    )?;
    let m: Value = serde_json::from_slice(&options.launch.manifest()?)?;
    for &s in SPEC_SWITCHES {
        assert_eq!(
            m[s.replace('-', "_")],
            !matches!(s, "prompt-lookup" | "relax-thinking-only"),
            "{s}"
        );
    }
    for &s in SPEC_VALUES {
        let pos = args.iter().position(|x| x == &format!("--{s}")).unwrap();
        let v = &m[s.replace('-', "_")];
        if let Some(n) = v.as_f64() {
            assert!((n - args[pos + 1].parse::<f64>()?).abs() < 1e-6, "{s}");
        } else {
            assert_eq!(v, &args[pos + 1]);
        }
    }
    let pos = args.iter().position(|s| s == "--priority-sm-count").unwrap();
    args[pos] = "--green-priority-sms".into();
    for count in [32, 40, 48] {
        args[pos + 1] = count.to_string();
        let alias = Options::parse_with_env(&args, |_| None, env)?;
        assert_eq!(alias.launch.profile().unwrap().priority_sm_count, count);
    }
    assert_eq!(m["draft_verify_row_budget"], 320);
    assert_eq!(m["draft_max_k"], 63);
    assert_eq!(m["draft_proposal_max_k"], 5);
    Ok(())
}

#[test]
fn verify_budget_env_and_no_draft_are_scoped() -> Result<()> {
    let parse = |file: &str, flags: &[&str]| {
        let path = format!("{}/../../configs/{file}.toml", env!("CARGO_MANIFEST_DIR"));
        let args = ["--profile", &path, "--checkpoint", "/weights"]
            .into_iter()
            .chain(flags.iter().copied())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        Options::parse_with_env(
            &args,
            |_| None,
            |key| match key {
                "HDLAB_DRAFT_VERIFY_ROW_BUDGET" => Some("128".into()),
                "HDLAB_SUFFIX_DRAFT" | "HDLAB_TOKEN_RECYCLE" if flags.contains(&"--no-draft") => {
                    Some("1".into())
                }
                _ => None,
            },
        )
    };
    for (explicit, expected) in [("1", 65), ("96", 96)] {
        let args = [
            "--profile",
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../configs/deepseek_v41_fitq20_tp2.toml"
            ),
            "--checkpoint",
            "/weights",
            "--drafter-batch",
            "/batch",
        ]
        .map(str::to_owned);
        let options = Options::parse_with_env(
            &args,
            |_| None,
            |key| (key == "HDLAB_DRAFT_MAX_ACTIVE").then(|| explicit.to_owned()),
        )?;
        assert_eq!(
            options.launch.profile().unwrap().draft_auto_max_active,
            expected
        );
        assert!(
            options
                .env_overrides
                .contains(&("HDLAB_DRAFT_MAX_ACTIVE", Some(expected.to_string())))
        );
    }
    let history = parse(
        "deepseek_v41_fitq20_tp2",
        &["--drafter", "omit", "--suffix-draft"],
    )?;
    let p = history.launch.profile().unwrap();
    assert_eq!(p.draft, "off");
    assert!(p.no_learn());
    assert_eq!(p.draft_verify_row_budget, 128);
    for (file, rows) in [
        ("glimmer15_fitq10_dflash2_tp1_auto", 64),
        ("glimmer15_fitq20_dflash2_tp1_auto", 64),
        ("qwen4_35b_fitq10_tp1", 0),
        ("gemma4_31b_bf16_tp1", 0),
        ("deepseek_v41_fitq20_tp2", 128),
        ("deepseek_v41_mxfp4_tp4", 128),
    ] {
        let options = parse(file, &[])?;
        assert_eq!(
            options.launch.profile().unwrap().draft_verify_row_budget,
            rows
        );
        let off = parse(
            file,
            &[
                "--no-draft",
                "--prompt-lookup",
                "--copy-verify",
                "--varlen-verify-budget",
                "--relax-topk",
                "4",
                "--draft-typical",
                "--draft-fuzzy-js",
                "0.1",
                "--drafter-batch",
                "/batch",
                "--draft-verify-row-budget",
                "96",
            ],
        )?;
        let p = off.launch.profile().unwrap();
        assert_eq!(p.draft, "off");
        assert!(!p.no_learn() && !p.varlen_verify_budget && !p.relax_enabled());
        assert_eq!((p.verify_slots(), p.draft_verify_row_budget), (0, 0));
        assert_eq!((p.n_verify_cap, p.dead_row_tau), (0, 0.));
        assert!(p.drafter_batch.is_none() && p.throttle(63).is_none());
        if p.deepseek_v41() {
            let m: serde_json::Value = serde_json::from_slice(&off.launch.manifest()?)?;
            for key in [
                "target_verify",
                "prompt_lookup",
                "suffix_draft",
                "token_recycle",
                "copy_verify",
                "varlen_verify_budget",
                "draft_typical",
                "relax_thinking_only",
                "relax_auto_backoff",
            ] {
                assert_eq!(m[key], false, "{file}: {key}");
            }
            assert_eq!(m["drafter"], "off");
            assert_eq!(m["draft"], "off");
            assert_eq!(m["relax_topk"], 0);
            assert_eq!(m["draft_fuzzy_js"], 0.);
            assert_eq!(m["dead_row_tau"], 0.);
            assert_eq!(m["ram_kv_offload"], true);
            assert_eq!(m["engram_prefetch"], true);
            assert_eq!(m["tp_fused_ar"], true);
        }
    }
    Ok(())
}

// @card model_deepseek_v41_flash
// @card quant_fitq20
// @card capability_drafter
#[test]
fn tuning_overrides_follow_source_precedence() -> Result<()> {
    let mut args = [
        "--profile",
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/deepseek_v41_fitq20_tp2.toml"
        ),
        "--checkpoint",
        "/weights",
        "--drafter-ko",
        "/ko",
    ]
    .map(str::to_owned)
    .to_vec();
    let settings = [
        ("n-verify-cap", "3", "5"),
        ("table-mode", "ram", "nvme-cache"),
        ("dead-row-tau", "0.1", "0"),
        ("draft-cum-conf", "0.15", "0.25"),
        ("draft-proposal-cost", "1.5", "0.5"),
        ("draft-verify-cost", "1.75", "1.25"),
        ("draft-min-accept-ema", "2", "3"),
    ];
    let env = |name: &str| {
        settings.iter().find_map(|(flag, value, _)| {
            (name == format!("HDLAB_{}", flag.replace('-', "_").to_ascii_uppercase()))
                .then(|| value.to_string())
        })
    };
    let options = Options::parse_with_env(&args, |_| None, env)?;
    let p = options.launch.profile().unwrap();
    assert_eq!((p.n_verify_cap, p.table_mode.as_str()), (3, "ram"));
    assert_eq!(
        (p.dead_row_tau, p.draft_cumulative_confidence_threshold),
        (0.1, 0.15)
    );
    assert_eq!(
        (
            p.draft_proposal_cost,
            p.draft_verify_cost,
            p.draft_min_accept_ema
        ),
        (1.5, 1.75, Some(2.))
    );
    for (flag, _, value) in settings {
        assert!(Options::usage().contains(&format!("--{flag}")));
        args.extend([format!("--{flag}"), value.to_owned()]);
    }
    let options = Options::parse_with_env(&args, |_| None, |key| env(key).map(|_| "bad".into()))?;
    let p = options.launch.profile().unwrap();
    assert_eq!((p.n_verify_cap, p.table_mode.as_str()), (5, "nvme-cache"));
    assert_eq!(
        (p.dead_row_tau, p.draft_cumulative_confidence_threshold),
        (0., 0.25)
    );
    assert_eq!(
        (
            p.draft_proposal_cost,
            p.draft_verify_cost,
            p.draft_min_accept_ema
        ),
        (0.5, 1.25, Some(3.))
    );
    let m: serde_json::Value = serde_json::from_slice(&options.launch.manifest()?)?;
    assert_eq!(m["draft_cum_conf"], 0.25);
    assert_eq!(m["dead_row_tau"], 0.);
    args.push("--no-draft".into());
    let off = Options::parse_with_env(&args, |_| None, env)?;
    let p = off.launch.profile().unwrap();
    assert_eq!(
        (p.draft.as_str(), p.dead_row_tau, p.n_verify_cap),
        ("off", 0., 0)
    );
    assert!(!p.no_learn() && !p.varlen_verify_budget);
    Ok(())
}
// @end
// @end
// @end

// @card capability_vision
#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn glimmer_cli_vision_dir_is_accepted_and_forwarded() -> Result<()> {
    let profile = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/glimmer15_fitq20_dflash2_tp1_8gb.toml");
    let args = vec![
        "--profile".into(),
        profile.display().to_string(),
        "--checkpoint".into(),
        "/tmp/glimmer-t3".into(),
        "--vision".into(),
        "/tmp/vision_fq4".into(),
        "--api-key".into(),
        "k".into(),
    ];
    let opts = Options::parse_with_env(&args, |_| None, |_| None)?;
    let prof = opts.launch.profile().expect("live profile");
    assert!(prof.vision);
    assert_eq!(prof.vision_path.as_deref(), Some("/tmp/vision_fq4"));
    assert_eq!(prof.max_vision_pixels, 16_777_216);
    assert_eq!(prof.max_image_tiles, 4_096);
    assert!(opts
        .env_overrides
        .iter()
        .any(|(k, v)| *k == "HDLAB_GLIMMER_VISION_DIR" && v.as_deref() == Some("/tmp/vision_fq4")));
    // Explicit --no-vision clears inherited HDLAB_GLIMMER_VISION_DIR.
    let no_vis_args = vec![
        "--profile".into(),
        profile.display().to_string(),
        "--checkpoint".into(),
        "/tmp/glimmer-t3".into(),
        "--no-vision".into(),
        "--api-key".into(),
        "k".into(),
    ];
    let no_vis = Options::parse_with_env(
        &no_vis_args,
        |k| (k == "HDLAB_GLIMMER_VISION_DIR").then(|| "/inherited".into()),
        |_| None,
    )?;
    assert!(!no_vis.launch.profile().unwrap().vision);
    assert!(no_vis
        .env_overrides
        .iter()
        .any(|(k, v)| *k == "HDLAB_GLIMMER_VISION_DIR" && v.is_none()));
    Ok(())
}
// @end
