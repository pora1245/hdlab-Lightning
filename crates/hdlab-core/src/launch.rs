//! Private worker launch settings and the smaller, public backend manifest.
//! The HTTP credential and served model alias never cross this boundary.
pub use crate::planner::PrefixCacheMode;
use crate::{
    planner::{Profile, parse_kv_tokens},
    state::Execution,
};
// @card model_deepseek_v41_flash
use anyhow::{Context, Result, ensure};
// @end use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
pub const HDLAB_FEATURE_VRAM_PREFIX_CACHE: u64 = 1 << 11;
pub const HDLAB_FEATURE_VRAM_STATE_RAM: u64 = 1 << 12;
/// Set only when the backend retained hardware Green Contexts across all ranks.
pub const HDLAB_FEATURE_GREEN_CTX_ACTIVE: u64 = 1 << 13;
pub const HDLAB_FEATURE_CED_V1: u64 = 1 << 14;
use std::path::PathBuf;

// @card model_deepseek_v41_flash
fn engram_dir(checkpoint: &str, env: Option<std::ffi::OsString>) -> PathBuf {
    env.filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(checkpoint).with_file_name("DeepSeek-V4.1-Flash-1214-engram")
        })
}
// @end

#[derive(Clone, Debug, Deserialize, Serialize)]
pub enum Launch {
    Mock(Execution),
    MockWithMode(Execution, PrefixCacheMode),
    Profile {
        profile: Box<Profile>,
        checkpoint: Option<PathBuf>,
    },
}
impl Launch {
    pub fn profile(&self) -> Option<&Profile> {
        match self {
            Self::Mock(_) | Self::MockWithMode(..) => None,
            Self::Profile { profile, .. } => Some(profile),
        }
    }
    pub fn execution(&self) -> Execution {
        match self {
            Self::Mock(e) | Self::MockWithMode(e, _) => *e,
            Self::Profile { profile, .. } => profile.execution,
        }
    }
    pub fn live(&self) -> bool {
        matches!(
            self,
            Self::Profile {
                checkpoint: Some(_),
                ..
            }
        )
    }
    /// Checkpoint SAVE/RESTORE support belongs to the driver, independent of
    /// the served alias and the tokenizer's chat format.
    pub fn supports_checkpoint_offload(&self) -> bool {
        self.vram_prefix_cache_enabled() || self.ram_checkpoint_offload_enabled()
    }
    pub fn prefix_cache_mode(&self) -> PrefixCacheMode {
        // @card model_deepseek_v41_flash
        // Fast warm-up depends on the original split. External taps are not snapshotted.
        if self.profile().is_some_and(|p| {
            p.deepseek_v41()
                && (p.ced_mode() == crate::prefill::CedMode::Fast
                    || matches!(p.draft.as_str(), "dflash2" | "eagle3")
                    || p.drafter_ko.is_some()
                    || p.drafter_batch.is_some())
        }) {
            return PrefixCacheMode::Off;
        }
        // @end
        let mode = match self {
            Self::MockWithMode(_, m) => *m,
            _ => self
                .profile()
                .and_then(|p| p.prefix_cache_mode)
                .unwrap_or_default(),
        };
        // @card model_deepseek_v41_flash
        // The ready handshake still checks actual driver support.
        if self.profile().is_some_and(Profile::deepseek_v41) {
            return mode;
        }
        // @end
        mode.for_topology(
            self.profile().map_or(1, |p| p.tp as usize),
            self.execution().cp_kv_degree as u8,
        )
    }
    pub fn set_mode(&mut self, m: PrefixCacheMode) {
        match self {
            Self::Profile { profile, .. } => profile.prefix_cache_mode = Some(m),
            _ => *self = Self::MockWithMode(self.execution(), m),
        }
    }
    pub fn resolve_env(&mut self) -> Result<()> {
        self.resolve_env_with_overrides(None, None)
    }

    /// Resolve env and CLI overrides with strict precedence: CLI > env > TOML.
    /// `0` means uncapped (full GPU VRAM / full remaining KV pool).
    pub fn resolve_env_with_overrides(
        &mut self,
        cli_context: Option<u64>,
        cli_max_vram: Option<u64>,
    ) -> Result<()> {
        self.resolve_env_with_full_overrides(cli_context, None, cli_max_vram)
    }

    pub fn resolve_env_with_full_overrides(
        &mut self,
        cli_context: Option<u64>,
        cli_max_model_len: Option<u64>,
        cli_max_vram: Option<u64>,
    ) -> Result<()> {
        let env_avail = std::env::var("HDLAB_AVAILABLE_BYTES").ok();
        let env_vram_mib = std::env::var("HDLAB_MAX_VRAM_MIB").ok();
        let env_kv = std::env::var("HDLAB_MAX_KV_TOKENS").ok();
        let env_req_ctx = std::env::var("HDLAB_MAX_MODEL_LEN").ok();
        if let Self::Profile { profile, .. } = self {
            if let Some(tokens) = cli_max_model_len {
                profile.max_model_len = Some(tokens);
            } else if let Some(raw) = env_req_ctx.as_deref().filter(|v| !v.trim().is_empty()) {
                let tokens = parse_kv_tokens(raw)
                    .map_err(|e| anyhow::anyhow!("invalid HDLAB_MAX_MODEL_LEN {raw:?}: {e}"))?;
                profile.max_model_len = Some(tokens);
            }
        }
        self.resolve_env_with_sources(
            cli_context,
            cli_max_vram,
            env_kv.as_deref(),
            env_avail.as_deref(),
            env_vram_mib.as_deref(),
        )
    }

    pub fn resolve_env_with_sources(
        &mut self,
        cli_context: Option<u64>,
        cli_max_vram: Option<u64>,
        env_max_kv_tokens: Option<&str>,
        env_available_bytes: Option<&str>,
        env_max_vram_mib: Option<&str>,
    ) -> Result<()> {
        self.set_mode(PrefixCacheMode::resolve(
            Some(self.prefix_cache_mode()),
            std::env::var("HDLAB_PREFIX_CACHE_MODE").ok().as_deref(),
            std::env::var("HDLAB_CHECKPOINT_OFFLOAD").ok().as_deref(),
        )?);
        let Self::Profile { profile, .. } = self else {
            return Ok(());
        };
        if let Some(bytes) = cli_max_vram {
            profile.available_bytes = (bytes > 0).then_some(bytes);
        } else if let Some(raw) = env_available_bytes.filter(|v| !v.trim().is_empty()) {
            let bytes: u64 = raw
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid HDLAB_AVAILABLE_BYTES {raw:?}"))?;
            profile.available_bytes = (bytes > 0).then_some(bytes);
        } else if let Some(raw) = env_max_vram_mib.filter(|v| !v.trim().is_empty()) {
            let mib: u64 = raw
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid HDLAB_MAX_VRAM_MIB {raw:?}"))?;
            let bytes = mib
                .checked_mul(1 << 20)
                .ok_or_else(|| anyhow::anyhow!("HDLAB_MAX_VRAM_MIB overflow"))?;
            profile.available_bytes = (bytes > 0).then_some(bytes);
        }
        if let Some(tokens) = cli_context {
            profile.max_kv_tokens = Some(tokens);
        } else if let Some(raw) = env_max_kv_tokens.filter(|v| !v.trim().is_empty()) {
            let tokens = parse_kv_tokens(raw)
                .map_err(|e| anyhow::anyhow!("invalid HDLAB_MAX_KV_TOKENS {raw:?}: {e}"))?;
            profile.max_kv_tokens = Some(tokens);
        }
        profile.validate()?;
        Ok(())
    }
    pub fn vram_prefix_cache_enabled(&self) -> bool {
        self.prefix_cache_mode().vram_enabled()
    }
    pub fn ram_checkpoint_offload_enabled(&self) -> bool {
        self.prefix_cache_mode().ram_enabled()
    }
    pub fn validate(&self, ranks: u32, capacity: u32) -> Result<()> {
        ensure!(hdlab_sys::supported_abi_ranks(ranks));
        self.execution().validate_for_ranks(ranks)?;
        ensure!((1..=256).contains(&capacity));
        if let Some(p) = self.profile() {
            p.validate()?;
            p.validate_build()?;
            ensure!(p.tp == ranks && p.n_active == capacity);
        }
        Ok(())
    }
    pub fn encode(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
    pub fn decode(data: &str) -> Result<Self> {
        Ok(serde_json::from_str(data)?)
    }
    pub fn manifest(&self) -> Result<Vec<u8>> {
        // @card capability_drafter
        self.manifest_with_dspark(false)
    }
    pub fn manifest_with_dspark(&self, skip_multi_ingest: bool) -> Result<Vec<u8>> {
        // @end let skip_multi_ingest = false;
        let e = self.execution();
        e.validate()?;
        let p = self.profile();
        let checkpoint = match self {
            Self::Profile {
                checkpoint: Some(dir),
                ..
            } => dir
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("invalid checkpoint path"))?,
            _ => "",
        };
        // Keep private launch fields (including fast_math) out of OpenC even
        // when the Rust execution or profile schema grows.
        let mut value = json!({
            "model": p.map_or("mock", |p| p.model.as_str()),
            "checkpoint_dir": checkpoint,
            "ple_table": p.and_then(|p| p.ple_table.as_deref()).unwrap_or("int8row"),
            "vision": p.is_some_and(|p| p.vision),
            // @card model_deepseek_v41_flash
            "drafter": p.map_or("off", |p| if p.dspark() && !p.deepseek_v41() { "block-tap" } else { p.draft.as_str() }),
            // @end "drafter": p.map_or("off", |p| if p.dspark() { "block-tap" } else { p.draft.as_str() }),
            "available_bytes": p.and_then(|p| p.available_bytes).unwrap_or(0),
            "exec_mode": e.exec_mode,
            "router_precision": e.router_precision,
            "linear_state_dtype": e.linear_state_dtype,
            "hw_fp8": e.hw_fp8,
            "kv_format": e.kv_format,
            "v_rot_enabled": e.v_rot_enabled,
            "rht_sign_mask_version": e.rht_sign_mask_version,
            "draft_kv_format": e.draft_kv_format,
            "draft_window_cap": e.draft_window_cap,
            "draft_sink_tokens": e.draft_sink_tokens,
            "draft_kv_offload": e.draft_kv_offload,
            "dspark_skip_multi_ingest": skip_multi_ingest,
            "cp_kv_degree": e.cp_kv_degree,
            "attn_kv_shard_mode": e.attn_kv_shard_mode,
        });
        if let Some(profile) = p.filter(|p| p.draft_cumulative_confidence_threshold > 0.) {
            value["draft_cum_conf"] = json!(profile.draft_cumulative_confidence_threshold);
        }
        // @card model_gemma4
        if let Some(profile) = p.filter(|profile| profile.gemma4()) {
            value["quant"] = json!(profile.quant);
        }
        // @end
        // @card model_deepseek_v41_flash
        if let Some(profile) = p.filter(|profile| profile.deepseek_v41()) {
            profile.validate()?;
            let tables = profile
                .engram_dir
                .as_ref()
                .map(PathBuf::from)
                .unwrap_or_else(|| engram_dir(checkpoint, std::env::var_os("DSV41_ENGRAM_DIR")));
            value["attn_mode"] = json!(profile.attn_mode);
            value["moe_balance"] = json!(profile.moe_balance);
            value["comm_mode"] = json!(profile.comm_mode);
            value["engram_prefetch"] = json!(profile.engram_prefetch);
            value["ram_kv_offload"] = json!(profile.ram_kv_offload);
            value["ram_kv_budget_bytes"] = json!(profile.ram_kv_budget_bytes);
            value["tp_fused_ar"] = json!(profile.tp_fused_ar);
            // The native arena checks max_k against draft_max_k. A copy
            // verifier can be wider than the learned proposal block.
            value["draft_max_k"] = json!(profile.verify_depth());
            value["draft_proposal_max_k"] = json!(profile.draft_max_k);
            value["draft_verify_row_budget"] = json!(profile.draft_verify_row_budget);
            value["prompt_lookup"] = json!(profile.prompt_lookup);
            value["suffix_draft"] = json!(profile.suffix_draft);
            value["token_recycle"] = json!(profile.token_recycle);
            value["copy_verify"] = json!(profile.copy_verify);
            value["varlen_verify_budget"] = json!(profile.varlen_verify_budget);
            value["dead_row_tau"] = json!(profile.dead_row_tau);
            value["drafter_ko"] = json!(profile.drafter_ko.as_deref().unwrap_or_default());
            value["drafter_batch"] = json!(profile.drafter_batch.as_deref().unwrap_or_default());
            value["relax_thinking_only"] = json!(profile.relax_thinking_only);
            value["relax_topk"] = json!(profile.relax_topk);
            value["relax_logit_delta"] = json!(profile.relax_logit_delta);
            value["relax_auto_backoff"] = json!(profile.relax_auto_backoff);
            value["draft_typical"] = json!(profile.draft_typical);
            value["draft_typical_eps"] = json!(profile.draft_typical_eps);
            value["draft_typical_alpha"] = json!(profile.draft_typical_alpha);
            value["draft_fuzzy_js"] = json!(profile.draft_fuzzy_js);
            value["moe_mass_threshold"] = json!(profile.moe_mass_threshold);
            value["moe_min_experts"] = json!(profile.moe_min_experts);
            value["moe_relative_drop"] = json!(profile.moe_relative_drop);
            value["moe_renorm"] = json!(profile.moe_renorm);
            value["sere_threshold"] = json!(profile.sere_threshold);
            value["yoco_replay_tokens"] = json!(profile.yoco_replay_tokens);
            value["prefill_version"] = json!(1);
            value["prefill_ced_mode"] = json!(profile.ced_mode() as u32);
            value["green_ctx"] = json!(profile.green_ctx);
            value["priority_sm_pct"] = json!(profile.priority_sm_pct);
            value["priority_sm_count"] = json!(profile.priority_sm_count);
            value["dbo"] = json!(profile.dbo);
            value["dbo_min_rows"] = json!(profile.dbo_min_rows);
            value["engram_dir"] = serde_json::to_value(tables)?;
            value["quant"] = json!(profile.quant);
            value["table_mode"] = json!(profile.table_mode);
            value["draft"] = json!(profile.draft);
            value["target_verify"] = json!(profile.no_learn() || profile.draft != "off");
            let explicit = if profile.dspark() {
                std::env::var("HDLAB_DRAFT_MAX_ACTIVE")
                    .ok()
                    .map(|v| v.parse::<u32>())
                    .transpose()
                    .context("invalid HDLAB_DRAFT_MAX_ACTIVE")?
            } else {
                None
            };
            value["draft_max_active"] = json!(profile.draft_max_active(explicit));
            value["dspark_confidence_threshold"] = json!(profile.draft_confidence_threshold);
        }
        // @end
        if let Some(path) = p.and_then(|p| p.drafter_path.as_ref()) {
            value["drafter_path"] = json!(path);
        }
        if let Some(path) = p.and_then(|p| p.vision_path.as_ref()) {
            value["vision_path"] = json!(path);
        }
        if !self.live() {
            value["mock"] = json!(true);
        }
        Ok(serde_json::to_vec(&value)?)
    }
}

#[test]
fn glimmer_dflash2_manifest_maps_to_block_tap() -> Result<()> {
    let profile = Profile::load(include_str!(
        "../../../configs/glimmer15_bf16_dflash2_tp1_e1.toml"
    ))?;
    assert_eq!(profile.model, "muse-glimmer-1.5");
    assert_eq!(profile.draft, "dflash2");
    let launch = Launch::Profile {
        profile: Box::new(profile),
        checkpoint: Some("/weights/glimmer".into()),
    };
    let manifest: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
    assert_eq!(manifest["drafter"], "block-tap");
    Ok(())
}

#[test]
fn glimmer_memory_ceiling() -> Result<()> {
    for limit in [None, Some(96 * crate::planner::GIB)] {
        let mut profile = Profile::load(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_a100.toml"
        ))?;
        profile.available_bytes = limit;
        let launch = Launch::Profile {
            profile: Box::new(profile),
            checkpoint: None,
        };
        let manifest: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
        assert_eq!(manifest["available_bytes"], limit.unwrap_or(0));
    }
    Ok(())
}

#[test]
fn gemma4_launch_manifest() -> Result<()> {
    let profile = Profile::load(include_str!("../../../configs/gemma4_31b_bf16_tp1.toml"))?;
    let launch = Launch::Profile {
        profile: Box::new(profile),
        checkpoint: Some("/weights/gemma4".into()),
    };
    launch.validate(1, 6)?;
    let manifest: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
    assert_eq!(manifest["quant"], "bf16");
    assert_eq!(manifest["kv_format"], "bf16");
    assert_eq!(manifest["drafter"], "off");
    assert_eq!(manifest["vision"], false);
    Ok(())
}

#[test]
fn qwen4_launch_manifest() -> Result<()> {
    let profile = Profile::load(include_str!("../../../configs/qwen4_35b_fitq10_tp1.toml"))?;
    let launch = Launch::Profile {
        profile: Box::new(profile),
        checkpoint: Some("/weights/qwen4".into()),
    };
    launch.validate(1, 32)?;
    assert!(launch.supports_checkpoint_offload());
    let manifest: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
    assert_eq!(manifest["model"], "qwen4-35b-a3b");
    assert_eq!(manifest["checkpoint_dir"], "/weights/qwen4");
    assert_eq!(manifest["drafter"], "off");
    assert_eq!(manifest["ple_table"], "int8row");
    assert_eq!(manifest["kv_format"], "rht_int8_kv");
    Ok(())
}

#[test]
fn prefix_policy_and_wire() -> Result<()> {
    use PrefixCacheMode::*;
    assert_eq!(Launch::Mock(Default::default()).prefix_cache_mode(), Vram);
    let mut p = Profile::load(include_str!("../../../configs/qwen4_35b_fitq10_tp1.toml"))?;
    for m in [Vram, VramRam, Ram, Off] {
        assert_eq!(PrefixCacheMode::resolve(Some(m), None, None)?, m);
        for value in ["0", "no", "false", "off"] {
            assert_eq!(
                PrefixCacheMode::resolve(Some(m), None, Some(value))?,
                if m.vram_enabled() { Vram } else { Off }
            );
        }
        for value in ["1", "yes", "true", "on"] {
            assert_eq!(
                PrefixCacheMode::resolve(Some(m), None, Some(value))?,
                if m.vram_enabled() { VramRam } else { Ram }
            );
        }
        assert_eq!(
            PrefixCacheMode::resolve(Some(Off), Some(m.as_str()), Some("bad"))?,
            m
        );
        for (tp, cp) in [(2, 1), (1, 2)] {
            assert_eq!(
                m.for_topology(tp, cp),
                if m.ram_enabled() { Ram } else { Off }
            );
        }
        p.prefix_cache_mode = Some(m);
        for l in [
            Launch::MockWithMode(Default::default(), m),
            Launch::Profile {
                profile: Box::new(p.clone()),
                checkpoint: None,
            },
        ] {
            assert_eq!(Launch::decode(&l.encode()?)?.prefix_cache_mode(), m);
            assert_eq!(l.supports_checkpoint_offload(), m != Off);
        }
    }
    Ok(())
}

#[test]
fn qwen38_vision_manifest() -> Result<()> {
    let source = include_str!("../../../configs/qwen38_fitq10_tp1_p3_vision.toml");
    for explicit in [false, true] {
        let mut profile = Profile::load(source)?;
        assert!(profile.vision_path.is_none());
        if explicit {
            profile.vision_path = Some("/model_vision/drafter.fitq".into());
        }
        profile.validate()?;
        let launch = Launch::Profile {
            profile: Box::new(profile),
            checkpoint: Some("/model".into()),
        };
        let manifest: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
        assert_eq!(manifest["vision"], true);
        assert_eq!(
            manifest["vision_path"].as_str(),
            explicit.then_some("/model_vision/drafter.fitq")
        );
    }
    Ok(())
}

#[test]
fn deepseek_tp3_manifest() -> Result<()> {
    let source = include_str!("../../../configs/deepseek_v41_fitq_hybrid_tp3.toml");
    let mut p = Profile::load(source)?;
    p.engram_dir = Some("/weights/DeepSeek-V4.1-Flash-1214-engram".into());
    for name in [
        "deepseek-v4.1-flash",
        "deepseek-v41-flash",
        "deepseek_v41_flash",
        "deepseek-v4.1-flash-1214",
    ] {
        p.model = name.into();
        assert!(p.deepseek_v41());
        let launch = Launch::Profile {
            profile: Box::new(p.clone()),
            checkpoint: Some("/weights/flash".into()),
        };
        launch.validate(3, 16)?;
        let m: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
        if name == "deepseek-v4.1-flash" {
            let fixture: serde_json::Value =
                serde_json::from_str(include_str!("../../../tests/models/dsv41_launch.json"))?;
            assert_eq!(m, fixture);
        }
        assert_eq!(m["drafter"], "native-dspark");
        assert_eq!(m["draft"], "native-dspark");
        assert_eq!(m["target_verify"], true);
        assert_eq!(m["draft_max_active"], 8);
        assert_eq!((p.n_verify_cap, p.draft_verify_row_budget), (8, 48));
        assert_eq!(m["dspark_confidence_threshold"], 0.0);
        assert_eq!(m["table_mode"], "hybrid");
        assert!(m["engram_dir"].is_string() && m.get("drafter_path").is_none());
    }
    for (key, value) in [
        ("tp = 3", "tp = 5"),
        ("fitq_hybrid", "bf16"),
        ("max_k = 5", "max_k = 64"),
        ("hybrid\"\nvision", "page_cache\"\nvision"),
        ("native-dspark", "dspark"),
    ] {
        assert!(Profile::load(&source.replace(key, value)).is_err());
    }
    p.draft = "off".into();
    p.n_verify_cap = 0;
    p.validate()
}

#[test]
fn deepseek_engram_dir_override_or_checkpoint_fallback() {
    let fallback = PathBuf::from("/weights/DeepSeek-V4.1-Flash-1214-engram");
    assert_eq!(engram_dir("/weights/flash", None), fallback);
    assert_eq!(engram_dir("/weights/flash", Some("".into())), fallback);
    assert_eq!(
        engram_dir("/weights/flash", Some("/engram/custom".into())),
        PathBuf::from("/engram/custom")
    );
}

#[test]
fn cli_overrides_bad_env_and_mock_ignores_env() -> Result<()> {
    let profile = Profile::load(include_str!(
        "../../../configs/glimmer15_fitq10_dflash2_24gb_coexist.toml"
    ))?;
    for bad in ["8k", "not-a-size"] {
        let mut launch = Launch::Profile {
            profile: Box::new(profile.clone()),
            checkpoint: Some("/weights".into()),
        };
        launch.resolve_env_with_sources(
            Some(65_536),
            Some(20 * crate::planner::GIB),
            Some(bad),
            Some("bad"),
            Some("bad"),
        )?;
        let p = launch.profile().unwrap();
        assert_eq!(p.max_kv_tokens, Some(65_536));
        assert_eq!(p.available_bytes, Some(20 * crate::planner::GIB));
    }
    let mut mock = Launch::Mock(Default::default());
    mock.resolve_env_with_sources(None, None, Some("bad"), Some("bad"), Some("bad"))?;
    let mut launch = Launch::Profile {
        profile: Box::new(profile),
        checkpoint: Some("/weights".into()),
    };
    launch.resolve_env_with_sources(None, Some(0), Some("max"), Some("100"), None)?;
    assert_eq!(launch.profile().unwrap().max_kv_tokens, Some(0));
    assert_eq!(launch.profile().unwrap().available_bytes, None);
    Ok(())
}

#[test]
fn deepseek_engine_manifest_and_modes() -> Result<()> {
    for (text, tp, quant, fixture) in [
        (
            include_str!("../../../configs/deepseek_v41_fitq20_tp2.toml"),
            2,
            "fitq20",
            include_str!("../../../tests/models/dsv41_fitq20_tp2.json"),
        ),
        (
            include_str!("../../../configs/deepseek_v41_mxfp4_tp4.toml"),
            4,
            "mxfp4_fp8",
            include_str!("../../../tests/models/dsv41_mxfp4_tp4.json"),
        ),
    ] {
        let mut p = Profile::load(text)?;
        // Pin only the asset location so DSV41_ENGRAM_DIR cannot affect fixture parity.
        p.engram_dir = Some("/weights/DeepSeek-V4.1-Flash-1214-engram".into());
        let shipped = Launch::Profile {
            profile: Box::new(p.clone()),
            checkpoint: Some("/weights/flash".into()),
        };
        shipped.validate(tp, p.n_active)?;
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&shipped.manifest()?)?,
            serde_json::from_str::<serde_json::Value>(fixture)?
        );
        p.engram_dir = Some("/tables".into());
        p.ram_kv_budget_bytes = Some(8 << 30);
        p.execution.cp_kv_degree = tp as u8;
        for mode in [
            PrefixCacheMode::VramRam,
            PrefixCacheMode::Vram,
            PrefixCacheMode::Ram,
            PrefixCacheMode::Off,
        ] {
            p.prefix_cache_mode = Some(mode);
            let launch = Launch::Profile {
                profile: Box::new(p.clone()),
                checkpoint: Some("/weights/flash".into()),
            };
            let launch = Launch::decode(&launch.encode()?)?;
            launch.validate(tp, p.n_active)?;
            assert_eq!(launch.prefix_cache_mode(), mode);
            let m: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
            assert_eq!(m["quant"], quant);
            assert_eq!(m["attn_mode"], "auto");
            assert_eq!(m["moe_balance"], if tp == 2 { "column_split" } else { "ep" });
            assert_eq!(m["comm_mode"], "auto");
            assert_eq!(m["engram_dir"], "/tables");
            assert_eq!(m["engram_prefetch"], true);
            assert_eq!(m["ram_kv_offload"], true);
            assert_eq!(m["ram_kv_budget_bytes"], 8u64 << 30);
            assert_eq!(m["tp_fused_ar"], true);
            assert_eq!(m["draft"], "off");
            assert_eq!(m["target_verify"], tp != 2);
            assert_eq!(m["dead_row_tau"], json!(if tp == 2 { 0.0_f32 } else { 0.05_f32 }));
            assert_eq!(m["draft_max_k"], p.draft_max_k);
            assert!(m.get("drafter_path").is_none() && m.get("lpm_max_skips").is_none());
        }
    }
    let launch = Launch::Profile {
        profile: Box::new(Profile::load(include_str!(
            "../../../configs/qwen4_35b_fitq10_tp1.toml"
        ))?),
        checkpoint: None,
    };
    let m: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
    for key in [
        "attn_mode",
        "moe_balance",
        "comm_mode",
        "engram_prefetch",
        "engram_dir",
        "ram_kv_offload",
        "ram_kv_budget_bytes",
        "tp_fused_ar",
        "draft_max_k",
        "quant",
    ] {
        assert!(m.get(key).is_none(), "{key}");
    }
    Ok(())
}

#[test]
fn deepseek_speculation_keys_are_model_scoped() -> Result<()> {
    let keys = [
        "target_verify",
        "prompt_lookup",
        "suffix_draft",
        "token_recycle",
        "copy_verify",
        "varlen_verify_budget",
        "dead_row_tau",
        "drafter_ko",
        "drafter_batch",
        "relax_thinking_only",
        "relax_topk",
        "relax_logit_delta",
        "relax_auto_backoff",
        "draft_typical",
        "draft_typical_eps",
        "draft_typical_alpha",
        "draft_fuzzy_js",
        "moe_mass_threshold",
        "moe_min_experts",
        "moe_relative_drop",
        "moe_renorm",
        "sere_threshold",
        "yoco_replay_tokens",
        "prefill_version",
        "prefill_ced_mode",
        "green_ctx",
        "priority_sm_pct",
        "priority_sm_count",
        "dbo",
        "dbo_min_rows",
        "draft_verify_row_budget",
        "draft_proposal_max_k",
    ];
    for text in [
        include_str!("../../../configs/deepseek_v41_fitq20_tp2.toml"),
        include_str!("../../../configs/qwen4_35b_fitq10_tp1.toml"),
    ] {
        let profile = Profile::load(text)?;
        let ds = profile.deepseek_v41();
        let launch = Launch::Profile {
            profile: Box::new(profile),
            checkpoint: Some("/weights".into()),
        };
        let json: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
        for key in keys {
            assert_eq!(json.get(key).is_some(), ds, "{key}");
        }
        if ds {
            assert_eq!(json["priority_sm_pct"], 28.0);
        }
        assert!(json.get("spec_boundaries").is_none());
    }
    Ok(())
}

// @card model_deepseek_v41_flash
// @card quant_fitq20
// @card capability_drafter
#[test]
fn batch_drafter_manifest_preserves_all_lanes() -> Result<()> {
    let text = include_str!("../../../configs/deepseek_v41_fitq20_tp2.toml");
    let profile = Profile::load(&format!("{text}\ndrafter_batch='/eagle'"))?;
    let launch = Launch::Profile {
        profile: Box::new(profile),
        checkpoint: Some("/weights".into()),
    };
    let m: serde_json::Value = serde_json::from_slice(&launch.manifest()?)?;
    assert_eq!(m["drafter"], "eagle3");
    assert_eq!(m["drafter_path"], "/eagle");
    assert_eq!(m["draft_max_active"], 65);
    assert_eq!(m["target_verify"], true);
    Ok(())
}
// @end
// @end
// @end
