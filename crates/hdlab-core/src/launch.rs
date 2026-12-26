//! Private worker launch settings and the smaller, public backend manifest.
//! The HTTP credential and served model alias never cross this boundary.
pub use crate::planner::PrefixCacheMode;
use crate::{
    planner::{Profile, parse_kv_tokens},
    state::Execution,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
pub const HDLAB_FEATURE_VRAM_PREFIX_CACHE: u64 = 1 << 11;
use std::path::PathBuf;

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
        let mode = match self {
            Self::MockWithMode(_, m) => *m,
            _ => self
                .profile()
                .and_then(|p| p.prefix_cache_mode)
                .unwrap_or_default(),
        };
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
        self.manifest_with_dspark(false)
    }
    pub fn manifest_with_dspark(&self, skip_multi_ingest: bool) -> Result<Vec<u8>> {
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
            "drafter": p.map_or("off", |p| if p.dspark() && !p.deepseek_v41() { "block-tap" } else { p.draft.as_str() }),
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
        if let Some(profile) = p.filter(|profile| profile.gemma4()) {
            value["quant"] = json!(profile.quant);
        }
        if let Some(profile) = p.filter(|profile| profile.deepseek_v41()) {
            profile.validate()?;
            let tables = std::env::var_os("DSV41_ENGRAM_DIR")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(checkpoint).with_file_name("DeepSeek-V4.1-Flash-1214-engram")
                });
            value["engram_dir"] = serde_json::to_value(tables)?;
            value["quant"] = json!(profile.quant);
            value["table_mode"] = json!(profile.table_mode);
            value["draft"] = json!(profile.draft);
            value["draft_max_active"] = json!(profile.draft_auto_max_active);
            value["dspark_confidence_threshold"] = json!(profile.draft_confidence_threshold);
        }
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
        assert_eq!(m["drafter"], "native-dspark");
        assert_eq!(m["draft"], "native-dspark");
        assert_eq!(m["draft_max_active"], 1);
        assert_eq!(m["dspark_confidence_threshold"], 0.0);
        assert_eq!(m["table_mode"], "hybrid");
        assert!(m["engram_dir"].is_string() && m.get("drafter_path").is_none());
    }
    for (key, value) in [
        ("tp = 3", "tp = 2"),
        ("fitq_hybrid", "fitq10"),
        ("max_k = 5", "max_k = 6"),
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
