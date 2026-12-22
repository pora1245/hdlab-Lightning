//! Private worker launch settings and the smaller, public backend manifest.
//! The HTTP credential and served model alias never cross this boundary.
use crate::{
    planner::{GIB, Profile},
    state::Execution,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub enum Launch {
    Mock(Execution),
    Profile {
        profile: Box<Profile>,
        checkpoint: Option<PathBuf>,
    },
}
impl Launch {
    pub fn profile(&self) -> Option<&Profile> {
        match self {
            Self::Mock(_) => None,
            Self::Profile { profile, .. } => Some(profile),
        }
    }
    pub fn execution(&self) -> Execution {
        match self {
            Self::Mock(e) => *e,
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
        true
    }
    pub fn validate(&self, ranks: u32, capacity: u32) -> Result<()> {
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
            "drafter": p.map_or("off", |p| if p.dspark() { "block-tap" } else { p.draft.as_str() }),
            "available_bytes": p.and_then(|p| p.available_bytes).unwrap_or(80 * GIB),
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
            "cp_kv_degree": e.cp_kv_degree,
            "attn_kv_shard_mode": e.attn_kv_shard_mode,
        });
        if let Some(path) = p.and_then(|p| p.drafter_path.as_ref()) {
            value["drafter_path"] = json!(path);
        }
        if !self.live() {
            value["mock"] = json!(true);
        }
        Ok(serde_json::to_vec(&value)?)
    }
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
