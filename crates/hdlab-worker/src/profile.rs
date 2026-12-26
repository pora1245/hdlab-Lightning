//! Deployment-specific estimates. The planner still validates the queried strides.
use crate::dspark::{draft_mode_code, dspark_kv};
use anyhow::{Result, ensure};
use hdlab_core::{
    planner::{GIB, Kv, Profile, Search},
    state::KvFormat,
};
use hdlab_sys::{ArenaConfigC, GroupHandle, ModelCapsC};

pub const QWEN_DRAFT_K: u32 = 7;
pub const DEEPSEEK_BOS_ID: u32 = 0;
pub const DEEPSEEK_EOS_ID: u32 = 1;
pub const DEEPSEEK_PAD_ID: u32 = 2;
const QWEN_EOS_ID: u32 = 248044;
const IMAGE_ID: u32 = 248056;

pub fn qwen38_vision(p: &Profile) -> bool {
    cfg!(all(
        feature = "capability-vision",
        any(target_os = "linux", windows)
    )) && p.model == "qwen38-fn"
        && p.vision
        && p.max_image_tiles > 0
        && p.max_vision_pixels >= 1024
}

pub fn glimmer_vision(p: &Profile) -> bool {
    cfg!(all(
        feature = "capability-vision",
        any(target_os = "linux", windows)
    )) && p.glimmer()
        && (p.vision || std::env::var_os("HDLAB_GLIMMER_VISION_DIR").is_some_and(|v| !v.is_empty()))
}

pub fn profile_kv(profile: &Profile) -> Result<Kv> {
    if profile.deepseek_v41() {
        profile.validate()?;
        // Three half-rate and one full-rate KV/index pair. SWA and MTP live in S_slot.
        return Ok(Kv {
            target: (384 + 68) * 5 / 2,
            draft: 0,
            separate_draft: 0,
        });
    }
    if profile.gemma4() {
        profile.validate()?;
        return Ok(Kv {
            target: 10 * 2 * 4 * (512 * 2),
            draft: 0,
            separate_draft: 0,
        });
    }
    if matches!(
        profile.model.as_str(),
        "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
    ) {
        ensure!(matches!(
            profile.quant.as_str(),
            "bf16" | "fractional_q4" | "fitq10"
        ));
        // The native Glimmer driver charges the assistant rings in F
        // using checkpoint geometry. They never change target page stride.
        ensure!(matches!(profile.draft.as_str(), "off" | "dflash2"));
        // Only the 13 global layers consume pages. SWA rings live in S_slot.
        let vector_bytes = match profile.execution.kv_format {
            KvFormat::RhtInt8Kv => 128 + 4,
            KvFormat::Bf16 => 128 * 2,
            _ => anyhow::bail!("unsupported Glimmer KV format"),
        };
        return Ok(Kv {
            target: 13 * 2 * 2 * vector_bytes,
            draft: 0,
            separate_draft: 0,
        });
    }
    let layers = match profile.model.as_str() {
        "qwen38-fn" if profile.quant == "fitq10" => 12,
        "qwen4-35b-a3b"
            if profile.draft == "off" && matches!(profile.quant.as_str(), "fitq10" | "bf16") =>
        {
            10
        }
        _ => anyhow::bail!("unsupported model or draft mode"),
    };
    // K and V each have 2 x 256 elements. Pooled keys stay FP32.
    let source = |format| match format {
        KvFormat::RhtInt8K | KvFormat::RhtInt8Kv => 4 * (256 + 4),
        KvFormat::Fp8E4m3 => 1024 + 1024 / 64 * 2,
        KvFormat::Bf16 => 1024 * 2,
    } + 128;
    if profile.dspark() {
        let slots = u32::try_from(
            u64::from(profile.n_active) + u64::from(profile.n_pm) + u64::from(profile.n_transit),
        )?;
        let kv = dspark_kv(
            layers * source(profile.execution.kv_format),
            slots,
            profile.execution.draft_window_cap,
        )?;
        ensure!(kv.separate_draft <= 4 * GIB, "DSpark ring exceeds 4 GiB");
        return Ok(kv);
    }
    Ok(Kv {
        target: layers * source(profile.execution.kv_format),
        draft: if profile.draft == "off" {
            0
        } else {
            source(profile.execution.draft_kv_format)
        },
        separate_draft: 0,
    })
}

/// Plan against the actual rank limits. Native drivers may pad each layer
/// beyond the logical payload, so use the queried physical stride.
pub(crate) fn initialize(group: &mut GroupHandle, p: &Profile) -> Result<ModelCapsC> {
    let mut kv = profile_kv(p)?;
    let mode = draft_mode_code(&p.draft)?;
    let decode_rows = (p.n_active + p.n_pm).max(mode.block_rows);
    let config = ArenaConfigC {
        n_active: p.n_active,
        n_pm: p.n_pm,
        n_transit: p.n_transit,
        // DFlash-2 verifies in the resident SWA ring. Keep the scheduler
        // limit in the profile and omit shadow slots from the arena budget.
        n_verify_cap: if p.draft == "dflash2" {
            0
        } else {
            p.n_verify_cap
        },
        bucket_rows: decode_rows,
        graph_count: p.graph_count,
        graph_rows: p.graph_rows,
        chunk_tokens: p.chunk_tokens,
        max_k: if p.dspark() {
            p.draft_max_k
        } else {
            mode.max_k
        },
        logits_rows: if p.gemma4() {
            decode_rows + p.n_transit
        } else if p.draft == "dflash2" && p.draft_verify_row_budget > 0 {
            decode_rows.max(p.draft_verify_row_budget)
        } else {
            decode_rows
        },
        logprobs_k: 20,
        vision: (p.vision || glimmer_vision(p)).into(),
        max_vision_pixels: p.max_vision_pixels,
        max_image_tiles: p.max_image_tiles,
        draft_mask: mode.draft_mask,
        draft_kv_bytes: kv.separate_draft,
        table_mode: match p.table_mode.as_str() {
            "ram" => 0,
            "hybrid" => 1,
            "nvme-cache" => 2,
            "page_cache" => 3,
            _ => anyhow::bail!("unknown table mode"),
        },
        guard_bytes: p.guard_bytes,
        ..Default::default()
    };
    let (_, ranks) = group.query(&config)?;
    let stride = ranks[0].kv_bytes_per_token;
    ensure!(stride >= kv.kv_tok()?, "undersized KV stride");
    kv.target = stride - kv.draft;
    let devices = group.devices().to_vec();
    let max_kv_tokens = p.max_kv_tokens.filter(|&v| v > 0);
    let max_pages = max_kv_tokens.map(|t| t.div_ceil(64));
    let max_device_total = devices
        .iter()
        .map(|d| d.total_bytes)
        .max()
        .unwrap_or(80 * GIB);
    let explicit_ceiling = p.available_bytes.filter(|&v| v > 0);
    let search = Search {
        devices: &devices,
        ceiling: explicit_ceiling.unwrap_or(max_device_total),
        kv,
        min_active: p.n_active,
        min_chunk: p.chunk_tokens,
        min_context: p.min_context,
        extra_pages: 0,
    };
    // Explicit P bypasses native auto-sizing. Try the graph budget first,
    // keeping the original minimum context and retrying before any allocation.
    let mut choose = |config| {
        search.choose_with_execution_capped(config, p.execution, max_pages, |a| Ok(group.query(a)?))
    };
    let graph_guard = 320 << 20;
    // Auto retries the same min_context and graph budget with host weights.
    let mut fit = |cfg: ArenaConfigC| {
        choose(cfg).or_else(|err| {
            if glimmer_vision(p)
                && std::env::var("HDLAB_GLIMMER_VISION_MODE").unwrap_or_else(|_| "auto".into())
                    == "auto"
            {
                choose(ArenaConfigC { vision: 2, ..cfg })
            } else {
                Err(err)
            }
        })
    };
    let graphs_enabled = !matches!(
        std::env::var("HDLAB_GLIMMER_GRAPH").as_deref(),
        Ok("0" | "off" | "OFF")
    );
    // On >=20 GiB GPUs without an explicit VRAM cap, add graph_guard on top of
    // guard_bytes so CUDA graph instantiation never leaves <300 MiB free.
    let desired_guard = if p.draft == "dflash2" && config.guard_bytes > 0 && graphs_enabled {
        if explicit_ceiling.is_none() && max_device_total >= 20 * GIB && config.guard_bytes < GIB {
            config.guard_bytes.saturating_add(graph_guard).min(GIB)
        } else {
            config.guard_bytes.max(graph_guard)
        }
    } else {
        config.guard_bytes
    };
    let plan = if desired_guard > config.guard_bytes {
        fit(ArenaConfigC {
            guard_bytes: desired_guard,
            ..config
        })
        .or_else(|_| fit(config))?
    } else {
        fit(config)?
    };
    if let Some(cap) = max_pages
        && plan.config.pages > cap
    {
        eprintln!(
            "hdlab-worker: raised KV pool from {} to {} pages ({} tokens) to fit minimum pool or driver transit tail",
            cap,
            plan.config.pages,
            plan.config.pages * 64,
        );
    }
    plan.init_and_seal(group)?;
    let r = &plan.ranks[0];
    let mib = |bytes: u64| bytes as f64 / 1_048_576.0;
    eprintln!(
        "hdlab-worker: sealed arena pages={} kv_tokens={} serve_peak_mib={:.1} usable_mib={:.1} W_mib={:.1} S_mib={:.1} P_mib={:.1} F_mib={:.1} T_mib={:.1}",
        plan.config.pages,
        plan.config.pages * 64,
        mib(r.w + r.f + r.c + r.s + r.p + r.t),
        mib(r.usable),
        mib(r.w),
        mib(r.s),
        mib(r.p),
        mib(r.f),
        mib(r.t),
    );
    Ok(plan.driver_caps)
}

/// The text driver checks these companion cursors against its committed cut.
#[derive(Clone, Default)]
pub(crate) struct Tail {
    pub deepseek: bool,
    position: u64,
    last_eos: Option<u64>,
    ids: [i32; 2],
    count: usize,
}
impl Tail {
    pub fn reset(&mut self) {
        *self = Self {
            deepseek: self.deepseek,
            ..Default::default()
        };
    }
    pub fn eos(&self) -> u32 {
        if self.deepseek {
            DEEPSEEK_EOS_ID
        } else {
            QWEN_EOS_ID
        }
    }
    pub fn extend(&mut self, input: &[i32]) {
        for &id in input {
            match id as u32 {
                token if token == self.eos() => {
                    self.last_eos = Some(self.position);
                    self.count = 0;
                }
                IMAGE_ID => self.count = 0,
                _ => {
                    self.ids[0] = self.ids[1];
                    self.ids[1] = id;
                    self.count = (self.count + 1).min(2);
                }
            }
            self.position += 1;
        }
    }
    pub fn apply(&self, d: &mut hdlab_sys::SlotStepDescC) -> &[i32] {
        d.last_eos = self.last_eos.unwrap_or(hdlab_sys::HDLAB_NO_POS);
        d.ple_ring_pos = (self.position % 9) as u32;
        d.indexer_ring_pos = (self.position % 4) as u32;
        d.ple_tail_count = self.count as u32;
        &self.ids[2 - self.count..]
    }
}

#[cfg(test)]
mod glimmer_tests {
    use super::*;
    fn check_formats(text: &str) -> Profile {
        let p = Profile::load(text).unwrap();
        let rollback = std::env::var("HDLAB_GLIMMER_KV_BF16").as_deref() == Ok("1");
        let expected = if rollback {
            KvFormat::Bf16
        } else {
            KvFormat::RhtInt8Kv
        };
        assert_eq!(p.execution.kv_format, expected);
        assert_eq!(p.execution.draft_kv_format, expected);
        assert_eq!(p.execution.v_rot_enabled, !rollback);
        assert_eq!(
            profile_kv(&p).unwrap().kv_tok().unwrap(),
            if rollback { 13312 } else { 6864 }
        );
        let legacy = text
            .replace("rht_int8_kv", "bf16")
            .replace("v_rot_enabled = true", "v_rot_enabled = false");
        assert_eq!(
            profile_kv(&Profile::load(&legacy).unwrap()).unwrap().target,
            13312
        );
        p
    }

    #[test]
    fn glimmer_a100_profiles() {
        for (text, quant, active, verify, auto, budget, confidence) in [
            (
                include_str!("../../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"),
                "fitq10",
                64,
                64,
                64,
                256,
                0.30,
            ),
            (
                include_str!("../../../configs/glimmer15_int4_dflash2_tp1_a100.toml"),
                "fractional_q4",
                32,
                32,
                16,
                128,
                0.30,
            ),
            (
                include_str!("../../../configs/glimmer15_fitq10_tp1_a100.toml"),
                "fitq10",
                128,
                0,
                1,
                0,
                0.0,
            ),
        ] {
            let p = check_formats(text);
            assert_eq!(p.quant, quant);
            assert_eq!(p.chunk_tokens, 1024);
            assert_eq!(p.n_active, active);
            assert_eq!(p.n_verify_cap, verify);
            assert_eq!(p.draft_auto_max_active, auto);
            assert_eq!(p.draft_verify_row_budget, budget);
            assert_eq!(p.draft_confidence_threshold, confidence);
            if verify > 0 {
                assert_eq!(p.draft, "dflash2");
                assert_eq!(p.draft_max_k, 15);
            } else {
                assert_eq!(p.draft, "off");
            }
            let kv = profile_kv(&p).unwrap();
            assert_eq!((kv.draft, kv.separate_draft), (0, 0));
        }
    }

    #[test]
    fn invalid_verify_row_budgets() {
        let mut p = Profile::load(include_str!(
            "../../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        ))
        .unwrap();
        p.draft_verify_row_budget = p.chunk_tokens;
        p.validate().unwrap();
        p.draft_verify_row_budget += 1;
        assert_eq!(
            p.validate().unwrap_err().to_string(),
            "invalid draft verify row budget"
        );

        let mut off = Profile::load(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_a100.toml"
        ))
        .unwrap();
        off.draft_verify_row_budget = 1;
        assert_eq!(
            off.validate().unwrap_err().to_string(),
            "invalid draft verify row budget"
        );
    }

    #[test]
    fn glimmer_dflash2_profiles() {
        for text in [
            include_str!("../../../configs/glimmer15_bf16_dflash2_tp1_e1.toml"),
            include_str!("../../../configs/glimmer15_int4_dflash2_tp1_e1.toml"),
        ] {
            let p = check_formats(text);
            let mode = draft_mode_code(&p.draft).unwrap();
            assert_eq!(
                (mode.draft_mask, mode.block_rows, p.draft_max_k),
                (8, 16, 15)
            );
            assert_eq!(
                p.throttle(mode.max_k).unwrap().limits.depth(1, 0, false),
                15
            );
        }
    }

    #[test]
    fn muse_glimmer_profile_kv() {
        for (cfg_txt, q) in [
            (
                include_str!("../../../configs/glimmer15_fitq10_tp1_5080.toml"),
                "fitq10",
            ),
            (
                include_str!("../../../configs/glimmer15_bf16_tp1_e1.toml"),
                "bf16",
            ),
            (
                include_str!("../../../configs/glimmer15_int4_tp1_e1.toml"),
                "fractional_q4",
            ),
        ] {
            let p = check_formats(cfg_txt);
            assert_eq!(p.quant, q);
            p.validate().unwrap();
            let kv = profile_kv(&p).unwrap();
            assert_eq!(kv.draft, 0);
            assert_eq!(kv.separate_draft, 0);
        }
    }
}

#[test]
fn qwen4_kv_stride() -> Result<()> {
    let profile = Profile::load(include_str!("../../../configs/qwen4_35b_fitq10_tp1.toml"))?;
    let kv = profile_kv(&profile)?;
    assert_eq!((kv.target, kv.draft, kv.separate_draft), (10 * 1168, 0, 0));
    let direct = Profile::load(include_str!("../../../configs/qwen4_35b_bf16_tp1.toml"))?;
    assert_eq!(profile_kv(&direct)?.target, kv.target);
    Ok(())
}

#[test]
fn gemma4_profile() {
    let p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/gemma4_31b_bf16_tp1.toml"
    ))
    .unwrap();
    assert_eq!(profile_kv(&p).unwrap().target, 81920);
}
