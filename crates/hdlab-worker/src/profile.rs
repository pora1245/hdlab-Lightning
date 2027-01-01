//! Deployment-specific estimates. The planner still validates the queried strides.
// @card capability_drafter
// @card internal
use crate::dspark::{dspark_kv, profile_draft_mode};
// @end use crate::dspark::profile_draft_mode;
// @end
use anyhow::{Result, ensure};
use hdlab_core::{
    planner::{GIB, Kv, Profile, Search},
    state::KvFormat,
};
use hdlab_sys::{ArenaConfigC, GroupHandle, ModelCapsC};

pub const QWEN_DRAFT_K: u32 = 7;
// @card model_deepseek_v41_flash
pub const DEEPSEEK_BOS_ID: u32 = 0;
pub const DEEPSEEK_EOS_ID: u32 = 1;
pub const DEEPSEEK_PAD_ID: u32 = 2;
// @end
const QWEN_EOS_ID: u32 = 248044;
const IMAGE_ID: u32 = 248056;

// @card internal
pub fn qwen38_vision(p: &Profile) -> bool {
    cfg!(all(
        feature = "capability-vision",
        any(target_os = "linux", windows)
    )) && p.model == "qwen38-fn"
        && p.vision
        && p.max_image_tiles > 0
        && p.max_vision_pixels >= 1024
}
// @end

// @card model_muse_glimmer15
pub fn glimmer_vision(p: &Profile) -> bool {
    cfg!(all(
        feature = "capability-vision",
        any(target_os = "linux", windows)
    )) && p.glimmer()
        && (p.vision || std::env::var_os("HDLAB_GLIMMER_VISION_DIR").is_some_and(|v| !v.is_empty()))
}
// @end pub fn glimmer_vision(_: &Profile) -> bool { false }

pub fn profile_kv(profile: &Profile) -> Result<Kv> {
    // @card model_deepseek_v41_flash
    if profile.deepseek_v41() {
        profile.validate()?;
        // Three half-rate and one full-rate KV/index pair. SWA and MTP live in S_slot.
        return Ok(Kv {
            target: (384 + 68) * 5 / 2,
            draft: 0,
            separate_draft: 0,
        });
    }
    // @end
    // @card model_gemma4
    if profile.gemma4() {
        profile.validate()?;
        return Ok(Kv {
            target: 10 * 2 * 4 * (512 * 2),
            draft: 0,
            separate_draft: 0,
        });
    }
    // @end
    // @card model_muse_glimmer15
    if matches!(
        profile.model.as_str(),
        "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
    ) {
        ensure!(matches!(
            profile.quant.as_str(),
            "bf16" | "fractional_q4" | "fitq10" | "fitq20"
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
    // @end
    // @card internal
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
    // @end anyhow::bail!("unsupported model or draft mode")
}

/// Plan against the actual rank limits. Native drivers may pad each layer
/// beyond the logical payload, so use the queried physical stride.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Initialized {
    pub caps: ModelCapsC,
    pub n_active: u32,
    pub n_pm: u32,
    pub chunk_tokens: u32,
    pub n_verify_cap: u32,
}

pub(crate) fn initialize(group: &mut GroupHandle, p: &Profile) -> Result<Initialized> {
    let mut kv = profile_kv(p)?;
    // @card capability_drafter
    let mode = profile_draft_mode(p)?;
    let decode_rows = (p.n_active + p.n_pm).max(mode.block_rows);
    // @end ensure!(p.draft == "off"); let decode_rows = p.n_active + p.n_pm;
    let mut config = ArenaConfigC {
        n_active: p.n_active,
        n_pm: p.n_pm,
        n_transit: p.n_transit,
        // Glimmer DFlash-2 verifies in the resident SWA ring. Keep the scheduler
        // limit in the profile and omit shadow slots from the arena budget.
        n_verify_cap: if p.glimmer() && p.draft == "dflash2" {
            0
        } else {
            p.verify_slots()
        },
        bucket_rows: decode_rows,
        graph_count: p.graph_count,
        graph_rows: p.graph_rows,
        chunk_tokens: p.chunk_tokens,
        // @card capability_drafter
        max_k: if p.dspark() {
            p.verify_depth()
        } else {
            mode.max_k
        },
        // @end max_k: 0,
        // @card internal
        logits_rows: if p.gemma4() {
            decode_rows + p.n_transit
        // @card capability_drafter
        } else if p.deepseek_v41() && mode.draft_mask != 0 {
            let rows = mode.block_rows * p.verify_slots();
            let budget = match p.draft_verify_row_budget {
                0 => p.chunk_tokens,
                limit => limit,
            };
            decode_rows.max(rows.min(budget))
        // @end
        } else if matches!(p.draft.as_str(), "dflash2" | "native-dspark")
        // @end logits_rows: if p.draft == "dflash2"
            && p.draft_verify_row_budget > 0
        {
            decode_rows.max(p.draft_verify_row_budget)
        } else {
            decode_rows
        },
        logprobs_k: 20,
        vision: (p.vision || glimmer_vision(p)).into(),
        max_vision_pixels: p.max_vision_pixels,
        max_image_tiles: p.max_image_tiles,
        // @card capability_drafter
        draft_mask: mode.draft_mask,
        // @end draft_mask: 0,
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
    let max_pages = max_kv_tokens.map(|t| t / 64);
    let max_device_total = devices
        .iter()
        .map(|d| d.total_bytes)
        .max()
        .unwrap_or(80 * GIB);
    let explicit_ceiling = p.available_bytes.filter(|&v| v > 0);
    let explicit_slots = std::env::var("HDLAB_SLOTS_EXPLICIT").as_deref() == Ok("1");
    let explicit_chunk = std::env::var("HDLAB_CHUNK_EXPLICIT").as_deref() == Ok("1");
    let explicit_guard = std::env::var("HDLAB_GUARD_EXPLICIT").as_deref() == Ok("1");
    let graph_guard = if p.draft == "dflash2" {
        320 << 20
    } else {
        256 << 20
    };
    let effective_budget = explicit_ceiling.unwrap_or(max_device_total);
    // On <= 9 GiB GPUs/caps (e.g. 8 GB cards), start from a compact Glimmer envelope
    // for any parameter the user did not explicitly pin so KV cache is not starved by
    // 12 GB+ defaults (n_active=8, n_pm=1, chunk=1024, guard=512 MiB).
    if p.glimmer() && effective_budget <= 9 * GIB {
        if !explicit_slots && config.n_active > 2 {
            config.n_active = 2;
            config.n_verify_cap = config.n_verify_cap.min(2);
        }
        if !explicit_slots && config.n_pm > 0 {
            config.n_pm = 0;
        }
        // @card capability_drafter
        config.bucket_rows = (config.n_active + config.n_pm).max(mode.block_rows);
        // @end config.bucket_rows = config.n_active + config.n_pm;
        if !explicit_chunk && config.chunk_tokens > 256 {
            config.chunk_tokens = 256;
        }
        if !explicit_guard && config.guard_bytes > graph_guard {
            config.guard_bytes = graph_guard;
        }
        if p.draft == "dflash2" && config.n_active <= 2 && config.logits_rows > 32 {
            config.logits_rows = 32;
        }
    }
    let search = Search {
        devices: &devices,
        ceiling: effective_budget,
        kv,
        min_active: if explicit_slots { config.n_active } else { 1 },
        min_chunk: if explicit_chunk {
            config.chunk_tokens
        } else {
            config.chunk_tokens.min(256).max(64)
        },
        min_context: p.min_context,
        extra_pages: 0,
    };
    // Explicit P bypasses native auto-sizing. Try the graph budget first,
    // keeping the original minimum context and retrying before any allocation.
    let mut choose = |config| {
        search.choose_with_execution_capped(config, p.execution, max_pages, |a| Ok(group.query(a)?))
    };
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
    let desired_guard = if p.glimmer()
        && config.guard_bytes > 0
        && graphs_enabled
    {
        if explicit_ceiling.is_none() && max_device_total >= 20 * GIB && config.guard_bytes < GIB {
            config.guard_bytes.saturating_add(graph_guard).min(GIB)
        } else {
            config.guard_bytes.max(graph_guard)
        }
    } else {
        config.guard_bytes
    };
    let tight_fallback = |base: ArenaConfigC| ArenaConfigC {
        guard_bytes: if !explicit_guard && base.guard_bytes > graph_guard {
            graph_guard
        } else {
            base.guard_bytes
        },
        logits_rows: if p.draft == "dflash2" && base.logits_rows > 32 {
            32
        } else {
            base.logits_rows
        },
        ..base
    };
    let plan = if desired_guard > config.guard_bytes {
        fit(ArenaConfigC {
            guard_bytes: desired_guard,
            ..config
        })
        .or_else(|_| fit(config))
    } else {
        fit(config)
    }
    .or_else(|err| {
        let tight = tight_fallback(config);
        if tight.guard_bytes < config.guard_bytes || tight.logits_rows < config.logits_rows {
            fit(tight)
        } else {
            Err(err)
        }
    })?;
    plan.init_and_seal(group)?;
    let r = &plan.ranks[0];
    let mib = |bytes: u64| bytes as f64 / 1_048_576.0;
    if plan.config.n_active < p.n_active
        || plan.config.n_pm < p.n_pm
        || plan.config.chunk_tokens < p.chunk_tokens
        || plan.config.guard_bytes < p.guard_bytes
    {
        eprintln!(
            "hdlab-worker: auto-fit adjusted n_active {}->{} n_pm {}->{} chunk_tokens {}->{} guard_mib {}->{} for usable_mib={:.1}",
            p.n_active,
            plan.config.n_active,
            p.n_pm,
            plan.config.n_pm,
            p.chunk_tokens,
            plan.config.chunk_tokens,
            p.guard_bytes >> 20,
            plan.config.guard_bytes >> 20,
            mib(r.usable),
        );
    }
    eprintln!(
        "hdlab-worker: sealed arena quant={} draft={} n_active={} pages={} kv_tokens={} serve_peak_mib={:.1} usable_mib={:.1} W_mib={:.1} S_mib={:.1} P_mib={:.1} F_mib={:.1} T_mib={:.1}",
        p.quant,
        p.draft,
        plan.config.n_active,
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
    Ok(Initialized {
        caps: plan.driver_caps,
        n_active: plan.config.n_active,
        n_pm: plan.config.n_pm,
        chunk_tokens: plan.config.chunk_tokens,
        n_verify_cap: plan.config.n_verify_cap,
    })
}

/// The text driver checks these companion cursors against its committed cut.
#[derive(Clone, Default)]
pub(crate) struct Tail {
    // @card model_deepseek_v41_flash
    pub deepseek: bool,
    // @end
    position: u64,
    last_eos: Option<u64>,
    ids: [i32; 2],
    count: usize,
}
impl Tail {
    pub fn reset(&mut self) {
        *self = Self {
            // @card model_deepseek_v41_flash
            deepseek: self.deepseek,
            // @end
            ..Default::default()
        };
    }
    pub fn eos(&self) -> u32 {
        // @card model_deepseek_v41_flash
        if self.deepseek {
            DEEPSEEK_EOS_ID
        } else {
            QWEN_EOS_ID
        }
        // @end QWEN_EOS_ID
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

// @card model_muse_glimmer15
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
            let mode = profile_draft_mode(&p).unwrap();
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
// @end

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
