//! Deployment-specific estimates. The planner still validates the queried strides.
use crate::dspark::{draft_mode_code, dspark_kv};
use anyhow::{Result, ensure};
use hdlab_core::{
    planner::{GIB, Kv, Profile, Search},
    state::KvFormat,
};
use hdlab_sys::{ArenaConfigC, GroupHandle, ModelCapsC};

pub const QWEN_DRAFT_K: u32 = 7;
pub(crate) const EOS_ID: u32 = 248044;
const IMAGE_ID: u32 = 248056;

pub fn profile_kv(profile: &Profile) -> Result<Kv> {
    ensure!(profile.model == "qwen38-fn" && profile.quant == "fitq10");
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
            12 * source(profile.execution.kv_format),
            slots,
            profile.execution.draft_window_cap,
        )?;
        ensure!(kv.separate_draft <= 4 * GIB, "DSpark ring exceeds 4 GiB");
        return Ok(kv);
    }
    Ok(Kv {
        target: 12 * source(profile.execution.kv_format),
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
        n_verify_cap: p.n_verify_cap,
        bucket_rows: decode_rows,
        graph_count: p.graph_count,
        graph_rows: p.graph_rows,
        chunk_tokens: p.chunk_tokens,
        max_k: if p.dspark() {
            p.draft_max_k
        } else {
            mode.max_k
        },
        logits_rows: decode_rows,
        logprobs_k: 20,
        vision: p.vision.into(),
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
    let plan = Search {
        devices: &devices,
        ceiling: p.available_bytes.unwrap_or(80 * GIB),
        kv,
        min_active: p.n_active,
        min_chunk: p.chunk_tokens,
        min_context: p.min_context,
        extra_pages: 0,
    }
    .choose_with_execution(config, p.execution, |a| Ok(group.query(a)?))?;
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
    position: u64,
    last_eos: Option<u64>,
    ids: [i32; 2],
    count: usize,
}
impl Tail {
    pub fn extend(&mut self, input: &[i32]) {
        for &id in input {
            match id as u32 {
                EOS_ID => {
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
