//! All byte values are integral. Physical strides come from the caps query.
use crate::{
    scheduler::{ConfidenceThrottle, KvAdmission, KvWatermarks, Throttle},
    state::{BundleHeader, ExecMode, Execution, PageLayout},
};
use anyhow::{Context, Result, ensure};
use hdlab_sys::{ArenaConfigC, DeviceC, GroupHandle, ModelCapsC, RankCapsC};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const GIB: u64 = 1 << 30;
fn sum(items: &[u64]) -> Result<u64> {
    items
        .iter()
        .try_fold(0u64, |a, b| a.checked_add(*b))
        .context("byte sum overflow")
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).context("byte product overflow")
}
pub fn align(n: u64, a: u64) -> Result<u64> {
    ensure!(a.is_power_of_two());
    Ok(sum(&[n, a - 1])? & !(a - 1))
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Slots {
    pub n_active: u32,
    pub n_pm: u32,
    pub n_transit: u32,
    pub n_verify_cap: u32,
}
impl Slots {
    pub fn n_verify(self) -> u32 {
        self.n_active.min(self.n_verify_cap)
    }
    pub fn resident(self) -> Result<u64> {
        ensure!(self.n_active > 0 && self.n_transit > 0);
        Ok(u64::from(self.n_active) + u64::from(self.n_pm) + u64::from(self.n_transit))
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Kv {
    pub target: u64,
    pub draft: u64,
    pub separate_draft: u64,
}
impl Kv {
    pub fn kv_tok(self) -> Result<u64> {
        ensure!(self.target != 0 && (self.draft == 0 || self.separate_draft == 0));
        sum(&[self.target, self.draft])
    }
}
#[derive(Clone, Copy, Debug)]
pub struct RankBudget {
    pub w: u64,
    pub f: u64,
    pub c: u64,
    pub s: u64,
    pub p: u64,
    pub t: u64,
    pub g: u64,
    pub usable: u64,
    pub residual: u64,
    pub page_limit: u64,
}
pub fn rank_budget(
    slots: Slots,
    kv: Kv,
    ceiling: u64,
    device: &DeviceC,
    r: &RankCapsC,
) -> Result<RankBudget> {
    let usable = ceiling
        .min(device.available_bytes)
        .min(device.total_bytes)
        .min(r.usable_bytes);
    ensure!(r.page_tokens == 64 && r.kv_bytes_per_token == kv.kv_tok()? && r.S_slot > 0);
    ensure!(
        align(mul(kv.kv_tok()?, 64)?, r.page_align)? <= r.page_bytes
            && align(r.page_bytes, r.page_align)? == r.page_bytes
    );
    let s = mul(
        slots.resident()? + u64::from(slots.n_verify()),
        align(r.S_slot, r.state_align)?,
    )?;
    let base = sum(&[r.W, r.F, r.C, s, r.T, r.G, kv.separate_draft])?;
    let free = usable
        .checked_sub(base)
        .context("fixed or separate draft pool exceeds rank")?;
    let p = sum(&[kv.separate_draft, mul(r.page_count, r.page_bytes)?])?;
    ensure!(
        sum(&[r.init_peak_bytes.max(r.serve_peak_bytes), r.G])? <= usable,
        "peak exceeds rank"
    );
    let residual = free
        .checked_sub(p - kv.separate_draft)
        .context("page pool exceeds rank")?;
    Ok(RankBudget {
        w: r.W,
        f: r.F,
        c: r.C,
        s,
        p,
        t: r.T,
        g: r.G,
        usable,
        residual,
        page_limit: free / r.page_bytes,
    })
}
#[derive(Clone, Debug)]
pub struct Plan {
    pub config: ArenaConfigC,
    pub layout_id: u64,
    pub bundle: BundleHeader,
    pub caps: ModelCapsC,
    pub driver_caps: ModelCapsC,
    pub ranks: Vec<RankBudget>,
}
impl Plan {
    pub fn admission(&self, limits: KvWatermarks) -> Result<KvAdmission> {
        KvAdmission::for_layout(self.config.pages, limits, self.bundle)
    }
    pub fn init_and_seal(&self, group: &mut GroupHandle) -> Result<()> {
        // The frozen ABI requires the opaque cookie from the exact query.
        group.init_and_seal_with_degree(
            &self.config,
            self.driver_caps.layout_id,
            self.bundle.cp_kv_degree(),
        )?;
        Ok(())
    }
}
/// Bits 0..7 are the original backend capabilities. The next two encode
/// log2(degree), followed by the attention mode tag.
const KV_FEATURE_MASK: u64 = 0b111 << 8;

pub fn bundle_page_bytes_per_rank(
    full_page_bytes: u64,
    cp_kv_degree: u8,
    alignment: u64,
) -> Result<u64> {
    PageLayout::new(cp_kv_degree)?;
    ensure!(full_page_bytes > 0 && alignment >= 64 && alignment.is_power_of_two());
    if cp_kv_degree == 1 {
        return Ok(full_page_bytes);
    }
    align(full_page_bytes.div_ceil(u64::from(cp_kv_degree)), alignment)
}

/// Bind a fresh query to the Rust catalog. A backend already reporting the
/// requested split has included the slack and stride in its sizes. Otherwise
/// project full serialized sizes into the split layout exactly once.
pub fn bind_layout(caps: &mut ModelCapsC, execution: Execution) -> Result<BundleHeader> {
    execution.validate_for_ranks(caps.rank_count)?;
    ensure!(caps.layout_id != 0);
    let degree = execution.cp_kv_degree;
    let bits =
        (u64::from(degree.trailing_zeros()) << 8) | ((execution.attn_kv_shard_mode as u64) << 10);
    let reported = caps.feature_bits & KV_FEATURE_MASK;
    ensure!(
        reported == 0 || reported == bits,
        "incompatible backend KV layout"
    );
    let mut bound = *caps;
    if reported == 0 && degree > 1 {
        ensure!(
            hdlab_sys::supported_abi_ranks(caps.rank_count),
            "rank count exceeds backend ABI"
        );
        let n = caps.rank_count as usize;
        let alignment = *caps.bundle_align[..n].iter().max().unwrap();
        for r in 0..n {
            let full = caps.bundle_page_bytes[r];
            // A fingerprint-only query has no serialized extents.
            if full == 0 && caps.bundle_state_bytes[r] == 0 && alignment == 0 {
                continue;
            }
            ensure!(
                caps.bundle_state_bytes[r] > 0
                    && caps.bundle_align[r] >= 64
                    && caps.bundle_align[r].is_power_of_two()
            );
            bound.bundle_page_bytes[r] = bundle_page_bytes_per_rank(full, degree, alignment)?;
            bound.bundle_state_bytes[r] = sum(&[caps.bundle_state_bytes[r], full])?;
        }
    }
    let header = BundleHeader::new(caps.layout_id, caps.generation, caps.rank_count, execution);
    bound.feature_bits |= bits;
    bound.layout_id = header.layout_id();
    *caps = bound;
    Ok(header)
}
pub struct Search<'a> {
    pub devices: &'a [DeviceC],
    pub ceiling: u64,
    pub kv: Kv,
    pub min_active: u32,
    pub min_chunk: u32,
    pub min_context: u64,
    pub extra_pages: u64,
}
impl Search<'_> {
    /// Try the largest ordinary concurrency first. Re-query at each whole-page
    /// candidate because F, T and initialization peak can depend on page count.
    pub fn choose(
        &self,
        a: ArenaConfigC,
        query: impl FnMut(&ArenaConfigC) -> Result<(ModelCapsC, Vec<RankCapsC>)>,
    ) -> Result<Plan> {
        self.choose_with_execution(a, Execution::default(), query)
    }
    pub fn choose_with_execution(
        &self,
        a: ArenaConfigC,
        execution: Execution,
        query: impl FnMut(&ArenaConfigC) -> Result<(ModelCapsC, Vec<RankCapsC>)>,
    ) -> Result<Plan> {
        self.choose_with_execution_capped(a, execution, None, query)
    }
    pub fn choose_with_execution_capped(
        &self,
        mut a: ArenaConfigC,
        execution: Execution,
        max_pages: Option<u64>,
        mut query: impl FnMut(&ArenaConfigC) -> Result<(ModelCapsC, Vec<RankCapsC>)>,
    ) -> Result<Plan> {
        let ranks = self.devices.len().try_into()?;
        execution.validate_for_ranks(ranks)?;
        ensure!(
            hdlab_sys::supported_abi_ranks(ranks)
                && self.min_active > 0
                && self.min_context > 0
                && self.min_chunk > 0
                && a.n_transit > 0
        );
        ensure!(
            a.draft_kv_bytes == self.kv.separate_draft
                && a.draft_mask.count_ones() <= 1
                && a.draft_mask <= 8
        );
        ensure!(
            a.draft_mask != 0
                || (self.kv.draft == 0 && a.draft_kv_bytes == 0 && a.n_verify_cap == 0)
        );
        let max_chunk = a.chunk_tokens;
        let verify = a.n_verify_cap;
        let initial_slots = u64::from(a.n_active) + u64::from(a.n_pm) + u64::from(a.n_transit);
        for n in (self.min_active..=a.n_active).rev() {
            a.n_active = n;
            a.n_verify_cap = n.min(verify);
            let slots = Slots {
                n_active: n,
                n_pm: a.n_pm,
                n_transit: a.n_transit,
                n_verify_cap: a.n_verify_cap,
            };
            let mut kv = self.kv;
            if a.draft_mask == 8 {
                ensure!(kv.separate_draft.is_multiple_of(initial_slots));
                kv.separate_draft = mul(kv.separate_draft / initial_slots, slots.resident()?)?;
                a.draft_kv_bytes = kv.separate_draft;
            }
            let min = sum(&[
                mul(slots.resident()?, self.min_context.div_ceil(64))?,
                self.extra_pages,
            ])?;
            a.chunk_tokens = max_chunk;
            while a.chunk_tokens >= self.min_chunk {
                let mut attempt = |pages: u64| -> Result<Plan> {
                    let config = ArenaConfigC { pages, ..a };
                    let (mut c, rs) = query(&config)?;
                    ensure!(
                        c.layout_id != 0
                            && c.rank_count as usize == self.devices.len()
                            && rs.len() == self.devices.len()
                            && u64::from(c.context_tokens) >= self.min_context
                    );
                    let mut ranks = Vec::new();
                    for (i, (r, d)) in rs.iter().zip(self.devices).enumerate() {
                        ensure!(
                            r.rank as usize == i
                                && d.rank == r.rank
                                && r.page_count == pages
                                && (rs.len() > 1 || r.C == 0)
                        );
                        let b = rank_budget(slots, kv, self.ceiling, d, r)?;
                        ensure!(b.s == r.S && b.p == r.P);
                        ranks.push(b);
                    }
                    let driver_caps = c;
                    let bundle = bind_layout(&mut c, execution)?;
                    c.ranks = std::ptr::null_mut();
                    Ok(Plan {
                        config,
                        layout_id: c.layout_id,
                        driver_caps,
                        bundle,
                        caps: c,
                        ranks,
                    })
                };
                if let Ok(zero) = attempt(0) {
                    let mut high = zero.ranks.iter().map(|r| r.page_limit).min().unwrap();
                    let page_bytes = zero.driver_caps.bundle_page_bytes[0];
                    let tail_pages = if page_bytes > 0 {
                        zero.driver_caps.host_transit_bytes.div_ceil(page_bytes)
                    } else {
                        0
                    };
                    let mut low = min.max(tail_pages);
                    if let Some(cap) = max_pages {
                        ensure!(
                            cap >= low,
                            "max_kv_tokens ({} tokens / {} pages) is below minimum required by resident slots and driver transit tail ({} tokens / {} pages)",
                            cap.saturating_mul(64),
                            cap,
                            low.saturating_mul(64),
                            low,
                        );
                        high = high.min(cap);
                    }
                    let mut best = None;
                    while low <= high {
                        let mid = low + (high - low) / 2;
                        if attempt(mid).is_ok() {
                            best = Some(mid);
                            low = mid + 1
                        } else {
                            high = mid - 1
                        }
                    }
                    if let Some(p) = best {
                        return attempt(p);
                    }
                }
                if a.chunk_tokens == self.min_chunk {
                    break;
                }
                a.chunk_tokens = ((a.chunk_tokens / 2) / 64 * 64).max(self.min_chunk);
            }
        }
        anyhow::bail!("minimum context and concurrency do not fit")
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Host {
    pub mem_available: u64,
    pub pinned_tables: u64,
    pub cache_tables: u64,
    pub os_margin: u64,
    pub unaccounted_pinned: u64,
    pub pending_reservations: u64,
    pub shm_free: u64,
    pub shm_pending: u64,
    pub cgroup_headroom: u64,
    pub cgroup_pending: u64,
}
impl Host {
    pub fn budget(self) -> Result<u64> {
        let signed = |x| i64::try_from(x);
        signed(sum(&[self.pinned_tables, self.cache_tables])?)?;
        // Populated locked/tmpfs pages are already absent from MemAvailable.
        let ram = signed(self.mem_available)?
            .saturating_sub(signed(self.cache_tables)?)
            .saturating_sub(signed(self.os_margin)?)
            .saturating_sub(signed(self.unaccounted_pinned)?)
            .saturating_sub(signed(self.pending_reservations)?);
        let mount = signed(self.shm_free)?.saturating_sub(signed(self.shm_pending)?);
        let cgroup = signed(self.cgroup_headroom)?.saturating_sub(signed(self.cgroup_pending)?);
        Ok(ram.min(mount).min(cgroup).max(0) as u64)
    }
}
pub fn bundle_extent(c: &ModelCapsC, t: u64, offset: u64) -> Result<u64> {
    let n = c.rank_count as usize;
    ensure!(hdlab_sys::supported_abi_ranks(c.rank_count));
    let alignments = &c.bundle_align[..n];
    ensure!(alignments.iter().all(|&a| a >= 64 && a.is_power_of_two()));
    let a = *alignments.iter().max().unwrap();
    ensure!(offset % a == 0);
    let pages = t.div_ceil(64);
    u32::try_from(pages)?;
    let mut total = 0;
    for i in 0..n {
        ensure!(c.bundle_state_bytes[i] > 0 && c.bundle_page_bytes[i] > 0);
        total = sum(&[
            total,
            align(
                sum(&[c.bundle_state_bytes[i], mul(pages, c.bundle_page_bytes[i])?])?,
                a,
            )?,
        ])?;
    }
    sum(&[offset, total])?;
    Ok(total)
}
/// Distinct backing identities are charged once, including overlapping lifetimes
/// of the old and unpublished replacement bundles. Call under the host lock.
#[derive(Default)]
pub struct Parked {
    blocks: HashMap<u64, (u64, usize)>,
    leases: HashMap<u64, Vec<u64>>,
}
impl Parked {
    pub fn n_parked(&self) -> usize {
        self.leases.len()
    }
    pub fn reserve(&mut self, key: u64, extents: &[(u64, u64)], sample: Host) -> Result<u64> {
        ensure!(!self.leases.contains_key(&key) && !extents.is_empty());
        let mut unique = HashMap::new();
        let mut charge = 0;
        for &(id, bytes) in extents {
            ensure!(bytes > 0 && unique.insert(id, bytes).is_none());
            if let Some(&(size, _)) = self.blocks.get(&id) {
                ensure!(size == bytes)
            } else {
                charge = sum(&[charge, bytes])?
            }
        }
        ensure!(charge <= sample.budget()?, "park exceeds host headroom");
        self.leases.insert(key, unique.keys().copied().collect());
        for (id, bytes) in unique {
            self.blocks.entry(id).or_insert((bytes, 0)).1 += 1
        }
        Ok(charge)
    }
    pub fn release(&mut self, key: u64) -> Result<u64> {
        let mut bytes = 0;
        for id in self.leases.remove(&key).context("stale park")? {
            let (n, count) = self.blocks.get_mut(&id).unwrap();
            *count -= 1;
            if *count == 0 {
                bytes = sum(&[bytes, *n])?;
                self.blocks.remove(&id);
            }
        }
        Ok(bytes)
    }
}

pub const DSPARK_MAX_K: u32 = 6;
pub const DFLASH2_MAX_K: u32 = 15;

fn single_slot() -> u32 {
    1
}
fn default_proposal_cost() -> f32 {
    0.5
}
fn default_verify_cost() -> f32 {
    1.5
}

pub fn valid_draft_tree_spec(raw: &str) -> bool {
    let value = raw.trim();
    if value.is_empty()
        || value == "0"
        || value.eq_ignore_ascii_case("off")
        || value.eq_ignore_ascii_case("linear")
        || value.eq_ignore_ascii_case("ddtree")
    {
        return true;
    }
    if matches!(value, "1" | "9" | "11") {
        return true;
    }
    let mut branches = 0u32;
    let mut total = 0u32;
    for part in value.split(',') {
        let Ok(len) = part.trim().parse::<u32>() else {
            return false;
        };
        if branches == 4 || len == 0 || len > DFLASH2_MAX_K.saturating_sub(total) {
            return false;
        }
        branches += 1;
        total += len;
    }
    branches > 0
}

fn default_draft_max_k() -> u32 {
    DSPARK_MAX_K
}

fn deserialize_draft_max_k<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    Ok(u32::deserialize(d)?.clamp(1, DFLASH2_MAX_K))
}

#[derive(Deserialize, Serialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub prefix_cache_mode: Option<PrefixCacheMode>,
    #[serde(flatten)]
    pub execution: Execution,
    #[serde(flatten)]
    pub watermarks: KvWatermarks,
    pub model: String,
    pub quant: String,
    pub tp: u32,
    pub n_active: u32,
    pub n_pm: u32,
    pub n_transit: u32,
    pub n_verify_cap: u32,
    pub chunk_tokens: u32,
    pub min_context: u64,
    pub guard_bytes: u64,
    pub boundary: u64,
    /// Optional intermediate VRAM prefix-cache checkpoint cadence in tokens (0 disables; default auto).
    #[serde(default)]
    pub prefix_cache_step: Option<u64>,
    /// Maximum host-RAM bytes retained by prefix-cache checkpoints (0 disables saves).
    #[serde(default)]
    pub checkpoint_budget_bytes: Option<u64>,
    /// Idle TTL in seconds before unpinned checkpoints are reclaimed (0 disables).
    #[serde(default)]
    pub checkpoint_idle_ttl_secs: Option<u64>,
    /// Short TTL in seconds for unpinned linear ancestor checkpoints (0 disables).
    #[serde(default)]
    pub checkpoint_ancestor_ttl_secs: Option<u64>,
    pub table_mode: String,
    pub ple_table: Option<String>,
    pub available_bytes: Option<u64>,
    /// Optional cap on total paged KV tokens allocated at startup (0 or unset = auto-fill VRAM).
    #[serde(default)]
    pub max_kv_tokens: Option<u64>,
    /// Optional per-request max context length (0 or unset = auto up to min(model limit, KV pool)).
    #[serde(default)]
    pub max_model_len: Option<u64>,
    /// Optional token threshold above which `min_free_kv_pct_long_ctx` applies (default 30,000).
    #[serde(default)]
    pub long_context_tokens: Option<u64>,
    pub draft: String,
    /// Optional DFlash-2 tree layout (e.g. "11,2,1,1", "7,2,1,1", or "linear"/"0" to disable).
    #[serde(default)]
    pub draft_tree: Option<String>,
    #[serde(default)]
    pub draft_confidence_threshold: f32,
    #[serde(default)]
    pub draft_cumulative_confidence_threshold: f32,
    #[serde(
        default = "default_draft_max_k",
        deserialize_with = "deserialize_draft_max_k"
    )]
    pub draft_max_k: u32,
    #[serde(default = "single_slot")]
    pub draft_auto_max_active: u32,
    /// Maximum verification rows per batch, including one per active request. Zero disables the limit.
    #[serde(default)]
    pub draft_verify_row_budget: u32,
    /// Cost in ordinary single-token decode steps per proposal and verification.
    #[serde(default = "default_proposal_cost")]
    pub draft_proposal_cost: f32,
    #[serde(default = "default_verify_cost")]
    pub draft_verify_cost: f32,
    /// Override the cost-derived minimum accepted tokens per proposal.
    #[serde(default)]
    pub draft_min_accept_ema: Option<f32>,
    pub drafter_path: Option<String>,
    #[serde(default)]
    pub vision_path: Option<String>,
    pub vision: bool,
    pub max_vision_pixels: u32,
    pub max_image_tiles: u32,
    pub graph_count: u32,
    #[serde(default)]
    pub graph_rows: [u32; 2],
}
/// Parse a KV pool token size (`32k`, `64k`, `128k`, `1m`, raw integer, or
/// `max`/`auto`/`unlimited`/`0` which returns `0` = uncapped).
pub fn parse_kv_tokens(raw: &str) -> Result<u64> {
    let s = raw.trim().to_ascii_lowercase();
    ensure!(!s.is_empty(), "empty context size");
    if matches!(s.as_str(), "0" | "max" | "auto" | "unlimited") {
        return Ok(0);
    }
    let (digits, mult) = if let Some(prefix) = s.strip_suffix('k') {
        (prefix, 1024_u64)
    } else if let Some(prefix) = s.strip_suffix('m') {
        (prefix, 1024_u64 * 1024_u64)
    } else {
        (s.as_str(), 1_u64)
    };
    ensure!(
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
        "invalid context size {raw:?} (expected e.g. 32k, 128k, 1m, 65536, or max)"
    );
    let base: u64 = digits
        .parse()
        .map_err(|_| anyhow::anyhow!("context size overflow: {raw:?}"))?;
    ensure!(
        base > 0,
        "invalid context size {raw:?} (use 0 or max to fill remaining VRAM)"
    );
    base.checked_mul(mult)
        .ok_or_else(|| anyhow::anyhow!("context size overflow: {raw:?}"))
}

/// Parse a GPU VRAM cap (`16g`, `20gb`, `18000m`, `18000mib`, raw bytes, or
/// `max`/`auto`/`unlimited`/`0` which returns `0` = full GPU).
pub fn parse_vram_bytes(raw: &str) -> Result<u64> {
    let s = raw.trim().to_ascii_lowercase();
    ensure!(!s.is_empty(), "empty VRAM size");
    if matches!(s.as_str(), "0" | "max" | "auto" | "unlimited") {
        return Ok(0);
    }
    let (digits, mult) = if let Some(p) = s
        .strip_suffix("gib")
        .or_else(|| s.strip_suffix("gb"))
        .or_else(|| s.strip_suffix('g'))
    {
        (p, GIB)
    } else if let Some(p) = s
        .strip_suffix("mib")
        .or_else(|| s.strip_suffix("mb"))
        .or_else(|| s.strip_suffix('m'))
    {
        (p, 1_u64 << 20)
    } else if let Some(p) = s
        .strip_suffix("kib")
        .or_else(|| s.strip_suffix("kb"))
        .or_else(|| s.strip_suffix('k'))
    {
        (p, 1024_u64)
    } else if let Some(p) = s.strip_suffix('b') {
        (p, 1_u64)
    } else {
        (s.as_str(), 1_u64)
    };
    ensure!(
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
        "invalid VRAM size {raw:?} (expected e.g. 16g, 20g, 18000m, or max)"
    );
    let base: u64 = digits
        .parse()
        .map_err(|_| anyhow::anyhow!("VRAM size overflow: {raw:?}"))?;
    ensure!(
        base > 0,
        "invalid VRAM size {raw:?} (use 0 or max for full GPU VRAM)"
    );
    let bytes = base
        .checked_mul(mult)
        .ok_or_else(|| anyhow::anyhow!("VRAM size overflow: {raw:?}"))?;
    ensure!(
        bytes >= (1_u64 << 20),
        "VRAM size {raw:?} is smaller than 1 MiB (did you mean {base}g or {base}m?)"
    );
    Ok(bytes)
}

impl Profile {
    pub fn deepseek_v41(&self) -> bool {
        matches!(
            self.model.as_str(),
            "deepseek-v4.1-flash"
                | "deepseek-v41-flash"
                | "deepseek_v41_flash"
                | "deepseek-v4.1-flash-1214"
        )
    }
    pub fn gemma4(&self) -> bool {
        matches!(
            self.model.as_str(),
            "gemma-4-31b" | "gemma4-31b" | "gemma4" | "gemma-4-31b-it" | "gemma-4-31b-bf16"
        )
    }
    pub fn glimmer(&self) -> bool {
        matches!(
            self.model.as_str(),
            "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
        )
    }
    pub fn dspark(&self) -> bool {
        matches!(
            self.draft.as_str(),
            "block-tap" | "dspark" | "dflash2" | "native-dspark"
        )
    }
    pub fn load(source: &str) -> Result<Self> {
        let mut p: Self = toml::from_str(source)?;
        if p.glimmer() && std::env::var("HDLAB_GLIMMER_KV_BF16").as_deref() == Ok("1") {
            p.execution.kv_format = crate::state::KvFormat::Bf16;
            p.execution.draft_kv_format = crate::state::KvFormat::Bf16;
            p.execution.v_rot_enabled = false;
        }
        if p.draft != "dflash2" {
            p.draft_max_k = p.draft_max_k.min(DSPARK_MAX_K);
        }
        p.validate()?;
        Ok(p)
    }
    pub fn min_kv_pool_tokens(&self) -> u64 {
        let resident =
            u64::from(self.n_active) + u64::from(self.n_pm) + u64::from(self.n_transit);
        resident
            .saturating_mul(self.min_context.div_ceil(64))
            .saturating_mul(64)
    }
    pub fn validate(&self) -> Result<()> {
        self.execution.validate_for_ranks(self.tp)?;
        ensure!(
            (0.0..=1.0).contains(&self.draft_confidence_threshold),
            "invalid draft confidence threshold"
        );
        ensure!(
            (0.0..=1.0).contains(&self.draft_cumulative_confidence_threshold),
            "invalid cumulative draft confidence threshold"
        );
        if self.draft_verify_row_budget > 0 {
            ensure!(
                self.draft != "off" && self.draft_verify_row_budget <= self.chunk_tokens,
                "invalid draft verify row budget"
            );
        }
        ensure!(
            [
                self.draft_proposal_cost,
                self.draft_verify_cost,
                self.draft_min_accept_ema.unwrap_or_default()
            ]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0)
                && (self.draft_proposal_cost + self.draft_verify_cost).is_finite(),
            "invalid draft costs or acceptance threshold"
        );
        ensure!(self.available_bytes != Some(0));
        ensure!(self.ple_table.as_ref().is_none_or(|t| !t.is_empty()));
        self.watermarks.validate()?;
        ensure!(
            !self.model.trim().is_empty()
                && (matches!(self.quant.as_str(), "fitq10" | "fitq20" | "bf16" | "fractional_q4")
                    || (self.deepseek_v41() && self.quant == "fitq_hybrid"))
        );
        if self.quant == "fitq20" {
            ensure!(self.glimmer(), "fitq20 profile is currently supported for muse-glimmer-1.5");
        }
        ensure!(self.graph_count <= 2);
        let (active, unused) = self.graph_rows.split_at(self.graph_count as usize);
        ensure!(unused.iter().all(|&rows| rows == 0));
        if !active.is_empty() {
            ensure!(
                self.execution.exec_mode == ExecMode::Fast
                    && (self.draft == "off" || self.dspark())
            );
            ensure!(active.iter().all(|rows| (1..=self.n_active).contains(rows)));
            ensure!(active.len() == 1 || active[0] != active[1]);
        }
        ensure!(
            self.n_active > 0
                && self
                    .n_active
                    .checked_add(self.n_pm)
                    .and_then(|n| n.checked_add(self.n_transit))
                    .is_some()
                && self.n_transit > 0
                && self.min_context > 0
                && self.chunk_tokens > 0
                && self.chunk_tokens.is_multiple_of(64)
        );
        ensure!(
            matches!(self.boundary, 512 | 1024 | 2048 | 4096 | 8192)
                && matches!(
                    self.table_mode.as_str(),
                    "ram" | "hybrid" | "nvme-cache" | "page_cache"
                )
        );
        ensure!(
            (self.dspark() || matches!(self.draft.as_str(), "off" | "external-mtp"))
                && self.n_verify_cap <= self.n_active
                && (self.draft != "off" || self.n_verify_cap == 0)
        );
        if let Some(path) = &self.vision_path {
            ensure!(self.model == "qwen38-fn" && self.vision && !path.trim().is_empty());
        }
        if let Some(path) = &self.drafter_path {
            ensure!(self.draft != "off" && !path.trim().is_empty());
        }
        if self.gemma4() {
            ensure!(
                self.quant == "bf16"
                    && self.tp == 1
                    && self.draft == "off"
                    && !self.vision
                    && self.execution.kv_format == crate::state::KvFormat::Bf16
            );
        }
        if self.model == "qwen4-35b-a3b" {
            ensure!(
                matches!(self.quant.as_str(), "fitq10" | "bf16")
                    && self.draft == "off"
                    && self.tp == 1
            );
        }
        if self.deepseek_v41() {
            ensure!(
                self.quant == "fitq_hybrid"
                    && self.tp == 3
                    && !self.vision
                    && self.graph_count == 0
                    && self.execution.cp_kv_degree == 1
                    && self.n_active <= 16
                    && self.n_pm <= 1
                    && self.chunk_tokens <= 3072
                    && self.execution.kv_format == crate::state::KvFormat::RhtInt8Kv
                    && matches!(self.table_mode.as_str(), "hybrid" | "nvme-cache" | "ram")
                    && self.drafter_path.is_none()
                    && (self.draft == "off"
                        || (self.draft == "native-dspark"
                            && (1..=5).contains(&self.draft_max_k)
                            && self.n_verify_cap > 0
                            && self.draft_auto_max_active <= 16)),
                "invalid DeepSeek V4.1 profile"
            );
        } else if self.draft == "dflash2" {
            ensure!(matches!(
                self.model.as_str(),
                "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
            ));
            ensure!(matches!(
                self.quant.as_str(),
                "bf16" | "fractional_q4" | "fitq10" | "fitq20"
            ));
            ensure!(self.tp == 1 && self.n_verify_cap > 0);
            ensure!(matches!(
                self.execution.draft_kv_format,
                crate::state::KvFormat::RhtInt8Kv | crate::state::KvFormat::Bf16
            ));
        } else if self.dspark() {
            ensure!(self.draft_max_k <= DSPARK_MAX_K);
            ensure!(
                self.draft != "native-dspark"
                    && self.model == "qwen38-fn"
                    && self.tp == 1
                    && self.n_verify_cap > 0
            );
            ensure!(self.drafter_path.is_some(), "DSpark requires drafter_path");
            ensure!(self.execution.draft_kv_format == crate::state::KvFormat::RhtInt8Kv);
        }
        if let Some(step) = self.prefix_cache_step {
            ensure!(
                step == 0 || (step >= 64 && step.is_multiple_of(64)),
                "prefix_cache_step ({step}) must be 0 or a non-zero multiple of 64"
            );
        }
        if let Some(cap) = self.max_kv_tokens {
            let min_pool = self.min_kv_pool_tokens();
            ensure!(
                cap == 0 || cap >= min_pool,
                "max_kv_tokens ({cap}) must be 0 or >= minimum KV pool ({min_pool})"
            );
        }
        if let Some(req_cap) = self.max_model_len {
            ensure!(
                req_cap == 0 || req_cap >= self.min_context,
                "max_model_len ({req_cap}) must be 0 or >= min_context ({})",
                self.min_context
            );
        }
        if let Some(long_ctx) = self.long_context_tokens {
            ensure!(
                long_ctx >= 64,
                "long_context_tokens ({long_ctx}) must be >= 64"
            );
        }
        if let Some(spec) = self.draft_tree.as_deref() {
            ensure!(
                valid_draft_tree_spec(spec),
                "invalid draft_tree specification {spec:?}"
            );
            let s = spec.trim();
            let is_linear = s == "0"
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("linear");
            ensure!(
                is_linear || self.draft == "dflash2",
                "non-linear draft_tree {spec:?} is only supported when draft = 'dflash2'"
            );
        }
        // Glimmer can enable its sidecar at launch and default either limit independently.
        if !self.glimmer() {
            ensure!(
                self.vision == (self.max_vision_pixels > 0)
                    && self.vision == (self.max_image_tiles > 0)
            );
        }
        Ok(())
    }
    pub fn validate_build(&self) -> Result<()> {
        if self.quant == "fitq20" {
            ensure!(cfg!(feature = "quant-fitq20"));
        } else if self.quant == "fitq10" || self.quant == "fitq_hybrid" {
            ensure!(cfg!(feature = "quant-fitq10"));
        } else {
            ensure!(self.gemma4() || cfg!(feature = "quant-fitq10") || cfg!(feature = "quant-fitq20"));
        }
        ensure!(!self.vision || cfg!(feature = "capability-vision"));
        ensure!(self.draft == "off" || cfg!(feature = "capability-drafter"));
        Ok(())
    }
    pub fn throttle(&self, max_k: u32) -> Option<ConfidenceThrottle> {
        if self.draft == "off" || self.n_verify_cap == 0 {
            return None;
        }
        let max_k = if self.dspark() {
            max_k.min(self.draft_max_k)
        } else {
            max_k
        };
        Some(ConfidenceThrottle {
            limits: Throttle {
                max_k,
                shadows: self.n_verify_cap,
                saturation: if self.dspark() {
                    self.n_active.max(2)
                } else {
                    self.n_active
                },
                node_budget: self.n_verify_cap.saturating_mul(max_k.saturating_add(1)),
            },
            min_confidence: 0.5,
        })
    }
}

#[cfg(test)]
mod draft_tests {
    use super::*;

    #[test]
    fn three_rank_layout_and_backend() -> Result<()> {
        let exec = Execution::default();
        exec.validate_for_ranks(3)?;
        crate::launch::Launch::Mock(exec).validate(3, 1)?;
        let (backend, mut caps) = hdlab_sys::ChaosMockBackend::with_bundle(1, 3, 1, None)?;
        assert_eq!(backend.group.devices().len(), 3);
        assert_eq!(caps.rank_count, 3);
        bind_layout(&mut caps, exec)?;
        caps.bundle_align = [64, 64, 64, 0];
        caps.bundle_state_bytes = [64, 64, 64, 0];
        caps.bundle_page_bytes = [64, 64, 64, 0];
        assert_eq!(bundle_extent(&caps, 64, 0)?, 384);
        for n in [0, 5, 6, 7, 8, 9] {
            assert_eq!(exec.validate_for_ranks(n).is_ok(), n == 8);
            assert!(!hdlab_sys::supported_abi_ranks(n));
            caps.rank_count = n;
            assert!(bundle_extent(&caps, 64, 0).is_err());
        }
        Ok(())
    }

    #[test]
    fn tp_eight_is_valid_for_planning_but_respects_current_abi_width() {
        let exec = Execution::default();
        exec.validate_for_ranks(8).unwrap();
        assert!(exec.validate_for_ranks(9).is_err());
        let mut caps = ModelCapsC {
            rank_count: 8,
            layout_id: 1,
            ..Default::default()
        };
        bind_layout(&mut caps, exec).unwrap();
        assert!(bundle_extent(&caps, 64, 0).is_err());
    }

    #[test]
    fn glimmer_accepts_fitq20_profile() -> Result<()> {
        let mut profile = Profile::load(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_a100.toml"
        ))?;
        profile.quant = "fitq20".into();
        profile.validate()?;
        #[cfg(feature = "quant-fitq20")]
        profile.validate_build()?;
        #[cfg(not(feature = "quant-fitq20"))]
        assert!(profile.validate_build().is_err());

        let mut draft_profile = Profile::load(include_str!(
            "../../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        ))?;
        draft_profile.quant = "fitq20".into();
        draft_profile.validate()?;
        #[cfg(all(feature = "quant-fitq20", feature = "capability-drafter"))]
        draft_profile.validate_build()?;
        #[cfg(not(all(feature = "quant-fitq20", feature = "capability-drafter")))]
        assert!(draft_profile.validate_build().is_err());
        Ok(())
    }

    #[test]
    fn search_respects_streaming_tail_lower_bound() -> Result<()> {
        let devices = [DeviceC {
            rank: 0,
            total_bytes: 24 * GIB,
            available_bytes: 24 * GIB,
            ..Default::default()
        }];
        let page_bytes = 64 * 1024 * 1024;
        let tail_pages = 80u64;
        let search = Search {
            devices: &devices,
            ceiling: 24 * GIB,
            kv: Kv {
                target: page_bytes / 64,
                draft: 0,
                separate_draft: 0,
            },
            min_active: 1,
            min_chunk: 512,
            min_context: 128,
            extra_pages: 0,
        };
        let cfg = ArenaConfigC {
            n_active: 1,
            n_pm: 0,
            n_transit: 1,
            chunk_tokens: 512,
            ..Default::default()
        };
        let plan = search.choose(cfg, |a| {
            if a.pages != 0 && a.pages < tail_pages {
                anyhow::bail!("insufficient vision tail pages");
            }
            let p = a.pages * page_bytes;
            let peak = 10 * GIB + 2 * GIB + 512 * 1024 * 1024 + p;
            let r = RankCapsC {
                rank: 0,
                W: 10 * GIB,
                F: 2 * GIB,
                S_slot: 256 * 1024 * 1024,
                S: 512 * 1024 * 1024,
                P: p,
                G: 512 * 1024 * 1024,
                arena_align: 4096,
                state_align: 256,
                io_align: 4096,
                page_tokens: 64,
                page_count: a.pages,
                page_bytes,
                page_align: 256,
                kv_bytes_per_token: page_bytes / 64,
                usable_bytes: 24 * GIB,
                init_peak_bytes: peak,
                serve_peak_bytes: peak,
                ..Default::default()
            };
            let mut caps = ModelCapsC {
                layout_id: 7,
                context_tokens: 131072,
                rank_count: 1,
                host_transit_bytes: tail_pages * page_bytes,
                ..Default::default()
            };
            caps.bundle_page_bytes[0] = page_bytes;
            caps.bundle_align[0] = 4096;
            Ok((caps, vec![r]))
        })?;
        assert!(plan.config.pages >= tail_pages);
        Ok(())
    }

    #[test]
    fn dflash2_accepts_fitq10() -> Result<()> {
        let source = include_str!("../../../configs/glimmer15_bf16_dflash2_tp1_e1.toml");
        let mut profile = Profile::load(source)?;
        profile.quant = "fitq10".into();
        profile.validate()
    }

    #[test]
    fn dspark_profile_defaults_and_limits() -> Result<()> {
        let source = include_str!("../../../configs/qwen38_fitq10_tp1_c1_dspark.toml");
        let p = Profile::load(source)?;
        assert_eq!(p.draft_cumulative_confidence_threshold, 0.0);
        let cumulative = Profile::load(&format!(
            "{source}\ndraft_cumulative_confidence_threshold = 0.20"
        ))?;
        assert_eq!(cumulative.draft_cumulative_confidence_threshold, 0.20);
        assert_eq!((p.draft_confidence_threshold, p.draft_max_k), (0.0, 6));
        assert_eq!((p.draft_auto_max_active, p.draft_min_accept_ema), (1, None));
        let tuned = Profile::load(&format!(
            "{source}\ndraft_auto_max_active = 3\ndraft_min_accept_ema = 0.75"
        ))?;
        assert_eq!(
            (tuned.draft_auto_max_active, tuned.draft_min_accept_ema),
            (3, Some(0.75))
        );
        for invalid in [
            "draft_min_accept_ema = nan",
            "draft_verify_cost = -1",
            "draft_proposal_cost = inf",
        ] {
            assert!(Profile::load(&format!("{source}\n{invalid}")).is_err());
        }
        for (requested, depth) in [(0, 1), (3, 3), (9, 6)] {
            let p = Profile::load(&format!(
                "{source}\ndraft_max_k = {requested}\ndraft_confidence_threshold = 0.75"
            ))?;
            assert_eq!(p.draft_confidence_threshold, 0.75);
            assert_eq!(p.draft_max_k, depth);
            assert_eq!(p.throttle(6).unwrap().limits.depth(1, 0, false), depth);
        }
        for invalid in ["-0.1", "1.1", "nan"] {
            assert!(
                Profile::load(&format!(
                    "{source}\ndraft_cumulative_confidence_threshold = {invalid}"
                ))
                .is_err()
            );
            assert!(
                Profile::load(&format!("{source}\ndraft_confidence_threshold = {invalid}"))
                    .is_err()
            );
        }
        Ok(())
    }
}

#[test]
fn profile_checkpoint_ttl_fields_optional_and_parsed() -> Result<()> {
    let base = include_str!("../../../configs/qwen4_35b_fitq10_tp1.toml");
    let p_default = Profile::load(base)?;
    assert_eq!(p_default.checkpoint_idle_ttl_secs, None);
    assert_eq!(p_default.checkpoint_ancestor_ttl_secs, None);
    let with_ttl =
        format!("{base}\ncheckpoint_idle_ttl_secs = 120\ncheckpoint_ancestor_ttl_secs = 30\n");
    let p_ttl = Profile::load(&with_ttl)?;
    assert_eq!(p_ttl.checkpoint_idle_ttl_secs, Some(120));
    assert_eq!(p_ttl.checkpoint_ancestor_ttl_secs, Some(30));
    let disabled =
        format!("{base}\ncheckpoint_idle_ttl_secs = 0\ncheckpoint_ancestor_ttl_secs = 0\n");
    let p_off = Profile::load(&disabled)?;
    assert_eq!(p_off.checkpoint_idle_ttl_secs, Some(0));
    assert_eq!(p_off.checkpoint_ancestor_ttl_secs, Some(0));
    Ok(())
}

#[test]
fn qwen4_profile() -> Result<()> {
    let mut p = Profile::load(include_str!("../../../configs/qwen4_35b_fitq10_tp1.toml"))?;
    p.validate()?;
    assert_eq!(&p.graph_rows[..2], &[1, 32]);
    p = Profile::load(include_str!("../../../configs/qwen4_35b_bf16_tp1.toml"))?;
    p.validate()?;
    assert_eq!(p.quant, "bf16");
    p.quant = "fractional_q4".into();
    assert!(p.validate().is_err());
    p.quant = "fitq10".into();
    p.draft = "external-mtp".into();
    assert!(p.validate().is_err());
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefixCacheMode {
    #[default]
    Vram,
    #[serde(rename = "vram+ram")]
    VramRam,
    Ram,
    Off,
}
impl PrefixCacheMode {
    pub fn vram_enabled(self) -> bool {
        matches!(self, Self::Vram | Self::VramRam)
    }
    pub fn ram_enabled(self) -> bool {
        matches!(self, Self::Ram | Self::VramRam)
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::VramRam => "vram+ram",
            Self::Ram => "ram",
            Self::Off => "off",
        }
    }
    pub fn resolve(
        base: Option<Self>,
        mode: Option<&str>,
        legacy: Option<&str>,
    ) -> anyhow::Result<Self> {
        if let Some(m) = mode {
            return Ok(serde_json::from_value(serde_json::Value::String(
                m.trim().to_ascii_lowercase(),
            ))?);
        }
        let b = base.unwrap_or_default();
        let Some(l) = legacy else { return Ok(b) };
        let ram = match l.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => false,
            "1" | "true" | "on" | "yes" => true,
            _ => anyhow::bail!("invalid HDLAB_CHECKPOINT_OFFLOAD"),
        };
        Ok(match (b.vram_enabled(), ram) {
            (true, true) => Self::VramRam,
            (true, false) => Self::Vram,
            (false, true) => Self::Ram,
            _ => Self::Off,
        })
    }
    pub fn for_topology(self, tp: usize, cp: u8) -> Self {
        if tp > 1 || cp > 1 {
            if self.ram_enabled() {
                Self::Ram
            } else {
                Self::Off
            }
        } else {
            self
        }
    }
}

#[test]
fn gemma4_profile() {
    let p = Profile::load(include_str!("../../../configs/gemma4_31b_bf16_tp1.toml")).unwrap();
    for alias in [
        "gemma-4-31b",
        "gemma4-31b",
        "gemma4",
        "gemma-4-31b-it",
        "gemma-4-31b-bf16",
    ] {
        let mut p = p.clone();
        p.model = alias.into();
        assert!(p.gemma4() && p.validate().is_ok());
        p.quant = "fitq10".into();
        assert!(p.validate().is_err());
        p.quant = "bf16".into();
        p.execution.kv_format = crate::state::KvFormat::RhtInt8Kv;
        assert!(p.validate().is_err());
    }
}

#[test]
fn profile_accepts_draft_tree_and_max_kv_tokens() -> Result<()> {
    let base = include_str!("../../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml");
    let with_opts = format!("{base}\ndraft_tree = \"11,2,1,1\"\nmax_kv_tokens = 270336\n");
    let p = Profile::load(&with_opts)?;
    assert_eq!(p.draft_tree.as_deref(), Some("11,2,1,1"));
    assert_eq!(p.max_kv_tokens, Some(270336));
    assert!(Profile::load(&format!("{base}\ndraft_tree = \"Linear\"\n")).is_ok());
    assert!(Profile::load(&format!("{base}\ndraft_tree = \"ddtree\"\n")).is_ok());
    assert!(Profile::load(&format!("{base}\ndraft_tree = \"DDTree\"\n")).is_ok());
    assert!(Profile::load(&format!("{base}\ndraft_tree = \"10,6\"\n")).is_err());
    assert!(Profile::load(&format!("{base}\nmax_kv_tokens = 4096\n")).is_err());
    let coexist = Profile::load(include_str!("../../../configs/glimmer15_fitq10_dflash2_24gb_coexist.toml"))?;
    assert_eq!(coexist.max_kv_tokens, Some(131072));
    assert_eq!(coexist.draft_tree.as_deref(), Some("11,2,1,1"));
    Ok(())
}


#[test]
fn parse_kv_tokens_and_vram_bytes_variants() -> Result<()> {
    assert_eq!(parse_kv_tokens("max")?, 0);
    assert_eq!(parse_kv_tokens("AUTO")?, 0);
    assert_eq!(parse_kv_tokens("0")?, 0);
    assert_eq!(parse_kv_tokens("32k")?, 32_768);
    assert_eq!(parse_kv_tokens("128K")?, 131_072);
    assert_eq!(parse_kv_tokens("1m")?, 1_048_576);
    assert_eq!(parse_kv_tokens("65536")?, 65_536);
    for bad in ["", " ", "0k", "0m", "-128k", "12.5k", "abc", "999999999999999999m"] {
        assert!(parse_kv_tokens(bad).is_err(), "expected error for {bad:?}");
    }

    assert_eq!(parse_vram_bytes("max")?, 0);
    assert_eq!(parse_vram_bytes("0")?, 0);
    assert_eq!(parse_vram_bytes("16g")?, 16 * GIB);
    assert_eq!(parse_vram_bytes("20GB")?, 20 * GIB);
    assert_eq!(parse_vram_bytes("18000m")?, 18_000 * (1 << 20));
    assert_eq!(parse_vram_bytes("16384MiB")?, 16 * GIB);
    assert_eq!(parse_vram_bytes("1073741824")?, GIB);
    for bad in ["", "0g", "0m", "20", "-16g", "16.5g", "abc", "999999999999g"] {
        assert!(parse_vram_bytes(bad).is_err(), "expected error for {bad:?}");
    }
    Ok(())
}


#[test]
fn choose_with_cap_below_tail_pages_rejects_and_exact_tail_succeeds() -> Result<()> {
    let devices = [DeviceC {
        rank: 0,
        total_bytes: 24 * GIB,
        available_bytes: 24 * GIB,
        ..Default::default()
    }];
    let kv = Kv {
        target: 6864,
        draft: 0,
        separate_draft: 0,
    };
    let page_bytes = kv.kv_tok()? * 64;
    let tail_pages = 197_u64;
    let search = Search {
        devices: &devices,
        ceiling: 24 * GIB,
        kv,
        min_active: 1,
        min_chunk: 1024,
        min_context: 4096,
        extra_pages: 0,
    };
    let cfg = ArenaConfigC {
        n_active: 1,
        n_pm: 1,
        n_transit: 1,
        chunk_tokens: 1024,
        ..Default::default()
    };
    let query = |a: &ArenaConfigC| -> Result<(ModelCapsC, Vec<RankCapsC>)> {
        let p_bytes = a.pages * page_bytes;
        let s_slot = 64 * 1024 * 1024;
        let s_bytes = 3 * s_slot;
        let peak = 10 * GIB + 512 * 1024 * 1024 + s_bytes + p_bytes;
        let rank = RankCapsC {
            rank: 0,
            W: 10 * GIB,
            F: 512 * 1024 * 1024,
            S_slot: s_slot,
            S: s_bytes,
            P: p_bytes,
            G: 512 * 1024 * 1024,
            arena_align: 4096,
            state_align: 256,
            io_align: 4096,
            page_tokens: 64,
            page_count: a.pages,
            page_bytes,
            page_align: 256,
            kv_bytes_per_token: kv.target,
            usable_bytes: 24 * GIB,
            init_peak_bytes: peak,
            serve_peak_bytes: peak,
            ..Default::default()
        };
        let mut caps = ModelCapsC {
            layout_id: 7,
            context_tokens: 131_072,
            rank_count: 1,
            host_transit_bytes: tail_pages * page_bytes,
            ..Default::default()
        };
        caps.bundle_page_bytes[0] = page_bytes;
        caps.bundle_align[0] = 4096;
        Ok((caps, vec![rank]))
    };
    // min = 192 pages, tail_pages = 197 pages -> explicit cap 192 must FAIL (never exceed cap!)
    let err = search
        .choose_with_execution_capped(cfg, Execution::default(), Some(192), query)
        .unwrap_err();
    assert!(err.to_string().contains("197 pages"), "unexpected error: {err}");
    // Explicit cap 197 succeeds with exact 197 pages
    let plan = search.choose_with_execution_capped(cfg, Execution::default(), Some(197), query)?;
    assert_eq!(plan.config.pages, tail_pages);
    Ok(())
}
