//! Logical immutable page leases, cache namespaces and atomic session cuts.
use anyhow::{Context, Result, ensure};
use hdlab_sys::CopyBlockOp;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Namespace {
    pub cache_salt: u64,
    pub namespace_epoch: u64,
    pub nonce: u64,
}
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Identity(pub [u8; 32]);
impl Identity {
    /// Length-prefix each field of the canonical manifest, including the
    /// ordered codec, schedule, sidecars, media, tokenizer and template.
    pub fn digest(fields: &[&[u8]]) -> Self {
        let mut h = Sha256::new();
        for field in fields {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field)
        }
        Self(h.finalize().into())
    }
}

// These discriminants are persistent format tags, independent of the TOML
// spelling and the Rust representation of the containing struct.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum ExecMode {
    #[default]
    #[serde(alias = "Strict")]
    Strict = 0,
    #[serde(alias = "Fast")]
    Fast = 1,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum LinearStateDtype {
    #[default]
    #[serde(alias = "FP32")]
    Fp32 = 0,
    #[serde(alias = "FP16")]
    Fp16 = 1,
    #[serde(alias = "BF16")]
    Bf16 = 2,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum KvFormat {
    #[serde(alias = "FP8_E4M3")]
    Fp8E4m3 = 0,
    #[serde(alias = "BF16")]
    Bf16 = 1,
    #[serde(alias = "RHT_INT8_K")]
    RhtInt8K = 2,
    #[default]
    #[serde(alias = "RHT_INT8_KV", alias = "rht_int8", alias = "RHT_INT8")]
    RhtInt8Kv = 3,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum RouterPrecision {
    #[default]
    Fp32 = 0,
    Bf16 = 1,
}
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum AttnKvShardMode {
    #[default]
    #[serde(alias = "TP_SHARDED")]
    TpSharded = 0,
    #[serde(alias = "CP_KV_SPLIT")]
    CpKvSplit = 1,
}

/// Validated mapping between group page IDs and rank-local slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageLayout(u8);
impl PageLayout {
    pub fn new(cp_kv_degree: u8) -> Result<Self> {
        ensure!(matches!(cp_kv_degree, 1 | 2 | 4), "invalid KV degree");
        Ok(Self(cp_kv_degree))
    }
    pub fn degree(self) -> u8 {
        self.0
    }
    pub fn page_owner_rank(self, global_page_id: u64) -> u8 {
        global_page_id as u8 & (self.0 - 1)
    }
    pub fn local_page(self, global_page_id: u64) -> u64 {
        global_page_id >> self.0.trailing_zeros()
    }
    pub fn child_owner(self, parent_page_id: u64) -> u8 {
        self.page_owner_rank(parent_page_id.wrapping_add(1))
    }
    pub fn validate_copy(self, op: &CopyBlockOp) -> Result<()> {
        ensure!(op.src.id != op.dst.id, "copy requires a private page");
        ensure!(
            self.page_owner_rank(op.src.id) == self.page_owner_rank(op.dst.id),
            "cross-owner KV copy"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct Execution {
    pub exec_mode: ExecMode,
    pub linear_state_dtype: LinearStateDtype,
    pub kv_format: KvFormat,
    pub hw_fp8: bool,
    pub v_rot_enabled: bool,
    pub rht_sign_mask_version: u32,
    pub draft_kv_format: KvFormat,
    pub draft_window_cap: u32,
    pub draft_sink_tokens: u8,
    pub draft_kv_offload: bool,
    pub fast_math: bool,
    pub router_precision: RouterPrecision,
    pub cp_kv_degree: u8,
    pub attn_kv_shard_mode: AttnKvShardMode,
}
impl Default for Execution {
    fn default() -> Self {
        Self {
            exec_mode: ExecMode::default(),
            linear_state_dtype: LinearStateDtype::default(),
            kv_format: KvFormat::default(),
            hw_fp8: false,
            v_rot_enabled: true,
            rht_sign_mask_version: 1,
            draft_kv_format: KvFormat::default(),
            draft_window_cap: 4096,
            draft_sink_tokens: 16,
            draft_kv_offload: false,
            fast_math: false,
            router_precision: RouterPrecision::default(),
            cp_kv_degree: 1,
            attn_kv_shard_mode: AttnKvShardMode::default(),
        }
    }
}
impl Execution {
    pub fn validate_for_ranks(self, ranks: u32) -> Result<()> {
        self.validate()?;
        ensure!(
            (hdlab_sys::supported_abi_ranks(ranks) || ranks == 8)
                && u32::from(self.cp_kv_degree) <= ranks,
            "KV degree exceeds rank group"
        );
        Ok(())
    }
    pub fn manifest(self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string(&self)?)
    }
    pub fn from_manifest(text: &str) -> Result<Self> {
        let execution: Self = if text.trim_start().starts_with('{') {
            serde_json::from_str(text)?
        } else {
            // Also accept legacy execution-only TOML.
            toml::from_str(text)?
        };
        execution.validate()?;
        Ok(execution)
    }
    pub fn validate(self) -> Result<()> {
        PageLayout::new(self.cp_kv_degree)?;
        ensure!(
            self.hw_fp8 || ![self.kv_format, self.draft_kv_format].contains(&KvFormat::Fp8E4m3),
            "FP8 KV requires explicit hardware FP8 support"
        );
        ensure!(
            (2048..=4096).contains(&self.draft_window_cap),
            "invalid draft window"
        );
        ensure!(
            matches!(self.draft_sink_tokens, 0 | 4 | 16),
            "invalid draft sink count"
        );
        ensure!(
            self.linear_state_dtype != LinearStateDtype::Fp16,
            "FP16 recurrent state awaits long-context drift qualification"
        );
        ensure!(
            self.exec_mode != ExecMode::Strict
                || (!self.fast_math && self.router_precision == RouterPrecision::Fp32),
            "strict mode requires IEEE math and FP32 routing"
        );
        Ok(())
    }
}

/// Rust's layout fingerprint for the checkpoint catalog. Keep the complete
/// digest for comparisons even though the layout ID is only 64 bits wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BundleHeader {
    fingerprint: Identity,
    cp_kv_degree: u8,
    root_parity: u8,
}
impl BundleHeader {
    pub fn new(backend_layout: u64, generation: u64, ranks: u32, execution: Execution) -> Self {
        let flags = [
            execution.exec_mode as u8,
            execution.linear_state_dtype as u8,
            execution.kv_format as u8,
            u8::from(execution.fast_math),
            execution.router_precision as u8,
            execution.cp_kv_degree,
            execution.attn_kv_shard_mode as u8,
            u8::from(execution.v_rot_enabled),
            execution.draft_kv_format as u8,
            execution.draft_sink_tokens,
            u8::from(execution.draft_kv_offload),
        ];
        let fingerprint = Identity::digest(&[
            b"hdlab.layout.v3",
            &backend_layout.to_le_bytes(),
            &generation.to_le_bytes(),
            &ranks.to_le_bytes(),
            &flags,
            &execution.rht_sign_mask_version.to_le_bytes(),
            &execution.draft_window_cap.to_le_bytes(),
        ]);
        Self {
            fingerprint,
            cp_kv_degree: execution.cp_kv_degree,
            root_parity: 0,
        }
    }
    pub fn cp_kv_degree(self) -> u8 {
        self.cp_kv_degree
    }
    pub fn root_parity(self) -> u8 {
        self.root_parity
    }
    /// The root belongs to a specific prefix, not to the model layout.
    /// A lookup can find a hit even when the new sequence starts on another rank.
    pub fn with_root_parity(self, root_parity: u8) -> Result<Self> {
        ensure!(root_parity < self.cp_kv_degree, "invalid root parity");
        Ok(Self {
            root_parity,
            ..self
        })
    }
    pub fn same_layout(self, other: Self) -> bool {
        self.fingerprint == other.fingerprint
    }
    pub fn validate_pages(self, pages: &[u64]) -> Result<()> {
        let layout = PageLayout::new(self.cp_kv_degree)?;
        let mut expected = self.root_parity;
        for &id in pages {
            ensure!(
                layout.page_owner_rank(id) == expected,
                "incorrect page owner"
            );
            expected = layout.child_owner(id);
        }
        Ok(())
    }
    pub fn layout_id(self) -> u64 {
        u64::from_le_bytes(self.fingerprint.0[..8].try_into().unwrap()).max(1)
    }
    pub fn prefix_identity(self, manifest: Identity) -> Identity {
        Identity::digest(&[b"hdlab.prefix.v2", &self.fingerprint.0, &manifest.0])
    }
}
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Ring {
    pub bytes: Vec<u8>,
    pub cursor: u32,
    pub valid: u32,
}
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Companions {
    pub conv: Ring,
    pub ple: Ring,
    pub last_eos: Option<u64>,
    pub ngram_tail: Vec<i32>,
    pub indexer: Ring,
    pub rope_delta: Option<i64>,
    pub mtp_hidden: Option<Arc<[u8]>>,
}
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Cut {
    pub rollback_token_cursor: u64,
    pub state_restore_cursor: u64,
    pub generation: u64,
    /// Saved with both turn-end and fixed prefix snapshots.
    pub bundle: Option<BundleHeader>,
    pub pages: Vec<Arc<Vec<u8>>>,
    pub recurrent: Arc<[u8]>,
    pub companions: Companions,
}
impl Cut {
    pub fn position(&self) -> Result<u64> {
        let t = self.rollback_token_cursor;
        ensure!(t == self.state_restore_cursor && self.pages.len() as u64 == t.div_ceil(64));
        ensure!(self.companions.last_eos.is_none_or(|e| e < t));
        Ok(t)
    }
    pub fn writable_page(&mut self, index: usize, spare: &mut usize) -> Result<&mut Vec<u8>> {
        let p = self.pages.get_mut(index).context("missing page")?;
        if Arc::strong_count(p) > 1 {
            *spare = spare.checked_sub(1).context("no COW pages")?
        }
        Ok(Arc::make_mut(p))
    }
}
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Continuation {
    pub pending: Option<i32>,
    pub logits: Option<Arc<[u8]>>,
    pub rng_seed: u64,
    pub rng_offset: u64,
    pub history: Vec<i32>,
    pub stop: Vec<u8>,
    pub grammar: Vec<u8>,
    pub guard: Vec<u8>,
    pub tool: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resume {
    Suffix { start: u64, len: u64 },
    Pending(i32),
    Logits(Arc<[u8]>),
    Replay,
}
impl Continuation {
    pub fn resume(&mut self, t: u64, target: u64) -> Result<Resume> {
        let delta = target
            .checked_sub(t)
            .context("anchor past requested prefix")?;
        if delta > 0 {
            return Ok(Resume::Suffix {
                start: t,
                len: delta,
            });
        }
        if let Some(id) = self.pending.take() {
            self.logits = None;
            return Ok(Resume::Pending(id));
        }
        Ok(self.logits.take().map_or(Resume::Replay, Resume::Logits))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trigger {
    TurnEnd,
    FixedBoundary64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Active,
    Quiescing,
    Copying,
    Parked,
    Restoring,
    Draining,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub cut: Cut,
    pub continuation: Continuation,
}
#[derive(Debug)]
pub struct Session {
    namespace: Namespace,
    identity: Identity,
    interval: u64,
    phase: Phase,
    live: Option<Snapshot>,
    turn: Option<Snapshot>,
    fixed: Option<Cut>,
    trigger: Option<Trigger>,
    transfer: u64,
    rank_mask: u32,
}
impl Session {
    /// A bundle-bound snapshot takes a manifest identity. Restores must
    /// supply the identity salted with the requesting layout.
    pub fn new(
        namespace: Namespace,
        identity: Identity,
        interval: u64,
        tp: u32,
        live: Snapshot,
    ) -> Result<Self> {
        ensure!(
            matches!(interval, 512 | 1024 | 2048 | 4096 | 8192 | 16384)
                && hdlab_sys::supported_abi_ranks(tp)
        );
        live.cut.position()?;
        let identity = live
            .cut
            .bundle
            .map_or(identity, |header| header.prefix_identity(identity));
        Ok(Self {
            namespace,
            identity,
            interval,
            phase: Phase::Active,
            live: Some(live),
            turn: None,
            fixed: None,
            trigger: None,
            transfer: 0,
            rank_mask: (1 << tp) - 1,
        })
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn live(&self) -> Option<&Snapshot> {
        self.live.as_ref()
    }
    pub fn fixed(&self) -> Option<&Cut> {
        self.fixed.as_ref()
    }
    pub fn quiesce(&mut self, trigger: Trigger, canonical: bool) -> Result<()> {
        ensure!(self.phase == Phase::Active);
        let t = self.live.as_ref().unwrap().cut.position()?;
        if trigger == Trigger::FixedBoundary64 {
            ensure!(canonical && t > 0 && t % 64 == 0 && t % self.interval == 0)
        }
        self.trigger = Some(trigger);
        self.phase = Phase::Quiescing;
        Ok(())
    }
    pub fn start_copy(&mut self, id: u64, reserved: bool) -> Result<()> {
        ensure!(self.phase == Phase::Quiescing && id > self.transfer);
        if !reserved {
            self.phase = Phase::Active;
            self.trigger = None;
            anyhow::bail!("transit busy")
        }
        self.transfer = id;
        self.phase = Phase::Copying;
        Ok(())
    }
    pub fn restore(&mut self, id: u64, current: Namespace, identity: Identity) -> Result<()> {
        ensure!(
            self.phase == Phase::Parked
                && id > self.transfer
                && current == self.namespace
                && identity == self.identity
        );
        self.transfer = id;
        self.phase = Phase::Restoring;
        Ok(())
    }
    /// Call under the publication lock after checking payload checksums and
    /// (for H2D) completing ordered penalty seeding.
    pub fn complete(
        &mut self,
        id: u64,
        current: Namespace,
        ranks: u32,
        verified: bool,
    ) -> Result<()> {
        ensure!(id == self.transfer && matches!(self.phase, Phase::Copying | Phase::Restoring));
        if current != self.namespace || ranks != self.rank_mask || !verified {
            self.phase = Phase::Draining;
            anyhow::bail!("unpublishable transfer")
        }
        if self.phase == Phase::Restoring {
            self.live = self.turn.clone();
            self.phase = Phase::Active;
        } else {
            match self.trigger.take().unwrap() {
                Trigger::TurnEnd => {
                    self.turn = self.live.take();
                    self.phase = Phase::Parked
                }
                Trigger::FixedBoundary64 => {
                    self.fixed = Some(self.live.as_ref().unwrap().cut.clone());
                    self.phase = Phase::Active
                }
            }
        }
        Ok(())
    }
    pub fn cancel(&mut self) {
        self.phase = Phase::Draining
    }
    pub fn drained(&mut self, id: u64) -> Result<()> {
        ensure!(self.phase == Phase::Draining && self.transfer == id);
        self.phase = if self.live.is_some() {
            Phase::Active
        } else {
            Phase::Parked
        };
        self.trigger = None;
        Ok(())
    }
    /// Replay only accepted inputs from the frozen pre-verify shadow. A
    /// failed replay drops the temporary pages and all companion mutations.
    pub fn commit_branch(
        &mut self,
        current: Namespace,
        accepted: u64,
        replay: impl FnOnce(&mut Snapshot) -> Result<()>,
    ) -> Result<()> {
        ensure!(current == self.namespace && self.phase == Phase::Active);
        let mut next = self.live.as_ref().unwrap().clone();
        let bundle = next.cut.bundle;
        let end = next
            .cut
            .position()?
            .checked_add(accepted)
            .context("cursor overflow")?;
        replay(&mut next)?;
        ensure!(next.cut.position()? == end && next.cut.bundle == bundle);
        self.live = Some(next);
        Ok(())
    }
}
type Edge = (usize, [i32; 64]);
#[derive(Default)]
struct Radix {
    edges: HashMap<Edge, usize>,
    // A serialized path can be restored to fresh IDs. Its first edge
    // fixes all owner ranks, including those of future siblings.
    roots: HashMap<usize, u8>,
    entries: HashMap<usize, Arc<Cut>>,
    pins: HashMap<usize, Instant>,
}
impl Radix {
    fn walk(&self, ids: &[i32]) -> Option<usize> {
        ids.as_chunks::<64>()
            .0
            .iter()
            .try_fold(0, |node, chunk| self.edges.get(&(node, *chunk)).copied())
    }
}
/// Namespace deletion unlinks the entire index in constant time. Reclamation
/// runs separately, and Arc readers retain immutable pages until they drain.
#[derive(Default)]
pub struct PrefixCache {
    epochs: HashMap<u64, Namespace>,
    trees: HashMap<u64, HashMap<Identity, Radix>>,
    retired: Vec<HashMap<Identity, Radix>>,
}
impl PrefixCache {
    pub fn create(&mut self, salt: u64, nonce: u64) -> Result<Namespace> {
        ensure!(salt > 0 && nonce > 0 && !self.epochs.contains_key(&salt));
        let ns = Namespace {
            cache_salt: salt,
            namespace_epoch: 1,
            nonce,
        };
        self.epochs.insert(salt, ns);
        Ok(ns)
    }
    pub fn current(&self, ns: Namespace) -> bool {
        self.epochs.get(&ns.cache_salt) == Some(&ns)
    }
    pub fn tombstone(&mut self, ns: Namespace) -> Result<Namespace> {
        ensure!(self.current(ns));
        let next = Namespace {
            namespace_epoch: ns
                .namespace_epoch
                .checked_add(1)
                .context("epoch exhausted")?,
            ..ns
        };
        self.epochs.insert(ns.cache_salt, next);
        if let Some(old) = self.trees.remove(&ns.cache_salt) {
            self.retired.push(old)
        }
        Ok(next)
    }
    pub fn reclaim(&mut self) {
        self.retired.clear()
    }
    /// For a layout-bound cut, pass the unsalted manifest identity here and
    /// to lookup_bundle. The root owner travels with the cached cut.
    pub fn publish(
        &mut self,
        ns: Namespace,
        key: Identity,
        ids: &[i32],
        cut: Arc<Cut>,
    ) -> Result<()> {
        ensure!(
            self.current(ns)
                && !ids.is_empty()
                && ids.len().is_multiple_of(512)
                && cut.position()? == ids.len() as u64
        );
        let key = cut.bundle.map_or(key, |header| header.prefix_identity(key));
        let tree = self
            .trees
            .entry(ns.cache_salt)
            .or_default()
            .entry(key)
            .or_default();
        let mut node = 0;
        for (depth, chunk) in ids.as_chunks::<64>().0.iter().enumerate() {
            let next = tree.edges.len() + 1;
            node = *tree.edges.entry((node, *chunk)).or_insert(next);
            if depth == 0
                && let Some(header) = cut.bundle
            {
                let parity = header.root_parity();
                ensure!(
                    *tree.roots.entry(node).or_insert(parity) == parity,
                    "conflicting radix root owner"
                );
            }
        }
        tree.entries.insert(node, cut);
        Ok(())
    }
    pub fn lookup_bundle(
        &self,
        ns: Namespace,
        manifest: Identity,
        header: BundleHeader,
        ids: &[i32],
    ) -> Option<Arc<Cut>> {
        self.lookup(ns, header.prefix_identity(manifest), ids)
            .filter(|cut| cut.bundle.is_some_and(|stored| header.same_layout(stored)))
    }
    pub fn lookup(&self, ns: Namespace, key: Identity, ids: &[i32]) -> Option<Arc<Cut>> {
        if !self.current(ns) {
            return None;
        }
        let tree = self.trees.get(&ns.cache_salt)?.get(&key)?;
        let (mut node, mut hit) = (0, None);
        for chunk in ids.as_chunks::<64>().0 {
            let Some(next) = tree.edges.get(&(node, *chunk)) else {
                break;
            };
            node = *next;
            if let Some(c) = tree.entries.get(&node) {
                hit = Some(c.clone())
            }
        }
        hit
    }
    pub fn pin(
        &mut self,
        ns: Namespace,
        key: Identity,
        ids: &[i32],
        ttl: Duration,
        quota: usize,
    ) -> Result<()> {
        ensure!(
            self.current(ns)
                && ids.len().is_multiple_of(64)
                && !ttl.is_zero()
                && ttl <= Duration::from_secs(3600)
        );
        let trees = self
            .trees
            .get_mut(&ns.cache_salt)
            .context("unknown namespace")?;
        let now = Instant::now();
        let mut total = 0;
        for t in trees.values_mut() {
            t.pins.retain(|_, end| *end > now);
            total += t.pins.len()
        }
        let tree = trees.get_mut(&key).context("unknown identity")?;
        let node = tree.walk(ids).context("unknown prefix")?;
        ensure!(
            tree.entries.contains_key(&node) && (tree.pins.contains_key(&node) || total < quota)
        );
        tree.pins.insert(node, now + ttl);
        Ok(())
    }
    pub fn evict(&mut self, ns: Namespace, key: Identity, ids: &[i32]) -> Result<()> {
        ensure!(self.current(ns) && ids.len().is_multiple_of(64));
        let t = self
            .trees
            .get_mut(&ns.cache_salt)
            .and_then(|trees| trees.get_mut(&key))
            .context("missing tree")?;
        let n = t.walk(ids).context("unknown prefix")?;
        ensure!(!t.pins.get(&n).is_some_and(|end| *end > Instant::now()));
        t.entries.remove(&n).context("missing entry")?;
        Ok(())
    }
}

/// Image identity in absolute prompt coordinates, including the entire grid
/// even when a cached prefix ends partway through the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MediaTag {
    pub first_token: u32,
    pub token_count: u32,
    pub grid: [u32; 3],
    pub codec: u8, // 1 = glimmer-image-v1, 2 = qwen38-image-v1
    pub sha256: [u8; 32],
}

pub fn media_for_prefix(media: &[MediaTag], len: usize) -> Box<[MediaTag]> {
    media
        .iter()
        .copied()
        .filter(|m| (m.first_token as usize) < len)
        .collect()
}

pub fn media_overlapping(media: &[MediaTag], start: usize, end: usize) -> Box<[MediaTag]> {
    if start >= end {
        return Box::default();
    }
    media
        .iter()
        .copied()
        .filter(|m| {
            (m.first_token as usize) < end
                && (m.first_token as usize).saturating_add(m.token_count as usize) > start
        })
        .collect()
}

pub fn media_prefix_matches(
    prefix_media: &[MediaTag],
    prefix_len: usize,
    query_media: &[MediaTag],
) -> bool {
    query_media
        .iter()
        .filter(|m| (m.first_token as usize) < prefix_len)
        .eq(prefix_media)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum BlockKey {
    Text(Box<[u32]>),
    Media(Box<[u32]>, Box<[MediaTag]>),
}
impl BlockKey {
    fn new(tokens: &[u32], start: usize, media: &[MediaTag]) -> Self {
        let overlap = media_overlapping(media, start, start + tokens.len());
        if overlap.is_empty() {
            Self::Text(tokens.into())
        } else {
            Self::Media(tokens.into(), overlap)
        }
    }
    fn tokens(&self) -> &[u32] {
        match self {
            Self::Text(t) | Self::Media(t, _) => t,
        }
    }
    fn media(&self) -> &[MediaTag] {
        match self {
            Self::Text(_) => &[],
            Self::Media(_, m) => m,
        }
    }
}

/// A radix of full KV blocks with exact partial-block terminals. Flat node IDs
/// keep destruction iterative even at maximum context.
#[derive(Default)]
pub struct PrefixIndex {
    roots: HashMap<(Namespace, u64), u64>,
    nodes: HashMap<u64, PrefixNode>,
    next: u64,
}
#[derive(Default)]
struct PrefixNode {
    children: HashMap<BlockKey, u64>,
    ends: HashMap<BlockKey, u64>,
}
impl PrefixIndex {
    pub fn insert(&mut self, ns: Namespace, layout: u64, tokens: &[u32], value: u64) {
        self.insert_with_media(ns, layout, tokens, &[], value)
    }
    pub fn insert_with_media(
        &mut self,
        ns: Namespace,
        layout: u64,
        tokens: &[u32],
        media: &[MediaTag],
        value: u64,
    ) {
        assert!(tokens.len() >= 64);
        let mut node = *self.roots.entry((ns, layout)).or_insert_with(|| {
            self.next += 1;
            self.next
        });
        let mut blocks = tokens.chunks_exact(64);
        let mut pos = 0;
        for block in &mut blocks {
            node = *self
                .nodes
                .entry(node)
                .or_default()
                .children
                .entry(BlockKey::new(block, pos, media))
                .or_insert_with(|| {
                    self.next += 1;
                    self.next
                });
            pos += 64;
        }
        self.nodes
            .entry(node)
            .or_default()
            .ends
            .insert(BlockKey::new(blocks.remainder(), pos, media), value);
    }
    pub fn longest(&self, ns: Namespace, layout: u64, tokens: &[u32]) -> Option<u64> {
        self.longest_with_media(ns, layout, tokens, &[])
    }
    pub fn longest_with_media(
        &self,
        ns: Namespace,
        layout: u64,
        mut tokens: &[u32],
        media: &[MediaTag],
    ) -> Option<u64> {
        let mut pos = 0;
        let mut node = *self.roots.get(&(ns, layout))?;
        let mut best = None;
        while tokens.len() >= 64 {
            let Some(&next) =
                self.nodes[&node]
                    .children
                    .get(&BlockKey::new(&tokens[..64], pos, media))
            else {
                break;
            };
            node = next;
            tokens = &tokens[64..];
            pos += 64;
            if let Some((_, &v)) = self.nodes[&node]
                .ends
                .iter()
                .filter(|(end, _)| {
                    tokens.starts_with(end.tokens())
                        && media_overlapping(media, pos, pos + end.tokens().len()).as_ref()
                            == end.media()
                })
                .max_by_key(|(end, _)| end.tokens().len())
            {
                best = Some(v)
            }
        }
        best
    }
    pub fn remove(&mut self, ns: Namespace, layout: u64, tokens: &[u32]) {
        self.remove_with_media(ns, layout, tokens, &[])
    }
    pub fn remove_with_media(
        &mut self,
        ns: Namespace,
        layout: u64,
        tokens: &[u32],
        media: &[MediaTag],
    ) {
        let Some(&root) = self.roots.get(&(ns, layout)) else {
            return;
        };
        let mut path = vec![root];
        let mut blocks = tokens.chunks_exact(64);
        let mut pos = 0;
        for block in &mut blocks {
            let Some(&child) = self.nodes[path.last().unwrap()]
                .children
                .get(&BlockKey::new(block, pos, media))
            else {
                return;
            };
            pos += 64;
            path.push(child)
        }
        self.nodes
            .get_mut(path.last().unwrap())
            .unwrap()
            .ends
            .remove(&BlockKey::new(blocks.remainder(), pos, media));
        while let Some(id) = path.pop() {
            let n = &self.nodes[&id];
            if !n.ends.is_empty() || !n.children.is_empty() {
                break;
            }
            self.nodes.remove(&id);
            if let Some(parent) = path.last() {
                let i = (path.len() - 1) * 64;
                self.nodes
                    .get_mut(parent)
                    .unwrap()
                    .children
                    .remove(&BlockKey::new(&tokens[i..i + 64], i, media));
            } else {
                self.roots.remove(&(ns, layout));
            }
        }
    }
}

#[test]
fn media_radix_cuts_and_branches() {
    let ns = Namespace {
        cache_salt: 1,
        namespace_epoch: 1,
        nonce: 1,
    };
    let image = |first_token, digest| MediaTag {
        first_token,
        token_count: 112,
        grid: [1, 16, 28],
        codec: 2,
        sha256: [digest; 32],
    };
    let tags = [image(80, 1), image(208, 2), image(336, 3)];
    let tokens = [248056; 460];
    let mut index = PrefixIndex::default();
    assert!(media_overlapping(&tags, 128, 128).is_empty());
    assert!(media_overlapping(&tags, 129, 128).is_empty());
    for cut in [
        64, 79, 80, 81, 127, 128, 129, 191, 192, 193, 208, 209, 320, 321,
    ] {
        let prefix = &tokens[..cut];
        let saved = media_for_prefix(&tags, cut);
        index.insert_with_media(ns, 1, prefix, &saved, 42);
        assert_eq!(index.longest_with_media(ns, 1, &tokens, &tags), Some(42));
        let expected = (cut <= 80).then_some(42);
        assert_eq!(index.longest(ns, 1, &tokens), expected);
        assert_eq!(
            index.longest_with_media(ns, 1, &tokens, &[image(80, 9)]),
            expected
        );
        index.remove_with_media(ns, 1, prefix, &tags);
        assert!(index.nodes.is_empty() && index.roots.is_empty());
    }
    index.insert(ns, 1, &tokens[..193], 9);
    assert_eq!(index.longest_with_media(ns, 1, &tokens, &tags), None);
    for (cut, n) in [(193, 1), (207, 1), (321, 2)] {
        index.insert_with_media(ns, 1, &tokens[..cut], &tags[..n], cut as u64);
        assert_eq!(
            index.longest_with_media(ns, 1, &tokens, &tags[..n + 1]),
            Some(cut as u64)
        );
    }
    assert_eq!(
        index.longest_with_media(ns, 1, &tokens, &[tags[0], image(208, 9)]),
        Some(207)
    );
    assert_eq!(index.longest(ns, 1, &tokens), Some(9));
    index.remove(ns, 1, &tokens[..193]);
    for cut in [207, 193, 321] {
        index.remove_with_media(ns, 1, &tokens[..cut], &tags);
    }
    assert!(index.nodes.is_empty() && index.roots.is_empty());
}

#[test]
fn full_context_page_owners_across_rank_groups() -> Result<()> {
    let pages: Vec<u64> = (0..1_048_576 / 64).collect();
    for tp in 1..=4 {
        for cp_kv_degree in [1, 2, 4] {
            let execution = Execution {
                cp_kv_degree,
                ..Default::default()
            };
            if u32::from(cp_kv_degree) > tp {
                assert!(execution.validate_for_ranks(tp).is_err());
                continue;
            }
            execution.validate_for_ranks(tp)?;
            let header = BundleHeader::new(1, 1, tp, execution);
            header.validate_pages(&pages)?;
            if cp_kv_degree > 1 {
                header.with_root_parity(1)?.validate_pages(&pages[1..])?;
                assert!(header.validate_pages(&pages[1..]).is_err());
            }
        }
    }
    Ok(())
}
