//! Pure planning and reconciliation for a single DSpark verification chain.

use crate::{
    CONTEXT,
    profile::{QWEN_DRAFT_K, Tail},
};
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{planner::Kv, sampling::Draw};
use hdlab_sys::{HDLAB_NONE, HDLAB_TOKEN_FLAG_RELAXED, RowC, SlotStepDescC};

// @card model_deepseek_v41_flash
pub use hdlab_core::planner::{DEEPSEEK_MAX_K, DFLASH2_MAX_K, DSPARK_MAX_K};
pub const CHAIN_ROWS: u32 = DEEPSEEK_MAX_K + 1;
// @end pub use hdlab_core::planner::{DFLASH2_MAX_K, DSPARK_MAX_K}; pub const CHAIN_ROWS: u32 = DFLASH2_MAX_K + 1;
/// Proposal-only sentinel in `SlotStepDescC.verify_kind` requesting GPU-native
/// Best-First DDTree expansion. Disjoint from linear (`0`) and static
/// root-branch bitsets (`<= 0x7fff`).
pub const DDTREE_VERIFY_KIND: u32 = 1u32 << 31;

// During DFlash-2 proposal, verify_kind carries either `DDTREE_VERIFY_KIND`
// or a bit per flattened branch start. Verification replaces it with the ABI
// chain (`1`) or tree (`2`) kind.
fn tree_layout(value: &str, cap: u32) -> Option<(u32, u32)> {
    if value == "1" || value == "9" || value == "11" {
        if cap < 4 {
            return Some((cap, 0));
        }
        let first = value.parse::<u32>().ok()?;
        let split = if first == 1 || first >= cap {
            cap * 4 / 5
        } else {
            first
        };
        return Some((cap, 1 | (1 << split)));
    }
    let mut roots = 0u32;
    let mut total = 0u32;
    for part in value.split(',') {
        let len = part.trim().parse::<u32>().ok()?;
        if roots.count_ones() == 4 || len == 0 || len > DFLASH2_MAX_K - total {
            return None;
        }
        roots |= 1 << total;
        total += len;
    }
    let depth = total.min(cap);
    let starts = roots & ((1 << depth) - 1);
    Some((depth, if starts == 1 { 0 } else { starts }))
}

pub(crate) fn resolve_draft_layout(
    cap: u32,
    env_override: Option<&str>,
    configured: Option<&str>,
    default_dflash2_tree: bool,
) -> (u32, u32) {
    let parse = |raw: &str| -> Option<(u32, u32)> {
        let trimmed = raw.trim();
        if trimmed == "0"
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("linear")
        {
            return Some((cap, 0));
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            let depth = cap.min(DFLASH2_MAX_K);
            return Some(if default_dflash2_tree && depth >= 2 {
                (depth, DDTREE_VERIFY_KIND)
            } else {
                (cap, 0)
            });
        }
        if trimmed.eq_ignore_ascii_case("ddtree") {
            let depth = cap.min(DFLASH2_MAX_K);
            return Some(if depth >= 2 {
                (depth, DDTREE_VERIFY_KIND)
            } else {
                (depth, 0)
            });
        }
        tree_layout(trimmed, cap.min(DFLASH2_MAX_K))
    };
    if let Some(value) = env_override.filter(|s| !s.trim().is_empty()) {
        if let Some(layout) = parse(value) {
            return layout;
        }
        eprintln!(
            "hdlab-worker: ignoring invalid HDLAB_GLIMMER_TREE={value:?}; falling back to profile/default"
        );
    }
    if let Some(value) = configured.filter(|s| !s.trim().is_empty()) {
        if let Some(layout) = parse(value) {
            return layout;
        }
    }
    if default_dflash2_tree && cap >= 2 {
        return (cap.min(DFLASH2_MAX_K), DDTREE_VERIFY_KIND);
    }
    (cap, 0)
}

pub(crate) fn draft_layout(cap: u32, configured: Option<&str>, default_dflash2_tree: bool) -> (u32, u32) {
    static ENV_VALUE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV_VALUE.get_or_init(|| std::env::var("HDLAB_GLIMMER_TREE").ok());
    resolve_draft_layout(cap, env.as_deref(), configured, default_dflash2_tree)
}


pub(crate) fn trim_tree_roots(roots: u32, draft_k: u32) -> u32 {
    if roots == 0 || draft_k == 0 {
        return 0;
    }
    if roots == DDTREE_VERIFY_KIND {
        return if draft_k >= 2 { DDTREE_VERIFY_KIND } else { 0 };
    }
    let mask = if draft_k >= 32 {
        u32::MAX
    } else {
        (1u32 << draft_k) - 1
    };
    let trimmed = roots & mask;
    if trimmed <= 1 { 0 } else { trimmed }
}

pub const DSPARK_BLOCK_ROWS: u32 = DSPARK_MAX_K + 1;
pub const DSPARK_KV_TOKEN_BYTES: u64 = 10_560; // 5 layers × 8 heads × K/V × (128 + 4)
pub const DSPARK_SLACK: u64 = 16;
const PAGE_TOKENS: u64 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftMode {
    pub native_mode: &'static str,
    pub draft_mask: u32,
    pub max_k: u32,
    pub block_rows: u32,
}

pub fn draft_mode_code(mode: &str) -> Result<DraftMode> {
    let (native_mode, draft_mask, max_k, block_rows) = match mode {
        "off" => ("off", 0, 0, 0),
        // @card model_deepseek_v41_flash
        "eagle3" => ("eagle3", 8, DEEPSEEK_MAX_K, DEEPSEEK_MAX_K + 1),
        // @end
        "native-dspark" => ("native-dspark", 8, 5, 6),
        "external-mtp" => ("external-mtp", 4, QWEN_DRAFT_K, 0),
        "block-tap" | "dspark" => ("block-tap", 8, DSPARK_MAX_K, DSPARK_BLOCK_ROWS),
        "dflash2" => ("block-tap", 8, DFLASH2_MAX_K, DFLASH2_MAX_K + 1),
        _ => bail!("unknown draft mode {mode:?}"),
    };
    Ok(DraftMode {
        native_mode,
        draft_mask,
        max_k,
        block_rows,
    })
}

/// Resolve model-dependent verification geometry without changing legacy
/// mode defaults used by the Qwen and Glimmer planners.
pub fn profile_draft_mode(p: &hdlab_core::planner::Profile) -> Result<DraftMode> {
    // @card model_deepseek_v41_flash
    let mut mode = draft_mode_code(&p.draft)?;
    if p.deepseek_v41() && (p.dspark() || p.no_learn()) {
        // Target verification uses the linear mask even with no learned model.
        mode.draft_mask = 8;
        ensure!((1..=DEEPSEEK_MAX_K).contains(&p.draft_max_k));
        mode.max_k = p.verify_depth();
        mode.block_rows = mode.max_k + 1;
    }
    Ok(mode)
    // @end draft_mode_code(&p.draft)
}

pub fn dspark_ring_bytes(slots: u32, window_cap: u32) -> Result<u64> {
    u64::from(window_cap)
        .checked_add(DSPARK_SLACK)
        .and_then(|tokens| tokens.checked_mul(u64::from(slots)))
        .and_then(|tokens| tokens.checked_mul(DSPARK_KV_TOKEN_BYTES))
        .context("DSpark ring size overflow")
}

/// The ring is allocated once per rank, outside the target page stride.
pub fn dspark_kv(target: u64, slots: u32, window_cap: u32) -> Result<Kv> {
    ensure!(target > 0);
    Ok(Kv {
        target,
        draft: 0,
        separate_draft: dspark_ring_bytes(slots, window_cap)?,
    })
}

/// Keep all three ABI arrays inline.
#[derive(Debug)]
pub struct ChainRows<T, const CAP: usize = { CHAIN_ROWS as usize }> {
    data: [T; CAP],
    len: usize,
}
impl<T: Default, const CAP: usize> Default for ChainRows<T, CAP> {
    fn default() -> Self {
        Self {
            data: std::array::from_fn(|_| T::default()),
            len: 0,
        }
    }
}
impl<T, const CAP: usize> ChainRows<T, CAP> {
    fn push(&mut self, value: T) {
        self.data[self.len] = value;
        self.len += 1;
    }
}
impl<T, const CAP: usize> std::ops::Deref for ChainRows<T, CAP> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data[..self.len]
    }
}
impl<T, const CAP: usize> std::ops::DerefMut for ChainRows<T, CAP> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data[..self.len]
    }
}
impl<T: PartialEq, const N: usize, const CAP: usize> PartialEq<[T; N]> for ChainRows<T, CAP> {
    fn eq(&self, rhs: &[T; N]) -> bool {
        &self[..] == rhs
    }
}

pub struct VerifyChainPlan {
    pub slot: SlotStepDescC,
    pub ids: ChainRows<i32>,
    pub rows: ChainRows<RowC>,
    pub verify_words: ChainRows<u32, { 2 * CHAIN_ROWS as usize }>,
}

impl VerifyChainPlan {
    pub(crate) fn set_lora(&mut self, pack: u32) {
        for row in self.rows.iter_mut() {
            row.reserved = pack;
        }
    }
}
pub(crate) fn lookahead_page(
    pages: &[u64],
    pos: u64,
    generation: u64,
) -> Option<hdlab_sys::PageRefC> {
    const { assert!(CHAIN_ROWS as u64 <= PAGE_TOKENS) };
    Some(hdlab_sys::PageRefC {
        id: *pages.get(pos.div_ceil(PAGE_TOKENS) as usize)?,
        generation,
        ..Default::default()
    })
}

fn pages_added(pos: u64, advance: u32) -> u32 {
    ((pos + u64::from(advance)).div_ceil(PAGE_TOKENS) - pos.div_ceil(PAGE_TOKENS)) as u32
}

/// Supply the batch's row offset in slot.row_start. Each short chain row uses
/// one word, so its absolute word index equals its row index. A rejected first
/// candidate returns None for ordinary decode.
pub fn build_verify_chain(
    slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    min_confidence: Option<f32>,
) -> Result<Option<VerifyChainPlan>> {
    ensure!(
        candidates.len() <= DSPARK_MAX_K as usize,
        "invalid draft length"
    );
    build_block_chain(
        slot,
        slot_index,
        root,
        candidates,
        min_confidence.unwrap_or_default(),
        0.0,
    )
}

pub(crate) fn accept_confidence(
    confidence: f32,
    min_confidence: f32,
    min_cumulative_confidence: f32,
    cum: &mut f32,
) -> bool {
    if min_confidence > 0.0 && confidence < min_confidence {
        return false;
    }
    *cum *= confidence;
    min_cumulative_confidence == 0.0 || *cum >= min_cumulative_confidence
}

pub(crate) fn build_block_chain(
    slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    min_confidence: f32,
    min_cumulative_confidence: f32,
) -> Result<Option<VerifyChainPlan>> {
    build_block_tree_chain(
        slot,
        slot_index,
        root,
        candidates,
        None,
        min_confidence,
        min_cumulative_confidence,
    )
}

pub(crate) fn build_block_tree_chain(
    slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    parents: Option<&[u32]>,
    min_confidence: f32,
    min_cumulative_confidence: f32,
) -> Result<Option<VerifyChainPlan>> {
    ensure!(!candidates.is_empty(), "invalid draft length");
    build_chain(
        slot,
        slot_index,
        root,
        candidates,
        parents,
        min_confidence,
        min_cumulative_confidence,
        false,
    )
}

#[cfg(test)]
pub(crate) fn build_block_chain_with_anchor(
    slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    min_confidence: f32,
    min_cumulative_confidence: f32,
) -> Result<VerifyChainPlan> {
    build_block_tree_chain_with_anchor(
        slot,
        slot_index,
        root,
        candidates,
        None,
        min_confidence,
        min_cumulative_confidence,
    )
}

pub(crate) fn build_block_tree_chain_with_anchor(
    slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    parents: Option<&[u32]>,
    min_confidence: f32,
    min_cumulative_confidence: f32,
) -> Result<VerifyChainPlan> {
    build_chain(
        slot,
        slot_index,
        root,
        candidates,
        parents,
        min_confidence,
        min_cumulative_confidence,
        true,
    )?
    .context("missing verification anchor")
}

fn build_chain(
    mut slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    parents: Option<&[u32]>,
    min_confidence: f32,
    min_cumulative_confidence: f32,
    keep_anchor: bool,
) -> Result<Option<VerifyChainPlan>> {
    // @card model_deepseek_v41_flash
    ensure!(
        candidates.len() <= DFLASH2_MAX_K as usize
            || (slot.verify_kind == 0
                && parents.is_none()
                && slot.draft_k <= DEEPSEEK_MAX_K
                && candidates.len() <= slot.draft_k as usize),
        "invalid draft length"
    );
    // @end ensure!(candidates.len() <= DFLASH2_MAX_K as usize, "invalid draft length");
    ensure!(
        (0.0..=1.0).contains(&min_confidence) && (0.0..=1.0).contains(&min_cumulative_confidence),
        "invalid confidence threshold"
    );
    let roots = slot.verify_kind;
    let mut ids = ChainRows::default();
    ids.push(i32::try_from(root)?);
    let mut kept_parents = [HDLAB_NONE; CHAIN_ROWS as usize];
    let mut kept_depths = [0u32; CHAIN_ROWS as usize];
    let mut kept_words = [0u32; CHAIN_ROWS as usize];
    kept_words[0] = 1;

    let use_tree = if roots == 0 && parents.is_none() {
        let mut cum = 1.0;
        for &(token, confidence) in candidates {
            ensure!(
                (0.0..=1.0).contains(&confidence),
                "invalid draft confidence"
            );
            if !accept_confidence(
                confidence,
                min_confidence,
                min_cumulative_confidence,
                &mut cum,
            ) {
                break;
            }
            let j = ids.len();
            kept_parents[j] = j as u32 - 1;
            kept_depths[j] = j as u32;
            kept_words[j] = u32::MAX >> 31usize.saturating_sub(j);
            ids.push(i32::try_from(token)?);
        }
        false
    } else if roots == DDTREE_VERIFY_KIND || parents.is_some() {
        let parents = match parents {
            Some(p) => {
                ensure!(p.len() == candidates.len(), "mismatched ddtree parent count");
                p
            }
            None => {
                ensure!(candidates.is_empty(), "missing ddtree parent links");
                &[]
            }
        };
        let mut remap = [u32::MAX; CHAIN_ROWS as usize];
        let mut cum_conf = [1.0_f32; CHAIN_ROWS as usize];
        remap[0] = 0;
        for (i, (&(token, confidence), &orig_parent)) in
            candidates.iter().zip(parents.iter()).enumerate()
        {
            ensure!(orig_parent <= i as u32, "invalid ddtree parent index");
            let mapped_parent = remap[orig_parent as usize];
            if mapped_parent == u32::MAX || token == u32::MAX {
                continue;
            }
            // Deduplicate identical sibling tokens under the same parent.
            if (1..ids.len()).any(|j| kept_parents[j] == mapped_parent && ids[j] as u32 == token) {
                continue;
            }
            ensure!(
                (0.0..=1.0).contains(&confidence),
                "invalid draft confidence"
            );
            let mut cum = cum_conf[mapped_parent as usize];
            if !accept_confidence(
                confidence,
                min_confidence,
                min_cumulative_confidence,
                &mut cum,
            ) {
                continue;
            }
            let new_local = ids.len() as u32;
            remap[i + 1] = new_local;
            cum_conf[new_local as usize] = cum;
            kept_parents[new_local as usize] = mapped_parent;
            kept_depths[new_local as usize] = kept_depths[mapped_parent as usize] + 1;
            kept_words[new_local as usize] = kept_words[mapped_parent as usize] | (1u32 << new_local);
            ids.push(i32::try_from(token)?);
        }
        (1..ids.len()).any(|j| kept_parents[j] != (j - 1) as u32)
    } else {
        let mut cum = 1.0_f32;
        let mut starts = 0u32;
        let mut skip = false;
        for (i, &(token, confidence)) in candidates.iter().enumerate() {
            let start = i == 0 || roots & (1 << i) != 0;
            if start {
                cum = 1.0;
                skip = (1..ids.len()).any(|j| starts & (1 << j) != 0 && ids[j] as u32 == token);
            }
            if skip || (roots != 0 && token == u32::MAX) {
                skip = true;
                continue;
            }
            ensure!(
                (0.0..=1.0).contains(&confidence),
                "invalid draft confidence"
            );
            if !accept_confidence(
                confidence,
                min_confidence,
                min_cumulative_confidence,
                &mut cum,
            ) {
                skip = true;
                continue;
            }
            if start {
                starts |= 1 << ids.len();
            }
            ids.push(i32::try_from(token)?);
        }
        for j in 1..ids.len() as u32 {
            let first = 31 - (starts & ((1 << (j + 1)) - 1)).leading_zeros();
            let depth = j - first + 1;
            let parent = if depth == 1 { 0 } else { j - 1 };
            kept_parents[j as usize] = parent;
            kept_depths[j as usize] = depth;
            kept_words[j as usize] = 1 | (((1u32 << depth) - 1) << first);
        }
        starts.count_ones() > 1
    };

    if !keep_anchor && ids.len() == 1 {
        return Ok(None);
    }
    let n = ids.len() as u32;
    ensure!(
        slot.row_start.checked_add(n).is_some(),
        "row range overflow"
    );
    ensure!(
        slot.committed_pos <= CONTEXT - u64::from(n),
        "chain exceeds context"
    );
    slot.verify_kind = if use_tree { 2 } else { 1 };
    slot.draft_k = n - 1;
    slot.row_count = n;
    slot.token_offset = slot.row_start;
    slot.token_count = n;
    slot.page_count = pages_added(slot.committed_pos, n);
    slot.valid_tail_tokens = slot
        .committed_pos
        .checked_sub(1)
        .map_or(0, |last| (last % PAGE_TOKENS + 1) as u32);

    let mut rows = ChainRows::default();
    let mut verify_words = ChainRows::default();
    // Cohort packing rebases the word offsets for variable-width masks.
    let words_per_row = n.div_ceil(u32::BITS);
    for j in 0..n {
        let index = slot.row_start + j;
        let (pos_off, parent, word) = if j == 0 {
            (0, HDLAB_NONE, 1)
        } else {
            (
                u64::from(kept_depths[j as usize]),
                slot.row_start + kept_parents[j as usize],
                kept_words[j as usize],
            )
        };
        rows.push(RowC {
            slot_index,
            token_index: index,
            position: slot.committed_pos + pos_off,
            slot_generation: slot.slot_generation,
            cache_salt: slot.cache_salt,
            write_mask: 1,
            sample: 1,
            grammar_index: HDLAB_NONE,
            parent_row: parent,
            verify_word_start: index * words_per_row,
            verify_word_count: words_per_row,
            ..Default::default()
        });
        verify_words.push(word);
        if words_per_row == 2 {
            verify_words.push(if j < 32 { 0 } else { u32::MAX >> (63 - j) });
        }
    }
    Ok(Some(VerifyChainPlan {
        slot,
        ids,
        rows,
        verify_words,
    }))
}

pub(crate) struct ChainOutcome<'a> {
    pub advance: u32,
    pub committed_pos: u64,
    pub page_delta: u32,
    pub tail: Tail,
    pub draws: &'a [Draw],
    pub next_rng_offset: u64,
}

/// For a nonterminal step, the last draw is the pending correction or bonus.
/// Only the anchor and matched inputs enter KV and the PLE tail. Any target
/// draws beyond the first mismatch are discarded, including their RNG costs.
pub(crate) fn apply_chain_outcome<'a>(
    plan: &VerifyChainPlan,
    tail: &Tail,
    accepted_count: u32,
    target: &'a [Draw],
) -> Result<ChainOutcome<'a>> {
    ensure!(
        accepted_count <= plan.slot.draft_k,
        "invalid accepted count"
    );
    let advance = accepted_count + 1;
    let draws = target
        .get(..advance as usize)
        .context("missing target draw")?;
    let sampler = &plan.slot.sampler;
    let mut offset = sampler.rng_offset;
    let mut tail = tail.clone();
    let mut cur = 0;
    let mut accepted_ids = ChainRows::<i32>::default();
    accepted_ids.push(plan.ids[0]);
    for (i, draw) in draws.iter().enumerate() {
        let token = i32::try_from(draw.token)?;
        let next = if plan.slot.verify_kind == 2 {
            let parent = plan.slot.row_start + cur as u32;
            (cur + 1..plan.rows.len())
                .find(|&j| plan.rows[j].parent_row == parent && plan.ids[j] == token)
        } else {
            (plan.ids.get(i + 1) == Some(&token)).then_some(i + 1)
        };
        if i < accepted_count as usize {
            cur = next.context("inconsistent accepted prefix")?;
            accepted_ids.push(token);
        } else if next.is_some() {
            // A native relaxed correction can equal the next proposal without
            // being committed. Only allow it on an explicitly eligible row.
            ensure!(
                plan.slot.verify_kind == 1
                    && sampler.lang_guard_state >> 63 != 0
                    && sampler.lang_guard_state & (1 << i) != 0,
                "inconsistent accepted prefix"
            );
        }
        if sampler.temperature > 0.0 {
            offset = offset.checked_add(1).context("RNG offset overflow")?;
        }
        ensure!(draw.next_offset == offset, "inconsistent target RNG offset");
    }
    tail.extend(&accepted_ids);
    let pos = plan.slot.committed_pos;
    Ok(ChainOutcome {
        advance,
        committed_pos: pos + u64::from(advance),
        page_delta: pages_added(pos, advance),
        tail,
        draws,
        next_rng_offset: offset,
    })
}

/// DeepSeek linear proposals longer than a DFlash tree need a larger
/// candidate buffer and variable-width verification masks. Keep these
/// plans single-slot so row and word offsets both start at zero.
pub(crate) fn run_long_chain(
    input: &crate::Input,
    vocab: u32,
    pages: &[u64],
    cached_mask: &[u32],
    history: &mut Tail,
    proposed: &mut u32,
    mut run: impl FnMut(hdlab_sys::Step<'_>, hdlab_sys::Output<'_>) -> Result<(usize, usize, usize)>,
) -> Result<Option<(crate::wire::ChainReply, SlotStepDescC, usize)>> {
    use hdlab_sys::{LogprobC, Output, SlotResultC, Step, TokenResultC};
    // @card model_deepseek_v41_flash
    ensure!(input.tree_roots == 0 && (DFLASH2_MAX_K + 1..=DEEPSEEK_MAX_K).contains(&input.depth));
    // @end ensure!(input.tree_roots == 0 && input.depth < CHAIN_ROWS);
    let mut d = SlotStepDescC {
        row_start: 0,
        row_count: 1,
        token_offset: 0,
        token_count: 1,
        page_start: 0,
        page_count: 0,
        ple_tail_start: 0,
        valid_tail_tokens: input
            .desc
            .committed_pos
            .checked_sub(1)
            .map_or(0, |n| (n % 64 + 1) as u32),
        draft_k: input.depth,
        verify_kind: 0,
        ..input.desc
    };
    if !input.eos.contains(&history.eos()) {
        d.sampler.stop_flags = 0;
    }
    let root = input.ids[0];
    let tail = history.apply(&mut d);
    let row = RowC {
        position: d.committed_pos,
        slot_generation: d.slot_generation,
        cache_salt: d.cache_salt,
        write_mask: 1,
        grammar_index: HDLAB_NONE,
        parent_row: HDLAB_NONE,
        ..Default::default()
    };
    let mut proposal = d;
    let filter = input.min_confidence > 0.0 || input.min_cumulative_confidence > 0.0;
    proposal.sampler.logprobs_requested = u32::from(filter);
    proposal.sampler.logprobs_k = 0;
    let mut stops = Vec::new();
    if input.probabilistic {
        stops = input
            .eos
            .iter()
            .copied()
            .map(i32::try_from)
            .collect::<Result<_, _>>()?;
        proposal.sampler.stop_start = 0;
        proposal.sampler.stop_count = stops.len().try_into()?;
    }
    let mut results = [SlotResultC::default()];
    let mut tokens = [TokenResultC::default(); CHAIN_ROWS as usize];
    let (width, n, k) = run(
        Step {
            kind: 3,
            draft_strategy: 8,
            bucket_rows: 1,
            slots: &[proposal],
            stops: &stops,
            ids: &[root.try_into()?],
            tail,
            rows: &[row],
            ..Default::default()
        },
        Output {
            slots: &mut results,
            tokens: &mut tokens,
            scores: &mut [],
        },
    )?;
    let r = results[0];
    ensure!(
        width == 1
            && k == 0
            && n <= input.depth as usize
            && r.slot_error == 0
            && r.token_count as usize == n
            && r.new_committed_pos == d.committed_pos
            && r.next_rng_offset == d.sampler.rng_offset
    );
    *proposed = n as u32;
    let mut previous = 1.0;
    let mut candidates = Vec::with_capacity(n);
    for t in &tokens[..n] {
        let token = t.token_id as u32;
        ensure!(t.flags == 4 && t.source_row == 0 && token < vocab);
        if input.eos.contains(&token) {
            break;
        }
        let current = if filter { t.logprob.exp() } else { 1.0 };
        // A random draw cannot determine its own eligibility.
        let confidence = if input.probabilistic {
            std::mem::replace(&mut previous, current)
        } else {
            current
        };
        candidates.push((token, confidence));
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    let Some(mut plan) = build_block_chain(
        d,
        0,
        root,
        &candidates,
        input.min_confidence,
        input.min_cumulative_confidence,
    )?
    else {
        return Ok(None);
    };
    let mask = if input.use_cached_mask {
        ensure!(!cached_mask.is_empty());
        cached_mask
    } else {
        &input.mask
    };
    let masks = [mask];
    if !mask.is_empty() {
        for row in plan.rows.iter_mut() {
            row.grammar_index = 0;
        }
    }
    let page = if plan.slot.page_count > 0 {
        Some(
            lookahead_page(pages, d.committed_pos, d.slot_generation)
                .context("unreserved verification page")?,
        )
    } else {
        None
    };
    let mut scores = [LogprobC::default(); CHAIN_ROWS as usize * 20];
    let (width, n, k) = run(
        Step {
            kind: 4,
            draft_strategy: 8,
            bucket_rows: plan.slot.row_count,
            slots: &[plan.slot],
            ids: &plan.ids,
            rows: &plan.rows,
            tail,
            masks: &masks[..usize::from(!mask.is_empty())],
            verify_words: &plan.verify_words,
            pages: page.as_slice(),
            ..Default::default()
        },
        Output {
            slots: &mut results,
            tokens: &mut tokens,
            scores: &mut scores,
        },
    )?;
    let r = results[0];
    ensure!(
        width == 1
            && r.slot_error == 0
            && n <= plan.ids.len()
            && k <= scores.len()
            && n == r.token_count as usize
            && n == r.accepted_count as usize + 1
            && r.pending_index as usize == n - 1
            && r.finish_reason <= 3
    );
    let mut reply = crate::wire::ChainReply::new();
    reply.proposed(*proposed);
    let mut draws = Vec::with_capacity(n);
    let mut used = 0;
    for (i, t) in tokens[..n].iter().enumerate() {
        let end = used + t.topk_count as usize;
        ensure!(
            t.source_row as usize == i
                && valid_verify_flags(t.flags, i + 1 == n)
                && t.topk_offset as usize == used
                && t.topk_count <= 20
                && end <= k
                && (t.token_id as u32) < vocab
                && scores[used..end]
                    .iter()
                    .all(|s| (s.token_id as u32) < vocab)
        );
        let draw = Draw {
            token: t.token_id as u32,
            logprob: t.logprob.into(),
            next_offset: t.rng_offset,
            top: Vec::new(),
        };
        reply.push(
            &draw,
            scores[used..end]
                .iter()
                .map(|s| (s.token_id as u32, s.logprob)),
        )?;
        draws.push(draw);
        used = end;
    }
    let outcome = apply_chain_outcome(&plan, history, r.accepted_count, &draws)?;
    ensure!(
        used == k
            && outcome.next_rng_offset == r.next_rng_offset
            && outcome.committed_pos == r.new_committed_pos
            && r.rollback_token_cursor == r.new_committed_pos
            && r.state_restore_cursor == r.new_committed_pos
    );
    *history = outcome.tail;
    let mut next = input.desc;
    next.committed_pos = r.new_committed_pos;
    next.rollback_token_cursor = r.rollback_token_cursor;
    next.state_restore_cursor = r.state_restore_cursor;
    next.sampler.rng_offset = r.next_rng_offset;
    Ok(Some((reply, next, plan.ids.len())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdlab_sys::SamplerC;

    const CANDIDATES: [(u32, f32); 6] = [
        (10, 0.9),
        (11, 0.8),
        (12, 0.7),
        (13, 0.6),
        (14, 0.5),
        (15, 1.0),
    ];

    fn slot(pos: u64) -> SlotStepDescC {
        SlotStepDescC {
            committed_pos: pos,
            row_start: 37,
            slot_generation: 42,
            cache_salt: 13,
            sampler: SamplerC {
                rng_offset: 100,
                temperature: 0.7,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn draw(token: u32, next_offset: u64) -> Draw {
        Draw {
            token,
            next_offset,
            logprob: -0.5,
            top: vec![(token, -0.5)],
        }
    }

    #[test]
    fn tree_settings_and_pruned_paths() -> Result<()> {
        for value in ["0", "", "16", "2,,1", "10,6", "1,0", "1,1,1,1,1", "-3"] {
            assert_eq!(tree_layout(value, 15), None);
        }
        for (value, split) in [("1", 12), ("9", 9), ("11", 11)] {
            assert_eq!(tree_layout(value, 15), Some((15, 1 | (1 << split))));
        }
        assert_eq!(tree_layout("4", 15), Some((4, 0)));
        assert_eq!(tree_layout("10,3,1,1", 12), Some((12, 1025)));
        let mut d = slot(63);
        d.verify_kind = tree_layout("3,2,1,1", 15).unwrap().1;
        let ids = [10, u32::MAX, 90, 11, 12, 11, 13].map(|x| (x, 1.0));
        let p = build_block_chain(d, 0, 9, &ids, 0.0, 0.0)?.unwrap();
        assert_eq!(p.ids, [9, 10, 11, 12, 13]);
        assert_eq!(p.verify_words, [1, 3, 5, 13, 17]);
        Ok(())
    }

    #[test]
    fn every_tree_path_and_bonus() -> Result<()> {
        for n in 2..=15 {
            for roots in (3u32..1 << n).step_by(2).filter(|r| r.count_ones() <= 4) {
                let ids: Vec<_> = (10..10 + n).map(|id| (id, 1.0)).collect();
                for temp in [0.0, 0.7] {
                    let mut d = slot(63);
                    d.verify_kind = roots;
                    d.sampler.temperature = temp;
                    let p = build_block_chain(d, 0, 9, &ids, 0.0, 0.0)?.unwrap();
                    assert_eq!(p.slot.verify_kind, 2);
                    let mut path = Vec::new();
                    let mut mask = 1;
                    let mut tail = Tail::default();
                    tail.extend(&[8; 63]);
                    let offset = |depth: usize| 100 + if temp > 0.0 { depth as u64 } else { 0 };
                    let miss = [draw(99, offset(1))];
                    assert_eq!(apply_chain_outcome(&p, &tail, 0, &miss)?.committed_pos, 64);
                    for j in 1..=n {
                        if roots & (1 << (j - 1)) != 0 {
                            path.clear();
                            mask = 1;
                        }
                        mask |= 1 << j;
                        let row = &p.rows[j as usize];
                        let parent = if path.is_empty() { 0 } else { j - 1 };
                        assert_eq!(row.parent_row, d.row_start + parent);
                        assert_eq!(row.position, 64 + path.len() as u64);
                        assert_eq!(p.verify_words[j as usize], mask);
                        path.push(draw(9 + j, offset(path.len() + 1)));
                        let accepted = path.len() as u32;
                        path.push(draw(99, offset(path.len() + 1)));
                        let out = apply_chain_outcome(&p, &tail, accepted, &path)?;
                        assert_eq!(out.committed_pos, 64 + u64::from(accepted));
                        assert_eq!(out.page_delta, 1);
                        assert_eq!(out.next_rng_offset, offset(path.len()));
                        assert_eq!(out.draws.last().unwrap().token, 99);
                        path.pop();
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn modes_match_native_configuration() -> Result<()> {
        for (name, native, mask, k, rows) in [
            ("off", "off", 0, 0, 0),
            ("external-mtp", "external-mtp", 4, 7, 0),
            ("block-tap", "block-tap", 8, 6, 7),
            ("dspark", "block-tap", 8, 6, 7),
            ("dflash2", "block-tap", 8, 15, 16),
        ] {
            let mode = draft_mode_code(name)?;
            assert_eq!(
                (
                    mode.native_mode,
                    mode.draft_mask,
                    mode.max_k,
                    mode.block_rows
                ),
                (native, mask, k, rows)
            );
        }
        assert!(draft_mode_code("unknown").is_err());
        Ok(())
    }

    #[test]
    fn separate_ring_preserves_stride_and_checks_products() -> Result<()> {
        let kv = dspark_kv(2048, 3, 4096)?;
        assert_eq!(kv.kv_tok()?, 2048);
        assert_eq!(kv.draft, 0);
        assert_eq!(kv.separate_draft, 3 * 4112 * 5 * 8 * 2 * 132);
        assert_eq!(dspark_ring_bytes(0, 0)?, 0);
        assert_eq!(dspark_ring_bytes(1, 0)?, 16 * 10560);
        assert_eq!(
            dspark_ring_bytes(1, u32::MAX)?,
            (u64::from(u32::MAX) + 16) * 10560
        );
        assert!(dspark_ring_bytes(u32::MAX, u32::MAX).is_err());
        assert!(dspark_ring_bytes(u32::MAX, 1_000_000).is_err());
        Ok(())
    }

    #[test]
    fn absolute_parents_and_local_ancestor_bits() -> Result<()> {
        let p = build_verify_chain(slot(64), 3, 9, &CANDIDATES, None)?.unwrap();
        assert_eq!(p.ids, [9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(p.verify_words, [1, 3, 7, 15, 31, 63, 127]);
        assert_eq!(
            (p.slot.verify_kind, p.slot.draft_k, p.slot.row_count),
            (1, 6, 7)
        );
        assert_eq!((p.slot.token_offset, p.slot.token_count), (37, 7));
        assert_eq!((p.slot.valid_tail_tokens, p.slot.page_count), (64, 1));
        assert_eq!(p.rows.len(), 7);
        for (j, row) in p.rows.iter().enumerate() {
            let j = j as u32;
            assert_eq!(row.parent_row, if j == 0 { HDLAB_NONE } else { 36 + j });
            assert_eq!(row.position, 64 + u64::from(j));
            assert_eq!((row.slot_index, row.token_index), (3, 37 + j));
            assert_eq!((row.verify_word_start, row.verify_word_count), (37 + j, 1));
            assert_eq!((row.slot_generation, row.cache_salt), (42, 13));
            assert_eq!(
                (row.sample, row.write_mask, row.grammar_index),
                (1, 1, HDLAB_NONE)
            );
        }
        Ok(())
    }

    #[test]
    fn confidence_keeps_only_contiguous_prefix_including_ties() -> Result<()> {
        let p = build_verify_chain(slot(61), 0, 9, &CANDIDATES, Some(0.8))?.unwrap();
        assert_eq!(p.ids, [9, 10, 11]);
        assert_eq!(p.verify_words, [1, 3, 7]);
        assert_eq!((p.slot.draft_k, p.slot.page_count), (2, 0));
        assert!(build_verify_chain(slot(0), 0, 9, &CANDIDATES, Some(0.91))?.is_none());
        Ok(())
    }

    #[test]
    fn cumulative_confidence_limits_prefix() -> Result<()> {
        let candidates = [(10, 0.55), (11, 0.50), (12, 0.45), (13, 0.40)];
        let chain = |threshold| build_block_chain(slot(0), 0, 9, &candidates, 0.30, threshold);
        assert_eq!(chain(0.0)?.unwrap().slot.draft_k, 4);
        assert_eq!(chain(0.20)?.unwrap().ids, [9, 10, 11]);
        assert_eq!(chain(0.275)?.unwrap().slot.draft_k, 2);
        assert!(chain(0.60)?.is_none());
        let anchor = build_block_chain_with_anchor(slot(0), 0, 9, &candidates, 0.30, 0.60)?;
        assert_eq!((anchor.slot.draft_k, anchor.slot.row_count), (0, 1));
        Ok(())
    }

    #[test]
    fn full_dflash2_chain_crosses_one_page() -> Result<()> {
        let p = build_block_chain(slot(63), 0, 9, &[(10, 1.0); 15], 0.0, 0.0)?.unwrap();
        assert_eq!((p.slot.page_count, p.slot.row_count), (1, 16));
        assert_eq!(p.verify_words[15], 0xffff);
        Ok(())
    }

    #[test]
    fn invalid_chains_fail_before_packing() {
        let build = |s, c: &[(u32, f32)], min| build_verify_chain(s, 0, 9, c, min);
        assert!(build(slot(0), &[], None).is_err());
        assert!(build(slot(0), &[(1, 0.5); 7], None).is_err());
        assert!(build_block_chain(slot(0), 0, 9, &[(1, 0.5); 16], 0.0, 0.0).is_err());
        assert!(build(slot(0), &[(u32::MAX, 0.5)], None).is_err());
        for bad in [f32::NAN, -0.1, 1.1] {
            assert!(build(slot(0), &[(1, bad)], None).is_err());
            assert!(build(slot(0), &CANDIDATES, Some(bad)).is_err());
        }
        assert!(build(slot(CONTEXT - 6), &CANDIDATES, None).is_err());
        assert!(build(slot(u64::MAX), &CANDIDATES, None).is_err());
        let mut s = slot(0);
        s.row_start = u32::MAX - 6;
        assert!(build(s, &CANDIDATES, None).is_err());
    }

    #[test]
    fn anchor_only_advances_one_row_and_one_draw() -> Result<()> {
        for pos in [63, 64] {
            let p = build_block_chain_with_anchor(slot(pos), 2, 9, &[], 0.3, 0.0)?;
            assert_eq!((p.slot.draft_k, p.slot.verify_kind), (0, 1));
            assert_eq!((p.slot.row_count, p.slot.token_count), (1, 1));
            assert_eq!(&p.ids[..], &[9]);
            assert_eq!(&p.verify_words[..], &[1]);
            assert_eq!(p.rows[0].parent_row, HDLAB_NONE);
            let draws = [draw(10, 101)];
            let out = apply_chain_outcome(&p, &Tail::default(), 0, &draws)?;
            assert_eq!(
                (out.advance, out.committed_pos, out.next_rng_offset),
                (1, pos + 1, 101)
            );
            assert_eq!(p.slot.page_count, u32::from(pos == 64));
            assert_eq!(out.page_delta, p.slot.page_count);
        }
        Ok(())
    }

    #[test]
    fn every_cut_commits_only_the_anchor_and_matches() -> Result<()> {
        for pos in 0..=65 {
            let mut tail = Tail::default();
            tail.extend(&vec![8; pos as usize]);
            for k in 1..=6 {
                let p = build_verify_chain(slot(pos), 0, 9, &CANDIDATES[..k], None)?.unwrap();
                for accepted in 0..=k {
                    let mut target: Vec<_> = (0..=k)
                        .map(|j| draw(10 + j as u32, 101 + j as u64))
                        .collect();
                    target[accepted].token = 99;
                    let out = apply_chain_outcome(&p, &tail, accepted as u32, &target)?;
                    assert_eq!(out.advance, 1 + accepted as u32);
                    assert_eq!(out.committed_pos, pos + 1 + accepted as u64);
                    assert_eq!(
                        out.page_delta,
                        u32::from(pos % 64 == 0 || pos % 64 + accepted as u64 >= 64)
                    );
                    assert_eq!(out.draws, &target[..=accepted]);
                    assert_eq!(out.next_rng_offset, 101 + accepted as u64);
                    let mut d = SlotStepDescC::default();
                    let mut history = vec![8; pos as usize];
                    history.extend_from_slice(&p.ids[..=accepted]);
                    assert_eq!(
                        out.tail.apply(&mut d),
                        &history[history.len().saturating_sub(2)..]
                    );
                    assert_eq!(u64::from(d.ple_ring_pos), out.committed_pos % 9);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn greedy_bonus_does_not_change_rng_or_enter_eos_tail() -> Result<()> {
        let mut s = slot(0);
        s.sampler.temperature = 0.0;
        s.sampler.rng_offset = u64::MAX;
        let p = build_verify_chain(s, 0, 9, &[(248044, 1.0)], None)?.unwrap();
        let draws = [draw(248044, u64::MAX), draw(99, u64::MAX)];
        let out = apply_chain_outcome(&p, &Tail::default(), 1, &draws)?;
        assert_eq!(out.next_rng_offset, u64::MAX);
        let mut d = SlotStepDescC::default();
        assert!(out.tail.apply(&mut d).is_empty());
        assert_eq!(d.last_eos, 1);
        Ok(())
    }

    #[test]
    fn relaxed_pending_match_is_not_committed_twice() -> Result<()> {
        let mut p = build_verify_chain(slot(63), 0, 9, &CANDIDATES[..3], None)?.unwrap();
        let draws = [draw(10, 101), draw(11, 102), draw(12, 103)];
        let tail = Tail::default();
        p.slot.sampler.lang_guard_state = (1 << 63) | 3;
        assert!(apply_chain_outcome(&p, &tail, 2, &draws).is_err());
        p.slot.sampler.lang_guard_state |= 4;
        let out = apply_chain_outcome(&p, &tail, 2, &draws)?;
        assert_eq!(out.committed_pos, 66);
        assert_eq!(out.next_rng_offset, 103);
        assert_eq!(out.tail.apply(&mut SlotStepDescC::default()), &[10, 11]);
        Ok(())
    }

    #[test]
    fn rejects_inconsistent_target_results_and_rng_overflow() -> Result<()> {
        let mut p = build_verify_chain(slot(63), 0, 9, &CANDIDATES[..1], None)?.unwrap();
        let tail = Tail::default();
        assert!(apply_chain_outcome(&p, &tail, 2, &[]).is_err());
        assert!(apply_chain_outcome(&p, &tail, 1, &[draw(10, 101)]).is_err());
        assert!(apply_chain_outcome(&p, &tail, 1, &[draw(11, 101), draw(12, 102)]).is_err());
        assert!(apply_chain_outcome(&p, &tail, 0, &[draw(10, 101)]).is_err());
        assert!(apply_chain_outcome(&p, &tail, 0, &[draw(11, 102)]).is_err());
        p.slot.sampler.rng_offset = u64::MAX;
        assert!(apply_chain_outcome(&p, &tail, 0, &[draw(11, 0)]).is_err());
        Ok(())
    }

    #[test]
    fn draft_layout_defaults_and_linear_opt_out() {
        // Default DFlash-2 auto-enables GPU-native DDTree across all caps 2..=15 when unset or "auto".
        for cap in 0u32..=15 {
            let expected = if cap >= 2 { (cap, DDTREE_VERIFY_KIND) } else { (cap, 0) };
            assert_eq!(resolve_draft_layout(cap, None, None, true), expected, "unset cap={cap}");
            assert_eq!(resolve_draft_layout(cap, None, Some(" auto "), true), expected, "toml auto cap={cap}");
            assert_eq!(resolve_draft_layout(cap, Some("AUTO"), Some("linear"), true), expected, "env AUTO cap={cap}");
            assert_eq!(resolve_draft_layout(cap, None, None, false), (cap, 0), "non-dflash2 cap={cap}");
            assert_eq!(resolve_draft_layout(cap, None, Some("auto"), false), (cap, 0), "non-dflash2 auto cap={cap}");
        }
        // Explicit legacy static aliases ("1", "9", "11") collapse to linear at cap < 4
        // rather than silently switching to DDTree.
        for alias in ["1", "9", "11"] {
            for cap in 0u32..=3 {
                assert_eq!(resolve_draft_layout(cap, None, Some(alias), true), (cap, 0), "alias={alias} cap={cap}");
                assert_eq!(resolve_draft_layout(cap, Some(alias), None, true), (cap, 0), "env alias={alias} cap={cap}");
            }
            assert_ne!(resolve_draft_layout(15, None, Some(alias), true).1, DDTREE_VERIFY_KIND);
        }
        // Explicit static comma specs honor truncation at smaller caps.
        assert_eq!(resolve_draft_layout(4, None, Some("4,2,1"), true), (4, 0));
        assert_eq!(resolve_draft_layout(7, None, Some("4,2,1"), true), tree_layout("4,2,1", 7).unwrap());
        // Explicit TOML draft_tree overrides default, and "linear"/"0" opts out.
        assert_eq!(resolve_draft_layout(15, None, Some("9,3,2,1"), true), tree_layout("9,3,2,1", 15).unwrap());
        assert_eq!(resolve_draft_layout(15, None, Some("linear"), true), (15, 0));
        assert_eq!(resolve_draft_layout(15, None, Some("0"), true), (15, 0));
        assert_eq!(resolve_draft_layout(15, None, Some("Linear"), true), (15, 0));
        assert_eq!(resolve_draft_layout(15, None, Some("Off"), true), (15, 0));
        // Invalid env override falls back to valid TOML instead of clobbering it.
        assert_eq!(
            resolve_draft_layout(15, Some("bad-tree"), Some("7,2,1,1"), true),
            tree_layout("7,2,1,1", 15).unwrap()
        );

        // P0-1 regression test: mixed-depth batch (e.g. k=15 alongside k=5 or k=12)
        // must trim per-slot static roots so driver rule (roots >> k == 0) always holds.
        let (d, roots) = resolve_draft_layout(15, None, Some("11,2,1,1"), true);
        assert_eq!(d, 15);
        for k in 0u32..=15 {
            let trimmed = trim_tree_roots(roots, k);
            assert_eq!(trimmed.checked_shr(k).unwrap_or(0), 0, "k={k} roots={trimmed:#x}");
            assert!(trimmed == 0 || trimmed & 1 != 0);
        }
        assert_eq!(trim_tree_roots(roots, 5), 0);
        assert_eq!(trim_tree_roots(roots, 12), 1 | (1 << 11));
        assert_eq!(trim_tree_roots(roots, 15), roots);
    }

    #[test]
    fn ddtree_spec_parsing_and_mixed_depth_trimming() {
        assert_eq!(resolve_draft_layout(15, None, Some("ddtree"), true), (15, DDTREE_VERIFY_KIND));
        assert_eq!(resolve_draft_layout(15, None, Some("DDTree"), false), (15, DDTREE_VERIFY_KIND));
        assert_eq!(resolve_draft_layout(11, None, Some(" ddtree "), true), (11, DDTREE_VERIFY_KIND));
        assert_eq!(resolve_draft_layout(5, None, Some("ddtree"), true), (5, DDTREE_VERIFY_KIND));
        assert_eq!(resolve_draft_layout(2, None, Some("ddtree"), true), (2, DDTREE_VERIFY_KIND));
        assert_eq!(resolve_draft_layout(1, None, Some("ddtree"), true), (1, 0));
        assert_eq!(resolve_draft_layout(0, None, Some("ddtree"), true), (0, 0));
        // Env override takes precedence over TOML.
        assert_eq!(
            resolve_draft_layout(15, Some("ddtree"), Some("11,2,1,1"), true),
            (15, DDTREE_VERIFY_KIND)
        );
        assert_eq!(
            resolve_draft_layout(15, Some("linear"), Some("ddtree"), true),
            (15, 0)
        );
        // Mixed-depth C>1 trimming: k>=2 keeps DDTREE_VERIFY_KIND, k<=1 falls back to linear.
        for k in 0u32..=15 {
            let trimmed = trim_tree_roots(DDTREE_VERIFY_KIND, k);
            assert_eq!(trimmed, if k >= 2 { DDTREE_VERIFY_KIND } else { 0 });
        }
    }

    #[test]
    fn ddtree_arbitrary_non_contiguous_parents_and_bitmasks() -> Result<()> {
        // 16-node tree (local 0 = anchor root, local 1..=15 = candidates) with mid-chain branches:
        //   0->1->2->3->5->8->12
        //   0->1->4->9->13->15     (includes non-contiguous path [0, 1, 4, 9, 13])
        //   0->1->2->3->7->11->14  (node 7 -> parent 3, node 8 -> parent 5)
        //   0->6->10
        let parents: [u32; 15] = [0, 1, 2, 1, 3, 0, 3, 5, 4, 6, 7, 8, 9, 11, 13];
        let cands: Vec<(u32, f32)> = (1..=15).map(|j| (100 + j, 0.9)).collect();

        for temp in [0.0_f32, 0.7] {
            let mut d = slot(62);
            d.verify_kind = DDTREE_VERIFY_KIND;
            d.sampler.temperature = temp;
            let p = build_block_tree_chain(d, 0, 9, &cands, Some(&parents), 0.0, 0.0)?.unwrap();
            assert_eq!(p.slot.verify_kind, 2);
            assert_eq!(p.slot.draft_k, 15);
            assert_eq!(p.slot.row_count, 16);
            assert_eq!(p.slot.page_count, 1);

            // Check exact parent_row, depth, and ancestor bitmask for every node.
            assert_eq!(p.rows[0].parent_row, HDLAB_NONE);
            assert_eq!(p.rows[0].position, 62);
            assert_eq!(p.verify_words[0], 1);
            for j in 1..=15usize {
                let par = parents[j - 1] as usize;
                assert_eq!(p.rows[j].parent_row, d.row_start + par as u32);
                assert_eq!(p.rows[j].position, p.rows[par].position + 1);
                assert_eq!(p.verify_words[j], p.verify_words[par] | (1u32 << j));
            }
            // Spot-check key non-contiguous bitmasks explicitly:
            // node 7: path [0, 1, 2, 3, 7]
            assert_eq!(p.verify_words[7], (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 7));
            // node 8: path [0, 1, 2, 3, 5, 8]
            assert_eq!(
                p.verify_words[8],
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 8)
            );
            // node 13: path [0, 1, 4, 9, 13]
            assert_eq!(
                p.verify_words[13],
                (1 << 0) | (1 << 1) | (1 << 4) | (1 << 9) | (1 << 13)
            );

            // Reconcile multiple non-contiguous accepted paths through apply_chain_outcome.
            let offset = |depth: usize| 100 + if temp > 0.0 { depth as u64 } else { 0 };
            let mut base_tail = Tail::default();
            base_tail.extend(&[8; 62]);
            for accepted_locals in [
                vec![],
                vec![1, 4, 9, 13],
                vec![1, 4, 9, 13, 15],
                vec![1, 2, 3, 7, 11, 14],
                vec![1, 2, 3, 5, 8, 12],
                vec![6, 10],
            ] {
                let mut draws: Vec<Draw> = accepted_locals
                    .iter()
                    .enumerate()
                    .map(|(k, &loc)| draw(100 + loc as u32, offset(k + 1)))
                    .collect();
                draws.push(draw(999, offset(accepted_locals.len() + 1)));
                let out = apply_chain_outcome(&p, &base_tail, accepted_locals.len() as u32, &draws)?;
                assert_eq!(out.advance, 1 + accepted_locals.len() as u32);
                assert_eq!(out.committed_pos, 62 + 1 + accepted_locals.len() as u64);
                assert_eq!(out.next_rng_offset, offset(accepted_locals.len() + 1));
                let mut expected_hist = vec![8; 62];
                expected_hist.push(9);
                for &loc in &accepted_locals {
                    expected_hist.push(100 + loc as i32);
                }
                let mut check_desc = SlotStepDescC::default();
                assert_eq!(
                    out.tail.apply(&mut check_desc),
                    &expected_hist[expected_hist.len().saturating_sub(2)..]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ddtree_subtree_pruning_dedup_and_linear_collapse() -> Result<()> {
        // Original nodes (1..=7):
        //   1(par 0, tok 10), 2(par 1, EOS), 3(par 1, tok 20), 4(par 2, tok 30 -> pruned w/ 2),
        //   5(par 3, tok 40), 6(par 1, tok 20 -> dup sibling of 3), 7(par 6, tok 50 -> pruned w/ 6)
        let mut d = slot(10);
        d.verify_kind = DDTREE_VERIFY_KIND;
        let cands = [
            (10, 0.9),
            (u32::MAX, 0.9),
            (20, 0.8),
            (30, 0.9),
            (40, 0.85),
            (20, 0.7),
            (50, 0.9),
        ];
        let parents = [0, 1, 1, 2, 3, 1, 6];
        let p = build_block_tree_chain(d, 0, 9, &cands, Some(&parents), 0.5, 0.0)?.unwrap();
        // Surviving nodes: 0(9) -> 1(10) -> 2(20) -> 3(40), which collapses to a linear chain!
        assert_eq!(p.ids, [9, 10, 20, 40]);
        assert_eq!(p.slot.verify_kind, 1);
        assert_eq!(p.verify_words, [1, 3, 7, 15]);

        // Cumulative confidence prunes one branch while preserving another branch off the same parent.
        let cands2 = [(10, 0.8), (11, 0.5), (12, 0.9), (13, 0.9), (14, 0.9)];
        // 0 -> 1(0.8) -> 2(0.5, cum 0.40 < 0.50 pruned!) -> 3(pruned w/ 2)
        //             -> 4(0.9, cum 0.72 kept)
        //   -> 5(0.9, cum 0.90 kept)
        let parents2 = [0, 1, 2, 1, 0];
        let p2 = build_block_tree_chain(d, 0, 9, &cands2, Some(&parents2), 0.0, 0.50)?.unwrap();
        assert_eq!(p2.ids, [9, 10, 13, 14]);
        assert_eq!(p2.slot.verify_kind, 2);
        assert_eq!(p2.rows[1].parent_row, d.row_start);
        assert_eq!(p2.rows[2].parent_row, d.row_start + 1);
        assert_eq!(p2.rows[3].parent_row, d.row_start);
        assert_eq!(p2.verify_words, [1, 3, 7, 9]);

        // Invalid parent topology fails cleanly.
        assert!(build_block_tree_chain(d, 0, 9, &[(10, 0.9), (11, 0.9)], Some(&[0, 2]), 0.0, 0.0).is_err());
        assert!(build_block_tree_chain(d, 0, 9, &[(10, 0.9)], Some(&[0, 0]), 0.0, 0.0).is_err());
        assert!(build_block_tree_chain(d, 0, 9, &[(10, 0.9)], None, 0.0, 0.0).is_err());
        Ok(())
    }
}

#[test]
fn deepseek_long_linear_proposals_and_masks() -> Result<()> {
    for depth in [16, 31, 32, 63] {
        for accepted in [0, depth / 2, depth] {
            let mut input = crate::Input::new(SlotStepDescC {
                committed_pos: 63,
                slot_generation: 2,
                ..Default::default()
            });
            input.ids.push(7);
            input.depth = depth;
            let mut history = Tail::default();
            history.deepseek = true;
            history.extend(&[8; 63]);
            let mut proposed = 0;
            let (reply, next, rows) = run_long_chain(
                &input,
                128,
                &[1, 2],
                &[],
                &mut history,
                &mut proposed,
                |step, out| {
                    let r = &mut out.slots[0];
                    r.new_committed_pos = 63;
                    if step.kind == 3 {
                        assert_eq!(step.slots[0].draft_k, depth);
                        r.token_count = depth;
                        for t in &mut out.tokens[..depth as usize] {
                            t.token_id = 8;
                            t.flags = 4;
                        }
                        return Ok((1, depth as usize, 0));
                    }
                    assert_eq!(step.kind, 4);
                    assert_eq!(step.pages.len(), 1);
                    let width = (depth + 1).div_ceil(32);
                    for (j, row) in step.rows.iter().enumerate() {
                        assert_eq!(row.verify_word_start, j as u32 * width);
                        assert_eq!(row.verify_word_count, width);
                        let offset = row.verify_word_start as usize;
                        let mut mask = u64::from(step.verify_words[offset]);
                        if width == 2 {
                            mask |= u64::from(step.verify_words[offset + 1]) << 32;
                        }
                        assert_eq!(mask, u64::MAX >> (63 - j));
                    }
                    r.accepted_count = accepted;
                    r.token_count = accepted + 1;
                    r.pending_index = accepted;
                    r.new_committed_pos += u64::from(r.token_count);
                    r.rollback_token_cursor = r.new_committed_pos;
                    r.state_restore_cursor = r.new_committed_pos;
                    for j in 0..=accepted {
                        let t = &mut out.tokens[j as usize];
                        t.source_row = j;
                        t.token_id = if j < accepted { 8 } else { 9 };
                        t.flags = if j < accepted { 1 } else { 2 };
                    }
                    Ok((1, r.token_count as usize, 0))
                },
            )?
            .unwrap();
            assert_eq!(proposed, depth);
            assert_eq!(rows, depth as usize + 1);
            assert_eq!(next.committed_pos, 64 + u64::from(accepted));
            assert_eq!(
                crate::wire::chain_draws(reply.bytes(), 128, depth)?.len(),
                accepted as usize + 1
            );
        }
    }
    Ok(())
}

// DeepSeek linear batches split proposal from verification so the global
// allocator sees confidence curves before any target rows are committed.
use crate::{
    Input,
    adaptive::{Candidates, SpecPlanner},
};
use hdlab_sys::{LogprobC, Output, SlotResultC, Step, TokenResultC};
use std::time::Instant;

pub(crate) fn learned_batch(
    inputs: &[Input],
    indices: &[usize],
    drafts: &mut [Candidates],
    vocab: u32,
    mut run: impl FnMut(Step<'_>, Output<'_>) -> Result<(usize, usize, usize)>,
) -> Result<()> {
    let start = Instant::now();
    let mut slots = Vec::new();
    let mut rows = Vec::new();
    let mut ids = Vec::new();
    let mut stops = Vec::new();
    let mut capacity = 0;
    for &i in indices {
        let input = &inputs[i];
        let s = rows.len() as u32;
        let mut d = SlotStepDescC {
            row_start: s,
            row_count: 1,
            token_offset: s,
            token_count: 1,
            page_start: 0,
            page_count: 0,
            valid_tail_tokens: input.desc.committed_pos.checked_sub(1).map_or(0, |n| (n % 64 + 1) as u32),
            draft_k: drafts[i].learned_depth as u32,
            verify_kind: 0,
            ..input.desc
        };
        d.sampler.logprobs_requested = 1;
        d.sampler.logprobs_k = 0;
        if input.probabilistic {
            d.sampler.stop_start = stops.len() as u32;
            d.sampler.stop_count = input.eos.len() as u32;
            for &id in &input.eos {
                stops.push(i32::try_from(id)?);
            }
        }
        capacity += d.draft_k as usize;
        slots.push(d);
        ids.push(i32::try_from(input.ids[0])?);
        rows.push(RowC {
            slot_index: s,
            token_index: s,
            position: d.committed_pos,
            slot_generation: d.slot_generation,
            cache_salt: d.cache_salt,
            write_mask: 1,
            grammar_index: HDLAB_NONE,
            parent_row: HDLAB_NONE,
            ..Default::default()
        });
    }
    let mut results = vec![SlotResultC::default(); slots.len()];
    let mut tokens = vec![TokenResultC::default(); capacity];
    let (count, n, k) = run(
        Step {
            kind: 3,
            draft_strategy: 8,
            bucket_rows: rows.len() as u32,
            slots: &slots,
            ids: &ids,
            stops: &stops,
            rows: &rows,
            ..Default::default()
        },
        Output {
            slots: &mut results,
            tokens: &mut tokens,
            scores: &mut [],
        },
    )?;
    ensure!(count == slots.len() && n <= capacity && k == 0);
    let mut cursor = 0;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    for ((&i, d), r) in indices.iter().zip(slots).zip(results) {
        let input = &inputs[i];
        let end = cursor + r.token_count as usize;
        ensure!(
            r.slot_error == 0
                && r.token_start as usize == cursor
                && end <= n
                && r.token_count <= d.draft_k
                && r.new_committed_pos == d.committed_pos
                && r.next_rng_offset == d.sampler.rng_offset
        );
        let draft = &mut drafts[i];
        draft.proposal_ms = ms;
        let mut previous = 1.;
        let mut cumulative = 1.;
        for t in &tokens[cursor..end] {
            let id = t.token_id as u32;
            // Native DSpark puts log(confidence) here. It can guide depth
            // selection but cannot supply q(x) for JS/TV relaxation.
            let current = t.logprob.exp();
            ensure!(
                t.flags == 4
                    && t.source_row == d.row_start
                    && id < vocab
                    && (0.0..=1.).contains(&current)
            );
            // A random token cannot decide its own verification eligibility.
            let confidence = if input.probabilistic {
                std::mem::replace(&mut previous, current)
            } else {
                current
            };
            if input.eos.contains(&id)
                || !accept_confidence(
                    confidence,
                    input.min_confidence,
                    input.min_cumulative_confidence,
                    &mut cumulative,
                )
            {
                break;
            }
            draft.ids.push(id);
            draft.confidence.push(confidence);
        }
        cursor = end;
    }
    ensure!(cursor == n);
    Ok(())
}

fn valid_verify_flags(flags: u32, pending: bool) -> bool {
    if pending {
        flags == 2
    } else {
        flags & !HDLAB_TOKEN_FLAG_RELAXED == 1
    }
}

pub(crate) struct LinearBatch<'a> {
    pub inputs: &'a [Input],
    pub drafts: &'a [Candidates],
    pub vocab: u32,
    pub pages: &'a [Vec<u64>],
    pub cached_mask: &'a [u32],
    pub slots: &'a mut [Option<SlotStepDescC>],
    pub tails: &'a mut [Tail],
    pub spec: &'a mut SpecPlanner,
}
impl LinearBatch<'_> {
    pub fn verify(
        &mut self,
        indices: &[usize],
        mut run: impl FnMut(Step<'_>, Output<'_>) -> Result<(usize, usize, usize)>,
    ) -> Result<Vec<(u64, crate::wire::ChainReply)>> {
        // Allocation already trimmed each suffix. Keep priority and worker
        // chains together so the backend can dispatch both lanes concurrently.
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let mut plans = Vec::new();
        let mut slots = Vec::new();
        let mut rows = Vec::new();
        let mut ids = Vec::new();
        let mut pages = Vec::new();
        let mut words = Vec::new();
        let mut masks = Vec::new();
        let mut stops = Vec::new();
        let p = &self.spec.profile;
        let internal_k = if p.draft_typical || p.draft_fuzzy_js > 0. {
            20
        } else {
            p.relax_topk.max(if p.token_recycle { 4 } else { 0 })
        };
        for &i in indices {
            let input = &self.inputs[i];
            let draft = &self.drafts[i];
            // Proposers stop before EOS/explicit stop IDs. Do not let a backend
            // commit any suffix across a stop, even if it accepts the whole block.
            ensure!(!draft.ids.iter().any(|id| input.eos.contains(id)));
            let mut d = input.desc;
            let slot = d.slot_id as usize;
            d.row_start = rows.len() as u32;
            d.page_start = pages.len() as u32;
            d.draft_k = draft.ids.len() as u32;
            d.verify_kind = 0;
            if p.relax_enabled() {
                d.sampler.lang_guard_state = self.spec.relax_rows(input, &draft.ids);
                d.sampler.stop_start = stops.len() as u32;
                let b = &p.spec_boundaries;
                stops.extend(
                    input
                        .eos
                        .iter()
                        .chain(&b.tools)
                        .chain(&b.begin_thinking_token)
                        .chain(&b.end_thinking_token)
                        .map(|&id| id as i32),
                );
                d.sampler.stop_count = stops.len() as u32 - d.sampler.stop_start;
            }
            if !input.eos.contains(&self.tails[slot].eos()) {
                d.sampler.stop_flags = 0;
            }
            if internal_k > 0 {
                d.sampler.logprobs_requested = 1;
                d.sampler.logprobs_k = d.sampler.logprobs_k.max(internal_k);
            }
            let candidates: Vec<_> = draft
                .ids
                .iter()
                .copied()
                .zip(draft.confidence.iter().copied())
                .collect();
            let mut plan =
                build_block_chain(d, slots.len() as u32, input.ids[0], &candidates, 0., 0.)?
                    .context("empty planned chain")?;
            if plan.slot.page_count > 0 {
                pages.push(
                    lookahead_page(&self.pages[slot], d.committed_pos, d.slot_generation)
                        .context("unreserved verification page")?,
                );
            }
            let mask = if input.use_cached_mask {
                ensure!(!self.cached_mask.is_empty());
                self.cached_mask
            } else {
                &input.mask
            };
            let mut word_offset = words.len() as u32;
            for row in plan.rows.iter_mut() {
                row.verify_word_start = word_offset;
                word_offset += row.verify_word_count;
                if !mask.is_empty() {
                    row.grammar_index = masks.len() as u32;
                }
            }
            if !mask.is_empty() {
                masks.push(mask);
            }
            slots.push(plan.slot);
            rows.extend_from_slice(&plan.rows);
            ids.extend_from_slice(&plan.ids);
            words.extend_from_slice(&plan.verify_words);
            plans.push(plan);
        }
        let mut results = vec![SlotResultC::default(); slots.len()];
        let mut tokens = vec![TokenResultC::default(); rows.len()];
        let mut scores = vec![LogprobC::default(); rows.len() * 20];
        let (count, n, k) = run(
            Step {
                kind: 4,
                draft_strategy: 8,
                bucket_rows: rows.len() as u32,
                slots: &slots,
                ids: &ids,
                rows: &rows,
                pages: &pages,
                masks: &masks,
                stops: &stops,
                verify_words: &words,
                ..Default::default()
            },
            Output {
                slots: &mut results,
                tokens: &mut tokens,
                scores: &mut scores,
            },
        )?;
        ensure!(count == slots.len() && n <= tokens.len() && k <= scores.len());
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let mut cursor = 0;
        let mut score = 0;
        let mut replies = Vec::new();
        for ((&i, plan), r) in indices.iter().zip(plans).zip(results) {
            let input = &self.inputs[i];
            let slot = input.desc.slot_id as usize;
            let end = cursor + r.token_count as usize;
            ensure!(
                r.slot_error == 0
                    && r.accepted_count <= plan.slot.draft_k
                    && r.token_count == r.accepted_count + 1
                    && r.token_start as usize == cursor
                    && end <= n
                    && r.pending_index as usize == end - 1
                    && r.finish_reason <= 3
            );
            let mut draws = Vec::new();
            for (j, t) in tokens[cursor..end].iter().enumerate() {
                let last = score + t.topk_count as usize;
                ensure!(
                    t.source_row == plan.slot.row_start + j as u32
                        && valid_verify_flags(t.flags, j == r.accepted_count as usize)
                        && t.topk_offset as usize == score
                        && t.topk_count <= 20
                        && last <= k
                        && (t.token_id as u32) < self.vocab
                        && scores[score..last]
                            .iter()
                            .all(|s| (s.token_id as u32) < self.vocab && s.logprob.is_finite())
                );
                draws.push(Draw {
                    token: t.token_id as u32,
                    logprob: t.logprob.into(),
                    next_offset: t.rng_offset,
                    top: scores[score..last]
                        .iter()
                        .map(|s| (s.token_id as u32, s.logprob.into()))
                        .collect(),
                });
                score = last;
            }
            let outcome = apply_chain_outcome(&plan, &self.tails[slot], r.accepted_count, &draws)?;
            ensure!(
                outcome.page_delta <= plan.slot.page_count
                    && outcome.next_rng_offset == r.next_rng_offset
                    && outcome.committed_pos == r.new_committed_pos
                    && r.rollback_token_cursor == r.new_committed_pos
                    && r.state_restore_cursor == r.new_committed_pos
            );
            self.tails[slot] = outcome.tail;
            let mut next = input.desc;
            next.committed_pos = r.new_committed_pos;
            next.rollback_token_cursor = r.rollback_token_cursor;
            next.state_restore_cursor = r.state_restore_cursor;
            next.sampler.rng_offset = r.next_rng_offset;
            self.slots[slot] = Some(next);
            let relaxed = tokens[cursor..end - 1]
                .iter()
                .map(|t| t.flags & HDLAB_TOKEN_FLAG_RELAXED != 0);
            self.spec
                .feedback(input, &self.drafts[i], &mut draws, relaxed, ms);
            let mut reply = crate::wire::ChainReply::new();
            reply.proposed(plan.slot.draft_k);
            for d in &draws {
                reply.push(
                    d,
                    d.top
                        .iter()
                        .take(input.desc.sampler.logprobs_k as usize)
                        .map(|&(id, v)| (id, v as f32)),
                )?;
            }
            replies.push((input.desc.seq_id, reply));
            cursor = end;
        }
        ensure!(cursor == n && score == k);
        Ok(replies)
    }
}

#[test]
fn planned_batch_calibration_and_pending_relaxation() -> Result<()> {
    let mut p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))?;
    p.varlen_verify_budget = true;
    p.relax_topk = 2;
    p.relax_logit_delta = 0.4;
    p.spec_boundaries.begin_thinking_token = Some(10);
    p.spec_boundaries.end_thinking_token = Some(11);
    p.draft_verify_row_budget = 5;
    let mut spec = SpecPlanner::new(&p, 2);
    let mut inputs = Vec::new();
    for i in 0..2 {
        spec.reset(i);
        spec.ingest(i, &[10, 7]);
        let mut input = Input::new(SlotStepDescC {
            slot_id: i as u32,
            seq_id: i as u64 + 1,
            committed_pos: 2,
            ..Default::default()
        });
        input.ids.push(7);
        input.depth = 3;
        input.chain_reply = true;
        inputs.push(input);
    }
    let mut drafts: Vec<_> = inputs.iter().map(|i| spec.propose(i, 2)).collect();
    learned_batch(&inputs, &[0, 1], &mut drafts, 128, |step, out| {
        assert_eq!(step.kind, 3);
        for i in 0..2 {
            out.slots[i].token_start = i as u32 * 3;
            out.slots[i].token_count = 3;
            out.slots[i].new_committed_pos = 2;
            for t in &mut out.tokens[i * 3..i * 3 + 3] {
                t.token_id = 8;
                t.flags = 4;
                t.source_row = i as u32;
                t.logprob = if i == 0 { -0.01 } else { -2. };
            }
        }
        Ok((2, 6, 0))
    })?;
    assert_eq!(spec.allocate(&inputs, &mut drafts), [3, 0]);
    let mut slots = [None; 2];
    for (boundary, expected) in [(10, 8), (11, 9)] {
        spec.ingest(0, &[boundary]);
        let mut batch = LinearBatch {
            inputs: &inputs,
            drafts: &drafts,
            vocab: 128,
            pages: &[vec![1], vec![2]],
            cached_mask: &[],
            slots: &mut slots,
            tails: &mut [Tail::default(), Tail::default()],
            spec: &mut spec,
        };
        let result = batch.verify(&[0], |step, out| {
            assert_eq!(step.kind, 4);
            assert_eq!(step.ids, &[7, 8, 8, 8]);
            assert_eq!(step.slots[0].sampler.logprobs_k, 2);
            let r = &mut out.slots[0];
            r.token_count = 1;
            r.new_committed_pos = 3;
            r.rollback_token_cursor = 3;
            r.state_restore_cursor = 3;
            let t = &mut out.tokens[0];
            t.flags = 2;
            t.token_id = 9;
            t.topk_count = 2;
            out.scores[0].token_id = 9;
            out.scores[0].logprob = -0.6;
            out.scores[1].token_id = 8;
            out.scores[1].logprob = -0.8;
            Ok((1, 1, 2))
        })?;
        let draws = crate::wire::chain_draws(result[0].1.bytes(), 128, 3)?;
        assert_eq!(draws[0].token, expected);
        assert!(draws[0].top.is_empty());
        assert_eq!(slots[0].unwrap().committed_pos, 3);
    }
    Ok(())
}

#[test]
fn copy_cohort_uses_real_ids_and_two_word_masks_without_learned_steps() -> Result<()> {
    let mut p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq20_tp2.toml"
    ))?;
    p.draft_max_k = 15;
    p.copy_verify = true;
    p.varlen_verify_budget = true;
    let mut spec = SpecPlanner::new(&p, 2);
    let mut inputs = Vec::new();
    for i in 0..2 {
        spec.reset(i);
        spec.ingest(i, &[6, 7, 8].repeat(6));
        let mut input = Input::new(SlotStepDescC {
            slot_id: i as u32,
            seq_id: i as u64 + 1,
            committed_pos: 17,
            ..Default::default()
        });
        input.ids.push(8);
        input.depth = 63;
        input.chain_reply = true;
        inputs.push(input);
    }
    let mut drafts: Vec<_> = inputs.iter().map(|i| spec.propose(i, 2)).collect();
    assert!(drafts.iter().all(|d| d.copy && d.learned_depth == 0));
    assert_eq!(spec.allocate(&inputs, &mut drafts), [63, 63]);
    let mut slots = [None; 2];
    let mut batch = LinearBatch {
        inputs: &inputs,
        drafts: &drafts,
        vocab: 128,
        pages: &[vec![1, 2], vec![3, 4]],
        cached_mask: &[],
        slots: &mut slots,
        tails: &mut [Tail::default(), Tail::default()],
        spec: &mut spec,
    };
    let result = batch.verify(&[0, 1], |step, out| {
        assert_eq!(step.kind, 4);
        assert_eq!(step.rows.len(), 128);
        assert_eq!(step.verify_words.len(), 256);
        for (i, row) in step.rows.iter().enumerate() {
            assert_eq!(row.verify_word_start as usize, i * 2);
            assert_eq!(row.verify_word_count, 2);
            assert_eq!(row.slot_index as usize, i / 64);
        }
        for i in 0..2 {
            let r = &mut out.slots[i];
            r.token_count = 2;
            r.accepted_count = 1;
            r.token_start = 2 * i as u32;
            r.pending_index = r.token_start + 1;
            r.new_committed_pos = 19;
            r.rollback_token_cursor = 19;
            r.state_restore_cursor = 19;
            for j in 0..2 {
                let t = &mut out.tokens[i * 2 + j];
                t.source_row = (64 * i + j) as u32;
                t.token_id = if j == 0 { 6 } else { 9 };
                t.flags = j as u32 + 1;
            }
        }
        Ok((2, 4, 0))
    })?;
    for (_, reply) in result {
        let draws = crate::wire::chain_draws(reply.bytes(), 128, 63)?;
        assert_eq!((draws[0].token, draws[1].token), (6, 9));
    }
    spec.release(0);
    spec.reset(0);
    assert!(spec.propose(&inputs[0], 1).ids.is_empty());
    Ok(())
}

#[test]
fn low_survival_trims_tails_in_one_mixed_green_panel() -> Result<()> {
    let mut p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))?;
    p.dead_row_tau = 0.05;
    p.green_ctx = true;
    p.varlen_verify_budget = false;
    let mut spec = SpecPlanner::new(&p, 2);
    let inputs = [1, 0].map(|slot_id| {
        spec.reset(slot_id as usize);
        let mut input = Input::new(SlotStepDescC {
            slot_id,
            role: slot_id,
            committed_pos: 2,
            ..Default::default()
        });
        input.ids.push(7);
        input.chain_reply = true;
        input
    });
    let mut drafts = [vec![0.5, 0.5, 0.1], vec![0.1; 3]].map(|confidence| Candidates {
        ids: vec![8; 3],
        confidence,
        learned_depth: 3,
        ..Default::default()
    });
    assert_eq!(spec.allocate(&inputs, &mut drafts), [2, 1]);
    assert_eq!(drafts[0].confidence, [0.5, 0.5]);
    assert_eq!(drafts[1].ids, [8]);
    let mut calls = 0;
    let mut batch = LinearBatch {
        inputs: &inputs,
        drafts: &drafts,
        vocab: 128,
        pages: &[vec![1], vec![2]],
        cached_mask: &[],
        slots: &mut [None; 2],
        tails: &mut [Tail::default(), Tail::default()],
        spec: &mut spec,
    };
    batch.verify(&[0, 1], |step, out| {
        assert_eq!(step.rows.len(), 5);
        assert_eq!(step.active_rows, None);
        assert_eq!(step.slots.len(), 2);
        assert_eq!((step.slots[0].role, step.slots[1].role), (1, 0));
        calls += 1;
        for (i, r) in out.slots.iter_mut().enumerate() {
            r.token_start = i as u32;
            r.pending_index = i as u32;
            r.token_count = 1;
            r.new_committed_pos = 3;
            r.rollback_token_cursor = 3;
            r.state_restore_cursor = 3;
            out.tokens[i].flags = 2;
            out.tokens[i].source_row = step.slots[i].row_start;
            out.tokens[i].token_id = 9;
        }
        Ok((2, 2, 0))
    })?;
    assert_eq!(calls, 1);
    Ok(())
}

#[test]
fn native_fuzzy_prefix_keeps_all_matches_and_pending_stop() -> Result<()> {
    let mut p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))?;
    p.draft_fuzzy_js = 0.1;
    p.relax_auto_backoff = true;
    assert!(!valid_verify_flags(2 | HDLAB_TOKEN_FLAG_RELAXED, true));
    assert!(!valid_verify_flags(1 | 4, false));
    p.relax_thinking_only = false;
    let mut spec = SpecPlanner::new(&p, 1);
    spec.reset(0);
    let mut input = Input::new(SlotStepDescC {
        committed_pos: 2,
        ..Default::default()
    });
    input.desc.sampler.temperature = 0.8;
    input.ids.push(7);
    input.eos = vec![1];
    input.chain_reply = true;
    let draft = Candidates {
        ids: vec![8, 9, 10, 11],
        confidence: vec![0.9; 4],
        learned_depth: 4,
        ..Default::default()
    };
    let mut slots = [None];
    let mut tails = [Tail::default()];
    let mut batch = LinearBatch {
        inputs: std::slice::from_ref(&input),
        drafts: std::slice::from_ref(&draft),
        vocab: 128,
        pages: &[vec![1]],
        cached_mask: &[],
        slots: &mut slots,
        tails: &mut tails,
        spec: &mut spec,
    };
    let result = batch.verify(&[0], |step, out| {
        assert_eq!(step.stops, &[1]);
        assert_eq!(step.slots[0].sampler.lang_guard_state, (1 << 63) | 15);
        let r = &mut out.slots[0];
        r.token_count = 5;
        r.accepted_count = 4;
        r.pending_index = 4;
        r.new_committed_pos = 7;
        r.rollback_token_cursor = 7;
        r.state_restore_cursor = 7;
        r.next_rng_offset = 5;
        for (j, id) in [8, 9, 10, 11, 1].into_iter().enumerate() {
            let t = &mut out.tokens[j];
            t.rng_offset = j as u64 + 1;
            t.flags = if j < 4 {
                1 | HDLAB_TOKEN_FLAG_RELAXED
            } else {
                2
            };
            t.token_id = id;
            t.source_row = j as u32;
            t.topk_offset = j as u32;
            t.topk_count = 1;
            out.scores[j].token_id = id;
            out.scores[j].logprob = -0.1;
        }
        Ok((1, 5, 5))
    })?;
    let draws = crate::wire::chain_draws(result[0].1.bytes(), 128, 4)?;
    assert_eq!(
        draws.iter().map(|d| d.token).collect::<Vec<_>>(),
        [8, 9, 10, 11, 1]
    );
    let mut next = slots[0].unwrap();
    assert_eq!(next.committed_pos, 7);
    assert_eq!(tails[0].apply(&mut next), &[10, 11]);
    // Four consecutive relaxed accepts enter cooldown in one round.
    assert_eq!(spec.relax_rows(&input, &[8]), 1 << 63);
    Ok(())
}
