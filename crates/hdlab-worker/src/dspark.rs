//! Pure planning and reconciliation for a single DSpark verification chain.

use crate::{
    CONTEXT,
    profile::{QWEN_DRAFT_K, Tail},
};
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{planner::Kv, sampling::Draw};
use hdlab_sys::{HDLAB_NONE, RowC, SlotStepDescC};

pub use hdlab_core::planner::{DFLASH2_MAX_K, DSPARK_MAX_K};
pub const CHAIN_ROWS: u32 = DFLASH2_MAX_K + 1;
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
            return None;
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
        if trimmed.eq_ignore_ascii_case("ddtree") {
            let depth = cap.min(DFLASH2_MAX_K);
            return Some(if depth >= 2 {
                (depth, DDTREE_VERIFY_KIND)
            } else {
                (depth, 0)
            });
        }
        tree_layout(trimmed, cap)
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
    if default_dflash2_tree {
        if cap >= 15 {
            return tree_layout("11,2,1,1", cap).unwrap_or((cap, 0));
        }
        if cap >= 11 {
            return tree_layout("7,2,1,1", cap).unwrap_or((cap, 0));
        }
        if cap == 7 {
            return tree_layout("4,2,1", cap).unwrap_or((cap, 0));
        }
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
        "native-dspark" => ("native-dspark", 8, 5, 6),
        "external-mtp" => ("external-mtp", 4, QWEN_DRAFT_K, 0),
        "block-tap" | "dspark" => ("block-tap", 8, DSPARK_MAX_K, DSPARK_BLOCK_ROWS),
        "dflash2" => ("block-tap", 8, DFLASH2_MAX_K, CHAIN_ROWS),
        _ => bail!("unknown draft mode {mode:?}"),
    };
    Ok(DraftMode {
        native_mode,
        draft_mask,
        max_k,
        block_rows,
    })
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
#[derive(Debug, Default)]
pub struct ChainRows<T> {
    data: [T; CHAIN_ROWS as usize],
    len: usize,
}
impl<T> ChainRows<T> {
    fn push(&mut self, value: T) {
        self.data[self.len] = value;
        self.len += 1;
    }
}
impl<T> std::ops::Deref for ChainRows<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data[..self.len]
    }
}
impl<T> std::ops::DerefMut for ChainRows<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data[..self.len]
    }
}
impl<T: PartialEq, const N: usize> PartialEq<[T; N]> for ChainRows<T> {
    fn eq(&self, rhs: &[T; N]) -> bool {
        &self[..] == rhs
    }
}

pub struct VerifyChainPlan {
    pub slot: SlotStepDescC,
    pub ids: ChainRows<i32>,
    pub rows: ChainRows<RowC>,
    pub verify_words: ChainRows<u32>,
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

/// Supply the batch's row offset in slot.row_start. Each chain row uses one
/// word, so its absolute word index equals its row index. A rejected first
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
    ensure!(
        candidates.len() <= DFLASH2_MAX_K as usize,
        "invalid draft length"
    );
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

    let use_tree = if roots == DDTREE_VERIFY_KIND || parents.is_some() {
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
            verify_word_start: index,
            verify_word_count: 1,
            ..Default::default()
        });
        verify_words.push(word);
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
        ensure!(
            next.is_some() == (i < accepted_count as usize),
            "inconsistent accepted prefix"
        );
        if let Some(j) = next {
            cur = j;
            accepted_ids.push(token);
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
        // Default DFlash-2 auto-enables optimal branching trees when unset.
        assert_eq!(resolve_draft_layout(15, None, None, true), tree_layout("11,2,1,1", 15).unwrap());
        assert_eq!(resolve_draft_layout(11, None, None, true), tree_layout("7,2,1,1", 11).unwrap());
        assert_eq!(resolve_draft_layout(8, None, None, true), (8, 0));
        // Non-DFlash-2 stays linear unless explicitly configured.
        assert_eq!(resolve_draft_layout(15, None, None, false), (15, 0));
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
        // must trim per-slot roots so driver rule (roots >> k == 0) always holds.
        let (d, roots) = resolve_draft_layout(15, None, None, true);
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
