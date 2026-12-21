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
    ensure!(!candidates.is_empty(), "invalid draft length");
    build_chain(
        slot,
        slot_index,
        root,
        candidates,
        min_confidence,
        min_cumulative_confidence,
        false,
    )
}

pub(crate) fn build_block_chain_with_anchor(
    slot: SlotStepDescC,
    slot_index: u32,
    root: u32,
    candidates: &[(u32, f32)],
    min_confidence: f32,
    min_cumulative_confidence: f32,
) -> Result<VerifyChainPlan> {
    build_chain(
        slot,
        slot_index,
        root,
        candidates,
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
    min_confidence: f32,
    min_cumulative_confidence: f32,
    keep_anchor: bool,
) -> Result<Option<VerifyChainPlan>> {
    ensure!(
        candidates.len() <= DFLASH2_MAX_K as usize,
        "invalid draft length"
    );
    let mut cum = 1.0_f32;
    ensure!(
        (0.0..=1.0).contains(&min_confidence) && (0.0..=1.0).contains(&min_cumulative_confidence),
        "invalid confidence threshold"
    );
    let mut ids = ChainRows::default();
    ids.push(i32::try_from(root)?);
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
        ids.push(i32::try_from(token)?);
    }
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
    slot.verify_kind = 1;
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
        rows.push(RowC {
            slot_index,
            token_index: index,
            position: slot.committed_pos + u64::from(j),
            slot_generation: slot.slot_generation,
            cache_salt: slot.cache_salt,
            write_mask: 1,
            sample: 1,
            grammar_index: HDLAB_NONE,
            parent_row: if j == 0 { HDLAB_NONE } else { index - 1 },
            verify_word_start: index,
            verify_word_count: 1,
            ..Default::default()
        });
        // validate_verify inherits the parent's local mask and sets bit j.
        verify_words.push((1 << (j + 1)) - 1);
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
    for (i, draw) in draws.iter().enumerate() {
        let token = i32::try_from(draw.token)?;
        let matched = plan.ids.get(i + 1) == Some(&token);
        ensure!(
            matched == (i < accepted_count as usize),
            "inconsistent accepted prefix"
        );
        if sampler.temperature > 0.0 {
            offset = offset.checked_add(1).context("RNG offset overflow")?;
        }
        ensure!(draw.next_offset == offset, "inconsistent target RNG offset");
    }
    let mut tail = tail.clone();
    tail.extend(&plan.ids[..advance as usize]);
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
}
