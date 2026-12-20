//! Pack one scheduler pass in step-local order. The persistent slot_id
//! indexes the lease, while slot_index indexes this step's descriptors.
use crate::{CONTEXT, Coordinator, ring::Endpoint};
use anyhow::{Context, Result, ensure};
use hdlab_core::sampling::Draw;
use hdlab_sys::{
    HDLAB_NONE, LogprobC, Output, PageRefC, RowC, SlotResultC, SlotStepDescC, Step, TokenResultC,
};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Delivery {
    Normal,
    Initial,
    Credited,
    Ahead,
}

pub(super) struct Input {
    pub delivery: Delivery,
    pub desc: SlotStepDescC,
    pub ids: Vec<u32>,
    pub mask: Vec<u32>,
    pub use_cached_mask: bool,
    pub depth: u32,
    pub min_confidence: f32,
    pub eos: Vec<u32>,
}

impl Input {
    pub fn new(desc: SlotStepDescC) -> Self {
        Self {
            delivery: Delivery::Normal,
            desc,
            ids: Vec::new(),
            mask: Vec::new(),
            use_cached_mask: false,
            depth: 0,
            min_confidence: 0.0,
            eos: Vec::new(),
        }
    }
}

impl Coordinator<'_> {
    pub(super) fn execute(
        &mut self,
        ep: &Endpoint,
        kind: u32,
        inputs: &[Input],
    ) -> Result<Vec<Draw>> {
        crate::timetable::plan();
        let count = inputs.len();
        let mut slots = Vec::with_capacity(count);
        let mut ids = Vec::new();
        let mut rows = Vec::new();
        let mut pages = Vec::new();
        let mut masks: Vec<&[u32]> = Vec::new();
        let mut tail = Vec::new();
        let mut history = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            let mut d = input.desc;
            let slot = d.slot_id as usize;
            d.row_start = rows.len() as u32;
            d.token_offset = ids.len() as u32;
            d.page_start = pages.len() as u32;
            d.ple_tail_start = tail.len() as u32;
            d.ple_tail_count = 0;
            d.sampler.history_start = history.len() as u32;
            d.sampler.history_count = 0;
            if d.op == 3 {
                for &id in &input.ids {
                    history.push(i32::try_from(id)?);
                }
                d.sampler.history_count = input.ids.len() as u32;
            } else {
                for &id in &input.ids {
                    ids.push(i32::try_from(id)?);
                }
            }
            if self.live && kind != 0 {
                tail.extend_from_slice(self.tails[slot].apply(&mut d));
            }
            let grammar_index = if input.use_cached_mask {
                let slice = self.cached_mask.as_slice();
                ensure!(!slice.is_empty(), "missing cached mask");
                if let Some(pos) = masks.iter().position(|m| {
                    std::ptr::eq(m.as_ptr(), slice.as_ptr()) && m.len() == slice.len()
                }) {
                    pos as u32
                } else {
                    masks.push(slice);
                    (masks.len() - 1) as u32
                }
            } else if input.mask.is_empty() {
                HDLAB_NONE
            } else {
                let slice = input.mask.as_slice();
                if let Some(pos) = masks.iter().position(|m| *m == slice) {
                    pos as u32
                } else {
                    masks.push(slice);
                    (masks.len() - 1) as u32
                }
            };
            d.token_count = ids.len() as u32 - d.token_offset;
            d.row_count = d.token_count;
            for i in 0..d.row_count {
                let position = d.committed_pos + u64::from(i);
                ensure!(position < CONTEXT);
                if position.is_multiple_of(64) {
                    pages.push(PageRefC {
                        id: *self.pages[slot]
                            .get((position / 64) as usize)
                            .context("missing KV page")?,
                        generation: d.slot_generation,
                        ..Default::default()
                    });
                }
                rows.push(RowC {
                    slot_index: index as u32,
                    token_index: d.token_offset + i,
                    position,
                    write_mask: 1,
                    sample: u32::from(kind == 2),
                    slot_generation: d.slot_generation,
                    cache_salt: d.cache_salt,
                    grammar_index,
                    parent_row: HDLAB_NONE,
                    ..Default::default()
                });
            }
            d.page_count = pages.len() as u32 - d.page_start;
            d.valid_tail_tokens = if d.committed_pos == 0 {
                0
            } else {
                1 + ((d.committed_pos - 1) % 64) as u32
            };
            slots.push(d);
        }

        let draws = if kind == 2 { count } else { 0 };
        let mut results = vec![SlotResultC::default(); count];
        let mut tokens = vec![TokenResultC::default(); draws];
        let mut scores = vec![LogprobC::default(); draws * 20];
        let (_, n, k) = self.backend.group.run(
            Step {
                kind,
                bucket_rows: rows.len().try_into()?,
                slots: &slots,
                ids: &ids,
                tail: &tail,
                history: &history,
                rows: &rows,
                pages: &pages,
                masks: &masks,
                ..Default::default()
            },
            Output {
                slots: &mut results,
                tokens: &mut tokens,
                scores: &mut scores,
            },
        )?;
        ensure!(n == draws);
        if kind != 0 {
            ep.record_step(kind == 1, slots.len(), rows.len(), slots[0].role == 1);
        }
        let mut output = Vec::with_capacity(draws);
        let mut used_scores = 0;
        // GroupHandle validates per-result identity and all output ranges.
        // Check the row owner as well before publishing any reply.
        for (mut d, r) in slots.into_iter().zip(results) {
            ensure!(
                r.slot_error == 0
                    && r.new_committed_pos == d.committed_pos + u64::from(d.row_count)
            );
            ensure!(r.token_count == u32::from(kind == 2));
            if kind == 2 {
                let token = tokens[r.token_start as usize];
                ensure!(
                    r.pending_index == r.token_start
                        && token.flags == 2
                        && token.source_row == d.row_start
                        && token.topk_count <= 20
                );
                let first = token.topk_offset as usize;
                let last = first + token.topk_count as usize;
                used_scores += last - first;
                output.push(Draw {
                    token: token.token_id.try_into()?,
                    logprob: token.logprob.into(),
                    top: scores[first..last]
                        .iter()
                        .map(|v| Ok((v.token_id.try_into()?, v.logprob.into())))
                        .collect::<Result<_>>()?,
                    next_offset: r.next_rng_offset,
                });
            }
            let slot = d.slot_id as usize;
            if d.op == 1 {
                self.tails[slot] = Default::default();
            } else if self.live && d.op == 3 {
                let start = d.sampler.history_start as usize;
                self.tails[slot].extend(&history[start..start + d.sampler.history_count as usize]);
            } else if self.live && kind != 0 {
                let start = d.token_offset as usize;
                self.tails[slot].extend(&ids[start..start + d.token_count as usize]);
            }
            let abort = d.op == 2;
            d.op = 0;
            d.committed_pos = r.new_committed_pos;
            d.rollback_token_cursor = r.rollback_token_cursor;
            d.state_restore_cursor = r.state_restore_cursor;
            self.slots[slot] = (!abort).then_some(d);
        }
        ensure!(used_scores == k);
        Ok(output)
    }
}

impl Coordinator<'_> {
    /// A proposal reads the pending root without publishing a page. The
    /// verifier uses the same cut, sampler and history for every target row.
    pub(super) fn verify_chain(
        &mut self,
        ep: &Endpoint,
        input: &Input,
        proposed: &mut u32,
    ) -> Result<Option<(crate::wire::ChainReply, u32)>> {
        let slot = input.desc.slot_id as usize;
        let Some((reply, next, rows)) = run_chain(
            input,
            self.vocab,
            &self.pages[slot],
            &self.cached_mask,
            &mut self.tails[slot],
            |step, out| {
                let verify = step.kind == 4;
                let counts = self.backend.group.run(
                    step,
                    Output {
                        slots: out.slots,
                        tokens: out.tokens,
                        scores: out.scores,
                    },
                )?;
                if !verify {
                    *proposed = counts.1.try_into()?;
                }
                // A published prefix is speculative until run confirms the
                // commit. Drain while the next proposal can still be running.
                if verify && let Some(stream) = &mut self.stream {
                    stream.poll(&out.slots[0], &out.tokens[..counts.1])?;
                }
                Ok(counts)
            },
        )?
        else {
            // Empty, EOS-only and confidence-filtered proposals still cost a pass.
            return Ok(None);
        };
        // The committed prefix includes one mandatory target draw.
        let accepted = next
            .committed_pos
            .saturating_sub(input.desc.committed_pos)
            .saturating_sub(1);
        self.slots[slot] = Some(next);
        ep.record_step(false, 1, rows, false);
        Ok(Some((reply, accepted as u32)))
    }
}

fn run_chain(
    input: &Input,
    vocab: u32,
    pages: &[u64],
    cached_mask: &[u32],
    history: &mut crate::profile::Tail,
    mut run: impl FnMut(Step<'_>, Output<'_>) -> Result<(usize, usize, usize)>,
) -> Result<Option<(crate::wire::ChainReply, SlotStepDescC, usize)>> {
    use crate::dspark::{DSPARK_BLOCK_ROWS, DSPARK_MAX_K, apply_chain_outcome, build_verify_chain};
    crate::timetable::plan();
    let root = input.ids[0];
    let mut d = input.desc;
    // Only tokenizer EOS IDs end this request. Exclude them from the
    // proposed prefix so the last target draw is always pending.
    if !input.eos.contains(&crate::profile::EOS_ID) {
        d.sampler.stop_flags = 0;
    }
    d.row_start = 0;
    d.row_count = 1;
    d.token_offset = 0;
    d.token_count = 1;
    d.page_start = 0;
    d.page_count = 0;
    d.ple_tail_start = 0;
    d.valid_tail_tokens = d
        .committed_pos
        .checked_sub(1)
        .map_or(0, |n| (n % 64 + 1) as u32);
    // BEGIN reserved the full output map. Keep one possible new page
    // private until the accepted cut is known, including across rejection.
    let lookahead = crate::dspark::lookahead_page(pages, d.committed_pos, d.slot_generation);
    d.draft_k = input.depth;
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
    let mut results = [SlotResultC::default()];
    let mut tokens = [TokenResultC::default(); DSPARK_BLOCK_ROWS as usize];
    // Request proposal log confidence only for filtering. Keep the target
    // sampler's logprob settings intact for verification and fallback.
    let mut proposal = d;
    proposal.sampler.logprobs_requested = u32::from(input.min_confidence > 0.0);
    proposal.sampler.logprobs_k = 0;
    let (_, n, k) = run(
        Step {
            kind: 3,
            draft_strategy: 8,
            bucket_rows: 1,
            slots: &[proposal],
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
        r.slot_error == 0
            && n <= input.depth as usize
            && k == 0
            && r.token_count as usize == n
            && r.new_committed_pos == d.committed_pos
            && r.next_rng_offset == d.sampler.rng_offset
    );
    crate::timetable::plan();
    let proposed = n as u32;
    let mut candidates = [(0, 1.0); DSPARK_MAX_K as usize];
    let mut count = 0;
    for t in &tokens[..n] {
        ensure!(t.flags == 4 && t.source_row == 0 && (t.token_id as u32) < vocab);
        let id = t.token_id as u32;
        // Never match a terminal child. EOS can only be a pending draw.
        if input.eos.contains(&id) {
            break;
        }
        // Fast DSpark proposals report log confidence. A zero threshold
        // preserves the legacy path without a per-token exponential.
        let confidence = if input.min_confidence > 0.0 {
            t.logprob.exp()
        } else {
            1.0
        };
        candidates[count] = (id, confidence);
        count += 1;
    }
    if count == 0 {
        return Ok(None);
    }
    let Some(mut plan) =
        build_verify_chain(d, 0, root, &candidates[..count], Some(input.min_confidence))?
    else {
        return Ok(None);
    };
    // This mask is the tokenizer's immutable vocabulary mask. Stateful
    // grammar and language masks always take the single-token path.
    let mask_slice = if input.use_cached_mask {
        ensure!(!cached_mask.is_empty(), "missing cached mask");
        cached_mask
    } else {
        input.mask.as_slice()
    };
    let masks = [mask_slice];
    let masks = if mask_slice.is_empty() {
        &masks[..0]
    } else {
        for row in plan.rows.iter_mut() {
            row.grammar_index = 0;
        }
        &masks[..]
    };
    let mut page = [PageRefC::default()];
    if plan.slot.page_count != 0 {
        page[0] = lookahead.context("unreserved verification page")?;
    }
    let mut scores = [LogprobC::default(); DSPARK_BLOCK_ROWS as usize * 20];
    let (_, n, k) = run(
        Step {
            kind: 4,
            draft_strategy: 8,
            bucket_rows: plan.slot.row_count,
            slots: &[plan.slot],
            ids: &plan.ids,
            rows: &plan.rows,
            tail,
            masks,
            verify_words: &plan.verify_words,
            pages: &page[..plan.slot.page_count as usize],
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
        r.slot_error == 0
            && n == r.token_count as usize
            && n == r.accepted_count as usize + 1
            && r.pending_index as usize == n - 1
            && r.finish_reason <= 3
    );
    let mut reply = crate::wire::ChainReply::new();
    reply.proposed(proposed);
    let mut draws: [Draw; DSPARK_BLOCK_ROWS as usize] = std::array::from_fn(|_| Draw {
        token: 0,
        logprob: 0.,
        next_offset: 0,
        top: Vec::new(),
    });
    let mut used = 0;
    for (i, t) in tokens[..n].iter().enumerate() {
        ensure!(t.source_row as usize == i && t.flags == if i + 1 == n { 2 } else { 1 });
        ensure!(t.topk_offset as usize == used && t.topk_count <= 20);
        let end = used + t.topk_count as usize;
        ensure!(
            (t.token_id as u32) < vocab
                && scores[used..end]
                    .iter()
                    .all(|s| (s.token_id as u32) < vocab)
        );
        draws[i].token = t.token_id as u32;
        draws[i].logprob = t.logprob.into();
        draws[i].next_offset = t.rng_offset;
        reply.push(
            &draws[i],
            scores[used..end]
                .iter()
                .map(|s| (s.token_id as u32, s.logprob)),
        )?;
        used = end;
    }
    let outcome = apply_chain_outcome(&plan, history, r.accepted_count, &draws[..n])?;
    ensure!(
        used == k
            && outcome.advance as usize == outcome.draws.len()
            && outcome.page_delta <= plan.slot.page_count
            && outcome.next_rng_offset == r.next_rng_offset
            && outcome.committed_pos == r.new_committed_pos
            && r.rollback_token_cursor == r.new_committed_pos
            && r.state_restore_cursor == r.new_committed_pos
    );
    *history = outcome.tail;
    let next = SlotStepDescC {
        committed_pos: r.new_committed_pos,
        rollback_token_cursor: r.rollback_token_cursor,
        state_restore_cursor: r.state_restore_cursor,
        ..input.desc
    };
    Ok(Some((reply, next, plan.ids.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_slots_reuse_only_step_local_shadow_zero() -> Result<()> {
        let mut tails = vec![crate::profile::Tail::default(); 4];
        for (i, tail) in tails.iter_mut().enumerate() {
            tail.extend(&[i as i32; 2]);
        }
        for (round, k) in [2, 3, 4, 6].into_iter().enumerate() {
            for slot in [3, 0, 2, 1] {
                let root = 10 + slot as i32;
                let pos = 2 + round as u64;
                let mut input = Input::new(SlotStepDescC {
                    slot_id: slot as u32,
                    seq_id: 100 + slot as u64,
                    slot_generation: 9 + slot as u64,
                    committed_pos: pos,
                    ..Default::default()
                });
                input.depth = k;
                input.desc.sampler.remaining_tokens = 32;
                input.ids.push(root as u32);
                let (_, next, rows) = run_chain(
                    &input,
                    64,
                    &[slot as u64 + 1],
                    &[],
                    &mut tails[slot],
                    |step, out| {
                        assert_eq!(step.slots.len(), 1);
                        assert_eq!(step.slots[0].slot_id, slot as u32);
                        assert_eq!(step.slots[0].seq_id, 100 + slot as u64);
                        assert!(step.rows.iter().all(|r| r.slot_index == 0));
                        assert_eq!(
                            step.tail.last(),
                            Some(&if round == 0 { slot as i32 } else { root })
                        );
                        let r = &mut out.slots[0];
                        if step.kind == 3 {
                            r.new_committed_pos = pos;
                            r.token_count = k;
                            for t in &mut out.tokens[..k as usize] {
                                t.flags = 4;
                                t.token_id = root + 10;
                            }
                            return Ok((1, k as usize, 0));
                        }
                        assert_eq!(step.kind, 4);
                        assert!(step.ids[1..].iter().all(|&id| id == root + 10));
                        r.token_count = 1;
                        r.new_committed_pos = pos + 1;
                        r.rollback_token_cursor = pos + 1;
                        r.state_restore_cursor = pos + 1;
                        out.tokens[0].flags = 2;
                        out.tokens[0].token_id = root;
                        Ok((1, 1, 0))
                    },
                )?
                .unwrap();
                assert_eq!(
                    (next.slot_id, next.committed_pos, rows),
                    (slot as u32, pos + 1, k as usize + 1)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn low_first_confidence_skips_verification() -> Result<()> {
        let mut input = Input::new(SlotStepDescC::default());
        input.ids.push(9);
        input.depth = 2;
        input.min_confidence = 0.75;
        let mut history = crate::profile::Tail::default();
        let result = run_chain(&input, 32, &[], &[], &mut history, |s, out| {
            assert_eq!((s.kind, s.slots[0].draft_k), (3, 2));
            assert_eq!(s.slots[0].sampler.logprobs_requested, 1);
            out.slots[0].token_count = 2;
            for t in &mut out.tokens[..2] {
                t.flags = 4;
                t.token_id = 10;
                t.logprob = 0.5_f32.ln();
            }
            Ok((1, 2, 0))
        })?;
        assert!(result.is_none());
        Ok(())
    }

    #[test]
    fn rejected_page_is_reused_by_the_pending_root() -> Result<()> {
        let mut history = crate::profile::Tail::default();
        history.extend(&[8; 63]);
        let mut input = Input::new(SlotStepDescC {
            committed_pos: 63,
            slot_generation: 19,
            ..Default::default()
        });
        input.desc.sampler.temperature = 0.7;
        input.desc.sampler.remaining_tokens = 12;
        input.depth = 6;
        input.ids.push(9);
        input.mask.push(u32::MAX);
        for (accepted, root) in [(0usize, 9), (6, 17)] {
            let pos = input.desc.committed_pos;
            let offset = input.desc.sampler.rng_offset;
            let mut calls = 0;
            let (reply, next, rows) =
                run_chain(&input, 32, &[55, 66], &[], &mut history, |s, out| {
                    calls += 1;
                    assert_eq!((s.kind, s.draft_strategy, s.ids[0]), (calls + 2, 8, root));
                    let r = &mut out.slots[0];
                    if s.kind == 3 {
                        assert!(s.pages.is_empty() && s.verify_words.is_empty());
                        assert_eq!(s.slots[0].sampler.logprobs_requested, 0);
                        r.new_committed_pos = pos;
                        r.next_rng_offset = offset;
                        r.token_count = 6;
                        for (i, t) in out.tokens[..6].iter_mut().enumerate() {
                            t.flags = 4;
                            t.token_id = 10 + i as i32;
                        }
                        return Ok((1, 6, 0));
                    }
                    assert_eq!(s.ids, &[root, 10, 11, 12, 13, 14, 15]);
                    assert_eq!(s.verify_words, &[1, 3, 7, 15, 31, 63, 127]);
                    assert_eq!(
                        (s.pages.len(), s.pages[0].id, s.pages[0].generation),
                        (1, 66, 19)
                    );
                    assert!(s.rows.iter().all(|row| row.grammar_index == 0));
                    let n = accepted + 1;
                    r.token_count = n as u32;
                    r.pending_index = accepted as u32;
                    r.accepted_count = accepted as u32;
                    r.new_committed_pos = pos + n as u64;
                    r.rollback_token_cursor = r.new_committed_pos;
                    r.state_restore_cursor = r.new_committed_pos;
                    r.next_rng_offset = offset + n as u64;
                    for (i, t) in out.tokens[..n].iter_mut().enumerate() {
                        t.source_row = i as u32;
                        t.flags = if i == accepted { 2 } else { 1 };
                        t.token_id = if i == accepted { 17 } else { 10 + i as i32 };
                        t.rng_offset = offset + 1 + i as u64;
                    }
                    Ok((1, n, 0))
                })?
                .unwrap();
            assert_eq!((calls, rows), (2, 7));
            let draws = crate::wire::chain_draws(reply.bytes(), 32, 6)?;
            let pending = draws.last().unwrap();
            assert_eq!((draws.len(), pending.token), (accepted + 1, 17));
            input.desc = next;
            input.desc.sampler.rng_offset = pending.next_offset;
            input.ids[0] = pending.token;
            assert_eq!(
                history.apply(&mut input.desc),
                if accepted == 0 { &[8, 9] } else { &[14, 15] }
            );
        }
        assert_eq!(
            (input.desc.committed_pos, input.desc.sampler.rng_offset),
            (71, 8)
        );
        Ok(())
    }
}
