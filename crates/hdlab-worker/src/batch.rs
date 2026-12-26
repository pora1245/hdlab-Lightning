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
    pub images: Option<std::sync::Arc<crate::wire::Images>>,
    pub delivery: Delivery,
    pub lora_pack: u32,
    pub desc: SlotStepDescC,
    pub ids: Vec<u32>,
    pub mask: Vec<u32>,
    pub use_cached_mask: bool,
    pub depth: u32,
    pub tree_roots: u32,
    pub min_confidence: f32,
    pub min_cumulative_confidence: f32,
    pub eos: Vec<u32>,
    pub probabilistic: bool,
    pub chain_reply: bool,
}

impl Input {
    pub(super) fn configure_draft(&mut self, batched: bool, exact: bool, with_lora: bool) {
        // The row ABI packs the adapter slot and scale in thousandths.
        let active = self.lora_pack & 0xffff != 0 && self.lora_pack >> 16 != 0;
        if !batched && active && !with_lora {
            self.depth = 0;
        }
        self.probabilistic = self.depth > 0 && !exact && self.desc.sampler.temperature > 0.0;
    }

    fn proposal_stops(&self, d: &mut SlotStepDescC, stops: &mut Vec<i32>) -> Result<()> {
        if self.probabilistic {
            d.sampler.stop_start = stops.len().try_into()?;
            d.sampler.stop_count = self.eos.len().try_into()?;
            for &id in &self.eos {
                stops.push(id.try_into()?);
            }
        }
        Ok(())
    }

    // The decision to verify a random draw must be independent of that
    // draw. Its confidence can prune the next position, including cumulatively.
    fn confidence(&self, logprob: f32, previous: &mut f32) -> f32 {
        if !self.needs_confidence() {
            return 1.0;
        }
        let current = logprob.exp();
        if self.probabilistic {
            std::mem::replace(previous, current)
        } else {
            current
        }
    }

    fn needs_confidence(&self) -> bool {
        self.min_confidence > 0.0 || self.min_cumulative_confidence > 0.0
    }

    pub fn new(desc: SlotStepDescC) -> Self {
        Self {
            images: None,
            delivery: Delivery::Normal,
            lora_pack: 0,
            desc,
            ids: Vec::new(),
            mask: Vec::new(),
            use_cached_mask: false,
            depth: 0,
            tree_roots: 0,
            min_confidence: 0.0,
            min_cumulative_confidence: 0.0,
            eos: Vec::new(),
            probabilistic: false,
            chain_reply: false,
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
        let mut vision = Vec::new();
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
            if let Some(images) = &input.images {
                images.append(&mut vision, index as u32, &d);
            }
            for i in 0..d.row_count {
                let position = d.committed_pos + u64::from(i);
                ensure!(position < CONTEXT);
                if position.is_multiple_of(64) {
                    pages.push(PageRefC {
                        id: *self.pages[slot]
                            .get((position / 64) as usize)
                            .context("missing KV page")?,
                        generation: 0,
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
                    reserved: input.lora_pack,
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
        let (_, n, k) = self.gens.run(
            &mut self.backend.group,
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
                vision: &vision,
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
                self.tails[slot].reset();
            } else if self.live && d.op == 3 {
                let start = d.sampler.history_start as usize;
                self.tails[slot].extend(&history[start..start + d.sampler.history_count as usize]);
            } else if self.live && kind != 0 {
                let start = d.token_offset as usize;
                self.tails[slot].extend(&ids[start..start + d.token_count as usize]);
            }
            if matches!(d.op, 1 | 2) {
                self.dspark_ring_stale[slot] = false;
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
                let counts = self.gens.run(
                    &mut self.backend.group,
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
    use crate::dspark::{
        CHAIN_ROWS, DDTREE_VERIFY_KIND, DFLASH2_MAX_K, apply_chain_outcome, build_block_tree_chain,
    };
    crate::timetable::plan();
    let root = input.ids[0];
    let mut d = input.desc;
    // Only tokenizer EOS IDs end this request. Exclude them from the
    // proposed prefix so the last target draw is always pending.
    if !input.eos.contains(&history.eos()) {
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
    d.verify_kind = input.tree_roots;
    let tail = history.apply(&mut d);
    let row = RowC {
        position: d.committed_pos,
        slot_generation: d.slot_generation,
        cache_salt: d.cache_salt,
        reserved: input.lora_pack,
        write_mask: 1,
        grammar_index: HDLAB_NONE,
        parent_row: HDLAB_NONE,
        ..Default::default()
    };
    let mut results = [SlotResultC::default()];
    let mut tokens = [TokenResultC::default(); CHAIN_ROWS as usize];
    // Request proposal log confidence only for filtering. Keep the target
    // sampler's logprob settings intact for verification and fallback.
    let mut proposal = d;
    proposal.sampler.logprobs_requested = u32::from(input.needs_confidence());
    proposal.sampler.logprobs_k = 0;
    let mut stops = Vec::new();
    input.proposal_stops(&mut proposal, &mut stops)?;
    let (_, n, k) = run(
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
        r.slot_error == 0
            && n <= input.depth as usize
            && k == 0
            && r.token_count as usize == n
            && r.new_committed_pos == d.committed_pos
            && r.next_rng_offset == d.sampler.rng_offset
    );
    crate::timetable::plan();
    let proposed = n as u32;
    let is_ddtree = d.verify_kind == DDTREE_VERIFY_KIND;
    let mut candidates = [(0, 1.0); DFLASH2_MAX_K as usize];
    let mut parents = [0u32; DFLASH2_MAX_K as usize];
    let mut node_conf = [1.0_f32; CHAIN_ROWS as usize];
    let mut count = 0;
    let mut previous = 1.0;
    for t in &tokens[..n] {
        ensure!(t.flags == 4 && t.source_row == 0 && (t.token_id as u32) < vocab);
        let id = t.token_id as u32;
        // Never match a terminal child. EOS can only be a pending draw.
        let is_eos = input.eos.contains(&id);
        if is_eos && input.tree_roots == 0 {
            break;
        }
        let confidence = if is_ddtree {
            let parent = u32::try_from(t.rng_offset).context("invalid ddtree parent")?;
            ensure!(parent <= count as u32, "invalid ddtree parent topology");
            parents[count] = parent;
            if !input.needs_confidence() {
                1.0
            } else {
                let current = t.logprob.exp();
                node_conf[count + 1] = current;
                if input.probabilistic {
                    node_conf[parent as usize]
                } else {
                    current
                }
            }
        } else {
            // Fast DSpark proposals report log confidence. A zero threshold
            // preserves the legacy path without a per-token exponential.
            if input.tree_roots & (1 << count) != 0 {
                previous = 1.0;
            }
            input.confidence(t.logprob, &mut previous)
        };
        candidates[count] = (if is_eos { u32::MAX } else { id }, confidence);
        count += 1;
    }
    if count == 0 {
        return Ok(None);
    }
    let Some(mut plan) = build_block_tree_chain(
        d,
        0,
        root,
        &candidates[..count],
        is_ddtree.then_some(&parents[..count]),
        input.min_confidence,
        input.min_cumulative_confidence,
    )?
    else {
        return Ok(None);
    };
    plan.set_lora(input.lora_pack);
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
    let mut scores = [LogprobC::default(); CHAIN_ROWS as usize * 20];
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
    let mut draws: [Draw; CHAIN_ROWS as usize] = std::array::from_fn(|_| Draw {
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

type ChainReplies = Vec<(u64, crate::wire::ChainReply)>;

impl Coordinator<'_> {
    pub(super) fn verify_chains_batched(
        &mut self,
        ep: &Endpoint,
        inputs: &mut [Input],
        depth: u32,
    ) -> Result<(ChainReplies, u32)> {
        let batch = DraftBatch {
            vocab: self.vocab,
            slot_cap: self.verify_slot_cap,
            row_cap: self.verify_row_cap,
            pages: &self.pages,
            cached_mask: &self.cached_mask,
            slots: &mut self.slots,
            tails: &mut self.tails,
        };
        let pending = batch.run_chains_batched(inputs, depth, |step, out| {
            let verify = step.kind == 4;
            let width = step.slots.len();
            let rows = step.rows.len();
            let counts = self.gens.run(&mut self.backend.group, step, out)?;
            if verify {
                ep.record_step(false, width, rows, false);
            }
            Ok(counts)
        })?;
        pending.finish(inputs, |fallback| self.execute(ep, 2, fallback))
    }
}

struct DraftBatch<'a> {
    vocab: u32,
    slot_cap: usize,
    row_cap: usize,
    pages: &'a [Vec<u64>],
    cached_mask: &'a [u32],
    slots: &'a mut [Option<SlotStepDescC>],
    tails: &'a mut [crate::profile::Tail],
}

struct BatchReplies {
    replies: ChainReplies,
    fallback: Vec<usize>,
    accepted: u32,
}

impl BatchReplies {
    fn finish(
        mut self,
        inputs: &mut [Input],
        decode: impl FnOnce(&[Input]) -> Result<Vec<Draw>>,
    ) -> Result<(ChainReplies, u32)> {
        if !self.fallback.is_empty() {
            // Dispatch consumes this pass. Move the requests without copying vocabulary masks.
            let fallback: Vec<_> = self
                .fallback
                .iter()
                .map(|&i| {
                    let desc = inputs[i].desc;
                    std::mem::replace(&mut inputs[i], Input::new(desc))
                })
                .collect();
            let draws = decode(&fallback)?;
            ensure!(draws.len() == fallback.len());
            for (i, draw) in self.fallback.into_iter().zip(draws) {
                self.replies[i].1.push(
                    &draw,
                    draw.top.iter().map(|&(id, score)| (id, score as f32)),
                )?;
            }
        }
        Ok((self.replies, self.accepted))
    }
}

struct Proposal {
    index: usize,
    desc: SlotStepDescC,
    candidates: Vec<(u32, f32)>,
    parents: Option<Vec<u32>>,
}

impl DraftBatch<'_> {
    fn run_chains_batched(
        mut self,
        inputs: &[Input],
        depth: u32,
        mut run: impl FnMut(Step<'_>, Output<'_>) -> Result<(usize, usize, usize)>,
    ) -> Result<BatchReplies> {
        use crate::dspark::{CHAIN_ROWS, DFLASH2_MAX_K};
        ensure!(inputs.len() <= self.slots.len() && (1..=DFLASH2_MAX_K).contains(&depth));
        ensure!(self.slot_cap > 0 && self.row_cap >= CHAIN_ROWS as usize);
        let mut output = BatchReplies {
            replies: inputs
                .iter()
                .map(|input| (input.desc.seq_id, crate::wire::ChainReply::new()))
                .collect(),
            fallback: Vec::new(),
            accepted: 0,
        };
        let proposals = self.propose(inputs, depth, &mut output, &mut run)?;
        let mut remaining = proposals.as_slice();
        while !remaining.is_empty() {
            let width = self.verify_chunk(inputs, remaining, &mut output, &mut run)?;
            remaining = &remaining[width..];
        }
        Ok(output)
    }

    fn propose(
        &self,
        inputs: &[Input],
        depth: u32,
        output: &mut BatchReplies,
        run: &mut impl FnMut(Step<'_>, Output<'_>) -> Result<(usize, usize, usize)>,
    ) -> Result<Vec<Proposal>> {
        let mut verify = Vec::with_capacity(inputs.len());
        for (chunk_index, chunk) in inputs.chunks(self.row_cap).enumerate() {
            crate::timetable::plan();
            let width = chunk.len();
            let mut slots = Vec::with_capacity(width);
            let mut stops = Vec::new();
            let mut ids = Vec::with_capacity(width);
            let mut rows = Vec::with_capacity(width);
            for (s, input) in chunk.iter().enumerate() {
                let mut d = input.desc;
                if !input.eos.contains(&self.tails[d.slot_id as usize].eos()) {
                    d.sampler.stop_flags = 0;
                }
                d.row_start = s as u32;
                d.row_count = 1;
                d.token_offset = s as u32;
                d.token_count = 1;
                d.page_start = 0;
                d.page_count = 0;
                d.draft_k = if input.depth > 0 { depth.min(input.depth) } else { depth };
                d.verify_kind = input.tree_roots;
                d.valid_tail_tokens = d
                    .committed_pos
                    .checked_sub(1)
                    .map_or(0, |n| (n % 64 + 1) as u32);
                d.sampler.logprobs_requested = u32::from(input.needs_confidence());
                d.sampler.logprobs_k = 0;
                input.proposal_stops(&mut d, &mut stops)?;
                slots.push(d);
                ids.push(i32::try_from(input.ids[0])?);
                rows.push(RowC {
                    slot_index: s as u32,
                    token_index: s as u32,
                    position: d.committed_pos,
                    slot_generation: d.slot_generation,
                    cache_salt: d.cache_salt,
                    reserved: input.lora_pack,
                    write_mask: 1,
                    grammar_index: HDLAB_NONE,
                    parent_row: HDLAB_NONE,
                    ..Default::default()
                });
            }
            let mut results = vec![SlotResultC::default(); width];
            let mut tokens = vec![TokenResultC::default(); width * depth as usize];
            let (count, n, k) = run(
                Step {
                    kind: 3,
                    draft_strategy: 8,
                    bucket_rows: width as u32,
                    stops: &stops,
                    slots: &slots,
                    ids: &ids,
                    rows: &rows,
                    ..Default::default()
                },
                Output {
                    slots: &mut results,
                    tokens: &mut tokens,
                    scores: &mut [],
                },
            )?;
            ensure!(count == width && n <= tokens.len() && k == 0);
            let mut used = 0;
            for (s, r) in results.into_iter().enumerate() {
                let index = chunk_index * self.row_cap + s;
                let input = &inputs[index];
                let mut d = slots[s];
                let end = used + r.token_count as usize;
                ensure!(
                    r.slot_error == 0
                        && r.token_count <= d.draft_k
                        && r.token_start as usize == used
                        && end <= n
                        && r.new_committed_pos == d.committed_pos
                        && r.next_rng_offset == d.sampler.rng_offset
                );
                output.replies[index].1.proposed(r.token_count);
                let is_ddtree = d.verify_kind == crate::dspark::DDTREE_VERIFY_KIND;
                let mut cum = 1.0_f32;
                let mut previous = 1.0;
                let mut node_conf = [1.0_f32; crate::dspark::CHAIN_ROWS as usize];
                let mut candidates = Vec::with_capacity(r.token_count as usize);
                let mut parents = is_ddtree.then(|| Vec::with_capacity(r.token_count as usize));
                for t in &tokens[used..end] {
                    let id = t.token_id as u32;
                    ensure!(t.flags == 4 && t.source_row == d.row_start && id < self.vocab);
                    let is_eos = input.eos.contains(&id);
                    if is_eos && input.tree_roots == 0 {
                        break;
                    }
                    let confidence = if is_ddtree {
                        let parent = u32::try_from(t.rng_offset).context("invalid ddtree parent")?;
                        let idx = candidates.len();
                        ensure!(parent <= idx as u32, "invalid ddtree parent topology");
                        parents.as_mut().unwrap().push(parent);
                        if !input.needs_confidence() {
                            1.0
                        } else {
                            let current = t.logprob.exp();
                            node_conf[idx + 1] = current;
                            if input.probabilistic {
                                node_conf[parent as usize]
                            } else {
                                current
                            }
                        }
                    } else {
                        if input.tree_roots & (1 << candidates.len()) != 0 {
                            previous = 1.0;
                        }
                        input.confidence(t.logprob, &mut previous)
                    };
                    ensure!((0.0..=1.0).contains(&confidence));
                    if input.tree_roots == 0
                        && !crate::dspark::accept_confidence(
                            confidence,
                            input.min_confidence,
                            input.min_cumulative_confidence,
                            &mut cum,
                        )
                    {
                        break;
                    }
                    candidates.push((if is_eos { u32::MAX } else { id }, confidence));
                }
                used = end;
                // Restore the target's logprob request before verification.
                d.sampler.stop_start = input.desc.sampler.stop_start;
                d.sampler.stop_count = input.desc.sampler.stop_count;
                d.sampler.logprobs_requested = input.desc.sampler.logprobs_requested;
                d.sampler.logprobs_k = input.desc.sampler.logprobs_k;
                verify.push(Proposal {
                    index,
                    desc: d,
                    candidates,
                    parents,
                });
            }
            ensure!(used == n);
        }

        // Keep empty prefixes as anchor rows unless the whole batch can decode directly.
        if verify.iter().all(|p| p.candidates.is_empty()) {
            output.fallback.extend(0..inputs.len());
            verify.clear();
        }
        Ok(verify)
    }

    fn verify_chunk(
        &mut self,
        inputs: &[Input],
        remaining: &[Proposal],
        output: &mut BatchReplies,
        run: &mut impl FnMut(Step<'_>, Output<'_>) -> Result<(usize, usize, usize)>,
    ) -> Result<usize> {
        use crate::dspark::{
            apply_chain_outcome, build_block_tree_chain_with_anchor, lookahead_page,
        };

        crate::timetable::plan();
        let mut plans = Vec::new();
        let mut slots = Vec::new();
        let mut rows = Vec::new();
        let mut ids = Vec::new();
        let mut words = Vec::new();
        let mut pages = Vec::new();
        let mut masks = Vec::new();
        for proposal in remaining.iter().take(self.slot_cap) {
            if rows.len() + 1 + proposal.candidates.len() > self.row_cap {
                break;
            }
            let input = &inputs[proposal.index];
            let mut d = proposal.desc;
            d.row_start = rows.len() as u32;
            d.token_offset = d.row_start;
            let mut plan = build_block_tree_chain_with_anchor(
                d,
                slots.len() as u32,
                input.ids[0],
                &proposal.candidates,
                proposal.parents.as_deref(),
                input.min_confidence,
                input.min_cumulative_confidence,
            )?;
            plan.set_lora(input.lora_pack);
            plan.slot.page_start = pages.len() as u32;
            if plan.slot.page_count != 0 {
                pages.push(
                    lookahead_page(
                        &self.pages[d.slot_id as usize],
                        d.committed_pos,
                        d.slot_generation,
                    )
                    .context("unreserved verification page")?,
                );
            }
            let mask = if input.use_cached_mask {
                ensure!(!self.cached_mask.is_empty(), "missing cached mask");
                self.cached_mask
            } else {
                input.mask.as_slice()
            };
            if !mask.is_empty() {
                for row in plan.rows.iter_mut() {
                    row.grammar_index = masks.len() as u32;
                }
                masks.push(mask);
            }
            slots.push(plan.slot);
            ids.extend_from_slice(&plan.ids);
            rows.extend_from_slice(&plan.rows);
            words.extend_from_slice(&plan.verify_words);
            plans.push(plan);
        }
        let width = slots.len();
        let mut results = vec![SlotResultC::default(); width];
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
                masks: &masks,
                verify_words: &words,
                pages: &pages,
                ..Default::default()
            },
            Output {
                slots: &mut results,
                tokens: &mut tokens,
                scores: &mut scores,
            },
        )?;
        ensure!(count == width && n <= tokens.len() && k <= scores.len());
        // Rejections compact both output buffers, but source rows stay absolute.
        let mut used = 0;
        let mut used_scores = 0;
        for (s, (plan, r)) in plans.iter().zip(results).enumerate() {
            let index = remaining[s].index;
            let slot = plan.slot.slot_id as usize;
            let end = used + r.token_count as usize;
            ensure!(
                r.slot_error == 0
                    && r.accepted_count <= plan.slot.draft_k
                    && r.token_count == r.accepted_count + 1
                    && r.token_start as usize == used
                    && end <= n
                    && r.pending_index as usize == end - 1
                    && r.finish_reason <= 3
            );
            let mut draws = Vec::with_capacity(r.token_count as usize);
            for (i, t) in tokens[used..end].iter().enumerate() {
                let last = used_scores + t.topk_count as usize;
                ensure!(
                    t.source_row == plan.slot.row_start + i as u32
                        && t.flags
                            == if i + 1 == r.token_count as usize {
                                2
                            } else {
                                1
                            }
                        && t.topk_offset as usize == used_scores
                        && t.topk_count <= 20
                        && last <= k
                        && (t.token_id as u32) < self.vocab
                );
                let top = &scores[used_scores..last];
                ensure!(top.iter().all(|v| (v.token_id as u32) < self.vocab));
                let draw = Draw {
                    token: t.token_id as u32,
                    logprob: t.logprob.into(),
                    next_offset: t.rng_offset,
                    top: Vec::new(),
                };
                output.replies[index]
                    .1
                    .push(&draw, top.iter().map(|v| (v.token_id as u32, v.logprob)))?;
                draws.push(draw);
                used_scores = last;
            }
            used = end;
            let outcome = apply_chain_outcome(plan, &self.tails[slot], r.accepted_count, &draws)?;
            ensure!(
                outcome.advance as usize == outcome.draws.len()
                    && outcome.page_delta <= plan.slot.page_count
                    && outcome.next_rng_offset == r.next_rng_offset
                    && outcome.committed_pos == r.new_committed_pos
                    && r.rollback_token_cursor == r.new_committed_pos
                    && r.state_restore_cursor == r.new_committed_pos
            );
            self.tails[slot] = outcome.tail;
            let mut next = inputs[index].desc;
            next.committed_pos = r.new_committed_pos;
            next.rollback_token_cursor = r.rollback_token_cursor;
            next.state_restore_cursor = r.state_restore_cursor;
            next.sampler.rng_offset = r.next_rng_offset;
            self.slots[slot] = Some(next);
            output.accepted += r.accepted_count;
        }
        ensure!(used == n && used_scores == k);
        Ok(width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_dflash_commits_and_fallbacks_in_request_order() -> Result<()> {
        // The second case hits the slot cap (6+6+6 would fit), then the row
        // cap (6+16). Exercise mixed and all-empty prefixes under both policies.
        for (cumulative, kept, slot_cap, expected) in [
            (false, [15, 5, 5, 0], 4, vec![(4, 29)]),
            (false, [5, 5, 5, 15], 2, vec![(2, 12), (1, 6), (1, 16)]),
            (false, [0, 5, 5, 0], 2, vec![(2, 7), (2, 7)]),
            (false, [0, 5, 5, 0], 4, vec![(4, 14)]),
            (false, [0; 4], 4, vec![]),
            (true, [0, 2, 2, 0], 4, vec![(4, 8)]),
            (true, [0; 4], 4, vec![]),
        ] {
            let mut inputs: Vec<_> = (0..4)
                .map(|i| {
                    let mut input = Input::new(SlotStepDescC {
                        slot_id: 3 - i,
                        seq_id: 100 + u64::from(i),
                        slot_generation: 7,
                        committed_pos: 60,
                        ..Default::default()
                    });
                    input.lora_pack = if i == 0 { 0 } else { i | ((700 + i) << 16) };
                    input.desc.sampler.temperature = 1.0;
                    input.desc.sampler.rng_offset = 30;
                    input.desc.sampler.logprobs_requested = 1;
                    input.desc.sampler.logprobs_k = 2;
                    input.ids.push(10 + i);
                    input.eos.push(63);
                    input.min_confidence = if i % 2 == 0 { 0.0 } else { 0.5 };
                    if cumulative {
                        input.min_confidence = if i == 1 { 0.30 } else { 0.0 };
                        input.min_cumulative_confidence = if kept == [0; 4] || i == 0 || i == 3 {
                            0.60
                        } else {
                            0.20
                        };
                    }
                    input.use_cached_mask = i == 0;
                    if i == 1 {
                        input.mask = vec![11, 12];
                    }
                    input
                })
                .collect();
            let pages: Vec<_> = (0..4).map(|i| vec![i, i + 10]).collect();
            let mut slots = vec![None; 4];
            let mut tails = vec![crate::profile::Tail::default(); 4];
            let mut chunks = Vec::new();
            let mut proposals = 0;
            let all_empty = kept == [0; 4];
            let accepted = [kept[0], kept[1].min(2), 0, 0];
            let pending = DraftBatch {
                vocab: 64,
                slot_cap,
                row_cap: if slot_cap == 4 { 64 } else { 20 },
                pages: &pages,
                cached_mask: &[8, 9],
                slots: &mut slots,
                tails: &mut tails,
            }
            .run_chains_batched(&inputs, 15, |step, out| {
                for row in step.rows {
                    let i = (step.slots[row.slot_index as usize].seq_id - 100) as u32;
                    assert_eq!(row.reserved, if i == 0 { 0 } else { i | ((700 + i) << 16) });
                }
                assert_eq!(step.draft_strategy, 8);
                assert_eq!(step.bucket_rows as usize, step.rows.len());
                assert_eq!(step.ids.len(), step.rows.len());
                if step.kind == 3 {
                    proposals += 1;
                    assert_eq!(step.ids, &[10, 11, 12, 13]);
                    assert_eq!(out.tokens.len(), 60);
                    assert!(out.scores.is_empty());
                } else {
                    assert_eq!(step.kind, 4);
                    chunks.push((step.slots.len(), step.rows.len()));
                    assert_eq!(out.tokens.len(), step.rows.len());
                    assert_eq!(out.scores.len(), step.rows.len() * 20);
                }
                let mut start = 0;
                let mut n = 0;
                let mut k = 0;
                let mut masks = 0;
                let mut pages = 0;
                for (s, d) in step.slots.iter().enumerate() {
                    let i = (d.seq_id - 100) as usize;
                    let r = &mut out.slots[s];
                    assert_eq!(d.row_start, start);
                    assert_eq!(d.token_offset, start);
                    assert_eq!(d.valid_tail_tokens, 60);
                    assert_eq!(step.ids[start as usize], 10 + i as i32);
                    r.token_start = n as u32;
                    if step.kind == 3 {
                        assert_eq!(
                            (d.row_count, d.draft_k, d.page_count, d.verify_kind),
                            (1, 15, 0, 0)
                        );
                        assert_eq!(d.sampler.logprobs_k, 0);
                        assert_eq!(
                            d.sampler.logprobs_requested,
                            u32::from(cumulative || i % 2 == 1)
                        );
                        assert_eq!(
                            (step.rows[s].slot_index, step.rows[s].token_index),
                            (start, start)
                        );
                        r.new_committed_pos = 60;
                        r.next_rng_offset = 30;
                        r.token_count = 15;
                        for j in 0..15 {
                            let t = &mut out.tokens[n];
                            t.source_row = start;
                            t.flags = 4;
                            t.token_id = 20 + j as i32;
                            if cumulative {
                                t.logprob = [0.55_f32, 0.50, 0.45, 0.40][j as usize % 4].ln();
                            } else if j == kept[i] {
                                if i % 2 == 0 {
                                    t.token_id = 63;
                                } else {
                                    t.logprob = -2.0;
                                }
                            }
                            n += 1;
                        }
                        start += 1;
                        continue;
                    }
                    assert_eq!(d.row_count, kept[i] + 1);
                    assert_eq!(d.sampler.logprobs_k, 2);
                    assert_eq!((d.verify_kind, d.draft_k), (1, kept[i]));
                    assert_eq!(
                        (d.page_start, d.page_count),
                        (pages as u32, u32::from(kept[i] >= 4))
                    );
                    if d.page_count != 0 {
                        assert_eq!(step.pages[pages].id, 10 + u64::from(d.slot_id));
                        pages += 1;
                    }
                    let grammar = if i < 2 {
                        assert_eq!(step.masks[masks], if i == 0 { &[8, 9] } else { &[11, 12] });
                        masks += 1;
                        masks as u32 - 1
                    } else {
                        HDLAB_NONE
                    };
                    for j in 0..d.row_count {
                        let idx = start + j;
                        let row = step.rows[idx as usize];
                        assert_eq!(
                            (row.slot_index, row.token_index, row.verify_word_start),
                            (s as u32, idx, idx)
                        );
                        assert_eq!(row.parent_row, if j == 0 { HDLAB_NONE } else { idx - 1 });
                        assert_eq!(row.grammar_index, grammar);
                        assert_eq!(step.verify_words[idx as usize], (1 << (j + 1)) - 1);
                    }
                    r.accepted_count = accepted[i];
                    r.token_count = accepted[i] + 1;
                    r.new_committed_pos = 60 + u64::from(r.token_count);
                    r.rollback_token_cursor = r.new_committed_pos;
                    r.state_restore_cursor = r.new_committed_pos;
                    r.next_rng_offset = 30 + u64::from(r.token_count);
                    for j in 0..r.token_count {
                        let t = &mut out.tokens[n];
                        t.source_row = start + j;
                        t.flags = if j == accepted[i] { 2 } else { 1 };
                        t.token_id = if t.flags == 2 {
                            50 + i as i32
                        } else {
                            20 + j as i32
                        };
                        t.rng_offset = 31 + u64::from(j);
                        t.topk_offset = k as u32;
                        t.topk_count = 2;
                        out.scores[k].token_id = t.token_id;
                        out.scores[k + 1].logprob = -1.5;
                        k += 2;
                        n += 1;
                    }
                    r.pending_index = n as u32 - 1;
                    start += d.row_count;
                }
                assert_eq!(start as usize, step.rows.len());
                Ok((step.slots.len(), n, k))
            })?;
            assert_eq!(proposals, 1);
            assert_eq!(chunks, expected);
            let mut calls = 0;
            let (replies, total) = pending.finish(&mut inputs, |fallback| {
                calls += 1;
                assert_eq!(
                    fallback.iter().map(|f| f.desc.seq_id).collect::<Vec<_>>(),
                    vec![100, 101, 102, 103]
                );
                Ok(fallback
                    .iter()
                    .map(|input| Draw {
                        token: input.ids[0] + 40,
                        logprob: -0.5,
                        next_offset: 31,
                        top: vec![(1, -1.0)],
                    })
                    .collect())
            })?;
            assert_eq!(calls, usize::from(all_empty));
            assert_eq!(total, accepted.iter().sum::<u32>());
            assert_eq!(replies.len(), 4);
            for (i, (id, reply)) in replies.iter().enumerate() {
                assert_eq!(*id, 100 + i as u64);
                assert_eq!(reply.bytes()[0], 15);
                let draws = crate::wire::chain_draws(reply.bytes(), 64, 15)?;
                assert_eq!(draws.len(), accepted[i] as usize + 1);
                let last = draws.last().unwrap();
                assert_eq!(last.token, 50 + i as u32);
                if all_empty {
                    assert_eq!(last.top, [(1, -1.0)]);
                    continue;
                }
                let mut d = slots[3 - i].unwrap();
                assert_eq!(d.committed_pos, 60 + draws.len() as u64);
                assert_eq!(d.sampler.rng_offset, 30 + draws.len() as u64);
                assert_eq!(last.top, [(last.token, 0.0), (0, -1.5)]);
                assert_eq!(
                    tails[3 - i].apply(&mut d).last(),
                    Some(&if accepted[i] == 0 {
                        10 + i as i32
                    } else {
                        19 + accepted[i] as i32
                    })
                );
            }
        }
        Ok(())
    }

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
    fn dspark_sampling_and_adapter_policy() {
        for (pack, with_lora, depth) in [
            (0, false, 6),
            (1, false, 6),
            (1000 << 16, false, 6),
            ((1000 << 16) | 1, false, 0),
            ((1000 << 16) | 1, true, 6),
        ] {
            for (temperature, exact) in [(0.7, false), (0.7, true), (0.0, false)] {
                let mut input = Input::new(SlotStepDescC::default());
                input.depth = 6;
                input.lora_pack = pack;
                input.desc.sampler.temperature = temperature;
                input.configure_draft(false, exact, with_lora);
                assert_eq!(input.depth, depth);
                assert_eq!(
                    input.probabilistic,
                    depth > 0 && temperature > 0.0 && !exact
                );
            }
        }
    }

    #[test]
    fn deepseek_dspark_eos_remains_pending() -> Result<()> {
        let mut input = Input::new(SlotStepDescC {
            committed_pos: 2,
            ..Default::default()
        });
        input.ids.push(9);
        input.eos.push(1);
        input.depth = 5;
        input.desc.sampler.stop_flags = 1;
        input.desc.sampler.remaining_tokens = 32;
        let mut history = crate::profile::Tail::default();
        history.deepseek = true;
        history.extend(&[0, 8]);
        let (reply, next, rows) = run_chain(&input, 32, &[55], &[], &mut history, |s, out| {
            let r = &mut out.slots[0];
            if s.kind == 3 {
                assert_eq!(s.slots[0].sampler.stop_flags, 1);
                r.token_count = 5;
                r.new_committed_pos = 2;
                for (t, id) in out.tokens.iter_mut().zip([10, 1, 12, 13, 14]) {
                    t.flags = 4;
                    t.token_id = id;
                }
                return Ok((1, 5, 0));
            }
            assert_eq!(s.kind, 4);
            assert_eq!(s.ids, &[9, 10]);
            r.token_count = 2;
            r.accepted_count = 1;
            r.pending_index = 1;
            r.new_committed_pos = 4;
            r.rollback_token_cursor = 4;
            r.state_restore_cursor = 4;
            out.tokens[0].flags = 1;
            out.tokens[0].token_id = 10;
            out.tokens[1].flags = 2;
            out.tokens[1].source_row = 1;
            out.tokens[1].token_id = 1;
            Ok((1, 2, 0))
        })?
        .unwrap();
        assert_eq!(
            (reply.proposed_count(), next.committed_pos, rows),
            (5, 4, 2)
        );
        Ok(())
    }

    #[test]
    fn stochastic_pruning_verifies_the_draw_that_triggered_it() -> Result<()> {
        let mut input = Input::new(SlotStepDescC::default());
        input.ids.push(9);
        input.eos.push(31);
        input.depth = 2;
        input.min_confidence = 0.75;
        input.desc.sampler.temperature = 0.7;
        input.configure_draft(false, false, false);
        input.desc.sampler.rng_seed = 42;
        input.desc.sampler.rng_offset = 100;
        input.desc.sampler.remaining_tokens = 4;
        let mut history = crate::profile::Tail::default();
        let result = run_chain(&input, 32, &[55], &[], &mut history, |s, out| {
            let sampler = s.slots[0].sampler;
            assert_eq!(sampler.temperature, 0.7);
            assert_eq!((sampler.rng_seed, sampler.rng_offset), (42, 100));
            let r = &mut out.slots[0];
            if s.kind == 3 {
                assert_eq!(s.stops, &[31]);
                assert_eq!(sampler.stop_count, 1);
                r.token_count = 2;
                r.next_rng_offset = 100;
                for t in &mut out.tokens[..2] {
                    t.flags = 4;
                    t.token_id = 10;
                    t.logprob = 0.5_f32.ln();
                }
                return Ok((1, 2, 0));
            }
            assert_eq!(s.kind, 4);
            assert_eq!(s.ids, &[9, 10]);
            assert_eq!(sampler.stop_count, 0);
            r.token_count = 1;
            r.next_rng_offset = 101;
            r.new_committed_pos = 1;
            r.rollback_token_cursor = 1;
            r.state_restore_cursor = 1;
            out.tokens[0].flags = 2;
            out.tokens[0].token_id = 11;
            out.tokens[0].rng_offset = 101;
            Ok((1, 1, 0))
        })?;
        assert!(result.is_some());
        Ok(())
    }

    #[test]
    fn low_first_confidence_skips_verification() -> Result<()> {
        let mut input = Input::new(SlotStepDescC::default());
        input.ids.push(9);
        input.depth = 2;
        for (per_token, cumulative) in [(0.75, 0.0), (0.0, 0.75)] {
            input.min_confidence = per_token;
            input.min_cumulative_confidence = cumulative;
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
        }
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

    #[test]
    fn ddtree_single_and_batched_non_contiguous_paths() -> Result<()> {
        use crate::{dspark::DDTREE_VERIFY_KIND, profile::Tail};

        // 1) Single-slot DDTree with non-contiguous accepted path [0, 1, 4, 9, 13]
        let parents: [u32; 15] = [0, 1, 2, 1, 3, 0, 3, 5, 4, 6, 7, 8, 9, 11, 13];
        let mut history = Tail::default();
        history.extend(&[7; 62]);
        let mut input = Input::new(SlotStepDescC {
            slot_id: 1,
            committed_pos: 62,
            slot_generation: 19,
            ..Default::default()
        });
        input.desc.sampler.temperature = 0.7;
        input.desc.sampler.rng_offset = 100;
        input.depth = 15;
        input.tree_roots = DDTREE_VERIFY_KIND;
        input.ids.push(9);
        let (reply, next, rows) =
            run_chain(&input, 256, &[55, 66], &[], &mut history, |s, out| {
                let r = &mut out.slots[0];
                if s.kind == 3 {
                    assert_eq!(s.slots[0].verify_kind, DDTREE_VERIFY_KIND);
                    r.new_committed_pos = 62;
                    r.next_rng_offset = 100;
                    r.token_count = 15;
                    for (i, t) in out.tokens[..15].iter_mut().enumerate() {
                        t.flags = 4;
                        t.token_id = 101 + i as i32;
                        t.rng_offset = u64::from(parents[i]);
                    }
                    return Ok((1, 15, 0));
                }
                assert_eq!(s.slots[0].verify_kind, 2);
                assert_eq!(s.rows[7].parent_row, 3);
                assert_eq!(s.rows[8].parent_row, 5);
                assert_eq!(s.rows[13].parent_row, 9);
                assert_eq!(
                    s.verify_words[13],
                    (1 << 0) | (1 << 1) | (1 << 4) | (1 << 9) | (1 << 13)
                );
                // Accept path [0, 1, 4, 9, 13] + pending bonus 200
                let matched = [101, 104, 109, 113, 200];
                r.token_count = matched.len() as u32;
                r.accepted_count = 4;
                r.pending_index = 4;
                r.new_committed_pos = 67;
                r.rollback_token_cursor = 67;
                r.state_restore_cursor = 67;
                r.next_rng_offset = 105;
                for (i, (&tok, t)) in matched.iter().zip(out.tokens.iter_mut()).enumerate() {
                    t.source_row = i as u32;
                    t.flags = if i == 4 { 2 } else { 1 };
                    t.token_id = tok;
                    t.rng_offset = 101 + i as u64;
                }
                Ok((1, 5, 0))
            })?
            .unwrap();
        assert_eq!((rows, next.committed_pos), (16, 67));
        let draws = crate::wire::chain_draws(reply.bytes(), 256, 15)?;
        assert_eq!(draws.iter().map(|d| d.token).collect::<Vec<_>>(), [101, 104, 109, 113, 200]);

        // 2) Multi-slot C=3 mixed-depth batch (k=15 DDTree, k=5 DDTree, k=1 trimmed linear)
        let mut slots = [None, None, None];
        let mut tails = [Tail::default(), Tail::default(), Tail::default()];
        let pages = [vec![10, 11], vec![20, 21], vec![30, 31]];
        let depths = [15u32, 5, 1];
        let mut inputs = Vec::new();
        for i in 0..3 {
            let mut inp = Input::new(SlotStepDescC {
                slot_id: i as u32,
                seq_id: 10 + i as u64,
                committed_pos: 20 + i as u64,
                slot_generation: 1,
                ..Default::default()
            });
            inp.depth = depths[i];
            inp.tree_roots = crate::dspark::trim_tree_roots(DDTREE_VERIFY_KIND, depths[i]);
            inp.ids.push(5 + i as u32);
            inp.chain_reply = true;
            inputs.push(inp);
        }
        assert_eq!(inputs[0].tree_roots, DDTREE_VERIFY_KIND);
        assert_eq!(inputs[1].tree_roots, DDTREE_VERIFY_KIND);
        assert_eq!(inputs[2].tree_roots, 0);

        let batch = DraftBatch {
            slots: &mut slots,
            tails: &mut tails,
            pages: &pages,
            vocab: 256,
            cached_mask: &[],
            slot_cap: 4,
            row_cap: 64,
        };
        let p5: [u32; 5] = [0, 1, 0, 1, 3]; // local 4 -> parent 1, local 5 -> parent 3
        let out = batch.run_chains_batched(&inputs, 15, |s, out| {
            if s.kind == 3 {
                let mut used = 0usize;
                for (idx, (d, r)) in s.slots.iter().zip(out.slots.iter_mut()).enumerate() {
                    r.token_start = used as u32;
                    r.token_count = d.draft_k;
                    r.new_committed_pos = d.committed_pos;
                    r.next_rng_offset = d.sampler.rng_offset;
                    for j in 0..d.draft_k as usize {
                        let t = &mut out.tokens[used + j];
                        t.flags = 4;
                        t.source_row = d.row_start;
                        t.token_id = (idx as i32 + 1) * 50 + j as i32;
                        t.rng_offset = match idx {
                            0 => u64::from(parents[j]),
                            1 => u64::from(p5[j]),
                            _ => d.sampler.rng_offset,
                        };
                    }
                    used += d.draft_k as usize;
                }
                return Ok((3, used, 0));
            }
            assert_eq!(s.slots[0].verify_kind, 2);
            assert_eq!(s.slots[1].verify_kind, 2);
            assert_eq!(s.slots[2].verify_kind, 1);
            let rs1 = s.slots[1].row_start;
            assert_eq!(s.rows[(rs1 + 4) as usize].parent_row, rs1 + 1);
            assert_eq!(s.verify_words[(rs1 + 4) as usize], (1 << 0) | (1 << 1) | (1 << 4));
            assert_eq!(s.rows[(rs1 + 5) as usize].parent_row, rs1 + 3);
            assert_eq!(s.verify_words[(rs1 + 5) as usize], (1 << 0) | (1 << 3) | (1 << 5));
            let mut used = 0usize;
            // Slot 0 accepts [1, 4, 9], Slot 1 accepts [3, 5], Slot 2 accepts [1]
            let seqs: [&[i32]; 3] = [&[50, 53, 58, 200], &[102, 104, 201], &[150, 202]];
            for (idx, (d, r)) in s.slots.iter().zip(out.slots.iter_mut()).enumerate() {
                let seq = seqs[idx];
                r.token_start = used as u32;
                r.token_count = seq.len() as u32;
                r.accepted_count = (seq.len() - 1) as u32;
                r.pending_index = (used + seq.len() - 1) as u32;
                r.new_committed_pos = d.committed_pos + seq.len() as u64;
                r.rollback_token_cursor = r.new_committed_pos;
                r.state_restore_cursor = r.new_committed_pos;
                r.next_rng_offset = d.sampler.rng_offset;
                for (i, &tok) in seq.iter().enumerate() {
                    let t = &mut out.tokens[used + i];
                    t.source_row = d.row_start + i as u32;
                    t.flags = if i + 1 == seq.len() { 2 } else { 1 };
                    t.token_id = tok;
                    t.rng_offset = d.sampler.rng_offset;
                }
                used += seq.len();
            }
            Ok((3, used, 0))
        })?;
        assert_eq!(out.accepted, 3 + 2 + 1);
        assert_eq!(slots[0].unwrap().committed_pos, 24);
        assert_eq!(slots[1].unwrap().committed_pos, 24);
        assert_eq!(slots[2].unwrap().committed_pos, 24);
        Ok(())
    }
}
