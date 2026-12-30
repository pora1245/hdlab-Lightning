//! CPU proposals. A match never grants permission to commit a token.
use anyhow::{Result, ensure};
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

// A state carries a transition map. Retain 16K..32K recent tokens per
// lease and amortize rebuilding over at least WINDOW appends.
const WINDOW: usize = 16_384;
const INDEX_SIZE: usize = 2 * WINDOW;

fn bucket(gram: &[u32]) -> usize {
    let mut hash = DefaultHasher::new();
    gram.hash(&mut hash);
    hash.finish() as usize % INDEX_SIZE
}

#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub tokens: Vec<u32>,
    pub confidence: f32,
    pub copy: bool,
    pub match_len: usize,
}
fn matched(ids: &[u32], len: usize) -> Proposal {
    Proposal {
        tokens: ids.to_vec(),
        match_len: len,
        confidence: len as f32 / (len as f32 + 1.),
        copy: false,
    }
}

pub struct PromptLookup {
    min_ngram: usize,
    max_ngram: usize,
    max_draft_k: usize,
    latest: Vec<Vec<u32>>,
}
impl PromptLookup {
    pub fn new(min_ngram: usize, max_ngram: usize, max_draft_k: usize) -> Result<Self> {
        ensure!(
            (2..=5).contains(&min_ngram) && (min_ngram..=8).contains(&max_ngram) && max_draft_k > 0,
            "invalid prompt lookup bounds"
        );
        Ok(Self {
            min_ngram,
            max_ngram,
            max_draft_k,
            latest: (min_ngram..=max_ngram)
                .map(|_| vec![0; INDEX_SIZE])
                .collect(),
        })
    }
    /// One-shot query for an unindexed slice. Live leases incrementally
    /// append each token and call indexed() directly.
    pub fn propose(&self, h: &[u32]) -> Option<Proposal> {
        let h = &h[h.len().saturating_sub(INDEX_SIZE)..];
        let mut lookup = Self::new(self.min_ngram, self.max_ngram, self.max_draft_k).ok()?;
        for end in 1..=h.len() {
            lookup.append(&h[..end]);
        }
        lookup.indexed(h)
    }
    // Index only suffixes for which a following token is available.
    fn append(&mut self, h: &[u32]) {
        let end = h.len() - 1;
        for n in self.min_ngram..=self.max_ngram.min(end) {
            self.latest[n - self.min_ngram][bucket(&h[end - n..end])] = end as u32;
        }
    }
    fn indexed(&self, h: &[u32]) -> Option<Proposal> {
        for n in (self.min_ngram..=self.max_ngram.min(h.len().saturating_sub(1))).rev() {
            let suffix = &h[h.len() - n..];
            let end = self.latest[n - self.min_ngram][bucket(suffix)] as usize;
            if end >= n && &h[end - n..end] == suffix {
                return Some(matched(
                    &h[end..h.len().min(end.saturating_add(self.max_draft_k))],
                    n,
                ));
            }
        }
        None
    }
}

#[derive(Clone, Default)]
struct State {
    len: usize,
    link: Option<usize>,
    end: usize,
    next: HashMap<u32, usize>,
}
/// Online suffix automaton. The suffix link of the unique full string
/// represents its longest repeated suffix. Clones retain the earlier end.
pub struct SuffixAutomaton {
    states: Vec<State>,
    last: usize,
    history: Vec<u32>,
}
impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self {
            states: vec![State::default()],
            last: 0,
            history: Vec::new(),
        }
    }
}
impl SuffixAutomaton {
    pub fn push(&mut self, t: u32) {
        if self.history.len() == 2 * WINDOW {
            let history = std::mem::take(&mut self.history);
            self.states.truncate(1);
            self.states[0].next.clear();
            self.last = 0;
            for &id in &history[WINDOW..] {
                self.push(id);
            }
        }
        self.history.push(t);
        let s = &mut self.states;
        let cur = s.len();
        s.push(State {
            len: self.history.len(),
            end: self.history.len(),
            link: Some(0),
            ..State::default()
        });
        let mut node = Some(self.last);
        self.last = cur;
        while let Some(p) = node {
            if let Some(&q) = s[p].next.get(&t) {
                if s[p].len + 1 == s[q].len {
                    s[cur].link = Some(q);
                } else {
                    let clone = s.len();
                    s.push(State {
                        len: s[p].len + 1,
                        ..s[q].clone()
                    });
                    s[q].link = Some(clone);
                    s[cur].link = Some(clone);
                    while let Some(i) = node {
                        if s[i].next.get(&t) != Some(&q) {
                            break;
                        }
                        s[i].next.insert(t, clone);
                        node = s[i].link;
                    }
                }
                break;
            }
            s[p].next.insert(t, cur);
            node = s[p].link;
        }
    }
    pub fn propose(&self, k: usize, corpus: Option<&CorpusTree>) -> Option<Proposal> {
        let node = &self.states[self.states[self.last].link?];
        let alt = corpus.and_then(|c| c.propose(&self.history, k));
        if node.len < 2 || k == 0 {
            return alt;
        }
        let rest = &self.history[node.end..];
        let local = matched(&rest[..k.min(rest.len())], node.len);
        Some(
            alt.filter(|a| a.confidence > local.confidence)
                .unwrap_or(local),
        )
    }
}

/// Optional read-only corpus at inference. Count every context up to the
/// chosen order and break frequency ties by the smaller token ID.
#[derive(Default)]
pub struct CorpusTree {
    counts: HashMap<Vec<u32>, HashMap<u32, u64>>,
    order: usize,
}
impl CorpusTree {
    pub fn insert(&mut self, doc: &[u32], order: usize) {
        self.order = self.order.max(order.min(doc.len()));
        for (i, &t) in doc.iter().enumerate() {
            for n in 1..=order.min(i) {
                *self
                    .counts
                    .entry(doc[i - n..i].to_vec())
                    .or_default()
                    .entry(t)
                    .or_default() += 1;
            }
        }
    }
    fn propose(&self, h: &[u32], k: usize) -> Option<Proposal> {
        let mut ctx = h[h.len().saturating_sub(self.order)..].to_vec();
        let start = ctx.len();
        let mut confidence = 0.;
        let mut match_len = 0;
        for _ in 0..k {
            let Some((n, counts)) = (1..=ctx.len().min(self.order))
                .rev()
                .find_map(|n| self.counts.get(&ctx[ctx.len() - n..]).map(|c| (n, c)))
            else {
                break;
            };
            let (&t, &count) = counts
                .iter()
                .max_by_key(|&(&id, &count)| (count, std::cmp::Reverse(id)))?;
            if ctx.len() == start {
                match_len = n;
                confidence = count as f32 / (counts.values().sum::<u64>() as f32 + 1. / n as f32);
            }
            ctx.push(t);
        }
        (ctx.len() > start).then(|| Proposal {
            tokens: ctx.split_off(start),
            match_len,
            confidence,
            copy: false,
        })
    }
}

#[derive(Default, Clone)]
struct Edges {
    key: Option<(Option<u32>, u32)>,
    ids: [u32; 4],
    len: usize,
}
/// Fixed-size direct mapped table. Collisions evict an entire context,
/// never alias two contexts. Each entry retains up to four alternatives.
pub struct TokenRecycler {
    table: Box<[Edges]>,
}
impl TokenRecycler {
    pub fn new(entries: usize) -> Self {
        Self {
            table: vec![Edges::default(); entries.max(2)].into_boxed_slice(),
        }
    }
    fn index(&self, key: (Option<u32>, u32)) -> usize {
        let hash = key.0.unwrap_or_default().wrapping_mul(0x9e3779b1) ^ key.1;
        (hash as usize % (self.table.len() / 2)) * 2 + usize::from(key.0.is_some())
    }
    pub fn record(&mut self, history: &[u32], top: &[u32]) {
        let Some((&last, before)) = history.split_last() else {
            return;
        };
        for prev in [None, before.last().copied()]
            .into_iter()
            .take(1 + usize::from(!before.is_empty()))
        {
            let key = (prev, last);
            let idx = self.index(key);
            let e = &mut self.table[idx];
            let old = e.clone();
            e.key = Some(key);
            e.len = 0;
            let retained = if old.key == Some(key) { old.len } else { 0 };
            for &id in top.iter().chain(&old.ids[..retained]) {
                if !e.ids[..e.len].contains(&id) {
                    e.ids[e.len] = id;
                    e.len += 1;
                }
                if e.len == 4 {
                    break;
                }
            }
        }
    }
    pub fn propose(&self, h: &[u32], k: usize) -> Option<Proposal> {
        let mut ctx = h[h.len().saturating_sub(2)..].to_vec();
        let start = ctx.len();
        for _ in 0..k {
            let (&last, before) = ctx.split_last()?;
            let next = [before.last().copied(), None].into_iter().find_map(|prev| {
                let key = (prev, last);
                let e = &self.table[self.index(key)];
                (e.key == Some(key))
                    .then(|| {
                        e.ids[..e.len]
                            .iter()
                            .copied()
                            .find(|id| !ctx[start..].contains(id))
                    })
                    .flatten()
            });
            let Some(id) = next else { break };
            ctx.push(id);
        }
        (ctx.len() > start).then(|| matched(&ctx[start..], 1))
    }
}

/// Retain four recent eligible continuations per hash bucket. Always
/// check the actual tokens, so collisions can evict but never forge a hit.
pub struct CopyVerifierDetector {
    ends: Vec<[u32; 4]>,
}
impl Default for CopyVerifierDetector {
    fn default() -> Self {
        Self {
            ends: vec![[0; 4]; INDEX_SIZE],
        }
    }
}
impl CopyVerifierDetector {
    /// One-shot query. NoLearnDraftCascade retains the index across rounds.
    pub fn detect(h: &[u32], cap: usize) -> Option<Proposal> {
        let h = &h[h.len().saturating_sub(INDEX_SIZE)..];
        let mut detector = Self::default();
        for end in 63..=h.len() {
            detector.append(&h[..end]);
        }
        detector.indexed(h, cap)
    }
    fn append(&mut self, h: &[u32]) {
        // Only insert when 31 tokens precede the current 16-token seed.
        if h.len() >= 16 + 31 + 16 {
            let end = h.len() - 16 - 31;
            let entries = &mut self.ends[bucket(&h[end - 16..end])];
            entries.rotate_right(1);
            entries[0] = end as u32;
        }
    }
    fn indexed(&self, h: &[u32], cap: usize) -> Option<Proposal> {
        if cap < 31 || h.len() < 16 {
            return None;
        }
        // Require three exact repeated columns and at least 16 tokens of evidence.
        for stride in 1..=64.min(h.len() / 3) {
            let span = (3 * stride).max(16);
            let tail = &h[h.len() - span..];
            if tail[stride..] == tail[..span - stride] {
                let k = if cap >= 63 { 63 } else { 31 };
                return Some(Proposal {
                    tokens: h[h.len() - stride..]
                        .iter()
                        .copied()
                        .cycle()
                        .take(k)
                        .collect(),
                    match_len: span,
                    confidence: 0.995,
                    copy: true,
                });
            }
        }
        // An edit may rejoin an earlier span. Require a unique continuation
        // after an exact splice, entirely before the current matching suffix.
        let (source, seed) = h.split_at(h.len() - 16);
        let mut continuation: Option<&[u32]> = None;
        for &end in &self.ends[bucket(seed)] {
            let end = end as usize;
            if end < 16 || &source[end - 16..end] != seed {
                continue;
            }
            let rest = &source[end..];
            continuation = Some(if let Some(prev) = continuation {
                let common = prev.iter().zip(rest).take_while(|(a, b)| a == b).count();
                &prev[..common]
            } else {
                &rest[..rest.len().min(cap).min(63)]
            });
        }
        let tokens = continuation?;
        let k = match tokens.len() {
            63.. => 63,
            31.. => 31,
            _ => return None,
        };
        Some(Proposal {
            tokens: tokens[..k].to_vec(),
            confidence: 0.99,
            copy: true,
            match_len: 16,
        })
    }
}

#[derive(Default)]
pub struct CalibratedConfidence {
    bins: [(u64, u64); 16],
}
impl CalibratedConfidence {
    fn bin(c: f32) -> usize {
        ((c * 16.) as usize).min(15)
    }
    pub fn observe(&mut self, confidence: &[f32], accepted: usize) {
        for (i, &c) in confidence
            .iter()
            .take(accepted.saturating_add(1))
            .enumerate()
        {
            let (hits, total) = &mut self.bins[Self::bin(c)];
            if *total >= 64 {
                *hits /= 2;
                *total /= 2;
            }
            *hits += u64::from(i < accepted);
            *total += 1;
        }
    }
    pub fn survival(&self, confidence: &[f32]) -> Vec<f64> {
        let mut survival = 1.;
        confidence
            .iter()
            .map(|&c| {
                let (hits, total) = self.bins[Self::bin(c)];
                // Two prior observations keep cold bins usable.
                survival *= (hits as f64 + 2. * f64::from(c.clamp(0., 1.))) / (total as f64 + 2.);
                survival
            })
            .collect()
    }
}

pub struct NoLearnDraftCascade {
    copy: Option<CopyVerifierDetector>,
    suffix: Option<SuffixAutomaton>,
    prompt_corpus: Option<std::cell::OnceCell<CorpusTree>>,
    lookup: Option<PromptLookup>,
    recycler: Option<TokenRecycler>,
    history: Vec<u32>,
}
impl NoLearnDraftCascade {
    pub fn new(p: &crate::planner::Profile) -> Self {
        Self {
            copy: p.copy_verify.then(CopyVerifierDetector::default),
            suffix: p.suffix_draft.then(SuffixAutomaton::default),
            prompt_corpus: (p.suffix_draft && p.prompt_lookup).then(std::cell::OnceCell::new),
            // The SAM already finds every repeated suffix in this window.
            lookup: (p.prompt_lookup && !p.suffix_draft)
                .then(|| PromptLookup::new(2, 8, p.draft_max_k as usize).expect("validated depth")),
            recycler: p.token_recycle.then(|| TokenRecycler::new(4096)),
            history: Vec::new(),
        }
    }
    fn history(&self) -> &[u32] {
        self.suffix.as_ref().map_or(&self.history, |s| &s.history)
    }
    pub fn push(&mut self, t: u32) {
        if let Some(r) = &mut self.recycler {
            let h = self.suffix.as_ref().map_or(&self.history, |s| &s.history);
            r.record(h, &[t]);
        }
        let rebuild = self.history().len() == 2 * WINDOW;
        let h = if let Some(s) = &mut self.suffix {
            s.push(t);
            &s.history
        } else if self.lookup.is_some() || self.copy.is_some() {
            if rebuild {
                self.history.drain(..WINDOW);
            }
            self.history.push(t);
            &self.history
        } else {
            if self.recycler.is_some() {
                if self.history.len() == 2 {
                    self.history.remove(0);
                }
                self.history.push(t);
            }
            return;
        };
        if rebuild {
            if let Some(copy) = &mut self.copy {
                copy.ends.fill([0; 4]);
            }
            if let Some(lookup) = &mut self.lookup {
                for positions in &mut lookup.latest {
                    positions.fill(0);
                }
            }
        }
        for end in (if rebuild { 1 } else { h.len() })..=h.len() {
            if let Some(copy) = &mut self.copy {
                copy.append(&h[..end]);
            }
            if let Some(lookup) = &mut self.lookup {
                lookup.append(&h[..end]);
            }
        }
    }
    pub fn rejected(&mut self, top: &[u32]) {
        if let Some(r) = &mut self.recycler {
            r.record(
                self.suffix.as_ref().map_or(&self.history, |s| &s.history),
                top,
            );
        }
    }
    pub fn propose(
        &self,
        cap: usize,
        copy_cap: usize,
        corpus: Option<&CorpusTree>,
    ) -> Option<Proposal> {
        self.propose_before_stop(cap, copy_cap, corpus, &[])
    }
    pub fn propose_before_stop(
        &self,
        cap: usize,
        copy_cap: usize,
        corpus: Option<&CorpusTree>,
        stops: &[u32],
    ) -> Option<Proposal> {
        let h = self.history();
        let truncate = |mut p: Proposal| {
            if let Some(n) = p.tokens.iter().position(|id| stops.contains(id)) {
                p.tokens.truncate(n);
            }
            if p.copy {
                if p.tokens.len() < 31 {
                    return None;
                }
                if p.tokens.len() < 63 {
                    p.tokens.truncate(31);
                }
            } else {
                p.tokens.truncate(cap);
            }
            (!p.tokens.is_empty()).then_some(p)
        };
        self.copy
            .as_ref()
            .and_then(|copy| copy.indexed(h, copy_cap))
            .and_then(truncate)
            .or_else(|| {
                let suffix = self.suffix.as_ref()?;
                // With both matchers enabled, use the end of this request's
                // prompt as a small, lease-local frequency prior. Build once.
                let corpus = corpus.or_else(|| {
                    Some(self.prompt_corpus.as_ref()?.get_or_init(|| {
                        let mut tree = CorpusTree::default();
                        tree.insert(&h[h.len().saturating_sub(512)..], 4);
                        tree
                    }))
                });
                suffix.propose(cap, corpus).and_then(truncate)
            })
            .or_else(|| self.lookup.as_ref()?.indexed(h).and_then(truncate))
            .or_else(|| self.recycler.as_ref()?.propose(h, cap).and_then(truncate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn longest_before_latest() {
        let l = PromptLookup::new(2, 8, 2).unwrap();
        assert_eq!(
            l.propose(&[1, 2, 3, 4, 5, 2, 3, 8, 1, 2, 3])
                .unwrap()
                .tokens,
            [4, 5]
        );
        assert!(PromptLookup::new(1, 8, 3).is_err());
        assert!(l.propose(&[1, 2]).is_none());
    }
    #[test]
    fn online_suffix_and_frequency() {
        let mut sam = SuffixAutomaton::default();
        for t in [1, 2, 2, 1, 2, 3, 1, 2, 2] {
            sam.push(t)
        }
        let p = sam.propose(3, None).unwrap();
        assert_eq!(p.tokens, [1, 2, 3]);
        assert_eq!(p.confidence, 0.75);
        let mut corpus = CorpusTree::default();
        for t in [4, 5, 5] {
            corpus.insert(&[1, 2, t], 2);
        }
        assert_eq!(corpus.propose(&[1, 2], 1).unwrap().tokens, [5]);
        assert!(sam.states.len() <= 2 * sam.history.len());
    }
    #[test]
    fn bounded_recycling() {
        let mut r = TokenRecycler::new(32);
        r.record(&[1, 2], &[3, 4]);
        r.record(&[9, 2], &[5]);
        assert_eq!(r.propose(&[1, 2], 1).unwrap().tokens, [3]);
        assert_eq!(r.propose(&[2], 1).unwrap().tokens, [5]);
        for i in 0..10000 {
            r.record(&[i], &[i + 1]);
        }
        assert_eq!(r.table.len(), 32);
    }
    #[test]
    fn copy_requires_exact_evidence() {
        let mut h: Vec<_> = (0..100).chain(0..16).collect();
        assert_eq!(
            CopyVerifierDetector::detect(&h, 63).unwrap().tokens,
            (16..79).collect::<Vec<_>>()
        );
        h.pop();
        assert!(CopyVerifierDetector::detect(&h, 63).is_none());
        let cycle = [1, 2, 3].repeat(6);
        assert_eq!(
            CopyVerifierDetector::detect(&cycle, 45)
                .unwrap()
                .tokens
                .len(),
            31
        );
        assert!(CopyVerifierDetector::detect(&cycle, 30).is_none());
    }
    #[test]
    fn calibration_censors_unseen_tail() {
        let mut c = CalibratedConfidence::default();
        c.observe(&[0.9, 0.5, 0.2, 0.2], 1);
        assert_eq!(c.bins[3], (0, 0));
        assert_eq!(c.bins[8], (0, 1));
        let s = c.survival(&[0.5, 0.5]);
        assert!((s[1] - 1. / 9.).abs() < 1e-8);
        c.observe(&[0.5; 2], 2);
        assert_eq!(c.bins[8], (2, 3));
    }
}

#[test]
fn cascade_chooses_copy_then_suffix_then_prompt_then_recycle() {
    let mut p = crate::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq20_tp2.toml"
    ))
    .unwrap();
    p.prompt_lookup = true;
    p.token_recycle = true;
    p.suffix_draft = true;
    p.copy_verify = true;
    let mut s = NoLearnDraftCascade::new(&p);
    for t in [1, 2, 3].repeat(6) {
        s.push(t);
    }
    assert!(s.propose(3, 63, None).unwrap().copy);
    assert!(!s.propose(3, 15, None).unwrap().copy);
    s.push(4);
    s.rejected(&[9, 10, 11]);
    assert_eq!(s.propose(2, 15, None).unwrap().tokens[0], 9);
    p.suffix_draft = false;
    let mut s = NoLearnDraftCascade::new(&p);
    for t in [1, 2, 3, 4, 1, 2] {
        s.push(t);
    }
    s.rejected(&[8]);
    assert_eq!(s.propose(2, 15, None).unwrap().tokens, [3, 4]);
}

#[test]
fn bounded_long_history_and_indexed_misses() {
    let mut p = crate::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq20_tp2.toml"
    ))
    .unwrap();
    p.copy_verify = true;
    p.prompt_lookup = true;
    for suffix in [true, false] {
        p.suffix_draft = suffix;
        let mut cascade = NoLearnDraftCascade::new(&p);
        for id in 0..200_000 {
            cascade.push(id);
        }
        assert!((WINDOW..=2 * WINDOW).contains(&cascade.history().len()));
        assert_eq!(cascade.copy.as_ref().unwrap().ends.len(), INDEX_SIZE);
        assert_eq!(cascade.lookup.is_none(), suffix);
        if let Some(sam) = &cascade.suffix {
            assert!(sam.states.len() <= 4 * WINDOW);
        }
        // Exercise repeated misses without imposing a machine-specific timeout.
        for _ in 0..1024 {
            assert!(cascade.propose(5, 63, None).is_none());
        }
        for id in 199_900..199_916 {
            cascade.push(id);
        }
        assert_eq!(
            cascade.propose(5, 63, None).unwrap().tokens,
            (199_916..199_979).collect::<Vec<_>>()
        );
        let fallback = cascade
            .propose_before_stop(5, 63, None, &[199_920])
            .unwrap();
        assert!(!fallback.copy);
        assert_eq!(fallback.tokens, [199_916, 199_917, 199_918, 199_919]);
    }
}

#[test]
fn copy_uses_common_prefix_and_skips_short_occurrences() {
    let h = (0..100)
        .chain(0..16)
        .chain([111, 112])
        .chain(0..16)
        .collect::<Vec<_>>();
    assert_eq!(
        CopyVerifierDetector::detect(&h, 63).unwrap().tokens.len(),
        63
    );
    for (end, expected) in [(46, None), (47, Some(31)), (60, Some(31)), (79, Some(63))] {
        let h = (0..100)
            .chain(0..end)
            .chain([111; 32])
            .chain(0..16)
            .collect::<Vec<_>>();
        assert_eq!(
            CopyVerifierDetector::detect(&h, 63).map(|p| p.tokens.len()),
            expected
        );
    }
}

#[test]
fn calibration_tracks_domain_shift() {
    let mut c = CalibratedConfidence::default();
    for _ in 0..1000 {
        c.observe(&[0.75], 1);
    }
    assert!(c.survival(&[0.75])[0] > 0.95);
    for _ in 0..96 {
        c.observe(&[0.75], 0);
    }
    assert!(c.bins[12].1 <= 64);
    assert!(c.survival(&[0.75])[0] < 0.2);
}
