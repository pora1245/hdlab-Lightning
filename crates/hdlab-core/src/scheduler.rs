use crate::state::{BundleHeader, PageLayout};
use anyhow::{Context, Result, ensure};
use hdlab_sys::CopyBlockOp;
use serde::Deserialize;
use std::collections::{HashMap, VecDeque};

pub const LONG_CONTEXT_TOKENS: u64 = 30_000;

/// Threshold above which `min_free_kv_pct_long_ctx` applies (default `30_000`,
/// override via `HDLAB_LONG_CONTEXT_TOKENS` or profile `long_context_tokens`).
pub fn long_context_tokens() -> u64 {
    std::env::var("HDLAB_LONG_CONTEXT_TOKENS")
        .ok()
        .and_then(|raw| crate::planner::parse_kv_tokens(&raw).ok())
        .filter(|&v| v >= 64)
        .unwrap_or(LONG_CONTEXT_TOKENS)
}

#[derive(Clone, Copy, Debug, Deserialize, serde::Serialize)]
#[serde(default)]
pub struct KvWatermarks {
    pub min_free_kv_pct_new: u8,
    pub min_free_kv_pct_long_ctx: u8,
}
impl Default for KvWatermarks {
    fn default() -> Self {
        Self {
            min_free_kv_pct_new: 20,
            min_free_kv_pct_long_ctx: 5,
        }
    }
}
impl KvWatermarks {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.min_free_kv_pct_long_ctx <= self.min_free_kv_pct_new
                && self.min_free_kv_pct_new <= 100,
            "expected 0 <= long-context watermark <= new-request watermark <= 100"
        );
        Ok(())
    }
}

/// Unused slots form an implicit range. Only recycled IDs need storage.
#[derive(Debug)]
struct FreeList {
    free: u64,
    next_local: u64,
    recycled: std::collections::BTreeSet<u64>,
}
impl FreeList {
    fn next(&self, owner: u8, degree: u8) -> Option<u64> {
        (self.free > 0).then(|| {
            self.recycled
                .first()
                .copied()
                .unwrap_or_else(|| self.next_local * u64::from(degree) + u64::from(owner))
        })
    }
    fn take(&mut self, owner: u8, degree: u8) -> Option<u64> {
        let id = self.next(owner, degree)?;
        self.free -= 1;
        if self.recycled.pop_first().is_none() {
            self.next_local += 1;
        }
        Some(id)
    }
}

/// Reservations include private output capacity. Forks share only committed
/// pages and a failed reservation never consumes a partial path.
#[derive(Debug)]
pub struct KvAdmission {
    total: u64,
    free: u64,
    high: u64,
    low: u64,
    long_ctx_tokens: u64,
    paused: bool,
    reclaimable_pages: u64,
    layout: PageLayout,
    header: Option<BundleHeader>,
    owners: Vec<FreeList>,
    leases: HashMap<u64, Reservation>,
    // Most pages are private. Count only references beyond the first.
    shared: HashMap<u64, usize>,
}
#[derive(Debug)]
struct Reservation {
    position: u64,
    root_parity: u8,
    pages: Vec<u64>,
}
impl KvAdmission {
    pub fn new(total: u64, limits: KvWatermarks) -> Result<Self> {
        Self::build(total, limits, None)
    }
    pub fn for_layout(total: u64, limits: KvWatermarks, header: BundleHeader) -> Result<Self> {
        Self::build(total, limits, Some(header))
    }
    fn build(total: u64, limits: KvWatermarks, header: Option<BundleHeader>) -> Result<Self> {
        limits.validate()?;
        ensure!(total > 0, "empty KV pool");
        let layout = PageLayout::new(header.map_or(1, BundleHeader::cp_kv_degree))?;
        let degree = u64::from(layout.degree());
        let owners = (0..degree)
            .map(|r| FreeList {
                free: total / degree + u64::from(r < total % degree),
                next_local: 0,
                recycled: Default::default(),
            })
            .collect();
        let pages = |pct: u8| (u128::from(total) * u128::from(pct)).div_ceil(100) as u64;
        Ok(Self {
            total,
            free: total,
            high: pages(limits.min_free_kv_pct_new),
            low: pages(limits.min_free_kv_pct_long_ctx),
            long_ctx_tokens: long_context_tokens(),
            paused: false,
            reclaimable_pages: 0,
            layout,
            header,
            owners,
            leases: HashMap::new(),
            shared: HashMap::new(),
        })
    }

    pub fn high(&self) -> u64 {
        self.high
    }
    pub fn low(&self) -> u64 {
        self.low
    }
    pub fn effective_free_pages(&self) -> u64 {
        self.free
            .saturating_add(self.reclaimable_pages)
            .min(self.total)
    }
    pub fn effective_free_ratio(&self) -> f64 {
        self.effective_free_pages() as f64 / self.total as f64
    }
    pub fn set_reclaimable_pages(&mut self, n: u64) {
        self.reclaimable_pages = n;
    }
    pub fn refresh_paused(&mut self) {
        if self.effective_free_pages() >= self.high {
            self.paused = false
        }
    }
    pub fn paused(&self) -> bool {
        self.paused
    }
    pub fn needs_page(&self, id: u64) -> Result<bool> {
        let l = self.leases.get(&id).context("missing KV lease")?;
        Ok(l.position == l.pages.len() as u64 * 64)
    }
    pub fn page_holder_count(&self, page: u64) -> usize {
        if let Some(n) = self.shared.get(&page) {
            return n + 1;
        }
        let l = &self.owners[self.layout.page_owner_rank(page) as usize];
        usize::from(
            page / u64::from(self.layout.degree()) < l.next_local && !l.recycled.contains(&page),
        )
    }
    pub fn retain_pages(&mut self, pages: &[u64]) {
        for &p in pages {
            *self.shared.entry(p).or_default() += 1
        }
    }
    pub fn release_retained_pages(&mut self, pages: &[u64]) {
        for &p in pages {
            self.release_page(p)
        }
        self.refresh_paused()
    }
    /// A temporary contiguous device buffer below the streaming tail.
    /// Fall back without displacing any text leases or crossing the low watermark.
    pub fn vision_cache_pages(&mut self, count: usize, limit: u64) -> Result<Vec<u64>> {
        ensure!(count > 0 && self.layout.degree() == 1);
        let Some(pages) = self.alloc_exclusive_pages_above_floor(count, 0, self.low)? else {
            return Ok(Vec::new());
        };
        let last = pages[count - 1];
        if last >= limit || last - pages[0] + 1 != count as u64 {
            self.release_retained_pages(&pages);
            return Ok(Vec::new());
        }
        Ok(pages)
    }
    pub fn alloc_exclusive_pages(&mut self, count: usize, owner: u8) -> Result<Option<Vec<u64>>> {
        self.alloc_exclusive_pages_above_floor(count, owner, 0)
    }
    pub fn alloc_exclusive_pages_above_floor(
        &mut self,
        count: usize,
        owner: u8,
        floor: u64,
    ) -> Result<Option<Vec<u64>>> {
        let list = self
            .owners
            .get_mut(owner as usize)
            .context("invalid owner")?;
        if count as u64 > list.free || self.free - (count as u64) < floor {
            return Ok(None);
        }
        let mut pages = Vec::new();
        pages.try_reserve_exact(count)?;
        for _ in 0..count {
            pages.push(list.take(owner, self.layout.degree()).unwrap())
        }
        self.free -= count as u64;
        Ok(Some(pages))
    }
    /// A shared VRAM prefix retains its original root even when the new
    /// sequence would have started on a different KV rank.
    pub fn reserve_cached_prefix(
        &mut self,
        id: u64,
        prompt: u64,
        output: u64,
        shared: &[u64],
    ) -> Result<bool> {
        let root = self
            .layout
            .page_owner_rank(shared.first().copied().unwrap_or(id));
        self.reserve_vram_restored(id, prompt, output, shared, None, root)
    }

    /// On success ownership of an optional preallocated private tail transfers to the lease.
    pub fn reserve_vram_restored(
        &mut self,
        id: u64,
        prompt: u64,
        output: u64,
        shared_prefix_pages: &[u64],
        new_tail: Option<u64>,
        root_parity: u8,
    ) -> Result<bool> {
        let mut pages = shared_prefix_pages.to_vec();
        pages.extend(new_tail);
        ensure!(
            root_parity < self.layout.degree()
                && shared_prefix_pages.len() as u64 <= prompt / 64
                && pages.len() as u64 <= prompt.div_ceil(64)
        );
        let mut unique = std::collections::HashSet::new();
        let mut owner = root_parity;
        for &p in &pages {
            ensure!(
                self.layout.page_owner_rank(p) == owner
                    && unique.insert(p)
                    && self.page_holder_count(p) > 0
            );
            owner = self.layout.child_owner(p);
        }
        if let Some(t) = new_tail {
            ensure!(self.page_holder_count(t) == 1)
        }
        let ok = self.reserve_path(id, prompt, output, root_parity, pages)?;
        if ok && let Some(t) = new_tail {
            self.release_page(t)
        }
        Ok(ok)
    }
    pub fn free_pages(&self) -> u64 {
        self.free
    }
    pub fn free_on_rank(&self, rank: u8) -> Option<u64> {
        self.owners.get(usize::from(rank)).map(|list| list.free)
    }
    pub fn free_ratio(&self) -> f64 {
        self.free as f64 / self.total as f64
    }
    pub fn active(&self) -> u32 {
        self.leases.len() as u32
    }
    pub fn page_ids(&self, id: u64) -> Result<&[u64]> {
        Ok(&self.leases.get(&id).context("missing KV lease")?.pages)
    }
    pub fn bundle_header(&self, id: u64) -> Result<BundleHeader> {
        let lease = self.leases.get(&id).context("missing KV lease")?;
        self.header
            .context("unbound layout")?
            .with_root_parity(lease.root_parity)
    }
    pub fn reserve(&mut self, id: u64, prompt: u64, output: u64) -> Result<bool> {
        self.reserve_path(
            id,
            prompt,
            output,
            self.layout.page_owner_rank(id),
            Vec::new(),
        )
    }
    pub fn reserve_restored(
        &mut self,
        id: u64,
        prompt: u64,
        output: u64,
        saved: BundleHeader,
    ) -> Result<bool> {
        ensure!(
            self.header.is_some_and(|header| header.same_layout(saved)),
            "incompatible bundle"
        );
        self.reserve_path(id, prompt, output, saved.root_parity(), Vec::new())
    }
    /// Branch at a committed page boundary. The suffix continues from the
    /// actual parent ID even if the new sequence has a different parity.
    pub fn fork(&mut self, id: u64, parent: u64, prefix_pages: usize, output: u64) -> Result<bool> {
        let lease = self.leases.get(&parent).context("missing parent")?;
        ensure!(prefix_pages > 0 && prefix_pages as u64 <= lease.position / 64);
        let prefix = lease.pages[..prefix_pages].to_vec();
        self.reserve_path(
            id,
            prefix_pages as u64 * 64,
            output,
            lease.root_parity,
            prefix,
        )
    }
    fn reserve_path(
        &mut self,
        id: u64,
        prompt: u64,
        output: u64,
        root: u8,
        mut pages: Vec<u64>,
    ) -> Result<bool> {
        ensure!(!self.leases.contains_key(&id), "duplicate KV lease");
        let tokens = prompt.checked_add(output).context("context overflow")?;
        let n = tokens.div_ceil(64);
        let private = n - pages.len() as u64;
        let floor = if tokens >= self.long_ctx_tokens {
            self.low
        } else {
            self.high
        };
        let Some(left) = self.free.checked_sub(private) else {
            return Ok(false);
        };
        if self.paused || left < floor {
            return Ok(false);
        }
        let mut owner = pages.last().map_or(root, |&p| self.layout.child_owner(p));
        let degree = self.layout.degree();
        for offset in 0..degree {
            let rank = (owner + offset) & (degree - 1);
            let need = private
                .saturating_sub(u64::from(offset))
                .div_ceil(u64::from(degree));
            if need > self.owners[rank as usize].free {
                return Ok(false);
            }
        }
        pages.try_reserve_exact(private.try_into()?)?;
        for &page in &pages {
            *self.shared.entry(page).or_default() += 1;
        }
        for _ in 0..private {
            let id = self.owners[owner as usize]
                .take(owner, degree)
                .expect("preflighted owner");
            pages.push(id);
            owner = self.layout.child_owner(id);
        }
        self.free = left;
        self.paused = left <= self.low;
        self.leases.insert(
            id,
            Reservation {
                position: prompt,
                pages,
                root_parity: root,
            },
        );
        Ok(true)
    }
    /// Existing sequences have priority over both admission watermarks.
    pub fn advance(&mut self, id: u64) -> Result<()> {
        self.advance_with_page(id).map(|_| ())
    }
    /// Return a newly allocated page only when decode outgrows the reservation.
    pub fn advance_with_page(&mut self, id: u64) -> Result<Option<u64>> {
        let lease = self.leases.get_mut(&id).context("missing KV lease")?;
        let end = lease.position.checked_add(1).context("context overflow")?;
        let mut allocated = None;
        if end.div_ceil(64) > lease.pages.len() as u64 {
            let owner = lease
                .pages
                .last()
                .map_or(lease.root_parity, |&p| self.layout.child_owner(p));
            let page = self.owners[owner as usize]
                .take(owner, self.layout.degree())
                .context("KV owner exhausted")?;
            lease.pages.push(page);
            allocated = Some(page);
            self.free -= 1;
            self.paused |= self.free <= self.low;
        }
        lease.position = end;
        Ok(allocated)
    }
    pub fn copy_destination(&self, src: u64) -> Result<u64> {
        let owner = self.layout.page_owner_rank(src);
        self.owners[owner as usize]
            .next(owner, self.layout.degree())
            .context("KV owner exhausted")
    }
    /// The exclusive borrow holds the proposed destination through the copy.
    /// A failure leaves both the original map and the free-list unchanged.
    pub fn copy_on_write(
        &mut self,
        id: u64,
        op: &CopyBlockOp,
        copy: impl FnOnce(&CopyBlockOp) -> Result<()>,
    ) -> Result<()> {
        self.layout.validate_copy(op)?;
        ensure!(
            self.copy_destination(op.src.id)? == op.dst.id,
            "stale copy destination"
        );
        let lease = self.leases.get_mut(&id).context("missing KV lease")?;
        let page = lease
            .pages
            .get_mut(op.page_index as usize)
            .context("missing page")?;
        ensure!(*page == op.src.id, "stale copy source");
        let owner = self.layout.page_owner_rank(*page);
        copy(op)?;
        *page = self.owners[owner as usize]
            .take(owner, self.layout.degree())
            .expect("checked destination");
        self.free -= 1;
        self.release_page(op.src.id);
        self.paused |= self.free <= self.low;
        Ok(())
    }
    fn release_page(&mut self, page: u64) {
        if let Some(extra) = self.shared.get_mut(&page) {
            *extra -= 1;
            if *extra == 0 {
                self.shared.remove(&page);
            }
        } else {
            let list = &mut self.owners[self.layout.page_owner_rank(page) as usize];
            assert!(list.recycled.insert(page));
            list.free += 1;
            self.free += 1;
        }
    }
    pub fn release(&mut self, id: u64) {
        if let Some(lease) = self.leases.remove(&id) {
            for page in lease.pages {
                self.release_page(page);
            }
            self.refresh_paused();
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Decode,
    Prefill,
    Priority,
    PriorityPrefill,
}
impl Lane {
    pub fn is_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::PriorityPrefill)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    pub id: u64,
    pub lane: Lane,
    pub remaining: u32,
    pub position: u64,
    pub queued_at: u64,
}
/// Ordinary prefills compete by restored prefix length until either FIFO guard fires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpmAdmissionPolicy {
    pub max_skips: u32,
    pub max_wait_ms: u64,
}
impl Default for LpmAdmissionPolicy {
    fn default() -> Self {
        Self {
            max_skips: 4,
            max_wait_ms: 500,
        }
    }
}

#[derive(Debug)]
struct QueuedWork {
    work: Work,
    prefix_hit_tokens: u64,
    cache_skips: u32,
}

impl LpmAdmissionPolicy {
    // The queue is stable and ordered by enqueue time, in microseconds.
    fn select(self, queue: &VecDeque<QueuedWork>, now: u64) -> usize {
        let mut best = 0;
        for (i, entry) in queue.iter().enumerate() {
            if entry.cache_skips >= self.max_skips
                || now.saturating_sub(entry.work.queued_at) / 1000 >= self.max_wait_ms
            {
                return i;
            }
            if entry.prefix_hit_tokens > queue[best].prefix_hit_tokens {
                best = i;
            }
        }
        best
    }
}

#[derive(Debug)]
pub struct Scheduler {
    decode: VecDeque<QueuedWork>,
    prefill: VecDeque<QueuedWork>,
    pm: VecDeque<QueuedWork>,
    admission: LpmAdmissionPolicy,
    phase: u8,
    chunk: u32,
    deadline_us: u64,
    decode_us: Option<u64>,
    last_prefill: Option<(u32, u64)>,
    prefill_fixed_us: Option<u64>,
    // Marginal cost per 64 rows above the fixed pass cost.
    quantum_us: Option<u64>,
    yield_to_decode: bool,
    boundary: u64,
}
impl Scheduler {
    pub fn new(chunk: u32, deadline_us: u64, quantum_us: u64, boundary: u64) -> Result<Self> {
        ensure!(quantum_us > 0);
        let mut scheduler = Self::adaptive(chunk, deadline_us, boundary)?;
        scheduler.quantum_us = Some(quantum_us);
        Ok(scheduler)
    }

    pub fn adaptive(chunk: u32, deadline_us: u64, boundary: u64) -> Result<Self> {
        ensure!(
            chunk >= 64
                && chunk.is_multiple_of(64)
                && (boundary == u64::from(chunk)
                    || matches!(boundary, 512 | 1024 | 2048 | 4096 | 8192 | 16384))
        );
        Ok(Self {
            decode: VecDeque::new(),
            prefill: VecDeque::new(),
            pm: VecDeque::new(),
            admission: LpmAdmissionPolicy::default(),
            phase: 0,
            chunk,
            deadline_us,
            decode_us: None,
            last_prefill: None,
            prefill_fixed_us: None,
            quantum_us: None,
            yield_to_decode: false,
            boundary,
        })
    }
    fn ewma(previous: Option<u64>, sample: u64) -> u64 {
        match previous {
            None => sample,
            Some(old) => ((3 * u128::from(old) + u128::from(sample)).div_ceil(4)) as u64,
        }
    }

    /// Use decode time only until two prefill sizes establish eager pass overhead.
    pub fn observe_decode(&mut self, elapsed_us: u64) {
        if elapsed_us != 0 {
            self.decode_us = Some(Self::ewma(self.decode_us, elapsed_us));
        }
    }

    /// Measure the whole pass, including all slots. Tiny final tails have
    /// mostly fixed overhead and would distort the cost of a full page.
    pub fn observe_prefill(&mut self, rows: u32, elapsed_us: u64) {
        // A split prompt can already be overdue when execution returns.
        // Give ready decodes one turn before honoring another deadline.
        self.yield_to_decode = true;
        if rows < 64 || elapsed_us == 0 {
            return;
        }
        let previous = self.last_prefill.replace((rows, elapsed_us));
        let cap = elapsed_us - elapsed_us.div_ceil(8);
        let slope = if let Some((prev_rows, prev_us)) =
            previous.filter(|&(r, t)| rows.abs_diff(r) >= 128 && rows.cmp(&r) == elapsed_us.cmp(&t))
        {
            let sample = (u128::from(elapsed_us.abs_diff(prev_us)) * 64)
                .div_ceil(u128::from(rows.abs_diff(prev_rows))) as u64;
            let variable = u128::from(sample) * u128::from(rows) / 64;
            let fixed = u128::from(elapsed_us).saturating_sub(variable) as u64;
            // Initialize both coefficients together on the first secant.
            // The provisional slope assumed a different (decode) intercept.
            if self.prefill_fixed_us.is_none() {
                self.quantum_us = None;
            }
            self.prefill_fixed_us = Some(Self::ewma(self.prefill_fixed_us, fixed.min(cap)));
            sample
        } else {
            let fixed = self
                .prefill_fixed_us
                .or(self.decode_us)
                .unwrap_or(0)
                .min(cap);
            if self.prefill_fixed_us.is_some_and(|old| elapsed_us < old) {
                self.prefill_fixed_us = Some(Self::ewma(
                    self.prefill_fixed_us,
                    elapsed_us - elapsed_us.div_ceil(4),
                ));
            }
            (u128::from(elapsed_us - fixed) * 64).div_ceil(u128::from(rows)) as u64
        };
        self.quantum_us = Some(Self::ewma(self.quantum_us, slope));
    }

    /// Active streams include those between decode commands. One stall
    /// affects them concurrently, so they share the same wall-clock limit.
    pub fn prefill_budget(&self, active_decodes: usize, slack_us: u64) -> u32 {
        if active_decodes == 0 {
            return self.chunk;
        }
        let Some(slope) = self.quantum_us else {
            return ((self.chunk / 2).clamp(256, 1024) / 64 * 64).min(self.chunk);
        };
        let fixed = self.prefill_fixed_us.or(self.decode_us).unwrap_or(0);
        let marginal_budget = slack_us.saturating_sub(fixed);
        let quanta = if marginal_budget == 0 {
            1
        } else {
            marginal_budget.saturating_add(slope / 2) / slope
        };
        let mut budget = quanta.clamp(1, u64::from(self.chunk / 64)) as u32 * 64;
        let b_rows = (self.boundary.min(u64::from(self.chunk)) as u32) / 64 * 64;
        if budget < b_rows && b_rows >= 128 {
            let est_half = fixed.saturating_add(
                (u128::from(slope) * u128::from(b_rows / 2) / 64).min(u128::from(u64::MAX)) as u64,
            );
            let est_boundary = fixed.saturating_add(
                (u128::from(slope) * u128::from(b_rows) / 64).min(u128::from(u64::MAX)) as u64,
            );
            // Avoid splitting a >=1024 boundary when half of it already uses >=80% of
            // slack and the full boundary fits within 1.4x slack. Keep 512-row boundaries
            // strictly within slack so fast 512-row TP3 prefills always split cleanly to 256.
            if self.boundary != 512
                && est_half >= slack_us.saturating_mul(4) / 5
                && est_boundary <= slack_us.saturating_mul(7) / 5
            {
                budget = b_rows;
            } else {
                // Prefer equal page-aligned passes over a short final pass.
                let parts = b_rows.div_ceil(budget);
                if parts >= 2 {
                    let even = (b_rows / parts) / 64 * 64;
                    if even >= 64 && b_rows % even == 0 {
                        budget = even;
                    }
                }
            }
        }
        budget
    }

    pub fn with_admission_policy(mut self, policy: LpmAdmissionPolicy) -> Self {
        self.admission = policy;
        self
    }

    pub fn push(&mut self, w: Work) -> Result<()> {
        self.push_with_prefix(w, 0)
    }

    /// Only the first prefill following a cache restore receives a hit.
    /// Requeued chunks and ordinary prompt progress do not count as cache hits.
    pub fn push_with_prefix(&mut self, w: Work, prefix_hit_tokens: u64) -> Result<()> {
        ensure!(w.remaining > 0 && w.position.checked_add(u64::from(w.remaining)).is_some());
        let entry = QueuedWork {
            work: w,
            prefix_hit_tokens,
            cache_skips: 0,
        };
        match w.lane {
            Lane::Decode => self.decode.push_back(entry),
            Lane::Priority | Lane::PriorityPrefill => self.pm.push_back(entry),
            Lane::Prefill => {
                let i = self
                    .prefill
                    .partition_point(|p| p.work.queued_at <= w.queued_at);
                self.prefill.insert(i, entry)
            }
        }
        Ok(())
    }
    pub fn cancel(&mut self, id: u64) {
        for q in [&mut self.pm, &mut self.prefill, &mut self.decode] {
            q.retain(|w| w.work.id != id)
        }
    }
    pub fn depth(&self) -> usize {
        self.pm.len() + self.prefill.len() + self.decode.len()
    }
    pub fn next(&mut self, now: u64, slack_us: u64) -> Option<Work> {
        self.next_batch(now, slack_us, 1, self.chunk).pop()
    }

    /// Charge the D,D,P cadence once per backend call. PM chooses the pass
    /// first, then ordinary slots of the same kind can use the remaining rows.
    pub fn next_batch(
        &mut self,
        now: u64,
        slack_us: u64,
        slots: usize,
        prefill_rows: u32,
    ) -> Vec<Work> {
        let budget = if self.decode.is_empty() {
            prefill_rows
        } else {
            prefill_rows.min(self.prefill_budget(self.decode.len(), slack_us))
        };
        self.take_batch(now, slots, budget, prefill_rows.min(self.chunk))
    }

    /// Use the worker's live stream count even during gaps in the decode queue.
    pub fn next_active_batch(
        &mut self,
        now: u64,
        slack_us: u64,
        slots: usize,
        active_decodes: usize,
    ) -> Vec<Work> {
        let budget = self.prefill_budget(active_decodes.max(self.decode.len()), slack_us);
        self.take_batch(now, slots, budget, self.chunk)
    }

    fn take_batch(&mut self, now: u64, slots: usize, prefill_rows: u32, limit: u32) -> Vec<Work> {
        let overdue = !self.yield_to_decode
            && self
                .prefill
                .front()
                .is_some_and(|w| now.saturating_sub(w.work.queued_at) >= self.deadline_us);
        let prefill = if let Some(pm) = self.pm.front() {
            pm.work.lane.is_prefill()
        } else if !self.prefill.is_empty() && (overdue || self.decode.is_empty() || self.phase == 2)
        {
            self.phase = 0;
            true
        } else {
            self.phase = if self.prefill.is_empty() {
                0
            } else {
                self.phase + 1
            };
            false
        };
        self.yield_to_decode = false;
        let mut budget = if prefill { prefill_rows } else { u32::MAX };
        // Pay for up to three extra quanta only if the entire ready queue
        // fits the slots and row cap. Per-prompt boundaries still apply below.
        if prefill && budget >= 512 && budget < limit {
            let ceiling = budget.saturating_add(192).min(limit);
            let ready = self
                .pm
                .iter()
                .take_while(|w| w.work.lane.is_prefill())
                .chain(&self.prefill)
                .map(|entry| entry.work);
            let total = ready.enumerate().try_fold(0u32, |sum, (i, w)| {
                let rows = sum.checked_add(w.remaining)?;
                (i < slots && rows <= ceiling).then_some(rows)
            });
            if let Some(rows) = total {
                budget = budget.max(rows);
            }
        }
        let mut batch = Vec::new();
        let mut deferred = Vec::new();
        let ordinary = if prefill {
            &mut self.prefill
        } else {
            &mut self.decode
        };
        for queue in [&mut self.pm, ordinary] {
            while batch.len() < slots && budget > 0 {
                let Some(front) = queue.front() else { break };
                let index = if front.work.lane == Lane::Prefill {
                    self.admission.select(queue, now)
                } else {
                    0
                };
                let w = queue[index].work;
                if w.lane.is_prefill() != prefill {
                    break;
                }
                let count = if prefill {
                    let offset = (w.position % 64) as u32;
                    let boundary = (self.boundary - w.position % self.boundary) as u32;
                    let quantum = w.remaining.min(boundary).min(self.chunk - offset);
                    if quantum > budget {
                        // Split a long prompt only on a page boundary.
                        let aligned = (budget + offset) / 64 * 64;
                        if aligned <= offset {
                            break;
                        }
                        aligned - offset
                    } else {
                        quantum
                    }
                } else {
                    1
                };
                // Charge only actual bypasses, after checking the row budget.
                let selected = queue.remove(index).unwrap();
                for waiting in queue.iter_mut().take(index) {
                    if waiting.prefix_hit_tokens < selected.prefix_hit_tokens {
                        waiting.cache_skips = waiting.cache_skips.saturating_add(1);
                    }
                }
                budget -= count;
                batch.push(Work {
                    remaining: count,
                    ..w
                });
                if count < w.remaining {
                    deferred.push(Work {
                        position: w.position + u64::from(count),
                        remaining: w.remaining - count,
                        queued_at: now,
                        ..w
                    });
                }
            }
        }
        // Do not include the same slot twice in a pass.
        for w in deferred {
            self.push(w).expect("validated range");
        }
        batch
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Throttle {
    pub max_k: u32,
    pub shadows: u32,
    pub saturation: u32,
    pub node_budget: u32,
}
impl Throttle {
    pub fn depth(self, active: u32, verifying: u32, pm: bool) -> u32 {
        if pm || active == 0 || active >= self.saturation || verifying >= self.shadows {
            return 0;
        }
        let adaptive = (u64::from(self.max_k) * u64::from(self.saturation - active))
            .div_ceil(u64::from(self.saturation - 1));
        (adaptive as u32).min((self.node_budget / active.min(self.shadows)).saturating_sub(1))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ConfidenceThrottle {
    pub limits: Throttle,
    pub min_confidence: f32,
}
impl ConfidenceThrottle {
    /// Pass the confidence head lazily. A saturated batch, a priority row
    /// or an unavailable shadow must not launch even the scoring pass.
    pub fn depth(self, active: u32, verifying: u32, pm: bool, score: impl FnOnce() -> f32) -> u32 {
        let cap = self.limits.depth(active, verifying, pm);
        if cap == 0 || !(0.0..=1.0).contains(&self.min_confidence) {
            return 0;
        }
        let confidence = score();
        if !(self.min_confidence..=1.).contains(&confidence) {
            return 0;
        }
        (f64::from(cap) * f64::from(confidence)).ceil() as u32
    }
}

/// Prefer the longest suffix, breaking ties in favor of the most recent
/// occurrence. Match the CPU adapter's 256-token comparison bound.
pub struct Suffix;
impl Suffix {
    pub fn continuation(history: &[u32]) -> &[u32] {
        let mut best = 0;
        let mut at = history.len();
        for end in (1..history.len()).rev() {
            if end <= best {
                break;
            }
            if history[end - 1] != history[history.len() - 1] {
                continue;
            }
            let n = history[..end]
                .iter()
                .rev()
                .zip(history.iter().rev())
                .take(256)
                .take_while(|(a, b)| a == b)
                .count();
            if n > best {
                best = n;
                at = end;
                if n == 256 {
                    break;
                }
            }
        }
        &history[at..]
    }
}

/// Request-local CPU state. The longer-lived trigram table can continue a
/// short suffix match or recover transitions outside the suffix window.
#[derive(Default, Debug)]
pub struct TokenRecyclingState {
    history: Vec<u32>,
    next: HashMap<[u32; 2], u32>,
    order: VecDeque<[u32; 2]>,
}
impl TokenRecyclingState {
    const WINDOW: usize = 4096;
    const CAPACITY: usize = 8192;

    /// Learn only from verified target inputs. Proposals never modify state.
    pub fn update(&mut self, token: u32) {
        if let [.., a, b] = self.history[..] {
            let key = [a, b];
            if self.next.insert(key, token).is_none() {
                self.order.push_back(key);
                if self.order.len() > Self::CAPACITY {
                    self.next.remove(&self.order.pop_front().unwrap());
                }
            }
        }
        if self.history.len() == Self::WINDOW {
            self.history.drain(..Self::WINDOW / 2);
        }
        self.history.push(token);
    }

    pub fn propose(&self, out: &mut [u32]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let suffix = Suffix::continuation(&self.history);
        let mut n = suffix.len().min(out.len());
        out[..n].copy_from_slice(&suffix[..n]);
        while n < out.len() {
            let key = match (n, &self.history[..]) {
                (0, [.., a, b]) => [*a, *b],
                (1, [.., b]) => [*b, out[0]],
                (0 | 1, _) => break,
                _ => [out[n - 2], out[n - 1]],
            };
            let Some(&token) = self.next.get(&key) else {
                break;
            };
            out[n] = token;
            n += 1;
        }
        n
    }
}

#[test]
fn retained_tail_atomicity_and_effective_hysteresis() -> Result<()> {
    let mut kv = KvAdmission::new(1000, Default::default())?;
    let pages = kv.alloc_exclusive_pages(150, 0)?.unwrap();
    assert!(kv.reserve(1, 800 * 64, 0)?);
    assert!(kv.paused());
    assert_eq!(kv.free_pages(), kv.low());
    kv.set_reclaimable_pages(149);
    kv.refresh_paused();
    assert!(kv.paused());
    kv.set_reclaimable_pages(150);
    kv.refresh_paused();
    assert!(!kv.paused());
    assert_eq!(kv.effective_free_pages(), kv.high());
    assert!(!kv.reserve_vram_restored(2, 65, 64, &pages[..1], Some(pages[1]), 0)?);
    assert_eq!(kv.page_holder_count(pages[0]), 1);
    assert_eq!(kv.page_holder_count(pages[1]), 1);
    kv.release(1);
    kv.set_reclaimable_pages(0);
    assert!(kv.reserve_vram_restored(2, 65, 64, &pages[..1], Some(pages[1]), 0)?);
    assert_eq!(kv.page_holder_count(pages[0]), 2);
    assert_eq!(kv.page_holder_count(pages[1]), 1);
    kv.release(2);
    assert_eq!(kv.page_holder_count(pages[1]), 0);
    kv.release_retained_pages(&pages[..1]);
    kv.release_retained_pages(&pages[2..]);
    assert_eq!(kv.free_pages(), 1000);
    Ok(())
}

#[test]
fn recycled_lowest_first() -> Result<()> {
    let mut kv = KvAdmission::new(100, Default::default())?;
    let pages = kv.alloc_exclusive_pages(6, 0)?.unwrap();
    assert_eq!(pages, [0, 1, 2, 3, 4, 5]);
    kv.release_retained_pages(&[2, 0, 4]);
    assert!(kv.vision_cache_pages(3, 80)?.is_empty());
    assert_eq!(kv.alloc_exclusive_pages(4, 0)?.unwrap(), [0, 2, 4, 6]);
    assert!(kv.vision_cache_pages(3, 9)?.is_empty());
    assert_eq!(kv.vision_cache_pages(3, 10)?, [7, 8, 9]);
    Ok(())
}

#[test]
fn prefill_calibration_and_stream_gaps() -> Result<()> {
    let mut scheduler = Scheduler::adaptive(512, 10_000, 4096)?;
    assert_eq!(scheduler.prefill_budget(2, 45_000), 256);
    scheduler.observe_prefill(512, 165_000);
    scheduler.observe_prefill(1, 90_000);
    assert_eq!(scheduler.prefill_budget(2, 45_000), 128);
    assert_eq!(scheduler.prefill_budget(1, 10_000), 64);
    scheduler.push(Work {
        id: 1,
        lane: Lane::Prefill,
        remaining: 1024,
        position: 0,
        queued_at: 0,
    })?;
    // The decode queue can be empty between consecutive token requests.
    assert_eq!(
        scheduler.next_active_batch(0, 45_000, 2, 2)[0].remaining,
        128
    );
    assert_eq!(
        scheduler.next_active_batch(1, 45_000, 2, 0)[0].remaining,
        512
    );
    Ok(())
}

#[test]
fn calibrated_passes_alternate_even_when_execution_exceeds_deadline() -> Result<()> {
    let mut scheduler = Scheduler::adaptive(512, 10_000, 4096)?;
    scheduler.observe_prefill(512, 160_000);
    for (id, lane) in [(1, Lane::Decode), (2, Lane::Prefill)] {
        scheduler.push(Work {
            id,
            lane,
            remaining: 4096,
            position: 0,
            queued_at: 0,
        })?;
    }
    for step in 1..=8 {
        let work = scheduler.next(40_000 * step, 45_000).unwrap();
        if step % 2 == 1 {
            assert_eq!(work.lane, Lane::Decode);
        } else {
            assert_eq!(work.remaining, 128);
            scheduler.observe_prefill(work.remaining, 40_000);
        }
    }
    Ok(())
}

#[test]
fn fast_prefill_scales_up_and_tracks_cost_changes() -> Result<()> {
    let mut scheduler = Scheduler::adaptive(512, 10_000, 4096)?;
    scheduler.observe_prefill(512, 32_000);
    assert_eq!(scheduler.prefill_budget(2, 45_000), 512);
    assert_eq!(scheduler.prefill_budget(2, 19_999), 256);
    scheduler.observe_prefill(128, 40_000);
    assert_eq!(scheduler.prefill_budget(2, 45_000), 256);
    assert_eq!(scheduler.prefill_budget(2, u64::MAX), 512);
    Ok(())
}

#[test]
fn affine_calibration_caps_fixed_cost_and_ignores_empty_samples() -> Result<()> {
    let mut scheduler = Scheduler::adaptive(128, 10_000, 4096)?;
    assert_eq!(scheduler.prefill_budget(1, 95_000), 128);
    scheduler.observe_decode(0);
    assert_eq!(scheduler.decode_us, None);
    scheduler.observe_decode(40_000);
    scheduler.observe_decode(0);
    scheduler.observe_decode(60_000);
    assert_eq!(scheduler.decode_us, Some(45_000));
    scheduler.observe_prefill(64, 40_001);
    scheduler.observe_prefill(63, 100_000);
    scheduler.observe_prefill(128, 0);
    assert_eq!(scheduler.quantum_us, Some(5_001));
    assert_eq!(scheduler.prefill_budget(1, 39_287), 64);
    assert_eq!(scheduler.prefill_budget(1, 39_288), 128);
    Ok(())
}

#[test]
fn prefill_fit_tracks_cost_drops_without_following_decode() -> Result<()> {
    let mut scheduler = Scheduler::adaptive(4096, 10_000, 4096)?;
    scheduler.observe_prefill(384, 102_200);
    scheduler.observe_prefill(1024, 159_200);
    scheduler.observe_decode(100_000);
    assert_eq!(scheduler.prefill_budget(1, 130_000), 704);
    scheduler.observe_prefill(1024, 32_000);
    assert_eq!(scheduler.prefill_fixed_us, Some(57_000));
    assert_eq!(scheduler.quantum_us, Some(4_338));
    scheduler.observe_prefill(512, 24_000);
    assert_eq!(scheduler.prefill_fixed_us, Some(46_750));
    assert_eq!(scheduler.quantum_us, Some(3_504));
    Ok(())
}

#[cfg(test)]
fn drain_mixed_prompt(
    scheduler: &mut Scheduler,
    decode_us: u64,
    prefill_us: impl Fn(u32) -> u64,
    expected_chunks: &[u32],
    steady_rows: u32,
) -> Result<(u64, u64, u64)> {
    for (id, lane, remaining) in [
        (1, Lane::Decode, 160),
        (2, Lane::Decode, 160),
        (3, Lane::Prefill, expected_chunks.iter().sum()),
    ] {
        scheduler.push(Work {
            id,
            lane,
            remaining,
            position: 0,
            queued_at: 0,
        })?;
    }
    let mut now = 0;
    let mut last_decode = 0;
    let mut gaps = Vec::new();
    let mut chunks = Vec::new();
    let mut ttft = 0;
    while scheduler.depth() > 0 {
        let budget = scheduler.prefill_budget(2, 130_000);
        assert!(budget > 64);
        let batch = scheduler.next_active_batch(now, 130_000, 2, 2);
        if batch[0].lane == Lane::Decode {
            assert_eq!(batch.len(), 2);
            scheduler.observe_decode(decode_us);
            now += decode_us;
            gaps.push(now - last_decode);
            last_decode = now;
        } else {
            assert_eq!(batch.len(), 1);
            if chunks.len() >= 2 {
                assert_eq!(budget, steady_rows);
            }
            let rows = batch[0].remaining;
            let elapsed = prefill_us(rows);
            scheduler.observe_prefill(rows, elapsed);
            now += elapsed;
            chunks.push(rows);
            ttft = now;
        }
    }
    assert_eq!(chunks, expected_chunks);
    assert_eq!(gaps.len(), 160);
    gaps.sort_unstable();
    let p95 = gaps[151];
    let max = gaps[159];
    let steady = scheduler.prefill_budget(2, 130_000);
    assert_eq!(steady, steady_rows);
    eprintln!("chunks={chunks:?} steady={steady} ttft={ttft}us p95={p95}us max={max}us");
    Ok((ttft, p95, max))
}

#[test]
fn deepseek_v4_1_tp3_mixed_prefill() -> Result<()> {
    let cost = |rows: u32| 35_000 + 16_000 * u64::from(rows) / 64;
    for history in [&[][..], &[64], &[512], &[64, 512], &[512, 64]] {
        for deadline in [10_000, u64::MAX] {
            let mut scheduler = Scheduler::adaptive(512, deadline, 512)?;
            assert_eq!(scheduler.prefill_budget(1, 130_000), 256);
            for &rows in history {
                scheduler.observe_decode(30_000);
                scheduler.observe_prefill(rows, cost(rows));
            }
            eprintln!("history={history:?} deadline={deadline}");
            let (ttft, p95, max) =
                drain_mixed_prompt(&mut scheduler, 30_000, cost, &[256; 16], 256)?;
            assert_eq!(scheduler.prefill_budget(1, 130_000), 256);
            assert_eq!(scheduler.prefill_budget(1, 95_000), 256);
            assert!(max <= 135_000);
            assert_eq!(p95, 129_000);
            if deadline == u64::MAX {
                // Without deadlines, strict D,D,P pays for two decodes per pass.
                assert_eq!(ttft, 16 * (99_000 + 2 * 30_000));
            } else {
                assert!(ttft <= 2_150_000);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn qwen_cost(rows: u32) -> u64 {
    68_000 + 5_700 * u64::from(rows) / 64
}

#[test]
fn qwen3_8_single_gpu_mixed_prefill() -> Result<()> {
    for warm in [false, true] {
        let mut scheduler = Scheduler::adaptive(4096, 10_000, 1024)?;
        assert_eq!(scheduler.prefill_budget(1, 130_000), 1024);
        if warm {
            scheduler.observe_decode(15_500);
            for rows in [1024, 384] {
                scheduler.observe_prefill(rows, qwen_cost(rows));
            }
        }
        let chunks: &[u32] = if warm {
            &[1024, 1024, 1024, 1024, 4]
        } else {
            // The second pass supplies the other anchor for the affine fit.
            &[1024, 512, 512, 1024, 1024, 4]
        };
        let (ttft, p95, max) = drain_mixed_prompt(&mut scheduler, 15_500, qwen_cost, chunks, 1024)?;
        assert_eq!(scheduler.prefill_fixed_us, Some(68_000));
        assert_eq!(scheduler.quantum_us, Some(5_700));
        assert_eq!(scheduler.prefill_budget(1, 130_000), 1024);
        assert!(ttft <= 950_000);
        assert!(p95 <= 25_000);
        assert!(max <= 185_000);
    }
    Ok(())
}

#[test]
fn qwen3_8_eight_stream_warm_mixed_keeps_1024_snap() -> Result<()> {
    // Recorded E1 A5_warm_8 envelope: 8-row decode ~21 ms, learned fixed ~58.6 ms,
    // 1024-row prefill ~172 ms (~7.1 ms/64). Must stay snapped to 1024 at 130 ms slack.
    let mut scheduler = Scheduler::adaptive(4096, 10_000, 1024)?;
    scheduler.observe_decode(21_100);
    scheduler.observe_prefill(384, 101_200);
    scheduler.observe_prefill(1024, 172_200);
    assert_eq!(scheduler.prefill_budget(8, 130_000), 1024);
    Ok(())
}

#[test]
fn deepseek_v4_1_tp3_optimized_mixed_prefill_stays_256_at_82ms() -> Result<()> {
    // Optimized TP3 curve: 512 rows ~131 ms, 256 rows ~80 ms.
    let cost = |rows: u32| 30_000 + 12_600 * u64::from(rows) / 64;
    for decode_us in [10_000, 20_000, 35_000] {
        let mut scheduler = Scheduler::adaptive(512, 10_000, 512)?;
        scheduler.observe_decode(decode_us);
        scheduler.observe_prefill(64, cost(64));
        scheduler.observe_prefill(512, cost(512));
        assert_eq!(scheduler.prefill_budget(2, 82_000), 256);
    }
    // Replay the recorded Arm B noisy secant (512->131ms, 87->77.67ms => fixed ~67ms)
    // and verify every single chunk across a 4K prompt stays 256 (never 64 or 512).
    let mut replay = Scheduler::adaptive(512, 10_000, 512)?;
    replay.observe_decode(35_000);
    replay.observe_prefill(512, 131_000);
    replay.observe_prefill(426, 118_750);
    replay.observe_prefill(87, 77_670);
    let mut chunks = Vec::new();
    for _ in 0..16 {
        let b = replay.prefill_budget(2, 82_000);
        assert!(b <= 256, "never snaps to 512, got {b}");
        chunks.push(b);
        replay.observe_prefill(b, cost(b));
    }
    assert_eq!(chunks.last(), Some(&256));
    assert!(
        chunks.iter().skip(2).all(|&b| b == 256),
        "chunks={chunks:?}"
    );
    // Even if EWMA drifts to fixed=55.5ms, slope=6.5ms/64 (512 est=107.5ms),
    // disabling the 1.4x snap at boundary=512 keeps budget at 256 (never 512).
    let mut drifted = Scheduler::adaptive(512, 10_000, 512)?;
    drifted.observe_prefill(64, 62_000);
    drifted.observe_prefill(512, 107_500);
    assert_eq!(drifted.prefill_budget(2, 82_000), 256);
    Ok(())
}

#[test]
fn mixed_prefill_burst_absorbs_only_small_tails() -> Result<()> {
    for (chunk, budget, total, expected) in [
        (4096, 1024, 890, 890),
        (4096, 704, 890, 890),
        (4096, 704, 818, 818),
        (4096, 704, 896, 896),
        (4096, 704, 897, 704),
        (512, 256, 512, 256),
    ] {
        let mut scheduler = Scheduler::adaptive(chunk, 10_000, 4096)?;
        scheduler.observe_decode(15_500);
        if budget == 704 {
            for rows in [1024, 384] {
                scheduler.observe_prefill(rows, qwen_cost(rows));
            }
        } else if chunk == 512 {
            scheduler.observe_prefill(64, 51_000);
            scheduler.observe_prefill(512, 163_000);
        }
        assert_eq!(scheduler.prefill_budget(1, 130_000), budget);
        for id in 0..31 {
            scheduler.push(Work {
                id,
                lane: Lane::Prefill,
                remaining: total / 31 + u32::from(id < u64::from(total % 31)),
                position: 0,
                queued_at: 0,
            })?;
        }
        let batch = scheduler.next_active_batch(0, 130_000, 32, 1);
        let rows = batch.iter().map(|w| w.remaining).sum::<u32>();
        if total == expected {
            assert_eq!(rows, total);
            assert_eq!(scheduler.depth(), 0);
        } else {
            assert!(rows <= expected);
            assert!(scheduler.depth() > 0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod lpm_tests {
    use super::*;

    fn request(id: u64, queued_at: u64) -> Work {
        Work {
            id,
            lane: Lane::Prefill,
            remaining: 64,
            position: 0,
            queued_at,
        }
    }

    #[test]
    fn longest_prefix_then_fifo_with_skip_guard() -> Result<()> {
        let mut s =
            Scheduler::adaptive(512, 10_000, 512)?.with_admission_policy(LpmAdmissionPolicy {
                max_skips: 2,
                max_wait_ms: 500,
            });
        for (id, hit) in [(1, 0), (2, 64), (3, 512), (4, 512), (5, 256)] {
            s.push_with_prefix(request(id, id), hit)?;
        }
        assert!(s.next_batch(10, 100, 1, 32).is_empty());
        assert!(s.prefill.iter().all(|w| w.cache_skips == 0));
        let batch = s.next_batch(10, 100, 5, 512);
        assert_eq!(
            batch.iter().map(|w| w.id).collect::<Vec<_>>(),
            [3, 4, 1, 2, 5]
        );
        Ok(())
    }

    #[test]
    fn elapsed_guard_uses_milliseconds_and_preserves_priority() -> Result<()> {
        for (now, expected) in [(500_099, 2), (500_100, 1)] {
            let mut s = Scheduler::adaptive(512, 10_000, 512)?;
            s.push_with_prefix(request(2, 200), 512)?;
            s.push(request(1, 100))?;
            s.push(Work {
                lane: Lane::PriorityPrefill,
                ..request(3, 300)
            })?;
            assert_eq!(s.next(now, 100).unwrap().id, 3);
            assert_eq!(s.next(now, 100).unwrap().id, expected);
        }
        Ok(())
    }

    #[test]
    fn split_cancel_and_fifo_override() -> Result<()> {
        let mut s = Scheduler::adaptive(64, 10_000, 512)?;
        s.push(request(1, 0))?;
        s.push_with_prefix(
            Work {
                remaining: 128,
                ..request(2, 1)
            },
            1024,
        )?;
        s.push_with_prefix(request(3, 2), 2048)?;
        s.cancel(3);
        assert_eq!(s.next(10, 100).unwrap().id, 2);
        assert_eq!(s.prefill[0].cache_skips, 1);
        assert_eq!(s.next(11, 100).unwrap().id, 1);
        assert_eq!(s.next(12, 100).unwrap().id, 2);
        for (max_skips, max_wait_ms) in [(0, 500), (4, 0)] {
            let mut s =
                Scheduler::adaptive(64, 10_000, 512)?.with_admission_policy(LpmAdmissionPolicy {
                    max_skips,
                    max_wait_ms,
                });
            s.push(request(4, 0))?;
            s.push_with_prefix(request(5, 1), 64)?;
            assert_eq!(s.next(1, 100).unwrap().id, 4);
            s.cancel(5);
            assert_eq!(s.depth(), 0);
        }
        Ok(())
    }
}

#[test]
fn cached_prefix_retains_split_kv_owner() -> Result<()> {
    for cp_kv_degree in [2, 4] {
        let execution = crate::state::Execution {
            cp_kv_degree,
            ..Default::default()
        };
        let header = BundleHeader::new(1, 1, 4, execution);
        let mut kv = KvAdmission::for_layout(128, Default::default(), header)?;
        assert!(kv.reserve(3, 256, 64)?);
        let prefix = kv.page_ids(3)?[..3].to_vec();
        assert!(kv.reserve_cached_prefix(4, 257, 64, &prefix)?);
        assert_eq!(kv.bundle_header(4)?.root_parity(), 3 % cp_kv_degree);
        kv.bundle_header(4)?.validate_pages(kv.page_ids(4)?)?;
        kv.release(3);
        kv.release(4);
        assert_eq!(kv.free_pages(), 128);
    }
    Ok(())
}
