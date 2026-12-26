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
        let floor = if tokens >= LONG_CONTEXT_TOKENS {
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
#[derive(Debug)]
pub struct Scheduler {
    decode: VecDeque<Work>,
    prefill: VecDeque<Work>,
    pm: VecDeque<Work>,
    phase: u8,
    chunk: u32,
    deadline_us: u64,
    chunk_us: u64,
    boundary: u64,
}
impl Scheduler {
    pub fn new(chunk: u32, deadline_us: u64, chunk_us: u64, boundary: u64) -> Result<Self> {
        ensure!(
            chunk >= 64
                && chunk.is_multiple_of(64)
                && chunk_us > 0
                && matches!(boundary, 512 | 1024 | 2048 | 4096 | 8192)
        );
        Ok(Self {
            decode: VecDeque::new(),
            prefill: VecDeque::new(),
            pm: VecDeque::new(),
            phase: 0,
            chunk,
            deadline_us,
            chunk_us,
            boundary,
        })
    }
    pub fn push(&mut self, w: Work) -> Result<()> {
        ensure!(w.remaining > 0 && w.position.checked_add(u64::from(w.remaining)).is_some());
        match w.lane {
            Lane::Decode => self.decode.push_back(w),
            Lane::Priority | Lane::PriorityPrefill => self.pm.push_back(w),
            Lane::Prefill => {
                let i = self.prefill.partition_point(|p| p.queued_at <= w.queued_at);
                self.prefill.insert(i, w)
            }
        }
        Ok(())
    }
    pub fn cancel(&mut self, id: u64) {
        for q in [&mut self.pm, &mut self.prefill, &mut self.decode] {
            q.retain(|w| w.id != id)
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
        let overdue = self
            .prefill
            .front()
            .is_some_and(|w| now.saturating_sub(w.queued_at) >= self.deadline_us);
        let prefill = if let Some(pm) = self.pm.front() {
            pm.lane.is_prefill()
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
        let mut budget = if prefill { prefill_rows } else { u32::MAX };
        if prefill && !self.decode.is_empty() {
            let quanta = (slack_us / self.chunk_us).max(1);
            budget = budget.min(quanta.min(u64::from(u32::MAX / 64)) as u32 * 64);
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
                let Some(w) = queue.front() else { break };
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
                let w = queue.pop_front().unwrap();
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
