use super::*;
use hdlab_core::state::PrefixIndex;

#[derive(Default, Debug, Clone, Copy)]
pub struct VramStats {
    pub pages: u64,
    pub entries: u64,
    pub hits: u64,
    pub evictions: u64,
    pub pinned_vram_pages: u64,
    pub reclaimable_pages: u64,
}
#[derive(Clone)]
pub(super) struct VramEntry {
    pub id: u64,
    pub owner: Namespace,
    pub prefix: Arc<[u32]>,
    pub media: Arc<[MediaTag]>,
    pub pages: Arc<[u64]>,
    pub packed: u64,
    in_flight: usize,
    pin_until: Option<Instant>,
    last_used: Instant,
    revoked: bool,
}
impl VramEntry {
    pub fn shared(&self) -> &[u64] {
        &self.pages[..self.prefix.len() / 64]
    }
    fn wire(&self, path: Option<&[u64]>) -> Vec<u8> {
        let k = self.prefix.len().div_ceil(64);
        let states = &self.pages[k..];
        let mut b = Vec::new();
        for v in [self.id, self.id, self.prefix.len() as u64] {
            b.extend(v.to_le_bytes())
        }
        let tail = if self.prefix.len() % 64 == 0 {
            u32::MAX
        } else {
            self.pages[k - 1] as u32
        };
        b.extend((if path.is_some() { k } else { states.len() } as u32).to_le_bytes());
        b.extend(tail.to_le_bytes());
        if let Some(path) = path {
            b.extend((states.len() as u32).to_le_bytes());
            for &id in &path[..k] {
                b.extend((id as u32).to_le_bytes())
            }
        }
        for &id in states {
            b.extend((id as u32).to_le_bytes())
        }
        b
    }
}
#[derive(Default)]
struct Holders {
    total: usize,
    idle: usize,
    pinned: usize,
    reclaimable: bool,
}

#[derive(Default)]
pub(super) struct VramPrefixCache {
    layout_id: u64,
    index: PrefixIndex,
    entries: HashMap<u64, Arc<VramEntry>>,
    next: u64,
    stats: VramStats,
    holders: HashMap<u64, Holders>,
    dirty: HashSet<u64>,
    restored: HashMap<u64, u64>,
    pub owners: HashMap<u64, (Namespace, Arc<[MediaTag]>)>,
}
impl VramPrefixCache {
    fn lookup(&self, ns: Namespace, t: &[u32], media: &[MediaTag]) -> Option<u64> {
        // Each cache belongs to one sealed worker layout.
        self.index.longest_with_media(ns, self.layout_id, t, media)
    }
    pub fn new(layout_id: u64) -> Self {
        Self {
            layout_id,
            ..Self::default()
        }
    }
    // Change only the affected pages. Reclaimability also depends on live
    // leases, so reconcile their holder counts after reservation or release.
    fn account(&mut self, id: u64, add: bool) {
        let e = &self.entries[&id];
        let pinned = e.pin_until.is_some();
        for &page in e.pages.iter() {
            let h = self.holders.entry(page).or_default();
            let adjust = |v: &mut usize| if add { *v += 1 } else { *v -= 1 };
            adjust(&mut h.total);
            if pinned {
                self.stats.pinned_vram_pages -= u64::from(h.pinned > 0);
                adjust(&mut h.pinned);
                self.stats.pinned_vram_pages += u64::from(h.pinned > 0);
            } else if e.in_flight == 0 {
                adjust(&mut h.idle)
            }
            self.dirty.insert(page);
        }
    }
    fn update(&mut self, id: u64, f: impl FnOnce(&mut VramEntry)) {
        self.account(id, false);
        f(Arc::make_mut(self.entries.get_mut(&id).unwrap()));
        self.account(id, true);
    }
    fn remove(&mut self, id: u64, kv: &mut KvAdmission) {
        let e = Arc::make_mut(self.entries.get_mut(&id).unwrap());
        if !e.revoked {
            self.index
                .remove_with_media(e.owner, self.layout_id, &e.prefix, &e.media);
            e.revoked = true;
        }
        if e.in_flight == 0 {
            self.account(id, false);
            let entry = self.entries.remove(&id).unwrap();
            kv.set_reclaimable_pages(0);
            kv.release_retained_pages(&entry.pages);
        }
    }
    fn unhold(&mut self, id: u64, kv: &mut KvAdmission) {
        self.update(id, |e| e.in_flight -= 1);
        if self.entries[&id].revoked {
            self.remove(id, kv)
        }
    }
    pub fn release(&mut self, id: u64, kv: &mut KvAdmission) {
        self.owners.remove(&id);
        if let Some(key) = self.restored.remove(&id) {
            self.unhold(key, kv);
        }
        if let Ok(pages) = kv.page_ids(id) {
            self.dirty.extend(
                pages
                    .iter()
                    .filter(|p| self.holders.contains_key(p))
                    .copied(),
            );
        }
        kv.release(id);
        self.refresh(kv);
    }
    pub fn refresh(&mut self, kv: &mut KvAdmission) {
        if self.stats.pinned_vram_pages > 0 {
            let now = Instant::now();
            let expired: Vec<_> = self
                .entries
                .values()
                .filter(|e| e.pin_until.is_some_and(|t| t <= now))
                .map(|e| e.id)
                .collect();
            for id in expired {
                self.update(id, |e| e.pin_until = None)
            }
        }
        for p in self.dirty.drain() {
            let h = self.holders.get_mut(&p).unwrap();
            self.stats.reclaimable_pages -= u64::from(h.reclaimable);
            if h.total == 0 {
                self.holders.remove(&p);
                continue;
            }
            h.reclaimable = h.idle == h.total && h.total == kv.page_holder_count(p);
            self.stats.reclaimable_pages += u64::from(h.reclaimable);
        }
        self.stats.pages = self.holders.len() as u64;
        self.stats.entries = self.entries.len() as u64;
        kv.set_reclaimable_pages(self.stats.reclaimable_pages);
        kv.refresh_paused();
    }
    // Called under both cache and admission locks. Active and pinned
    // holders survive a temporary lease via the virtual slot RAM bundle.
    pub fn borrow_tail(&mut self, kv: &mut KvAdmission, band: std::ops::Range<u64>) -> bool {
        let occupied = |kv: &KvAdmission| band.clone().any(|p| kv.page_holder_count(p) > 0);
        if !occupied(kv) {
            return false;
        }
        self.refresh(kv);
        let idle: Vec<_> = self
            .entries
            .values()
            .filter(|e| {
                e.in_flight == 0
                    && e.pin_until.is_none()
                    && e.pages.iter().any(|p| band.contains(p))
            })
            .map(|e| e.id)
            .collect();
        for id in idle {
            self.remove(id, kv);
            self.stats.evictions += 1;
        }
        self.refresh(kv);
        occupied(kv)
    }
    pub fn make_room(&mut self, kv: &mut KvAdmission, required: u64) -> bool {
        self.refresh(kv);
        let deficit = required.saturating_sub(kv.free_pages());
        if deficit == 0 {
            return true;
        }
        if self.stats.reclaimable_pages < deficit {
            return false;
        }
        let mut candidates: Vec<_> = self
            .entries
            .values()
            .filter(|e| e.pin_until.is_none() && e.in_flight == 0)
            .map(|e| {
                // All descendants must lie on one chain, even for a
                // multi-turn conversation with several intermediate cuts.
                let descendants = self.entries.values().filter(|other| {
                    other.owner == e.owner
                        && other.id != e.id
                        && !other.revoked
                        && other.prefix.starts_with(&e.prefix)
                        && media_prefix_matches(&e.media, e.prefix.len(), &other.media)
                });
                let linear = descendants
                    .clone()
                    .max_by_key(|other| other.prefix.len())
                    .is_some_and(|tip| {
                        descendants.into_iter().all(|other| {
                            tip.prefix.starts_with(&other.prefix)
                                && media_prefix_matches(
                                    &other.media,
                                    other.prefix.len(),
                                    &tip.media,
                                )
                        })
                    });
                (!linear, e.last_used, e.id)
            })
            .collect();
        candidates.sort_unstable();
        for (_, _, id) in candidates {
            self.remove(id, kv);
            self.stats.evictions += 1;
            if kv.free_pages() >= required {
                break;
            }
        }
        self.refresh(kv);
        kv.free_pages() >= required
    }
}
impl Worker {
    pub fn prefix_cache_mode(&self) -> PrefixCacheMode {
        self.launch.prefix_cache_mode()
    }
    pub fn vram_stats(&self) -> VramStats {
        self.vram_cache.lock().unwrap().stats
    }
    pub fn effective_free_ratio(&self) -> f64 {
        self.admission.lock().unwrap().effective_free_ratio()
    }
    pub(super) fn with_cache<T>(
        &self,
        f: impl FnOnce(&mut VramPrefixCache, &mut KvAdmission) -> T,
    ) -> T {
        let mut c = self.vram_cache.lock().unwrap();
        let mut kv = self.admission.lock().unwrap();
        let result = f(&mut c, &mut kv);
        c.refresh(&mut kv);
        self.free_pages
            .store(kv.free_pages() as u32, Ordering::Release);
        result
    }
    pub fn vram_refresh_expired_pins(&self) {
        self.with_cache(|_, _| ());
    }
    pub fn vram_contains(&self, generation: u64, id: u64, ns: Namespace) -> bool {
        generation == self.generation
            && self
                .vram_cache
                .lock()
                .unwrap()
                .entries
                .get(&id)
                .is_some_and(|e| e.owner == ns && !e.revoked)
    }
    pub fn vram_pin(&self, generation: u64, id: u64, ns: Namespace, until: Instant) -> bool {
        self.with_cache(|c, kv| {
            c.refresh(kv);
            let Some(e) = c.entries.get_mut(&id) else {
                return false;
            };
            if generation != self.generation || e.owner != ns || e.revoked {
                return false;
            }
            let old = e.pin_until;
            c.update(id, |e| e.pin_until = Some(until));
            c.refresh(kv);
            if c.stats.pinned_vram_pages > u64::from(self.total_pages.load(Ordering::Relaxed)) / 2 {
                c.update(id, |e| e.pin_until = old);
                return false;
            }
            true
        })
    }
    pub fn vram_drop(&self, generation: u64, id: u64, ns: Namespace) -> bool {
        self.with_cache(|c, kv| {
            if generation != self.generation
                || !c
                    .entries
                    .get(&id)
                    .is_some_and(|e| e.owner == ns && !e.revoked)
            {
                return false;
            }
            c.remove(id, kv);
            true
        })
    }
    pub fn vram_reset_ns(&self, ns: Namespace) {
        self.with_cache(|c, kv| {
            c.owners.retain(|_, (owner, _)| *owner != ns);
            let ids: Vec<_> = c
                .entries
                .values()
                .filter(|e| e.owner == ns)
                .map(|e| e.id)
                .collect();
            for id in ids {
                c.remove(id, kv)
            }
        })
    }
    pub(super) fn matching(
        &self,
        ns: Namespace,
        prompt: &[u32],
        media: &[MediaTag],
    ) -> Option<Arc<VramEntry>> {
        if !self.launch.vram_prefix_cache_enabled() {
            return None;
        }
        let mut c = self.vram_cache.lock().unwrap();
        let id = c.lookup(ns, prompt, media)?;
        c.update(id, |e| e.in_flight += 1);
        let result = c.entries[&id].clone();
        c.refresh(&mut self.admission.lock().unwrap());
        Some(result)
    }
    pub(super) fn unhold(&self, id: u64) {
        self.with_cache(|c, kv| c.unhold(id, kv))
    }
    pub(super) fn restore_vram(&self, id: u64, e: &VramEntry) -> Result<()> {
        let data = e.wire(Some(self.admission.lock().unwrap().page_ids(id)?));
        ensure!(
            self.connection.call(id, VRAM_RESTORE, &data)?.data == e.packed.to_le_bytes(),
            "VRAM restore rejected"
        );
        let mut c = self.vram_cache.lock().unwrap();
        c.restored.insert(id, e.id);
        c.stats.hits += 1;
        Arc::make_mut(c.entries.get_mut(&e.id).unwrap()).last_used = Instant::now();
        Ok(())
    }
    pub(super) fn best_effort_save_vram(&self, id: u64, t: &[u32]) -> Option<u64> {
        match self.save_vram_inner(id, t, true) {
            Ok(saved) => saved,
            Err(err) => {
                eprintln!("VRAM save failed for {id}: {err}");
                None
            }
        }
    }
    /// Non-evicting intermediate prefix snapshot used during long prefills so
    /// partial-prefix requests hit cached checkpoints without causing thrash on
    /// small VRAM pools.
    pub(super) fn best_effort_save_vram_intermediate(&self, id: u64, t: &[u32]) -> Option<u64> {
        match self.save_vram_inner(id, t, false) {
            Ok(saved) => saved,
            Err(err) => {
                eprintln!("VRAM intermediate save failed for {id}: {err}");
                None
            }
        }
    }
    /// Choose intermediate VRAM checkpoint cadence during long prefills.
    /// Returns 0 when intermediate checkpoints are disabled or free VRAM is tight.
    pub(super) fn intermediate_vram_step(&self) -> usize {
        if !self.launch.vram_prefix_cache_enabled() {
            return 0;
        }
        let boundary = self.launch.profile().map_or(4096, |p| p.boundary as usize);
        if let Ok(raw) = std::env::var("HDLAB_PREFIX_CACHE_STEP") {
            let trimmed = raw.trim();
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
                return 0;
            }
            if let Ok(step) = trimmed.parse::<usize>()
                && step >= 64
            {
                return (step / 64) * 64;
            }
        }
        if let Some(step) = self.launch.profile().and_then(|p| p.prefix_cache_step) {
            return if step == 0 {
                0
            } else {
                (step as usize / 64) * 64
            };
        }
        if !self.launch.live() && self.launch.profile().is_none() {
            return 0;
        }
        let kv = self.admission.lock().unwrap();
        let state = self.state_count.max(1) as u64;
        let headroom = kv.free_pages().saturating_sub(kv.high());
        if headroom < state.saturating_mul(4) {
            return 0;
        }
        let min_step = self.prefill_chunk_tokens().max(64);
        let auto = if boundary >= 4096 && headroom >= state.saturating_mul(16) {
            (boundary / 2).max(min_step)
        } else {
            boundary.max(min_step)
        };
        (auto / 64) * 64
    }
    fn save_vram_inner(&self, id: u64, t: &[u32], allow_evict: bool) -> Result<Option<u64>> {
        if !self.launch.vram_prefix_cache_enabled() || t.len() < 64 {
            return Ok(None);
        }
        let mut c = self.vram_cache.lock().unwrap();
        let Some((owner, media)) = c.owners.get(&id).cloned() else {
            return Ok(None);
        };
        let entry_media: Arc<[MediaTag]> = media_for_prefix(&media, t.len()).into();
        if let Some(key) = c.lookup(owner, t, &entry_media)
            && c.entries[&key].prefix.len() == t.len()
        {
            return Ok(Some(key));
        }
        let mut kv = self.admission.lock().unwrap();
        let Some(prefix) = kv.page_ids(id)?.get(..t.len() / 64) else {
            return Ok(None);
        };
        let mut pages = prefix.to_vec();
        let floor = kv.high();
        let needed = self.state_count + usize::from(t.len() % 64 != 0);
        let effective_floor = if allow_evict {
            floor
        } else {
            floor.saturating_add((needed as u64).saturating_mul(3))
        };
        let mut extra = kv.alloc_exclusive_pages_above_floor(needed, 0, effective_floor)?;
        if extra.is_none() && allow_evict && c.make_room(&mut kv, floor + needed as u64) {
            extra = kv.alloc_exclusive_pages_above_floor(needed, 0, floor)?;
        }
        let Some(extra) = extra else {
            return Ok(None);
        };
        self.free_pages
            .store(kv.free_pages() as u32, Ordering::Release);
        pages.extend_from_slice(&extra);
        c.next += 1;
        let mut e = VramEntry {
            id: c.next,
            owner,
            prefix: t.into(),
            media: entry_media,
            pages: pages.into(),
            packed: 0,
            in_flight: 0,
            pin_until: None,
            last_used: Instant::now(),
            revoked: false,
        };
        drop(kv);
        drop(c);
        let guard = Rollback(Some(|| {
            self.with_cache(|_, kv| kv.release_retained_pages(&extra))
        }));
        // The rollback guard owns both the state pages and any private tail.
        let reply = match self.connection.call(id, VRAM_SAVE, &e.wire(None)) {
            Ok(reply) => reply,
            Err(err) => {
                eprintln!("VRAM save failed for {id}: {err}");
                return Ok(None);
            }
        };
        e.packed = u64::from_le_bytes(reply.data.as_slice().try_into()?);
        if e.packed == 0 {
            return Ok(None);
        }
        if e.packed == u64::MAX {
            eprintln!("VRAM save rejected for {id}");
            return Ok(None);
        }
        self.with_cache(|c, kv| {
            if c.owners.get(&id) != Some(&(owner, media)) {
                kv.release_retained_pages(&extra);
                guard.commit();
                return Ok(None);
            }
            if let Some(key) = c.lookup(owner, t, &e.media)
                && c.entries[&key].prefix.len() == t.len()
            {
                kv.release_retained_pages(&extra);
                guard.commit();
                return Ok(Some(key));
            }
            kv.retain_pages(e.shared());
            let key = e.id;
            c.index
                .insert_with_media(owner, c.layout_id, t, &e.media, key);
            c.entries.insert(key, Arc::new(e));
            c.account(key, true);
            guard.commit();
            Ok(Some(key))
        })
    }
    pub(super) fn advance_with_page(&self, id: u64) -> Result<Option<u64>> {
        loop {
            let mut kv = self.admission.lock().unwrap();
            if kv.free_pages() != 0 || !kv.needs_page(id)? {
                let p = kv.advance_with_page(id)?;
                self.free_pages
                    .store(kv.free_pages() as u32, Ordering::Release);
                return Ok(p);
            }
            drop(kv);
            ensure!(
                self.with_cache(|c, kv| c.make_room(kv, 1)),
                "KV owner exhausted"
            );
        }
    }
}

#[test]
fn vision_tail_free_idle_and_active() -> Result<()> {
    let mut kv = KvAdmission::new(16, Default::default())?;
    let mut cache = VramPrefixCache::new(1);
    let _live = kv.alloc_exclusive_pages(12, 0)?.unwrap();
    assert!(!cache.borrow_tail(&mut kv, 12..16));
    let ns = Namespace {
        cache_salt: 1,
        namespace_epoch: 1,
        nonce: 2,
    };
    let prefix = vec![1; 64];
    let pages = kv.alloc_exclusive_pages(2, 0)?.unwrap();
    cache.index.insert(ns, 1, &prefix, 1);
    cache.entries.insert(
        1,
        Arc::new(VramEntry {
            id: 1,
            owner: ns,
            prefix: prefix.into(),
            media: Arc::from([]),
            pages: pages.into(),
            packed: 0,
            in_flight: 1,
            pin_until: None,
            last_used: Instant::now(),
            revoked: false,
        }),
    );
    cache.account(1, true);
    assert!(cache.borrow_tail(&mut kv, 12..16));
    assert_eq!(cache.stats.evictions, 0);
    cache.unhold(1, &mut kv);
    assert!(!cache.borrow_tail(&mut kv, 12..16));
    assert_eq!(cache.stats.evictions, 1);
    assert_eq!(kv.free_pages(), 4);
    let live = kv.alloc_exclusive_pages(2, 0)?.unwrap();
    assert!(cache.borrow_tail(&mut kv, 12..16));
    assert_eq!(kv.page_holder_count(12), 1);
    kv.release_retained_pages(&live);
    assert!(!cache.borrow_tail(&mut kv, 12..16));
    Ok(())
}

#[test]
fn eviction_preserves_shared_text_root_across_image_branches() -> Result<()> {
    let ns = Namespace {
        cache_salt: 1,
        namespace_epoch: 1,
        nonce: 1,
    };
    let mut kv = KvAdmission::new(16, Default::default())?;
    let mut cache = VramPrefixCache::new(1);
    let tokens = [200092; 192];
    let now = Instant::now();
    // The root branches into two different images. Neither image is
    // an ancestor of the other, so evict the older leaf first.
    for (id, len, age) in [(1, 64, 2), (2, 128, 1), (3, 192, 3)] {
        let media: Arc<[MediaTag]> = if id == 1 {
            Arc::from([])
        } else {
            Arc::from([MediaTag {
                first_token: 64,
                token_count: 4,
                grid: [1, 4, 4],
                codec: 1,
                sha256: [id as u8; 32],
            }])
        };
        let prefix = &tokens[..len];
        cache.index.insert_with_media(ns, 1, prefix, &media, id);
        cache.entries.insert(
            id,
            Arc::new(VramEntry {
                id,
                owner: ns,
                prefix: prefix.into(),
                media,
                pages: kv.alloc_exclusive_pages(len / 64, 0)?.unwrap().into(),
                packed: 1,
                in_flight: 0,
                pin_until: None,
                last_used: now - Duration::from_secs(age),
                revoked: false,
            }),
        );
        cache.account(id, true);
    }
    let a = cache.entries[&2].media.clone();
    let b = cache.entries[&3].media.clone();
    assert_eq!(cache.lookup(ns, &tokens, &a), Some(2));
    assert_eq!(cache.lookup(ns, &tokens, &b), Some(3));
    assert_eq!(cache.lookup(ns, &tokens, &[]), Some(1));
    let required = kv.free_pages() + 1;
    assert!(cache.make_room(&mut kv, required));
    assert_eq!(cache.lookup(ns, &tokens, &a), Some(2));
    assert_eq!(cache.lookup(ns, &tokens, &b), Some(1));
    assert_eq!(cache.stats.evictions, 1);
    Ok(())
}
