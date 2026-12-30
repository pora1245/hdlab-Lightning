//! The CPU fixture serializes identical, full token arrays on every rank.
//! Keep one reusable staging image for that driver when the catalog is split.
//! A driver reporting split extents transfers directly to the catalog.
use crate::CONTEXT;
use anyhow::{Context, Result, ensure};
use hdlab_core::{
    planner::{bind_layout, bundle_extent},
    state::{BundleHeader, Execution, PageLayout},
};
use hdlab_sys::files::FileExt;
use hdlab_sys::{ModelCapsC, OffloadC};
use std::fs::File;

// @card model_gemma4
fn gemma4_ring_bytes(chunk_tokens: u32) -> u64 {
    50 * 2 * (1023 + u64::from(chunk_tokens.max(32))) * 16 * 256 * 2
}
// @end

// @card model_muse_glimmer15
/// Exact packed SWA + DFlash-2 state-ring extent (including 256B header)
/// for Glimmer 1.5 profiles. Matches `glimmer15_driver.cu::bundle_layout`.
pub fn glimmer_state_bytes(profile: &hdlab_core::planner::Profile) -> Result<u64> {
    use hdlab_core::{planner::align, state::KvFormat};
    let kv = crate::profile::profile_kv(profile)?;
    // Mirror table_width and ModelConfig. Target SWA has three times
    // as many layers as global KV, and retains a whole prefill chunk.
    let rows = 2048 + u64::from(profile.chunk_tokens) - 1;
    let rows = if profile.execution.kv_format == KvFormat::Bf16 {
        rows
    } else {
        align(rows, 64)?
    };
    let swa = align(rows * 3 * kv.target, 256)?;
    // DFlash2Config uses the assistant window plus one 16-token block.
    let draft = if profile.draft == "dflash2" {
        let row = match profile.execution.draft_kv_format {
            KvFormat::Bf16 => 256,
            KvFormat::RhtInt8Kv => 132,
            _ => anyhow::bail!("unsupported DFlash-2 KV format"),
        };
        align(5 * 2 * 8 * (2048 + 16) * row, 256)?
    } else {
        0
    };
    256u64
        .checked_add(swa)
        .and_then(|n| n.checked_add(draft))
        .context("Glimmer state-ring size overflow")
}

/// Page-aligned sparse memfd stride for a single Glimmer 2-tier state slot.
pub fn glimmer_state_slot_stride(profile: &hdlab_core::planner::Profile) -> Result<u64> {
    hdlab_core::planner::align(glimmer_state_bytes(profile)?, 4096)
}
// @end

/// Sparse memfd slot pool for 2-tier VRAM prefix cache state rings (SWA + draft).
/// Global KV pages remain zero-copy in VRAM; only the state ring occupies host RAM.
pub struct StatePool {
    base: u64,
    stride: u64,
    allocated: Vec<u64>,
    reclaiming: Vec<bool>,
}

impl StatePool {
    pub fn new(file: &File, base: u64, extent: u64, packed: u64, align: u64) -> Result<Self> {
        ensure!(
            base.is_multiple_of(4096) && base <= extent && extent <= file.metadata()?.len(),
            "VRAM state pool extent [{base}..{extent}) exceeds backing file"
        );
        ensure!(
            packed > 0 && align >= 64 && align.is_power_of_two(),
            "invalid VRAM state pool geometry"
        );
        let page_align = align.max(4096);
        let stride = packed
            .checked_next_multiple_of(page_align)
            .context("VRAM state slot stride overflow")?;
        let count = ((extent - base) / stride).min(u32::MAX as u64) as usize;
        ensure!(
            count > 0,
            "VRAM state pool requires at least {stride} bytes, got {}",
            extent - base
        );
        Ok(Self {
            base,
            stride,
            allocated: vec![0; count],
            reclaiming: vec![false; count],
        })
    }

    pub fn slot_count(&self) -> usize {
        self.allocated.len()
    }

    pub fn slot_stride(&self) -> u64 {
        self.stride
    }

    pub fn slot_offset(&self, index: u32) -> Result<u64> {
        let slot = index as usize;
        ensure!(slot < self.allocated.len(), "VRAM state slot out of range");
        ensure!(!self.reclaiming[slot], "VRAM state slot is reclaiming");
        u64::from(index)
            .checked_mul(self.stride)
            .and_then(|n| n.checked_add(self.base))
            .context("VRAM state slot offset overflow")
    }

    /// Record dirty extent before SAVE so failed/partial transfers still get punched.
    pub fn mark_dirty(&mut self, index: u32) -> Result<()> {
        let slot = index as usize;
        ensure!(
            slot < self.allocated.len() && !self.reclaiming[slot],
            "VRAM state slot unavailable"
        );
        self.allocated[slot] = self.stride;
        Ok(())
    }

    /// Reserve a dirty slot for async hole-punching without allowing concurrent reuse.
    pub fn begin_reclaim(&mut self, index: u32) -> Result<Option<(u64, u64, u64)>> {
        let slot = index as usize;
        ensure!(slot < self.allocated.len(), "VRAM state slot out of range");
        ensure!(!self.reclaiming[slot], "VRAM state slot already reclaiming");
        let prev = self.allocated[slot];
        if prev == 0 {
            return Ok(None);
        }
        let offset = self.slot_offset(index)?;
        self.reclaiming[slot] = true;
        Ok(Some((offset, self.stride, prev)))
    }

    pub fn finish_reclaim(&mut self, index: u64, ok: bool) {
        if let Ok(slot) = usize::try_from(index)
            && slot < self.allocated.len()
        {
            self.reclaiming[slot] = false;
            if ok {
                self.allocated[slot] = 0;
            }
        }
    }
}

/// OpenC maps and seals the sparse backing before the backend can report
/// page counts or padded strides. Use a conservative catalog for that
/// mapping only. The actual catalog determines every checkpoint offset.
pub fn mapping_budget(profile: &hdlab_core::planner::Profile, slots: u32) -> Result<u64> {
    use hdlab_core::planner::{GIB, align};
    let kv = crate::profile::profile_kv(profile)?;
    // @card model_deepseek_v41_flash
    if profile.deepseek_v41() {
        // Each rank serializes its own rings, carry and padded KV pages.
        let rank_image = (4 << 20) + CONTEXT * align(kv.target, 64)?;
        return rank_image
            .checked_mul(u64::from(profile.tp))
            .and_then(|bytes| bytes.checked_mul(2 * u64::from(slots)))
            .context("DeepSeek checkpoint mapping overflow");
    }
    // @end
    // @card model_gemma4
    if profile.gemma4() {
        let ring = gemma4_ring_bytes(profile.chunk_tokens);
        return (4096 + ring + 2048 * 64 * kv.target)
            .checked_mul(2 * u64::from(slots))
            .context("Gemma checkpoint mapping overflow");
    }
    // @end
    // @card model_muse_glimmer15
    if profile.glimmer() {
        let state = glimmer_state_bytes(profile)?;
        return (state + 2048 * 64 * kv.target)
            .checked_mul(2 * u64::from(slots))
            .context("Glimmer checkpoint mapping overflow");
    }
    // @end
    let ceiling = profile.available_bytes.unwrap_or(80 * GIB);
    let ranks = profile.tp;
    // The recurrent state is resident for every slot. Include one draft
    // ring image and space for serialized state and page headers.
    // @card capability_drafter
    let draft = if profile.dspark() && profile.draft != "dflash2" {
        crate::dspark::dspark_ring_bytes(1, profile.execution.draft_window_cap)?
    } else {
        0
    };
    // @end let draft = 0;
    let state = (ceiling / u64::from(slots.max(1)))
        .checked_add(draft)
        .and_then(|n| n.checked_add(4096))
        .context("checkpoint state overflow")?;
    let token = kv.kv_tok()?;
    let page = align(token, 4096)?
        .checked_mul(64)
        .and_then(|n| n.checked_add(4096))
        .context("checkpoint page overflow")?;
    let catalog = ModelCapsC {
        rank_count: ranks,
        bundle_state_bytes: [state; 4],
        bundle_page_bytes: [page; 4],
        bundle_align: [4096; 4],
        ..Default::default()
    };
    let tokens = CONTEXT.min(ceiling / token);
    bundle_extent(&catalog, tokens, 0)?
        .checked_mul(2 * u64::from(slots))
        .context("checkpoint mapping overflow")
}

pub struct Bundles {
    file: File,
    driver: ModelCapsC,
    catalog: ModelCapsC,
    pub header: BundleHeader,
    scratch: u64,
    stride: u64,
    allocated: Vec<u64>,
}

impl Bundles {
    pub fn new(
        file: File,
        driver: ModelCapsC,
        execution: Execution,
        slots: u32,
        pages: u64,
        budget: u64,
    ) -> Result<Self> {
        let mut catalog = driver;
        let header = bind_layout(&mut catalog, execution)?;
        let mut tokens = CONTEXT.min(pages.saturating_mul(64));
        if driver.context_tokens != 0 {
            tokens = tokens.min(u64::from(driver.context_tokens));
        }
        // In legacy RAM-bundle offload mode, clamp per-bundle token capacity so very large
        // single-request context ceilings (e.g. 512K-1M) never exceed the mapped host budget.
        let slot_count = 2u64.saturating_mul(u64::from(slots));
        if slot_count > 0 && budget > 0 {
            let max_per_slot = budget / slot_count;
            while tokens > 4096
                && bundle_extent(&catalog, tokens, 0).map_or(true, |b| b > max_per_slot)
            {
                tokens = ((tokens / 2) / 64).max(64) * 64;
            }
        }
        let raw_stride = bundle_extent(&catalog, tokens, 0)?;
        let scratch = if catalog.bundle_state_bytes == driver.bundle_state_bytes {
            0
        } else {
            // This adapter is specific to the uniform host fixture.
            for r in 0..driver.rank_count as usize {
                ensure!(
                    driver.bundle_state_bytes[r] == 128
                        && driver.bundle_page_bytes[r] == 256
                        && driver.bundle_align[r] == 64
                );
            }
            bundle_extent(&driver, tokens, 0)?
        };
        // Prefer page-aligned slot strides when they fit the pre-allocated mapping budget,
        // so hole-punching can reclaim every page of an evicted slot without crossing boundaries.
        let aligned_stride = raw_stride
            .checked_next_multiple_of(4096)
            .unwrap_or(raw_stride);
        let stride = if aligned_stride
            .checked_mul(2 * u64::from(slots))
            .and_then(|n| n.checked_add(scratch))
            .is_some_and(|n| n <= budget)
        {
            aligned_stride
        } else {
            raw_stride
        };
        let size = stride
            .checked_mul(2 * u64::from(slots))
            .and_then(|n| n.checked_add(scratch))
            .context("checkpoint capacity overflow")?;
        ensure!(
            size <= budget && budget <= file.metadata()?.len(),
            "checkpoint layout requires {size} bytes, mapped {budget}"
        );
        Ok(Self {
            file,
            driver,
            catalog,
            header,
            scratch,
            stride,
            allocated: vec![0; 2 * slots as usize],
        })
    }

    pub fn slot_offset(&self, index: u64) -> Result<u64> {
        index
            .checked_mul(self.stride)
            .and_then(|n| n.checked_add(self.scratch))
            .context("checkpoint offset")
    }

    /// Return `(base_state_bytes, per_page_bytes)` for host-side byte budgeting.
    /// Exact when each rank's page stride is alignment-multiple (true for Qwen/Glimmer).
    /// Actual `slot.bytes` is always updated from the authoritative `SAVE` reply.
    pub fn base_and_page_bytes(&self) -> Result<(u64, u64)> {
        let base = bundle_extent(&self.catalog, 0, 0)?;
        let one_page = bundle_extent(&self.catalog, 64, 0)?;
        Ok((base, one_page.saturating_sub(base)))
    }

    /// Compute the memfd byte range for a slot reclaim without modifying `allocated`.
    pub fn reclaim_range(&self, index: u64) -> Result<Option<(u64, u64, u64)>> {
        let slot = usize::try_from(index)?;
        ensure!(slot < self.allocated.len(), "checkpoint slot out of range");
        let prev = self.allocated[slot];
        if prev == 0 {
            return Ok(None);
        }
        let offset = self.slot_offset(index)?;
        let len = prev
            .checked_next_multiple_of(4096)
            .unwrap_or(self.stride)
            .min(self.stride);
        Ok(Some((offset, len, prev)))
    }

    pub fn finish_reclaim(&mut self, index: u64, ok: bool) {
        if ok
            && let Ok(slot) = usize::try_from(index)
            && slot < self.allocated.len()
        {
            self.allocated[slot] = 0;
        }
    }

    /// Return the published extent separately from the driver's transfer.
    pub fn prepare(&self, index: u64, op: &mut OffloadC, path: &[u64]) -> Result<(u64, u64)> {
        let offset = self.slot_offset(index)?;
        let bytes = bundle_extent(&self.catalog, op.anchor_pos, offset)?;
        ensure!(bytes <= self.stride, "checkpoint exceeds physical pages");
        op.shm_offset = if self.scratch == 0 { offset } else { 0 };
        op.shm_bytes = bundle_extent(&self.driver, op.anchor_pos, op.shm_offset)?;
        if self.scratch != 0 && op.direction == 1 {
            self.stage(path, op.shm_bytes, offset, bytes, true)?;
        }
        Ok((offset, bytes))
    }

    /// A failed SAVE may have written any part of the requested extent.
    /// Preserve the old tail until a successful completion can punch it.
    pub fn mark_dirty(&mut self, index: u64, bytes: u64) -> Result<()> {
        let slot = usize::try_from(index)?;
        ensure!(slot < self.allocated.len(), "checkpoint slot out of range");
        self.allocated[slot] = self.allocated[slot].max(bytes);
        Ok(())
    }

    pub fn complete(
        &mut self,
        index: u64,
        op: &OffloadC,
        path: &[u64],
        offset: u64,
        bytes: u64,
    ) -> Result<()> {
        if self.scratch != 0 && op.direction == 0 {
            self.stage(path, op.shm_bytes, offset, bytes, false)?;
        }
        if op.direction == 0 {
            let slot = usize::try_from(index)?;
            ensure!(slot < self.allocated.len(), "checkpoint slot out of range");
            let prev = self.allocated[slot];
            if prev > bytes {
                let tail_end = prev.min(self.stride);
                if let Err(err) =
                    hdlab_sys::files::punch_hole(&self.file, offset + bytes, tail_end - bytes)
                {
                    eprintln!(
                        "hdlab-worker: checkpoint tail punch_hole failed (slot={slot}, off={}, len={}): {err}",
                        offset + bytes,
                        tail_end - bytes
                    );
                    // Retain the larger high-water mark so a later reclaim retries.
                    return Ok(());
                }
            }
            self.allocated[slot] = bytes;
        }
        Ok(())
    }

    /// Release all backing pages owned by an evicted checkpoint slot (best-effort).
    #[cfg(test)]
    pub fn reclaim_slot(&mut self, index: u64) -> Result<u64> {
        let Some((offset, len, prev)) = self.reclaim_range(index)? else {
            return Ok(0);
        };
        if let Err(err) = hdlab_sys::files::punch_hole(&self.file, offset, len) {
            eprintln!("hdlab-worker: checkpoint reclaim punch_hole failed (slot={index}): {err}");
            return Ok(0);
        }
        self.finish_reclaim(index, true);
        Ok(prev)
    }

    fn stage(
        &self,
        path: &[u64],
        transfer: u64,
        offset: u64,
        bytes: u64,
        restore: bool,
    ) -> Result<()> {
        let mut full = vec![0; usize::try_from(transfer)?];
        let mut packed = vec![0; usize::try_from(bytes)?];
        if restore {
            self.file.read_exact_at(&mut packed, offset)?;
        } else {
            self.file.read_exact_at(&mut full, 0)?;
        }
        let layout = PageLayout::new(self.header.cp_kv_degree())?;
        let degree = usize::from(layout.degree());
        let ranks = self.driver.rank_count as usize;
        let full_stride = full.len() / ranks;
        let rank_stride = packed.len() / ranks;
        let state = self.driver.bundle_state_bytes[0] as usize;
        let page = self.driver.bundle_page_bytes[0] as usize;
        ensure!(
            state + path.len() * page == full_stride
                && state + path.len().div_ceil(degree) * page <= rank_stride
        );
        let transfer = |raw: &mut [u8], saved: &mut [u8]| {
            if restore {
                raw.copy_from_slice(saved)
            } else {
                saved.copy_from_slice(raw)
            }
        };
        for (rank, image) in full.chunks_exact_mut(full_stride).enumerate() {
            let start = rank * rank_stride;
            transfer(&mut image[..state], &mut packed[start..start + state]);
            for (i, &id) in path.iter().enumerate() {
                let owner = rank / degree * degree + usize::from(layout.page_owner_rank(id));
                // Save one copy. Reconstruct the mock's duplicate CPU images
                // on read so the ABI driver can check every original checksum.
                if rank == owner || restore {
                    let src = state + i * page;
                    let dst = owner * rank_stride + state + (i / degree) * page;
                    transfer(&mut image[src..src + page], &mut packed[dst..dst + page]);
                }
            }
        }
        if restore {
            self.file.write_all_at(&full, 0)?;
        } else {
            self.file.write_all_at(&packed, offset)?;
        }
        Ok(())
    }
}

#[test]
fn bf16_checkpoint_stride_uses_physical_pages() -> Result<()> {
    let execution = Execution {
        kv_format: hdlab_core::state::KvFormat::Bf16,
        ..Default::default()
    };
    let mut caps = ModelCapsC {
        rank_count: 1,
        layout_id: 1,
        ..Default::default()
    };
    caps.bundle_page_bytes[0] = 64 * 12 * (2048 + 128) + 64;
    caps.bundle_state_bytes[0] = 256 << 20;
    caps.bundle_align[0] = 64;
    let pages = 3072;
    let size = 2 * bundle_extent(&caps, pages * 64, 0)?;
    assert!(size > 8 << 30);
    let mut profile = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/qwen38_fitq10_tp1_c1_dspark.toml"
    ))?;
    profile.execution.kv_format = execution.kv_format;
    assert!(mapping_budget(&profile, 1)? >= size);
    let file = hdlab_sys::files::temporary(c"hdlab-bf16")?;
    file.set_len(size)?;
    file.write_all_at(b"head", 0)?;
    file.write_all_at(b"tail", size - 4)?;
    let mut word = [0; 4];
    file.read_exact_at(&mut word, 0)?;
    assert_eq!(&word, b"head");
    file.read_exact_at(&mut word, size - 4)?;
    assert_eq!(&word, b"tail");
    assert_eq!(
        file.read_exact_at(&mut word, size - 1).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    let bundles = Bundles::new(file, caps, execution, 1, pages, size)?;
    assert_eq!(bundles.stride * 2, size);
    Ok(())
}

#[test]
fn glimmer_checkpoint_capacity() -> Result<()> {
    use hdlab_core::{
        planner::{GIB, Profile},
        state::KvFormat,
    };
    let mut p = Profile::load(include_str!(
        "../../../configs/glimmer15_fitq10_tp1_5080.toml"
    ))?;
    p.execution.kv_format = KvFormat::RhtInt8Kv;
    p.execution.draft_kv_format = KvFormat::RhtInt8Kv;
    for (gib, slots, chunk) in [(12, 1, 512), (16, 4, 512), (80, 128, 1024)] {
        p.available_bytes = Some(gib * GIB);
        p.chunk_tokens = chunk;
        for draft in [false, true] {
            p.draft = if draft { "dflash2" } else { "off" }.into();
            let mut caps = ModelCapsC {
                rank_count: 1,
                layout_id: 1,
                context_tokens: 131072,
                ..Default::default()
            };
            caps.bundle_align[0] = 256;
            caps.bundle_page_bytes[0] = 13 * 2 * 2 * 8448;
            caps.bundle_state_bytes[0] = 256
                + 39 * 2 * 2 * (2048 + u64::from(chunk)) * 132
                + if draft { 5 * 2 * 8 * 129 * 2112 } else { 0 };
            let budget = mapping_budget(&p, slots)?;
            assert_eq!(
                budget,
                bundle_extent(&caps, 131072, 0)? * 2 * u64::from(slots)
            );
            // Exercise the real file path at one slot without creating huge Windows temporary files.
            let file = hdlab_sys::files::temporary(c"hdlab-glimmer")?;
            let size = mapping_budget(&p, 1)?;
            file.set_len(size)?;
            let bundles = Bundles::new(file, caps, p.execution, 1, 4096, size)?;
            assert_eq!(bundles.scratch, 0);
            assert_eq!(bundles.stride * 2, size);
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn reclaim_and_shrink_punch_memfd_pages() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let execution = Execution::default();
    let mut caps = ModelCapsC {
        rank_count: 1,
        layout_id: 1,
        ..Default::default()
    };
    caps.bundle_state_bytes[0] = 4 << 20;
    caps.bundle_page_bytes[0] = 1 << 20;
    caps.bundle_align[0] = 4096;
    let budget = mapping_budget_for_test(&caps, 1, 16)?;
    let file = hdlab_sys::files::temporary(c"hdlab-bundles-punch")?;
    file.set_len(budget)?;
    let mut bundles = Bundles::new(file, caps, execution, 1, 16, budget)?;
    let (base, page) = bundles.base_and_page_bytes()?;
    assert_eq!((base, page), (4 << 20, 1 << 20));
    let pages: Vec<u64> = (0..8).collect();
    let mut op = OffloadC {
        direction: 0,
        anchor_pos: 8 * 64,
        ..Default::default()
    };
    let (off0, bytes0) = bundles.prepare(0, &mut op, &pages)?;
    let data = vec![0xABu8; bytes0 as usize];
    bundles.file.write_all_at(&data, off0)?;
    bundles.complete(0, &op, &pages, off0, bytes0)?;
    assert_eq!(bundles.allocated[0], bytes0);
    assert!(bundles.file.metadata()?.blocks() * 512 >= bytes0);
    // Shrink-overwrite slot 0 with a smaller checkpoint (2 pages = 6 MiB).
    op.anchor_pos = 2 * 64;
    let (off_s, bytes_s) = bundles.prepare(0, &mut op, &pages[..2])?;
    assert_eq!(off_s, off0);
    bundles.complete(0, &op, &pages[..2], off_s, bytes_s)?;
    let after_shrink = bundles.file.metadata()?.blocks() * 512;
    assert!(
        after_shrink <= bytes_s + (512 << 10),
        "after_shrink={after_shrink}, bytes_s={bytes_s}"
    );
    // Full reclaim frees all pages for slot 0.
    assert_eq!(bundles.reclaim_slot(0)?, bytes_s);
    assert_eq!(bundles.allocated[0], 0);
    assert_eq!(bundles.file.metadata()?.blocks() * 512, 0);
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
fn mapping_budget_for_test(caps: &ModelCapsC, slots: u32, pages: u64) -> Result<u64> {
    let stride = bundle_extent(caps, pages * 64, 0)?.next_multiple_of(4096);
    Ok(stride * 2 * u64::from(slots))
}

#[test]
fn gemma4_profile() {
    let p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/gemma4_31b_bf16_tp1.toml"
    ))
    .unwrap();
    assert_eq!(
        mapping_budget(&p, 1).unwrap(),
        2 * (4096 + 819200 * 1535 + 2048 * 5242880u64)
    );
    assert_eq!(gemma4_ring_bytes(1), 819200 * 1055);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn state_pool_reclaim_punches_memfd_pages() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let stride = 64u64 << 10;
    let base = 4096u64;
    let total = base + stride * 3;
    let file = hdlab_sys::files::temporary(c"hdlab-vram-states-test")?;
    file.set_len(total)?;
    let mut pool = StatePool::new(&file, base, total, stride - 512, 256)?;
    assert_eq!(pool.slot_count(), 3);
    assert_eq!(pool.slot_stride(), stride);
    let off1 = pool.slot_offset(1)?;
    assert_eq!(off1, base + stride);
    pool.mark_dirty(1)?;
    let data = vec![0x5Au8; stride as usize];
    file.write_all_at(&data, off1)?;
    assert!(file.metadata()?.blocks() * 512 >= stride);
    let (ro, rl, prev) = pool.begin_reclaim(1)?.expect("dirty slot");
    assert_eq!((ro, rl, prev), (off1, stride, stride));
    // Reclaiming slot must reject concurrent offset/dirty reuse until finished.
    assert!(pool.slot_offset(1).is_err());
    hdlab_sys::files::punch_hole(&file, ro, rl)?;
    pool.finish_reclaim(1, true);
    assert_eq!(file.metadata()?.blocks() * 512, 0);
    assert!(pool.begin_reclaim(1)?.is_none());
    assert_eq!(pool.slot_offset(1)?, off1);
    Ok(())
}

#[test]
fn deepseek_mapping_scales_with_actual_ranks() -> Result<()> {
    let mut p = hdlab_core::planner::Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq20_tp2.toml"
    ))?;
    for ranks in 1..=4 {
        p.tp = ranks;
        assert_eq!(
            mapping_budget(&p, 32)?,
            2 * 32 * u64::from(ranks) * ((4 << 20) + 1_048_576 * 1152)
        );
    }
    Ok(())
}
