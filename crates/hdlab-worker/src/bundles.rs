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

/// OpenC maps and seals the sparse backing before the backend can report
/// page counts or padded strides. Use a conservative catalog for that
/// mapping only. The actual catalog determines every checkpoint offset.
pub fn mapping_budget(profile: &hdlab_core::planner::Profile, slots: u32) -> Result<u64> {
    use hdlab_core::planner::{GIB, align};
    let kv = crate::profile::profile_kv(profile)?;
    if matches!(
        profile.model.as_str(),
        "muse-glimmer-1.5" | "muse_glimmer15" | "muse-glimmer-1.5-30b"
    ) {
        use hdlab_core::state::KvFormat;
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
            5 * 2 * 8 * (2048 + 16) * row
        } else {
            0
        };
        return (256 + swa + draft + 2048 * 64 * kv.target)
            .checked_mul(2 * u64::from(slots))
            .context("Glimmer checkpoint mapping overflow");
    }
    let ceiling = profile.available_bytes.unwrap_or(80 * GIB);
    let ranks = profile.tp;
    // The recurrent state is resident for every slot. Include one draft
    // ring image and space for serialized state and page headers.
    let draft = if profile.dspark() && profile.draft != "dflash2" {
        crate::dspark::dspark_ring_bytes(1, profile.execution.draft_window_cap)?
    } else {
        0
    };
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
        let stride = bundle_extent(&catalog, tokens, 0)?;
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
        })
    }

    /// Return the published extent separately from the driver's transfer.
    pub fn prepare(&self, index: u64, op: &mut OffloadC, path: &[u64]) -> Result<(u64, u64)> {
        let offset = index
            .checked_mul(self.stride)
            .and_then(|n| n.checked_add(self.scratch))
            .context("checkpoint offset")?;
        let bytes = bundle_extent(&self.catalog, op.anchor_pos, offset)?;
        ensure!(bytes <= self.stride, "checkpoint exceeds physical pages");
        op.shm_offset = if self.scratch == 0 { offset } else { 0 };
        op.shm_bytes = bundle_extent(&self.driver, op.anchor_pos, op.shm_offset)?;
        if self.scratch != 0 && op.direction == 1 {
            self.stage(path, op.shm_bytes, offset, bytes, true)?;
        }
        Ok((offset, bytes))
    }

    pub fn complete(&self, op: &OffloadC, path: &[u64], offset: u64, bytes: u64) -> Result<()> {
        if self.scratch != 0 && op.direction == 0 {
            self.stage(path, op.shm_bytes, offset, bytes, false)?;
        }
        Ok(())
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
