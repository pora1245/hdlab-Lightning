#![deny(warnings)]
use hdlab_sys::files::{FileExt, borrow};
use hdlab_sys::*;
fn bundle_file(bytes: u64) -> std::fs::File {
    let file = files::temporary(c"mock-bundle").unwrap();
    file.set_len(bytes).unwrap();
    file
}
fn slot(id: u32, generation: u64) -> SlotStepDescC {
    SlotStepDescC {
        op: 1,
        slot_id: id,
        state_slot_id: id,
        conv_state_slot: id,
        slot_generation: generation,
        state_generation: generation,
        seq_id: 90 + u64::from(id),
        namespace_epoch: 7,
        cache_salt: 19,
        sampler: SamplerC {
            top_p: 1.,
            repetition_penalty: 1.,
            remaining_tokens: 10,
            ..Default::default()
        },
        ..Default::default()
    }
}
fn submit(group: &mut GroupHandle, s: Step<'_>) -> Result<SlotResultC> {
    let mut results = [SlotResultC::default()];
    group.run(
        s,
        Output {
            slots: &mut results,
            tokens: &mut [TokenResultC::default()],
            scores: &mut [],
        },
    )?;
    Ok(results[0])
}
#[test]
fn layout_and_raw_headers() {
    assert_eq!(unsafe { hdlab_abi_version() }, 1);
    let mut g = GroupC::default();
    let mut p = ProbeC::default();
    for bad in [
        OpenC {
            reserved0: 1,
            ..Default::default()
        },
        OpenC {
            struct_size: 2,
            ..Default::default()
        },
        OpenC {
            abi_version: 0,
            ..Default::default()
        },
    ] {
        assert_eq!(unsafe { hdlab_backend_probe(&bad, &mut g, &mut p) }.code, 1);
    }
    assert_eq!(unsafe { hdlab_arena_seal(std::ptr::null()) }.code, 1);
    assert_eq!(CompletionC::default().result.struct_size, 248);
    assert_eq!(SlotStepDescC::default().sampler.struct_size, 112);
}
#[test]
fn rejects_before_publication_and_fences_fatal() {
    let mut mock = ChaosMockBackend::new(11, 2, 1).unwrap();
    let mut d = slot(0, 1);
    submit(
        &mut mock.group,
        Step {
            slots: &[d],
            ..Default::default()
        },
    )
    .unwrap();
    d.op = 0;
    d.row_count = 1;
    d.token_count = 1;
    let row = RowC {
        slot_generation: 1,
        cache_salt: 19,
        sample: 1,
        write_mask: 1,
        grammar_index: HDLAB_NONE,
        ..Default::default()
    };
    let run = |group: &mut GroupHandle, mut d: SlotStepDescC, row: RowC| {
        d.page_count = row.write_mask;
        let pages = [PageRefC {
            generation: 1,
            ..Default::default()
        }];
        submit(
            group,
            Step {
                kind: 2,
                slots: &[d],
                rows: &[row],
                ids: &[42],
                pages: &pages[..d.page_count as usize],
                bucket_rows: 1,
                ..Default::default()
            },
        )
    };
    assert_eq!(
        run(&mut mock.group, d, RowC { reserved: 1, ..row })
            .unwrap_err()
            .0
            .code,
        1
    );
    assert_eq!(
        run(&mut mock.group, SlotStepDescC { cache_salt: 3, ..d }, row)
            .unwrap_err()
            .0
            .code,
        5
    );
    assert_eq!(
        run(
            &mut mock.group,
            d,
            RowC {
                write_mask: 0,
                ..row
            }
        )
        .unwrap()
        .new_committed_pos,
        0
    );
    assert_eq!(run(&mut mock.group, d, row).unwrap().new_committed_pos, 1);
    assert!(run(&mut mock.group, d, row).is_err());
    mock.fail_next = Some(11);
    assert!(
        mock.run(
            Step::default(),
            Output {
                slots: &mut [],
                tokens: &mut [],
                scores: &mut []
            }
        )
        .is_err()
    );
    assert!(mock.group.stats().is_err());
}
#[test]
fn transfer_lifetime_and_generation() {
    let file = bundle_file(1024);
    let mut g = GroupHandle::open(12, &[0, 1], 0, None, Some((borrow(&file), 1024))).unwrap();
    drop(file);
    let config = ArenaConfigC {
        n_active: 1,
        n_transit: 1,
        chunk_tokens: 64,
        bucket_rows: 64,
        pages: 2,
        ..Default::default()
    };
    let (caps, _) = g.query(&config).unwrap();
    assert!(g.init_and_seal(&config, caps.layout_id + 1).is_err());
    g.init_and_seal(&config, caps.layout_id).unwrap();
    let d = slot(0, 1);
    submit(
        &mut g,
        Step {
            slots: &[d],
            ..Default::default()
        },
    )
    .unwrap();
    let mut o = OffloadC {
        slot_generation: 1,
        state_generation: 1,
        namespace_epoch: 7,
        cache_salt: 19,
        bundle_id: 1,
        bundle_generation: 2,
        shm_bytes: 255,
        ..Default::default()
    };
    assert!(g.enqueue(o, &[]).is_err());
    o.shm_bytes += 1;
    let id = g.enqueue(o, &[]).unwrap();
    assert!(g.enqueue(o, &[]).is_err());
    assert!(
        g.poll(&TransferIdC {
            namespace_epoch: 8,
            ..id
        })
        .is_err()
    );
    g.cancel(&id).unwrap();
    g.cancel(&id).unwrap();
    assert_eq!(g.poll(&id).unwrap().state, 0);
    assert_eq!(g.poll(&id).unwrap().state, 2);
    assert!(g.poll(&id).is_err());
    let id = g.enqueue(o, &[]).unwrap();
    assert_eq!(g.poll(&id).unwrap().state, 0);
    let c = g.poll(&id).unwrap();
    assert_eq!((c.state, c.completed_rank_mask, c.bytes_done), (1, 3, 256));
    g.enqueue(o, &[]).unwrap();
    drop(g);
    assert!(GroupHandle::open(12, &[0], 0, None, None).is_err());
    assert!(ChaosMockBackend::new(13, 1, 1).is_ok());
}

fn transfer(g: &mut GroupHandle, o: OffloadC, pages: &[PageRefC]) -> CompletionC {
    let mut scratch = pages.to_vec();
    let id = g.enqueue(o, &scratch).unwrap();
    scratch.fill(PageRefC::default()); // No borrowed pointer may survive enqueue.
    assert_eq!(g.poll(&id).unwrap().state, 0);
    g.poll(&id).unwrap()
}

#[test]
fn staging_control_and_decode() {
    use std::time::{Duration, Instant};
    const N: usize = 32;
    let mut control = Vec::new();
    for t in [64u64, 32768] {
        let file = bundle_file(128 + t * 4);
        let mut g =
            GroupHandle::open(100 + t, &[0], 0, None, Some((borrow(&file), 128 + t * 4))).unwrap();
        let cfg = ArenaConfigC {
            n_active: N as u32,
            n_transit: 1,
            chunk_tokens: 4096,
            bucket_rows: 4096,
            pages: 513 * N as u64,
            ..Default::default()
        };
        let (c, _) = g.query(&cfg).unwrap();
        g.init_and_seal(&cfg, c.layout_id).unwrap();
        let mut d = slot(0, 1);
        submit(
            &mut g,
            Step {
                slots: &[d],
                ..Default::default()
            },
        )
        .unwrap();
        let mut pages: Vec<_> = (0..t / 64)
            .map(|id| PageRefC {
                id,
                generation: 1,
                ..Default::default()
            })
            .collect();
        let m = t.min(4096);
        for base in (0..t).step_by(m as usize) {
            let rows: Vec<_> = (0..m)
                .map(|i| RowC {
                    token_index: i as u32,
                    slot_generation: 1,
                    cache_salt: 19,
                    position: base + i,
                    write_mask: 1,
                    grammar_index: HDLAB_NONE,
                    ..Default::default()
                })
                .collect();
            let step = SlotStepDescC {
                op: 0,
                committed_pos: base,
                valid_tail_tokens: if base == 0 { 0 } else { 64 },
                row_count: m as u32,
                token_count: m as u32,
                page_count: (m / 64) as u32,
                ..d
            };
            submit(
                &mut g,
                Step {
                    kind: 1,
                    bucket_rows: m as u32,
                    slots: &[step],
                    ids: &vec![17; m as usize],
                    rows: &rows,
                    pages: &pages[base as usize / 64..(base + m) as usize / 64],
                    ..Default::default()
                },
            )
            .unwrap();
        }
        let mut o = OffloadC {
            slot_generation: 1,
            state_generation: 1,
            namespace_epoch: 7,
            cache_salt: 19,
            bundle_id: 2,
            bundle_generation: 1,
            shm_bytes: 128 + t * 4,
            anchor_pos: t,
            ..Default::default()
        };
        assert_eq!(transfer(&mut g, o, &pages).state, 1);
        let mut word = [0u8; 4];
        file.read_exact_at(&mut word, 128 + t * 4 - 4).unwrap();
        assert_eq!(i32::from_le_bytes(word), 17);
        d.op = 2;
        d.committed_pos = t;
        d.valid_tail_tokens = 64;
        submit(
            &mut g,
            Step {
                slots: &[d],
                ..Default::default()
            },
        )
        .unwrap();
        let mut timings = Vec::new();
        let mut results = [SlotResultC::default(); N];
        let mut tokens = [TokenResultC::default(); N];
        o.direction = 1;
        for generation in 2..352 {
            let mut slots: [_; N] = std::array::from_fn(|i| slot(i as u32, generation));
            let mut rows = [RowC::default(); N];
            let mut adds = [PageRefC::default(); N];
            let start = Instant::now();
            let bound = g.run(
                Step {
                    slots: &slots,
                    ..Default::default()
                },
                Output {
                    slots: &mut results,
                    tokens: &mut [],
                    scores: &mut [],
                },
            );
            let elapsed = start.elapsed();
            bound.unwrap();
            if generation >= 52 {
                control.push(elapsed)
            }
            for i in 0..N {
                o.slot_generation = generation;
                o.state_generation = generation;
                o.slot_id = i as u32;
                o.state_slot_id = i as u32;
                for (j, page) in pages.iter_mut().enumerate() {
                    page.generation = generation;
                    page.id = (i * 513 + j) as u64
                }
                assert_eq!(transfer(&mut g, o, &pages).state, 1);
                slots[i] = SlotStepDescC {
                    op: 0,
                    committed_pos: t,
                    valid_tail_tokens: 64,
                    row_start: i as u32,
                    row_count: 1,
                    token_offset: i as u32,
                    token_count: 1,
                    page_start: i as u32,
                    page_count: 1,
                    ple_tail_start: 2 * i as u32,
                    ple_tail_count: 2,
                    rollback_token_cursor: t,
                    state_restore_cursor: t,
                    ..slots[i]
                };
                rows[i] = RowC {
                    slot_index: i as u32,
                    token_index: i as u32,
                    position: t,
                    slot_generation: generation,
                    cache_salt: 19,
                    write_mask: 1,
                    sample: 1,
                    grammar_index: HDLAB_NONE,
                    ..Default::default()
                };
                adds[i] = PageRefC {
                    id: (i * 513 + 512) as u64,
                    generation,
                    ..Default::default()
                };
            }
            let step = Step {
                kind: 2,
                bucket_rows: N as u32,
                slots: &slots,
                rows: &rows,
                ids: &[27; N],
                tail: &[17; N * 2],
                pages: &adds,
                ..Default::default()
            };
            let bytes = size_of::<StepPlanC>()
                + size_of_val(step.slots)
                + size_of_val(step.rows)
                + size_of_val(step.ids)
                + size_of_val(step.tail)
                + size_of_val(step.pages);
            assert_eq!(bytes, 12160);
            let start = Instant::now();
            let decoded = g.run(
                step,
                Output {
                    slots: &mut results,
                    tokens: &mut tokens,
                    scores: &mut [],
                },
            );
            let elapsed = start.elapsed();
            assert_eq!(decoded.unwrap(), (N, N, 0));
            assert!(results.iter().all(|r| r.new_committed_pos == t + 1));
            if generation >= 52 {
                timings.push(elapsed)
            }
            for (i, s) in slots.iter_mut().enumerate() {
                *s = SlotStepDescC {
                    op: 2,
                    committed_pos: t + 1,
                    valid_tail_tokens: 1,
                    ..slot(i as u32, generation)
                }
            }
            g.run(
                Step {
                    slots: &slots,
                    ..Default::default()
                },
                Output {
                    slots: &mut results,
                    tokens: &mut [],
                    scores: &mut [],
                },
            )
            .unwrap();
        }
        timings.sort_unstable();
        println!("mock t={t}, 32 rows, 12160 bytes, p99 {:?}", timings[296]);
        assert!(timings[296] <= Duration::from_micros(20));
        file.write_all_at(&[99], 128).unwrap();
        submit(
            &mut g,
            Step {
                slots: &[slot(0, 352)],
                ..Default::default()
            },
        )
        .unwrap();
        for (i, page) in pages.iter_mut().enumerate() {
            page.generation = 352;
            page.id = i as u64
        }
        let corrupt = transfer(
            &mut g,
            OffloadC {
                slot_id: 0,
                state_slot_id: 0,
                slot_generation: 352,
                state_generation: 352,
                ..o
            },
            &pages,
        );
        assert_eq!((corrupt.state, corrupt.result.code), (3, 7));
    }
    control.sort_unstable();
    println!("32-slot bind p99 {:?}", control[593]);
    assert!(control[593] <= Duration::from_micros(20));
}

#[test]
fn vram_header_generation_digest_and_copy() {
    let (mock, caps) = ChaosMockBackend::with_slots(3001, 1, 2, 1, None, None, 1).unwrap();
    assert_ne!(caps.feature_bits & (1 << 11), 0);
    let mut g = mock.group;
    let page = |id| PageRefC {
        id,
        generation: id + 1,
        ..Default::default()
    };
    let control = |g: &mut GroupHandle, d| {
        submit(
            g,
            Step {
                slots: &[d],
                ..Default::default()
            },
        )
    };
    let source = slot(0, 1);
    control(&mut g, source).unwrap();
    let rows: Vec<_> = (0..129)
        .map(|i| RowC {
            token_index: i,
            slot_generation: 1,
            cache_salt: 19,
            position: i.into(),
            write_mask: 1,
            grammar_index: HDLAB_NONE,
            ..Default::default()
        })
        .collect();
    submit(
        &mut g,
        Step {
            kind: 1,
            bucket_rows: 129,
            slots: &[SlotStepDescC {
                op: 0,
                row_count: 129,
                token_count: 129,
                page_count: 3,
                ..source
            }],
            ids: &[17; 129],
            rows: &rows,
            pages: &[page(0), page(1), page(2)],
            ..Default::default()
        },
    )
    .unwrap();
    let save = OffloadC {
        direction: 2,
        slot_generation: 1,
        state_generation: 1,
        cache_salt: 19,
        namespace_epoch: 7,
        bundle_id: 4,
        bundle_generation: 9,
        anchor_pos: 129,
        shm_offset: 1,
        shm_bytes: 384,
        ..Default::default()
    };
    let pages = [page(2), page(3), page(4), page(5)];
    for bad in [
        OffloadC {
            shm_offset: 0,
            ..save
        },
        OffloadC {
            shm_bytes: 385,
            ..save
        },
        OffloadC {
            cache_salt: 18,
            ..save
        },
        OffloadC {
            namespace_epoch: 6,
            ..save
        },
        OffloadC {
            direction: 4,
            ..save
        },
    ] {
        assert!(g.enqueue(bad, &pages).is_err());
    }
    assert_eq!(transfer(&mut g, save, &pages).state, 1);
    assert!(g.enqueue(save, &pages).is_err());
    let dest = slot(1, 2);
    control(&mut g, dest).unwrap();
    let restore = OffloadC {
        slot_id: 1,
        state_slot_id: 1,
        slot_generation: 2,
        state_generation: 2,
        direction: 3,
        shm_offset: 3,
        ..save
    };
    let mut refs = [page(0), page(1), page(6), page(3), page(4), page(5)];
    refs.swap(0, 1);
    assert_eq!(transfer(&mut g, restore, &refs).state, 3);
    refs.swap(0, 1);
    assert_eq!(
        transfer(
            &mut g,
            OffloadC {
                bundle_generation: 10,
                ..restore
            },
            &refs
        )
        .state,
        3
    );
    refs[3].generation += 1;
    assert!(g.enqueue(restore, &refs).is_err());
    refs[3] = page(3);
    assert_eq!(transfer(&mut g, restore, &refs).state, 1);
    let d = SlotStepDescC {
        committed_pos: 129,
        valid_tail_tokens: 1,
        ..dest
    };
    let mut seed = SlotStepDescC { op: 3, ..d };
    seed.sampler.history_count = 129;
    submit(
        &mut g,
        Step {
            slots: &[seed],
            history: &[17; 129],
            ..Default::default()
        },
    )
    .unwrap();
    let copy = CopyBlockOp {
        slot_generation: 2,
        cache_salt: 19,
        src: page(0),
        dst: page(7),
        valid_tokens: 64,
        ..Default::default()
    };
    let row = RowC {
        slot_generation: 2,
        cache_salt: 19,
        position: 129,
        write_mask: 1,
        grammar_index: HDLAB_NONE,
        ..Default::default()
    };
    submit(
        &mut g,
        Step {
            kind: 1,
            bucket_rows: 1,
            slots: &[SlotStepDescC {
                op: 0,
                row_count: 1,
                token_count: 1,
                ..d
            }],
            copies: &[copy],
            ids: &[18],
            rows: &[row],
            ..Default::default()
        },
    )
    .unwrap();
    control(
        &mut g,
        SlotStepDescC {
            op: 2,
            committed_pos: 130,
            valid_tail_tokens: 2,
            ..dest
        },
    )
    .unwrap();
    control(
        &mut g,
        SlotStepDescC {
            op: 2,
            committed_pos: 129,
            valid_tail_tokens: 1,
            ..source
        },
    )
    .unwrap();
}

#[test]
fn vram_ram_state_save_restore_and_corruption_rejection() {
    use hdlab_sys::files::FileExt;
    let file = hdlab_sys::files::temporary(c"hdlab-ffi-vram-ram").unwrap();
    let extent = 16 * 4096u64;
    file.set_len(extent).unwrap();
    let (mock, caps) = ChaosMockBackend::with_slots(
        3002,
        1,
        2,
        1,
        None,
        Some((hdlab_sys::files::borrow(&file), extent)),
        1,
    )
    .unwrap();
    assert_ne!(caps.feature_bits & (1 << 12), 0);
    let mut g = mock.group;
    let page = |id| PageRefC {
        id,
        generation: id + 1,
        ..Default::default()
    };
    let control = |g: &mut GroupHandle, d| {
        submit(
            g,
            Step {
                slots: &[d],
                ..Default::default()
            },
        )
    };
    let source = slot(0, 1);
    control(&mut g, source).unwrap();
    let rows: Vec<_> = (0..128)
        .map(|i| RowC {
            token_index: i,
            slot_generation: 1,
            cache_salt: 19,
            position: i.into(),
            write_mask: 1,
            grammar_index: HDLAB_NONE,
            ..Default::default()
        })
        .collect();
    submit(
        &mut g,
        Step {
            kind: 1,
            bucket_rows: 128,
            slots: &[SlotStepDescC {
                op: 0,
                row_count: 128,
                token_count: 128,
                page_count: 2,
                ..source
            }],
            ids: &[21; 128],
            rows: &rows,
            pages: &[page(0), page(1)],
            ..Default::default()
        },
    )
    .unwrap();
    // Page-aligned 2-tier VRAM save: 0 VRAM state pages, state ring written to SHM slot 1.
    let save = OffloadC {
        direction: 2,
        slot_generation: 1,
        state_generation: 1,
        cache_salt: 19,
        namespace_epoch: 7,
        bundle_id: 4,
        bundle_generation: 9,
        anchor_pos: 128,
        shm_offset: 4096,
        shm_bytes: 384,
        ..Default::default()
    };
    // Unaligned and out-of-bounds SHM offsets must be rejected.
    assert!(
        g.enqueue(
            OffloadC {
                shm_offset: 4097,
                ..save
            },
            &[]
        )
        .is_err()
    );
    assert!(
        g.enqueue(
            OffloadC {
                shm_offset: extent - 128,
                ..save
            },
            &[]
        )
        .is_err()
    );
    assert_eq!(transfer(&mut g, save, &[]).state, 1);

    let dest = slot(1, 2);
    control(&mut g, dest).unwrap();
    let restore = OffloadC {
        slot_id: 1,
        state_slot_id: 1,
        slot_generation: 2,
        state_generation: 2,
        direction: 3,
        ..save
    };
    let shared = [page(0), page(1)];
    // Corrupting the SHM state image (e.g. hole punch) must be rejected before mutating slot.
    let mut saved_byte = [0u8; 1];
    file.read_exact_at(&mut saved_byte, 4096 + 16).unwrap();
    file.write_all_at(&[saved_byte[0] ^ 0xFF], 4096 + 16)
        .unwrap();
    assert_eq!(transfer(&mut g, restore, &shared).state, 3);
    file.write_all_at(&saved_byte, 4096 + 16).unwrap();
    assert_eq!(transfer(&mut g, restore, &shared).state, 1);
}
