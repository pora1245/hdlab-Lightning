#![deny(warnings)]
use hdlab_core::{grammar::*, planner::*, sampling::*, scheduler::*, state::*};
use hdlab_sys::{ArenaConfigC, GroupHandle, ModelCapsC};
use serde_json::json;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
#[test]
fn smaller_rank_requery_and_seal() {
    let mut g = GroupHandle::open(400, &[0, 1], 0, None, None).unwrap();
    let mut devices = g.devices().to_vec();
    devices[1].available_bytes = 60000;
    let search = Search {
        devices: &devices,
        ceiling: GIB,
        kv: Kv {
            target: 4,
            ..Default::default()
        },
        min_active: 2,
        min_chunk: 64,
        min_context: 1024,
        extra_pages: 3,
    };
    let cfg = ArenaConfigC {
        n_active: 12,
        n_pm: 1,
        n_transit: 1,
        bucket_rows: 1024,
        chunk_tokens: 1024,
        ..Default::default()
    };
    let p = search.choose(cfg, |a| Ok(g.query(a)?)).unwrap();
    assert!(p.config.n_active < 12 && p.config.chunk_tokens < 1024 && p.config.n_active > 2);
    assert!(p.ranks[1].residual < 288);
    assert_eq!(p.layout_id, p.bundle.layout_id());
    assert_eq!(
        p.admission(KvWatermarks::default()).unwrap().free_pages(),
        p.config.pages
    );
    p.init_and_seal(&mut g).unwrap();
}
#[test]
fn anti_eviction_and_extent() {
    const TABLE_BYTES: u64 = 51_840_248_832;
    let h = Host {
        mem_available: 304 * GIB,
        os_margin: 8 * GIB,
        shm_free: 158 * GIB,
        cgroup_headroom: 200 * GIB,
        ..Default::default()
    };
    let pinned = Host {
        pinned_tables: TABLE_BYTES,
        mem_available: h.mem_available - TABLE_BYTES,
        shm_free: h.shm_free - TABLE_BYTES,
        ..h
    };
    assert_eq!(pinned.budget().unwrap(), 158 * GIB - TABLE_BYTES);
    assert_eq!(
        Host {
            mem_available: 50 * GIB,
            cache_tables: TABLE_BYTES,
            ..h
        }
        .budget()
        .unwrap(),
        0
    );
    assert_eq!(
        Host {
            cgroup_headroom: 5,
            cgroup_pending: 8,
            ..h
        }
        .budget()
        .unwrap(),
        0
    );
    assert!(
        Host {
            mem_available: u64::MAX,
            ..h
        }
        .budget()
        .is_err()
    );
    assert_eq!(
        Host {
            pinned_tables: 189 * GIB,
            mem_available: 115 * GIB,
            ..h
        }
        .budget()
        .unwrap(),
        107 * GIB
    );
    let caps = ModelCapsC {
        rank_count: 2,
        bundle_state_bytes: [65, 128, 0, 0],
        bundle_page_bytes: [64, 256, 0, 0],
        bundle_align: [64, 128, 0, 0],
        ..Default::default()
    };
    assert_eq!(bundle_extent(&caps, 65, 128).unwrap(), 256 + 640);
    assert!(bundle_extent(&caps, 65, 64).is_err());
    let mut parked = Parked::default();
    let sample = Host { shm_free: 100, ..h };
    parked.reserve(1, &[(1, 90), (2, 5)], sample).unwrap();
    let sample = Host {
        shm_pending: 95,
        ..sample
    };
    assert!(parked.reserve(2, &[(1, 90), (3, 6)], sample).is_err());
    assert_eq!(parked.reserve(2, &[(1, 90), (3, 5)], sample).unwrap(), 5);
    assert_eq!(parked.n_parked(), 2);
    assert_eq!(parked.release(1).unwrap(), 5);
    assert_eq!(parked.release(2).unwrap(), 95);
}
fn cut(t: u64) -> Cut {
    let ring = Ring {
        bytes: vec![5, 4, 3],
        cursor: (t % 4) as u32,
        valid: 3,
    };
    Cut {
        rollback_token_cursor: t,
        state_restore_cursor: t,
        generation: 2,
        bundle: None,
        pages: (0..t.div_ceil(64)).map(|_| Arc::new(vec![7])).collect(),
        recurrent: Arc::from([1, 2, 3]),
        companions: Companions {
            conv: ring.clone(),
            ple: ring.clone(),
            last_eos: t.checked_sub(1),
            ngram_tail: vec![4, 6],
            indexer: ring,
            rope_delta: Some(-9),
            mtp_hidden: Some(Arc::from([2, 3])),
        },
    }
}
#[test]
fn exact_hit_roundtrip_and_rejection() {
    let ns = PrefixCache::default().create(1, 1).unwrap();
    let key = Identity::digest(&[b"model", b"template"]);
    for t in [
        0, 1, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 8191, 8192, 8193,
        16384, 32768,
    ] {
        let mut continuation = Continuation {
            pending: Some(17),
            rng_offset: 100,
            ..Default::default()
        };
        let snap = Snapshot {
            cut: cut(t),
            continuation: continuation.clone(),
        };
        let mut session = Session::new(ns, key, 4096, 2, snap.clone()).unwrap();
        if t > 0 && t % 4096 == 0 {
            session.quiesce(Trigger::FixedBoundary64, true).unwrap();
            session.start_copy(1, true).unwrap();
            session.complete(1, ns, 3, true).unwrap();
            assert_eq!(session.fixed(), Some(&snap.cut));
        } else {
            assert!(session.quiesce(Trigger::FixedBoundary64, true).is_err())
        }
        session.quiesce(Trigger::TurnEnd, false).unwrap();
        session.start_copy(2, true).unwrap();
        assert!(session.complete(1, ns, 3, true).is_err());
        session.complete(2, ns, 3, true).unwrap();
        assert!(session.live().is_none());
        session.restore(3, ns, key).unwrap();
        assert!(
            session
                .complete(
                    3,
                    Namespace {
                        namespace_epoch: 2,
                        ..ns
                    },
                    3,
                    true
                )
                .is_err()
        );
        session.drained(3).unwrap();
        session.restore(4, ns, key).unwrap();
        session.complete(4, ns, 3, true).unwrap();
        assert!(
            session
                .commit_branch(ns, 0, |s| {
                    s.cut.companions.conv.bytes.clear();
                    anyhow::bail!("rejected")
                })
                .is_err()
        );
        assert_eq!(session.live(), Some(&snap));
        assert_eq!(
            continuation.resume(t, t + 1).unwrap(),
            Resume::Suffix { start: t, len: 1 }
        );
        assert_eq!(continuation.resume(t, t).unwrap(), Resume::Pending(17));
        assert_eq!(continuation.resume(t, t).unwrap(), Resume::Replay);
    }
}
#[test]
fn namespace_cow_pin_tombstone() {
    let mut cache = PrefixCache::default();
    let a = cache.create(1, 123).unwrap();
    let b = cache.create(2, 321).unwrap();
    let k = Identity::digest(&[b"512", b"0"]);
    let ids = vec![22; 4096];
    cache.publish(a, k, &ids, Arc::new(cut(4096))).unwrap();
    assert!(cache.lookup(b, k, &ids).is_none());
    assert!(
        cache
            .lookup(a, Identity::digest(&[b"448", b"64"]), &ids)
            .is_none()
    );
    let mut edited = ids.clone();
    edited[4000] = 9;
    assert!(cache.lookup(a, k, &edited).is_none());
    let hit = cache.lookup(a, k, &ids).unwrap();
    let mut fork = (*hit).clone();
    assert!(fork.writable_page(0, &mut 0).is_err());
    fork.writable_page(0, &mut 1).unwrap()[0] = 4;
    assert_eq!(hit.pages[0][0], 7);
    cache.pin(a, k, &ids, Duration::from_secs(1), 1).unwrap();
    assert!(cache.evict(a, k, &ids).is_err());
    let start = Instant::now();
    let next = cache.tombstone(a).unwrap();
    assert!(start.elapsed() < Duration::from_millis(5));
    assert!(cache.lookup(next, k, &ids).is_none() && cache.publish(a, k, &ids, hit).is_err());
    cache.reclaim();
}
#[test]
fn cadence_pm_aging_slack_and_throttle() {
    let mut q = Scheduler::new(512, 100, 10, 4096).unwrap();
    let work = Work {
        id: 1,
        lane: Lane::Decode,
        remaining: 20,
        position: 0,
        queued_at: 0,
    };
    q.push(work).unwrap();
    q.push(Work {
        id: 2,
        lane: Lane::Prefill,
        remaining: 4096,
        ..work
    })
    .unwrap();
    q.push(Work {
        id: 3,
        lane: Lane::Priority,
        remaining: 1,
        ..work
    })
    .unwrap();
    for id in [3, 1, 1, 2] {
        let w = q.next(0, 20).unwrap();
        assert_eq!(w.id, id);
        if id == 2 {
            assert_eq!(w.remaining, 128)
        }
    }
    assert_eq!(q.next(101, 0).unwrap().id, 2);
    q.cancel(1);
    assert_eq!(q.depth(), 1);
    let throttle = Throttle {
        max_k: 8,
        shadows: 4,
        saturation: 12,
        node_budget: 48,
    };
    assert_eq!(throttle.depth(1, 0, false), 8);
    assert_eq!(throttle.depth(12, 0, false), 0);
    assert_eq!(throttle.depth(4, 4, false), 0);
    assert_eq!(throttle.depth(2, 0, true), 0);
    assert!(throttle.depth(4, 0, false) > 0);
}
#[test]
fn committed_sampling() {
    let mut s = SamplerC {
        top_p: 1.,
        repetition_penalty: 2.,
        presence_penalty: 1.,
        frequency_penalty: 0.5,
        rng_offset: 27,
        logprobs_requested: 1,
        logprobs_k: 2,
        ..Default::default()
    };
    let d = sample(&s, &[4., 1., 1.], &[0, 0], None).unwrap();
    assert_eq!((d.token, d.next_offset), (1, 27));
    s.temperature = 1.;
    s.min_p = 0.9;
    let a = sample(&s, &[-1., -2., -2.], &[0], None).unwrap();
    assert_eq!(a, sample(&s, &[-1., -2., -2.], &[0], None).unwrap());
    assert_eq!(a.next_offset, 28);
    assert_eq!(a.top.len(), 2);
    assert!(sample(&s, &[1.], &[], Some(&[0])).is_err());
    assert_eq!(sample(&s, &[1., 2.], &[], Some(&[1])).unwrap().token, 0);
}
#[test]
fn streaming_stops_and_guard() {
    let mut m = StopMatcher::new(&["終!".into(), "ab".into()]).unwrap();
    let mut text = String::new();
    for b in "한a로終!other".bytes() {
        text += &m.push(&[b]).unwrap()
    }
    assert_eq!(text, "한a로");
    assert!(m.stopped());
    let mut g = LangGuard::default();
    g.advance(b"Hi", false).unwrap();
    assert!(g.advance("한".as_bytes(), false).is_err());
    g.advance("한".as_bytes(), true).unwrap();
    assert!(
        g.intersect(&mut [1], &["한".as_bytes().to_vec()], false)
            .is_err()
    );
}
#[test]
fn tokenizer_and_json_masks() {
    let tok = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
    let mut tok = tok;
    tok.add_tokens(&[tokenizers::AddedToken::from("x", false)]);
    tok.with_decoder(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::default(),
    ));
    let v = Vocabulary::load(tok.to_string(false).unwrap().as_bytes(), 0).unwrap();
    assert_eq!(v.encode("x").unwrap(), [0]);
    let mut grammar=Grammar::bytes(json!({"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false})).unwrap();
    assert!(grammar.commit(b'[' as u32).is_err());
    for b in br#"{"x":1}"# {
        grammar.commit(u32::from(*b)).unwrap()
    }
    assert!(grammar.accepting().unwrap());
}

#[test]
fn matching_feature_sets() {
    let manifest = |dir: &str| -> toml::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(dir)
            .join("Cargo.toml");
        toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let read = |name: &str| -> toml::Value {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        toml::from_str(&std::fs::read_to_string(root.join(name)).unwrap()).unwrap()
    };
    let catalog = read("features.toml");
    let all = read("profiles/dev/all.toml");
    let features = catalog["features"].as_table().unwrap();
    let enabled = |key: &str| match key {
        "capability_vision" => all["capabilities"]["vision"].as_bool().unwrap(),
        "capability_drafter" => all["capabilities"]["drafter_binding"].as_str() == Some("dynamic"),
        _ => {
            let (section, name) = key.split_once('_').unwrap();
            all[section]["enabled"].as_array().unwrap().iter().any(|k| k.as_str() == Some(name))
        }
    };
    for dir in ["../hdlab-sys", ".", "../hdlab-worker", "../hdlab-serve"] {
        let package = manifest(dir);
        let listed = package["features"].as_table().unwrap();
        let expected: Vec<_> = features
            .iter()
            .filter(|(key, _)| dir != "." || !key.starts_with("model_"))
            .collect();
        assert_eq!(listed.len(), expected.len() + 1);
        let defaults = listed["default"].as_array().unwrap();
        assert_eq!(
            defaults.len(),
            expected
                .iter()
                .filter(|(key, _)| enabled(key))
                .count()
        );
        for (key, _) in expected {
            let name = key.replace('_', "-");
            assert!(listed.contains_key(&name));
            assert_eq!(
                defaults.contains(&toml::Value::String(name)),
                enabled(key)
            )
        }
    }
}

#[test]
fn kv_watermarks_reserve_and_recover_with_hysteresis() {
    let mut pool = KvAdmission::new(10_000, KvWatermarks::default()).unwrap();
    // Leave exactly the short-request floor, including a partial output page.
    for (id, pages) in [(1, 550), (2, 950), (3, 6500)] {
        assert!(pool.reserve(id, 64 * pages - 1, 1).unwrap());
    }
    assert_eq!(pool.free_pages(), 2000);
    assert_eq!(pool.free_ratio(), 0.20);
    assert!(!pool.reserve(4, 1, 1).unwrap());
    assert!(pool.reserve(4, 48_000, 0).unwrap());
    assert!(!pool.reserve(5, 48_000, 1).unwrap());
    assert!(pool.reserve(5, 48_000, 0).unwrap());
    assert_eq!(pool.free_pages(), 500);

    // Releasing one request leaves enough pages to fit 30K, but the low
    // watermark latched. Only reaching the high watermark reopens the pool.
    pool.release(1);
    assert_eq!(pool.free_pages(), 1050);
    assert!(!pool.reserve(6, 30_000, 0).unwrap());
    pool.release(2);
    assert!(pool.reserve(6, 30_000, 0).unwrap());
    assert_eq!(pool.free_pages(), 2000 - 469);
    assert!(pool.reserve(6, 1, 0).is_err());
    for id in 1..=6 {
        pool.release(id);
    }
    assert_eq!(pool.active(), 0);
    assert_eq!(pool.free_ratio(), 1.0);
}

#[test]
fn kv_rounding_decode_growth_and_invalid_pools() {
    let limits = KvWatermarks::default();
    assert!(KvAdmission::new(0, limits).is_err());
    let mut pool = KvAdmission::new(11, limits).unwrap();
    assert!(!pool.reserve(1, 512, 1).unwrap()); // ceil(11 * 20%) = 3
    assert!(pool.reserve(1, 511, 1).unwrap());
    pool.advance(1).unwrap();
    assert_eq!(pool.free_pages(), 3);
    pool.advance(1).unwrap();
    assert_eq!(pool.free_pages(), 2);
    assert!(!pool.reserve(2, 1, 0).unwrap());
    pool.release(1);
    assert_eq!(pool.free_pages(), 11);
    assert!(pool.advance(1).is_err());
    let mut large = KvAdmission::new(u64::MAX, limits).unwrap();
    assert!(large.reserve(3, u64::MAX, 1).is_err());
    assert_eq!(large.free_pages(), u64::MAX);
}

#[test]
fn suffix_extends_with_recycled_trigrams_without_learning_rejections() {
    assert!(Suffix::continuation(&[1, 2, 3]).is_empty());
    assert_eq!(Suffix::continuation(&[1, 2, 3, 1, 2, 4, 1, 2]), [4, 1, 2]);
    let mut state = TokenRecyclingState::default();
    for token in [1, 2, 3, 1, 2] {
        state.update(token);
    }
    let mut out = [0; 7];
    assert_eq!(state.propose(&mut []), 0);
    assert_eq!(state.propose(&mut out), 7);
    assert_eq!(out, [3, 1, 2, 3, 1, 2, 3]);
    state.update(9); // target rejected the first proposal
    assert_eq!(state.propose(&mut out), 0);
    // The suffix window has moved past the original transition.
    for _ in 0..4096 {
        state.update(0);
    }
    state.update(1);
    state.update(2);
    assert_eq!(state.propose(&mut out[..1]), 1);
    assert_eq!(out[0], 9);
    assert_eq!(TokenRecyclingState::default().propose(&mut out), 0);
}

#[test]
fn confidence_throttle_skips_work_at_saturation_and_resumes() {
    let throttle = ConfidenceThrottle {
        limits: Throttle {
            max_k: 7,
            shadows: 4,
            saturation: 8,
            node_budget: 32,
        },
        min_confidence: 0.5,
    };
    let k = |active, score| throttle.depth(active, 0, false, || score);
    assert_eq!(k(1, 1.), 7);
    assert_eq!(k(1, 0.5), 4);
    for invalid in [0.49, f32::NAN, f32::INFINITY, -1., 1.1] {
        assert_eq!(k(1, invalid), 0);
    }
    for active in 1..8 {
        assert_eq!(k(active, 1.), 8 - active);
    }
    for (active, verifying, pm) in [(0, 0, false), (8, 0, false), (1, 4, false), (1, 0, true)] {
        assert_eq!(
            throttle.depth(active, verifying, pm, || panic!("scored while off")),
            0
        );
    }
    assert_eq!(k(1, 1.), 7);
}

#[test]
fn execution_salts_layout_prefix_and_parked_bundle() {
    let strict = Execution::default();
    let fast = Execution {
        exec_mode: ExecMode::Fast,
        ..strict
    };
    let caps = ModelCapsC {
        layout_id: 17,
        rank_count: 1,
        generation: 2,
        ..Default::default()
    };
    let mut rust_caps = caps;
    let base = bind_layout(&mut rust_caps, strict).unwrap();
    assert_eq!(base.layout_id(), rust_caps.layout_id);
    let mut fast_caps = caps;
    bind_layout(&mut fast_caps, fast).unwrap();
    assert_ne!(fast_caps.layout_id, rust_caps.layout_id);
    let manifest = Identity::digest(&[b"weights", b"template"]);
    let key = base.prefix_identity(manifest);
    let mut cache = PrefixCache::default();
    let ns = cache.create(1, 1).unwrap();
    let ids = vec![12; 4096];
    let snap = Snapshot {
        cut: cut(4096),
        continuation: Continuation::default(),
    };
    cache
        .publish(ns, key, &ids, Arc::new(snap.cut.clone()))
        .unwrap();
    let mut session = Session::new(ns, key, 4096, 1, snap).unwrap();
    session.quiesce(Trigger::TurnEnd, false).unwrap();
    session.start_copy(1, true).unwrap();
    session.complete(1, ns, 1, true).unwrap();
    let mut seen = std::collections::HashSet::from([base.layout_id()]);
    for policy in [
        fast,
        Execution {
            fast_math: true,
            ..fast
        },
        Execution {
            router_precision: RouterPrecision::Bf16,
            ..fast
        },
        Execution {
            linear_state_dtype: LinearStateDtype::Fp16,
            ..strict
        },
        Execution {
            kv_format: KvFormat::Bf16,
            ..strict
        },
    ] {
        let other = BundleHeader::new(17, 2, 1, policy);
        assert!(seen.insert(other.layout_id()));
        let wrong = other.prefix_identity(manifest);
        assert!(cache.lookup(ns, wrong, &ids).is_none());
        assert!(session.restore(2, ns, wrong).is_err());
        assert_eq!(session.phase(), Phase::Parked);
    }
    assert!(cache.lookup(ns, key, &ids).is_some());
    session.restore(2, ns, key).unwrap();
}

fn kv_policy(degree: u8) -> Execution {
    Execution {
        cp_kv_degree: degree,
        attn_kv_shard_mode: if degree == 1 {
            AttnKvShardMode::TpSharded
        } else {
            AttnKvShardMode::CpKvSplit
        },
        ..Execution::default()
    }
}

fn no_reserve() -> KvWatermarks {
    KvWatermarks {
        min_free_kv_pct_new: 0,
        min_free_kv_pct_long_ctx: 0,
    }
}

fn assert_balanced(path: &[u64], root: u8, degree: u8) {
    let layout = PageLayout::new(degree).unwrap();
    let mut counts = vec![0u64; degree as usize];
    for (depth, &id) in path.iter().enumerate() {
        let rank = layout.page_owner_rank(id);
        let expected = if depth == 0 {
            u64::from(root)
        } else {
            (path[depth - 1] + 1) % u64::from(degree)
        };
        assert_eq!(u64::from(rank), expected);
        assert_eq!(layout.local_page(id), id / u64::from(degree));
        counts[rank as usize] += 1;
        assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
    }
}

#[test]
fn branching_radix_balances_every_prefix_and_reuses_released_pages() {
    for degree in [1, 2, 4] {
        let header = BundleHeader::new(41, 2, 4, kv_policy(degree));
        let mut pool = KvAdmission::for_layout(1025, no_reserve(), header).unwrap();
        let manifest = Identity::digest(&[b"test"]);
        let mut cache = PrefixCache::default();
        let ns = cache.create(12, 23).unwrap();
        for root in 0..degree {
            let seq = 8 + u64::from(root);
            assert!(pool.reserve(seq, 4096, 0).unwrap());
            let mut paths = vec![(seq, vec![i32::from(root); 4096])];
            // Several siblings share a parent, others branch again below it.
            for (parent, depth) in [(0, 1), (0, 1), (0, 3), (1, 9), (1, 9), (4, 62), (6, 63)] {
                let child = 100 + paths.len() as u64;
                let (parent, tokens) = &paths[parent];
                let mut branch = tokens.clone();
                branch[depth * 64..].fill(child as i32);
                let suffix = (64 - depth) as u64 * 64;
                assert!(pool.fork(child, *parent, depth, suffix).unwrap());
                for _ in 0..suffix {
                    pool.advance(child).unwrap();
                }
                let parent_ids = pool.page_ids(*parent).unwrap();
                let child_ids = pool.page_ids(child).unwrap();
                assert_eq!(parent_ids[..depth], child_ids[..depth]);
                assert_ne!(parent_ids[depth], child_ids[depth]);
                paths.push((child, branch));
            }
            let mut allocated = std::collections::HashSet::new();
            for (id, tokens) in &paths {
                let pages = pool.page_ids(*id).unwrap();
                allocated.extend(pages.iter().copied());
                assert_balanced(pages, root, degree);
                let saved = pool.bundle_header(*id).unwrap();
                assert_eq!(saved.root_parity(), root);
                saved.validate_pages(pages).unwrap();
                let mut snapshot = cut(4096);
                snapshot.bundle = Some(saved);
                cache
                    .publish(ns, manifest, tokens, Arc::new(snapshot))
                    .unwrap();
            }
            assert_eq!(pool.free_pages() + allocated.len() as u64, 1025);
            for (id, tokens) in &paths {
                let hit = cache.lookup_bundle(ns, manifest, header, tokens).unwrap();
                assert_eq!(hit.bundle, Some(pool.bundle_header(*id).unwrap()));
                pool.release(*id);
            }
            assert_eq!(pool.free_pages(), 1025);
            for rank in 0..degree {
                assert_eq!(
                    pool.free_on_rank(rank),
                    Some(1025 / u64::from(degree) + u64::from(rank == 0 && degree != 1))
                );
            }
        }
    }
}

#[test]
fn owner_pressure_is_atomic_for_reserve_decode_and_copy() {
    let header = BundleHeader::new(77, 1, 2, kv_policy(2));
    let mut pool = KvAdmission::for_layout(5, no_reserve(), header).unwrap();
    for seq in [1, 3] {
        assert!(pool.reserve(seq, 64, 0).unwrap());
    }
    assert_eq!(pool.free_on_rank(1), Some(0));
    assert!(pool.copy_destination(1).is_err());
    assert!(!pool.reserve(2, 65, 0).unwrap());
    assert_eq!(pool.free_on_rank(0), Some(3));
    assert_eq!(pool.active(), 2);
    assert!(pool.reserve(2, 64, 0).unwrap());
    assert!(pool.advance(2).is_err());
    assert_eq!(pool.page_ids(2).unwrap(), [0]);
    pool.release(1);
    pool.advance(2).unwrap();
    assert_eq!(pool.page_ids(2).unwrap(), [0, 1]);
    pool.release(2);
    pool.release(3);
    assert_eq!(pool.free_pages(), 5);
}

#[test]
fn copy_block_is_owner_local_and_failure_preserves_the_shared_path() {
    use hdlab_sys::{CopyBlockOp, PageRefC};
    for degree in [1, 2, 4] {
        let header = BundleHeader::new(77, 1, 4, kv_policy(degree));
        let mut pool = KvAdmission::for_layout(32, no_reserve(), header).unwrap();
        let layout = PageLayout::new(degree).unwrap();
        pool.reserve(3, 256, 0).unwrap();
        pool.fork(4, 3, 4, 0).unwrap();
        let original = pool.page_ids(3).unwrap().to_vec();
        for (index, &src) in original.iter().enumerate() {
            let dst = pool.copy_destination(src).unwrap();
            let op = CopyBlockOp {
                src: PageRefC {
                    id: src,
                    generation: 1,
                    ..Default::default()
                },
                dst: PageRefC {
                    id: dst,
                    generation: 2,
                    ..Default::default()
                },
                valid_tokens: 64,
                page_index: index as u32,
                ..Default::default()
            };
            let before = pool.free_pages();
            if degree > 1 {
                let mut bad = op;
                bad.dst.id ^= 1;
                assert!(layout.validate_copy(&bad).is_err());
                assert!(
                    pool.copy_on_write(4, &bad, |_| panic!("cross-owner copy submitted"))
                        .is_err()
                );
            }
            assert!(
                pool.copy_on_write(4, &op, |_| anyhow::bail!("copy failed"))
                    .is_err()
            );
            assert_eq!(pool.free_pages(), before);
            assert_eq!(pool.page_ids(4).unwrap()[index], src);
            pool.copy_on_write(4, &op, |copy| layout.validate_copy(copy))
                .unwrap();
            assert_eq!(pool.page_ids(4).unwrap()[index], dst);
            assert_eq!(pool.free_pages(), before - 1);
            assert_eq!(pool.page_ids(3).unwrap(), original);
            assert_balanced(pool.page_ids(4).unwrap(), 3 % degree, degree);
        }
        pool.release(3);
        pool.release(4);
        assert_eq!(pool.free_pages(), 32);
    }
}

fn full_caps() -> ModelCapsC {
    ModelCapsC {
        rank_count: 4,
        layout_id: 91,
        generation: 3,
        feature_bits: 64,
        bundle_state_bytes: [128; 4],
        bundle_page_bytes: [4096; 4],
        bundle_align: [64, 128, 64, 128],
        ..Default::default()
    }
}

#[test]
fn split_extents_include_one_full_page_and_restore_on_the_saved_owner() {
    assert_eq!(bundle_page_bytes_per_rank(4160, 2, 128).unwrap(), 2176);
    assert!(bundle_page_bytes_per_rank(4096, 3, 128).is_err());
    assert!(bundle_page_bytes_per_rank(4096, 2, 96).is_err());
    let full = full_caps();
    for degree in [1, 2, 4] {
        let mut caps = full;
        let header = bind_layout(&mut caps, kv_policy(degree)).unwrap();
        let stride = 4096 / u64::from(degree);
        let fixed = 128 + if degree == 1 { 0 } else { 4096 };
        assert_eq!(caps.bundle_state_bytes, [fixed; 4]);
        assert_eq!(caps.bundle_page_bytes, [stride; 4]);
        assert_eq!(caps.feature_bits & 255, 64);
        let long = bundle_extent(&caps, 64 * 1024, 0).unwrap();
        if degree == 2 {
            let base = bundle_extent(&full, 64 * 1024, 0).unwrap();
            assert!(long * 100 > base * 50 && long * 100 < base * 51);
        }
        assert!(header.with_root_parity(degree).is_err());
        for t in [0_u64, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4097] {
            let n = t.div_ceil(64);
            assert_eq!(
                bundle_extent(&caps, t, 128).unwrap(),
                4 * (fixed + n * stride)
            );
            let mut pool = KvAdmission::for_layout(512, no_reserve(), header).unwrap();
            assert!(pool.reserve(3, t, 0).unwrap());
            let saved = pool.bundle_header(3).unwrap();
            let source = pool.page_ids(3).unwrap().to_vec();
            assert_eq!(saved.root_parity(), 3 % degree);
            assert_eq!(saved.layout_id(), header.layout_id());
            assert!(pool.reserve_restored(8, t, 0, saved).unwrap());
            let destination = pool.page_ids(8).unwrap();
            saved.validate_pages(destination).unwrap();
            for (&a, &b) in source.iter().zip(destination) {
                assert_ne!(a, b);
                assert_eq!(a % u64::from(degree), b % u64::from(degree));
            }
            for r in 0..degree {
                let owned = source
                    .iter()
                    .filter(|&&id| id % u64::from(degree) == u64::from(r))
                    .count() as u64;
                assert!(128 + owned * 4096 <= fixed + n * stride);
            }
            if degree > 1 && n > 0 {
                assert!(header.validate_pages(destination).is_err());
            }
        }
    }
    let mut bad = full;
    bad.bundle_state_bytes[3] = u64::MAX;
    assert!(bind_layout(&mut bad, kv_policy(2)).is_err());
    assert_eq!(bad.bundle_page_bytes, full.bundle_page_bytes);
    assert_eq!(bad.layout_id, full.layout_id);
}

#[test]
fn manifest_layout_and_cached_prefix_reject_mixed_sharding() {
    assert_eq!(Execution::from_manifest("").unwrap(), kv_policy(1));
    let split =
        Execution::from_manifest("cp_kv_degree = 2\nattn_kv_shard_mode = 'CP_KV_SPLIT'").unwrap();
    assert_eq!(split, kv_policy(2));
    assert_eq!(
        Execution::from_manifest(&split.manifest().unwrap()).unwrap(),
        split
    );
    assert!(Execution::from_manifest("attn_kv_shard_mode = 'unknown'").is_err());
    for degree in [0, 3, 5, 8, 255] {
        assert!(kv_policy(degree).validate().is_err());
    }
    assert!(split.validate_for_ranks(1).is_err());
    let manifest = Identity::digest(&[b"same assets"]);
    let mut cache = PrefixCache::default();
    let ns = cache.create(7, 4).unwrap();
    let tokens = vec![12; 4096];
    let mut caps = full_caps();
    let header = bind_layout(&mut caps, split)
        .unwrap()
        .with_root_parity(1)
        .unwrap();
    let mut snapshot = cut(4096);
    snapshot.bundle = Some(header);
    let mut session = Session::new(
        ns,
        manifest,
        4096,
        4,
        Snapshot {
            cut: snapshot.clone(),
            continuation: Continuation::default(),
        },
    )
    .unwrap();
    session.quiesce(Trigger::TurnEnd, false).unwrap();
    session.start_copy(1, true).unwrap();
    session.complete(1, ns, 15, true).unwrap();
    cache
        .publish(ns, manifest, &tokens, Arc::new(snapshot))
        .unwrap();
    let mut sibling = tokens.clone();
    sibling[64] += 1;
    let mut conflict = cut(4096);
    conflict.bundle = Some(header.with_root_parity(0).unwrap());
    assert!(
        cache
            .publish(ns, manifest, &sibling, Arc::new(conflict))
            .is_err()
    );
    let mut layouts = std::collections::HashSet::from([caps.layout_id]);
    let mut features = std::collections::HashSet::from([caps.feature_bits]);
    for policy in [
        kv_policy(1),
        kv_policy(4),
        Execution {
            attn_kv_shard_mode: AttnKvShardMode::TpSharded,
            ..split
        },
    ] {
        let mut other = full_caps();
        let wrong = bind_layout(&mut other, policy).unwrap();
        assert!(layouts.insert(other.layout_id));
        assert!(features.insert(other.feature_bits));
        assert_ne!(wrong, header);
        assert!(!wrong.same_layout(header));
        assert!(
            session
                .restore(2, ns, wrong.prefix_identity(manifest))
                .is_err()
        );
        assert_eq!(session.phase(), Phase::Parked);
        assert!(cache.lookup_bundle(ns, manifest, wrong, &tokens).is_none());
        let mut pool = KvAdmission::for_layout(128, no_reserve(), wrong).unwrap();
        assert!(pool.reserve_restored(8, 4096, 0, header).is_err());
        assert_eq!(pool.free_pages(), 128);
        let mut native = caps;
        assert!(bind_layout(&mut native, policy).is_err());
    }
    let mut native = caps;
    native.layout_id = full_caps().layout_id;
    let bound = bind_layout(&mut native, split).unwrap();
    assert!(bound.same_layout(header));
    session
        .restore(2, ns, bound.prefix_identity(manifest))
        .unwrap();
    session.complete(2, ns, 15, true).unwrap();
    assert_eq!(session.live().unwrap().cut.bundle, Some(header));
    assert_eq!(native.bundle_state_bytes, caps.bundle_state_bytes);
    assert_eq!(native.bundle_page_bytes, caps.bundle_page_bytes);
    assert_eq!(
        cache
            .lookup_bundle(ns, manifest, bound, &tokens)
            .unwrap()
            .bundle,
        Some(header)
    );
}

#[test]
fn split_plan_seals_with_backend_cookie_and_guards_step_copies() {
    use hdlab_sys::{CopyBlockOp, Output, PageRefC, Step};
    let mut group = GroupHandle::open(401, &[0, 1], 0, None, None).unwrap();
    let devices = group.devices().to_vec();
    let search = Search {
        devices: &devices,
        ceiling: 64 * 1024,
        kv: Kv {
            target: 4,
            ..Default::default()
        },
        min_active: 1,
        min_chunk: 64,
        min_context: 64,
        extra_pages: 0,
    };
    let config = ArenaConfigC {
        n_active: 2,
        n_transit: 1,
        bucket_rows: 64,
        chunk_tokens: 64,
        ..Default::default()
    };
    let plan = search
        .choose_with_execution(
            config,
            kv_policy(2),
            |candidate| Ok(group.query(candidate)?),
        )
        .unwrap();
    assert_eq!(plan.layout_id, plan.caps.layout_id);
    assert_eq!(plan.caps.bundle_page_bytes, [128, 128, 0, 0]);
    assert_eq!(plan.caps.bundle_state_bytes, [384, 384, 0, 0]);
    let mut pool = plan.admission(no_reserve()).unwrap();
    assert!(pool.reserve(1, 129, 0).unwrap());
    assert_balanced(pool.page_ids(1).unwrap(), 1, 2);
    plan.init_and_seal(&mut group).unwrap();
    let mut submit = |dst| {
        let copy = CopyBlockOp {
            src: PageRefC {
                id: 1,
                generation: 1,
                ..Default::default()
            },
            dst: PageRefC {
                id: dst,
                generation: 2,
                ..Default::default()
            },
            ..Default::default()
        };
        group
            .run(
                Step {
                    copies: &[copy],
                    ..Default::default()
                },
                Output {
                    slots: &mut [],
                    tokens: &mut [],
                    scores: &mut [],
                },
            )
            .unwrap_err()
            .0
            .code
    };
    assert_eq!(submit(2), 1); // Rejected by Rust before entering the driver.
    assert_eq!(submit(3), 1); // A copy requires a valid slot in the step.
}

#[test]
fn codec_and_drafter_isolate_caps_prefix_and_restore() {
    let base = Execution::default();
    let caps = ModelCapsC {
        layout_id: 9,
        generation: 3,
        rank_count: 1,
        ..Default::default()
    };
    let mut bound = caps;
    let header = bind_layout(&mut bound, base).unwrap();
    let mut pool = KvAdmission::for_layout(32, Default::default(), header).unwrap();
    let manifest = Identity::digest(&[b"same tokens"]);
    let mut seen = std::collections::HashSet::from([bound.layout_id]);
    for policy in [
        Execution {
            kv_format: KvFormat::RhtInt8K,
            ..base
        },
        Execution {
            kv_format: KvFormat::Bf16,
            ..base
        },
        Execution {
            v_rot_enabled: false,
            ..base
        },
        Execution {
            rht_sign_mask_version: 257,
            ..base
        },
        Execution {
            draft_kv_format: KvFormat::Bf16,
            ..base
        },
        Execution {
            draft_window_cap: 2048,
            ..base
        },
        Execution {
            draft_sink_tokens: 4,
            ..base
        },
        Execution {
            draft_kv_offload: true,
            ..base
        },
    ] {
        let mut other = caps;
        let saved = bind_layout(&mut other, policy).unwrap();
        assert_eq!(other.layout_id, saved.layout_id());
        assert!(seen.insert(other.layout_id));
        assert_ne!(
            saved.prefix_identity(manifest),
            header.prefix_identity(manifest)
        );
        assert!(pool.reserve_restored(1, 64, 1, saved).is_err());
    }
}

#[test]
fn scheduler_batches_one_pass_and_resumes_partial_prefill() {
    let mut scheduler = Scheduler::new(512, 1000, 10, 4096).unwrap();
    let request = |id, lane, remaining| Work {
        id,
        lane,
        remaining,
        position: 0,
        queued_at: 0,
    };
    for id in 0..32 {
        scheduler.push(request(id, Lane::Decode, 4)).unwrap();
    }
    scheduler.push(request(32, Lane::Prefill, 500)).unwrap();
    scheduler.push(request(33, Lane::Priority, 1)).unwrap();
    let first = scheduler.next_batch(0, 100, 33, 512);
    assert_eq!(first.len(), 33);
    assert_eq!(first[0].id, 33);
    assert!(first.iter().all(|w| w.remaining == 1));
    for i in 0..2 {
        let decode = scheduler.next_batch(i, 100, 33, 512);
        assert_eq!(decode.len(), 32);
        assert!(decode.iter().all(|w| w.lane == Lane::Decode));
    }
    scheduler
        .push(request(34, Lane::PriorityPrefill, 100))
        .unwrap();
    let prefill = scheduler.next_batch(2, 100, 33, 512);
    assert_eq!(prefill.len(), 2);
    assert_eq!((prefill[0].id, prefill[0].remaining), (34, 100));
    assert_eq!((prefill[1].id, prefill[1].remaining), (32, 384));
    let rest = scheduler.next_batch(3, 100, 33, 512);
    assert_eq!(rest.len(), 1);
    assert_eq!(
        (rest[0].id, rest[0].position, rest[0].remaining),
        (32, 384, 116)
    );
    assert_eq!(scheduler.next_batch(4, 100, 33, 512).len(), 32);
    assert_eq!(scheduler.depth(), 0);
}

#[test]
fn checkpoint_intervals() {
    let mut profile =
        Profile::load(include_str!("../../../configs/glimmer15_bf16_tp1_e1.toml")).unwrap();
    let mut cache = PrefixCache::default();
    let ns = cache.create(1, 1).unwrap();
    let key = Identity::digest(&[b"boundary"]);
    for t in [512, 1024, 2048, 4096, 8192, 256, 1536, 16384, 32768] {
        let valid = matches!(t, 512 | 1024 | 2048 | 4096 | 8192 | 16384);
        profile.boundary = t;
        assert_eq!(profile.validate().is_ok(), valid);
        assert_eq!(Scheduler::new(512, 10000, 100, t).is_ok(), valid);
        let session = Session::new(
            ns,
            key,
            t,
            1,
            Snapshot {
                cut: cut(t),
                continuation: Default::default(),
            },
        );
        assert_eq!(session.is_ok(), valid);
        if let Ok(mut session) = session {
            session.quiesce(Trigger::FixedBoundary64, true).unwrap();
            let ids = vec![1; t as usize];
            cache.publish(ns, key, &ids, Arc::new(cut(t))).unwrap();
            assert!(cache.lookup(ns, key, &ids).is_some());
        }
    }
}
