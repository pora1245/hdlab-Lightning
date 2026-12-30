#![deny(warnings)]
use hdlab_core::state::Namespace;
use hdlab_worker::Worker;
use std::{
    path::Path,
    time::{Duration, Instant},
};
#[cfg(windows)]
mod windows_process;

#[cfg(windows)]
fn kill_worker(pid: u32) {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> RawHandle;
        fn TerminateProcess(process: RawHandle, code: u32) -> i32;
    }
    const PROCESS_TERMINATE: u32 = 1;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    // SAFETY: this PID is the live worker just created by this test.
    let handle = unsafe { OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, 0, pid) };
    assert!(!handle.is_null());
    let worker = unsafe { OwnedHandle::from_raw_handle(handle) };
    assert_ne!(unsafe { TerminateProcess(worker.as_raw_handle(), 1) }, 0);
    windows_process::assert_exited(&worker, 1000);
}

fn replica(g: u64) -> Worker {
    Worker::spawn(Path::new(env!("CARGO_BIN_EXE_hdlab-worker")), g, 2, 1).unwrap()
}
const NS: Namespace = Namespace {
    cache_salt: 76,
    namespace_epoch: 1,
    nonce: 4,
};
#[test]
fn shm_p99_round_trip() {
    let w = replica(101);
    for _ in 0..500 {
        w.ping().unwrap()
    }
    let mut times = Vec::with_capacity(10000);
    for _ in 0..10000 {
        let t = Instant::now();
        w.ping().unwrap();
        times.push(t.elapsed())
    }
    times.sort_unstable();
    println!("10,000 SHM round trips, p99 {:?}", times[9899]);
    let in_ci = std::env::var("CI")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let limit = if in_ci {
        Duration::from_micros(35)
    } else {
        Duration::from_micros(15)
    };
    assert!(
        times[9899] < limit,
        "SHM p99 {:?} exceeded limit {:?}",
        times[9899],
        limit
    );
}
#[test]
fn isolation_epoch_fencing_and_clean_shutdown() {
    let mut a = replica(1);
    let mut b = replica(5);
    assert!(a.begin(7, NS, &b"hello".map(u32::from)).unwrap());
    assert!(b.begin(8, NS, &[42; 1200]).unwrap());
    assert!(!a.begin(9, NS, &b"full".map(u32::from)).unwrap());
    let pid = a.pid();
    // Only the freshly spawned, owned mock worker is killed.
    #[cfg(windows)]
    kill_worker(pid);
    #[cfg(unix)]
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGKILL) }, 0);
    assert!(a.ping().is_err());
    assert_eq!(b.token(8, 45).unwrap(), 45);
    assert!(a.restart(1).is_err());
    a.restart(2).unwrap();
    assert_ne!(pid, a.pid());
    assert!(a.begin(7, NS, &b"fresh".map(u32::from)).unwrap());
    a.finish(7).unwrap();
    let t = Instant::now();
    assert!(a.simulate_stall().is_err());
    assert!(t.elapsed() < Duration::from_millis(100));
    assert!(!a.is_ready());
    assert_eq!(b.token(8, 46).unwrap(), 46);
    assert_eq!(b.masked_token(8, 46, &[2, 0, 0, 0, 0, 0, 0, 0]).unwrap(), 1);
    b.finish(8).unwrap();
    #[cfg(windows)]
    let old = windows_process::observe(b.pid());
    #[cfg(unix)]
    let old = b.pid();
    drop(b);
    #[cfg(windows)]
    windows_process::assert_exited(&old, 0);
    #[cfg(unix)]
    assert!(!Path::new(&format!("/proc/{old}")).exists());
}

#[test]
fn same_generation_different_execution_forces_cold_prefill() {
    use hdlab_core::state::{ExecMode, Execution};
    let mut strict = Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        201,
        2,
        1,
        hdlab_core::launch::Launch::MockWithMode(
            Default::default(),
            hdlab_core::planner::PrefixCacheMode::Ram,
        ),
        Default::default(),
    )
    .unwrap();
    let mut fast = Worker::spawn_configured(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        201,
        2,
        1,
        Execution {
            exec_mode: ExecMode::Fast,
            ..Execution::default()
        },
        Default::default(),
    )
    .unwrap();
    let prompt = vec![31; 4097];
    let first = strict
        .begin_cached(1, NS, &prompt[..4096], None)
        .unwrap()
        .unwrap();
    strict.finish(1).unwrap();
    let checkpoint = first.checkpoint.unwrap();
    assert!(checkpoint.matches(&strict, NS, &prompt, &[]));
    assert!(!checkpoint.matches(&fast, NS, &prompt, &[]));
    let cold = fast
        .begin_cached(2, NS, &prompt, Some(checkpoint.clone()))
        .unwrap()
        .unwrap();
    assert_eq!(cold.restored, 0);
    fast.finish(2).unwrap();
    let warm = strict
        .begin_cached(3, NS, &prompt, Some(checkpoint))
        .unwrap()
        .unwrap();
    assert_eq!(warm.restored, 4096);
    assert_eq!(strict.kv().free_pages(), 1024 - 65);
    strict.finish(3).unwrap();
    assert_eq!(strict.kv().free_ratio(), 1.);
}

#[test]
fn split_checkpoints_restore_under_new_sequence_and_slot() {
    use hdlab_core::state::{AttnKvShardMode, Execution};
    let prompt: Vec<u32> = (0..32768 + 64).map(|i| i % 251).collect();
    let path = Path::new(env!("CARGO_BIN_EXE_hdlab-worker"));
    for degree in [2_u8, 4] {
        let mut worker = Worker::spawn_launch(
            path,
            702,
            usize::from(degree),
            2,
            hdlab_core::launch::Launch::MockWithMode(
                Execution {
                    cp_kv_degree: degree,
                    attn_kv_shard_mode: AttnKvShardMode::CpKvSplit,
                    ..Execution::default()
                },
                hdlab_core::planner::PrefixCacheMode::Ram,
            ),
            Default::default(),
        )
        .unwrap();
        let first = worker
            .begin_cached(3, NS, &prompt[..32768], None)
            .unwrap()
            .unwrap();
        let checkpoint = first.checkpoint.unwrap();
        assert_eq!(checkpoint.header().root_parity(), 3 % degree);
        let d = u64::from(degree);
        assert_eq!(checkpoint.shm_bytes(), d * (128 + 256 + 512 * (256 / d)));
        if degree == 2 {
            let original = d * (128 + 512 * 256);
            assert!(checkpoint.shm_bytes() * 100 < original * 51);
        }
        let original = worker.kv().page_ids(3).unwrap().to_vec();
        // Overwrite the staging image so a restore has to use the catalog.
        let second = worker
            .begin_cached(4, NS, &[7; 4096], None)
            .unwrap()
            .unwrap();
        assert_eq!(second.checkpoint.unwrap().header().root_parity(), 0);
        worker.finish(4).unwrap();
        // Keep the first slot occupied. The restored pages must be distinct.
        let warm = worker
            .begin_cached(8, NS, &prompt, Some(checkpoint.clone()))
            .unwrap()
            .unwrap();
        assert_eq!(warm.restored, 32768);
        let restored = worker.kv().page_ids(8).unwrap();
        for (&a, &b) in original.iter().zip(restored) {
            assert_ne!(a, b);
            assert_eq!(a % d, b % d);
        }
        assert_eq!(worker.token(8, 19).unwrap(), 19);
        checkpoint
            .header()
            .validate_pages(worker.kv().page_ids(8).unwrap())
            .unwrap();
        worker.finish(3).unwrap();
        worker.finish(8).unwrap();
        assert_eq!(worker.kv().free_pages(), 2048);
        let mut other = Worker::spawn(path, 702, usize::from(degree), 2).unwrap();
        assert!(!checkpoint.matches(&other, NS, &prompt, &[]));
        let cold = other
            .begin_cached(8, NS, &prompt, Some(checkpoint))
            .unwrap()
            .unwrap();
        assert_eq!(cold.restored, 0);
        assert_eq!(other.token(8, 19).unwrap(), 19);
        other.finish(8).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn preload_guard_spans_the_sealed_worker_lifetime() {
    use std::{fs, process::Command};
    const LOG: &str = "HDLAB_TEST_GUARD_LOG";
    if let Some(log) = std::env::var_os(LOG) {
        let mut w = replica(901);
        assert_eq!(fs::read(&log).unwrap(), b"A");
        assert!(w.begin(1, NS, &[10, 21]).unwrap());
        assert_eq!(w.token(1, 42).unwrap(), 42);
        w.finish(1).unwrap();
        assert_eq!(fs::read(&log).unwrap(), b"A");
        drop(w);
        assert_eq!(fs::read(log).unwrap(), b"AD");
        return;
    }
    // Isolate LD_PRELOAD from all the other tests and their workers.
    let dir = std::env::temp_dir().join(format!("hdlab-guard-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let lib = dir.join("probe.so");
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/serving/alloc_guard_probe.c");
    assert!(
        Command::new("cc")
            .args(["-std=c11", "-fPIC", "-shared"])
            .arg(source)
            .args(["-ldl", "-o"])
            .arg(&lib)
            .status()
            .unwrap()
            .success()
    );
    let probe = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "preload_guard_spans_the_sealed_worker_lifetime"])
        .env("LD_PRELOAD", lib)
        .env(LOG, dir.join("events"))
        .output()
        .unwrap();
    let events = fs::read(dir.join("events"));
    fs::remove_dir_all(dir).unwrap();
    assert!(probe.status.success(), "{probe:?}");
    assert_eq!(events.unwrap(), b"AD");
}

#[test]
fn concurrent_draws_route_masks_scores_and_new_pages_to_their_owners() {
    use hdlab_sys::SamplerC;
    use std::sync::Barrier;
    let worker = Worker::spawn(Path::new(env!("CARGO_BIN_EXE_hdlab-worker")), 902, 2, 8).unwrap();
    let start = Barrier::new(9);
    std::thread::scope(|scope| {
        for id in 1..=9 {
            let w = &worker;
            let ready = &start;
            scope.spawn(move || {
                let ns = Namespace {
                    cache_salt: id,
                    ..NS
                };
                ready.wait();
                let mut seq = id;
                for cycle in 0..2 {
                    // Start decode on a page boundary without reserving output.
                    // One short stream releases and refills during its peers' decode.
                    if cycle > 0 && id != 4 {
                        break;
                    }
                    let prompt = vec![seq as u32; 64 * (id as usize + 2)];
                    w.begin_request(seq, ns, &prompt, None, 0, id == 9)
                        .unwrap()
                        .unwrap();
                    for offset in 0..if id == 4 { 8 } else { 16 } {
                        let token = (seq * 7 + offset) as u32;
                        let mut mask = [0u32; 8];
                        mask[token as usize / 32] = 1 << (token % 32);
                        let sampler = SamplerC {
                            top_p: 1.,
                            temperature: 0.5,
                            repetition_penalty: 1.,
                            remaining_tokens: 20,
                            logprobs_requested: 1,
                            logprobs_k: 3,
                            rng_offset: seq * 100 + offset,
                            ..Default::default()
                        };
                        let draw = w.sample(seq, 0, &sampler, &mask).unwrap();
                        assert_eq!(draw.token, token);
                        assert_eq!(draw.top, [(token, 0.)]);
                        assert_eq!(draw.next_offset, sampler.rng_offset + 1);
                    }
                    w.finish(seq).unwrap();
                    seq += 10;
                }
            });
        }
    });
    let stats = worker.batch_stats();
    assert!(
        stats.max_decode_slots > 1 && stats.max_pm_decode_slots > 1,
        "{stats:?}"
    );
    assert!(stats.max_prefill_rows <= 4096);
    assert_eq!(worker.active(), 0);
    assert_eq!(worker.free_ratio(), 1.);
}

#[test]
fn cached_mask_persists_across_draws_overrides_and_restart() {
    let mut w = replica(301);
    let cached = [1u32 << 5, 0, 0, 0, 0, 0, 0, 0];
    let other = [1u32 << 9, 0, 0, 0, 0, 0, 0, 0];
    w.set_cached_mask(&cached).unwrap();
    assert!(w.begin(11, NS, &[1, 2, 3]).unwrap());
    // Hits the cached-mask compact wire path (68 B instead of full mask).
    assert_eq!(w.masked_token(11, 40, &cached).unwrap(), 5);
    // Inline override with a different mask still works identically.
    assert_eq!(w.masked_token(11, 40, &other).unwrap(), 9);
    w.finish(11).unwrap();
    // Restarting preserves the cached mask on the new child worker.
    w.restart(302).unwrap();
    assert!(w.begin(12, NS, &[4, 5, 6]).unwrap());
    assert_eq!(w.masked_token(12, 40, &cached).unwrap(), 5);
    w.finish(12).unwrap();
}

#[test]
fn pipelined_decode_stops_at_limit_and_preserves_rng() {
    let mut w = replica(401);
    let mask = [1u32 << 5, 0, 0, 0, 0, 0, 0, 0];
    w.set_cached_mask(&mask).unwrap();
    let mut counts = Vec::new();
    for id in 1..=3 {
        w.begin_request(id, NS, &[1; 63], None, 64, false)
            .unwrap()
            .unwrap();
        let sampler = hdlab_sys::SamplerC {
            temperature: 0.5,
            top_p: 1.,
            repetition_penalty: 1.,
            remaining_tokens: 64,
            logprobs_requested: 1,
            logprobs_k: 3,
            rng_offset: 17,
            ..Default::default()
        };
        let mut draw = w.start_decode(id, 3, &sampler, &mask, &[4], || {}).unwrap();
        let mut count = 0;
        loop {
            count += 1;
            assert_eq!(draw.token, 5);
            assert_eq!(draw.top, [(5, 0.)]);
            assert_eq!(draw.next_offset, 17 + count);
            if count == 64 {
                break;
            }
            draw = w.credit_decode(id, || {}).unwrap();
        }
        counts.push(count);
        w.finish(id).unwrap();
        assert_eq!(w.batch_stats().decode_steps, id * 64);
    }
    assert_eq!(counts, [64, 64, 64]);
    assert_eq!(w.free_ratio(), 1.);
}

#[test]
fn pipelined_eos_and_cancel_release_held_draw() {
    let w = replica(402);
    let sampler = hdlab_sys::SamplerC {
        top_p: 1.,
        repetition_penalty: 1.,
        remaining_tokens: 64,
        ..Default::default()
    };
    for (id, eos, steps) in [(1, 7, 1), (2, 8, 3), (3, 7, 4)] {
        w.begin_request(id, NS, &[1], None, 64, false)
            .unwrap()
            .unwrap();
        let draw = w.start_decode(id, 7, &sampler, &[], &[eos], || {}).unwrap();
        assert_eq!(draw.token, 7);
        let start = Instant::now();
        while w.batch_stats().decode_steps < steps {
            assert!(start.elapsed() < Duration::from_secs(1));
            std::thread::yield_now();
        }
        w.finish(id).unwrap();
        assert_eq!(w.batch_stats().decode_steps, steps);
        assert_eq!(w.free_ratio(), 1.);
    }
}

#[test]
fn pipeline_credits_route_concurrent_streams_and_allow_cancellation() {
    let w = Worker::spawn(Path::new(env!("CARGO_BIN_EXE_hdlab-worker")), 403, 2, 32).unwrap();
    for id in 1..=32 {
        w.begin_request(id, NS, &[1], None, 64, false)
            .unwrap()
            .unwrap();
    }
    let ready = std::sync::Barrier::new(32);
    std::thread::scope(|scope| {
        for id in 1..=32 {
            let worker = &w;
            let barrier = &ready;
            scope.spawn(move || {
                let sampler = hdlab_sys::SamplerC {
                    top_p: 1.,
                    repetition_penalty: 1.,
                    remaining_tokens: 64,
                    ..Default::default()
                };
                barrier.wait();
                let first = worker
                    .start_decode(id, id as u32, &sampler, &[], &[], || {})
                    .unwrap();
                assert_eq!(first.token, id as u32);
                if id != 1 {
                    for _ in 1..64 {
                        let draw = worker.credit_decode(id, || {}).unwrap();
                        assert_eq!(draw.token, id as u32);
                    }
                }
                worker.finish(id).unwrap();
            });
        }
    });
    assert!(w.batch_stats().max_decode_slots > 1);
    assert_eq!(w.active(), 0);
    assert_eq!(w.free_ratio(), 1.);
}

#[test]
fn prefill_progresses_with_unclaimed_and_continuously_credited_draws() {
    let w = Worker::spawn(Path::new(env!("CARGO_BIN_EXE_hdlab-worker")), 404, 2, 4).unwrap();
    let sampler = hdlab_sys::SamplerC {
        top_p: 1.,
        repetition_penalty: 1.,
        remaining_tokens: 512,
        ..Default::default()
    };
    for id in 1..=2 {
        w.begin_request(id, NS, &[1], None, 512, false)
            .unwrap()
            .unwrap();
        w.start_decode(id, id as u32, &sampler, &[], &[], || {})
            .unwrap();
    }
    // Owner 1 withholds its credit throughout admission. Owner 2 keeps
    // generating new Ahead work until the multi-chunk prompt completes.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let worker = &w;
        scope.spawn(move || {
            worker
                .begin_request(3, NS, &[3; 1536], None, 1, false)
                .unwrap()
                .unwrap();
            tx.send(()).unwrap();
        });
        let mut calls = 0;
        while rx.try_recv().is_err() {
            assert!(calls < 511, "prefill blocked through the entire decode");
            assert_eq!(w.credit_decode(2, || {}).unwrap().token, 2);
            calls += 1;
        }
    });
    assert_eq!(w.credit_decode(1, || {}).unwrap().token, 1);
    for id in 1..=3 {
        w.finish(id).unwrap();
    }
    assert_eq!(w.free_ratio(), 1.);
}

#[test]
fn dspark_profile_rejects_pipe_before_submission() {
    use hdlab_core::{launch::Launch, planner::Profile};
    let mut p = Profile::load(include_str!("../../configs/qwen38_fitq10_tp1_p1.toml")).unwrap();
    p.draft = "dspark".into();
    p.n_verify_cap = 1;
    p.drafter_path = Some("drafter.fitq".into());
    let w = Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        405,
        1,
        16,
        Launch::Profile {
            profile: Box::new(p),
            checkpoint: None,
        },
        Default::default(),
    )
    .unwrap();
    assert!(!w.supports_lookahead(&[]));
    w.begin_request(1, NS, &[1], None, 4, false)
        .unwrap()
        .unwrap();
    let sampler = hdlab_sys::SamplerC {
        top_p: 1.,
        repetition_penalty: 1.,
        remaining_tokens: 4,
        ..Default::default()
    };
    assert!(
        w.start_decode(1, 3, &sampler, &[], &[], || panic!("PIPE submitted"))
            .is_err()
    );
    assert_eq!(w.token(1, 3).unwrap(), 3);
    assert_eq!(w.batch_stats().decode_steps, 1);
    w.finish(1).unwrap();
}

use hdlab_core::launch::{Launch, PrefixCacheMode};
fn cache_worker(mode: PrefixCacheMode, capacity: u32) -> Worker {
    Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        901,
        1,
        capacity,
        Launch::MockWithMode(Default::default(), mode),
        Default::default(),
    )
    .unwrap()
}
#[test]
fn vram_branch_and_partial_tail() {
    let mut w = cache_worker(PrefixCacheMode::Vram, 3);
    let root: Vec<_> = (0..128).collect();
    let first = w.begin_cached(1, NS, &root, None).unwrap().unwrap();
    let key = first.vram_id.unwrap();
    let path = w.kv().page_ids(1).unwrap().to_vec();
    for id in [2, 3] {
        let mut t = root.clone();
        t.push(id as u32);
        let a = w.begin_cached(id, NS, &t, None).unwrap().unwrap();
        assert_eq!(a.restored, 128);
        assert_eq!(&w.kv().page_ids(id).unwrap()[..2], &path);
        assert_eq!(w.token(id, 42).unwrap(), 42);
        t.push(42);
        assert!(w.finish_with_prefix(id, &t, true).unwrap().is_some());
    }
    assert_eq!(w.kv().page_holder_count(path[0]), 4);
    assert_eq!(w.finish_with_prefix(1, &root, true).unwrap(), Some(key));
    let mut t = root.clone();
    t.extend([2, 42, 9]);
    for id in [4, 5] {
        assert_eq!(
            w.begin_cached(id, NS, &t, None).unwrap().unwrap().restored,
            130
        );
    }
    let kv = w.kv();
    assert_ne!(kv.page_ids(4).unwrap()[2], kv.page_ids(5).unwrap()[2]);
    assert_eq!(w.finish_with_prefix(4, &root, true).unwrap(), None);
    w.finish(5).unwrap();
    let wrong = Namespace {
        namespace_epoch: 2,
        ..NS
    };
    assert!(!w.vram_drop(901, key, wrong));
    assert!(!w.vram_pin(900, key, NS, Instant::now() + Duration::from_secs(10)));
    assert!(w.vram_pin(901, key, NS, Instant::now() + Duration::from_secs(10)));
    assert_eq!(w.vram_stats().pinned_vram_pages, 4);
    assert!(w.vram_pin(901, key, NS, Instant::now()));
    w.vram_refresh_expired_pins();
    assert_eq!(w.vram_stats().pinned_vram_pages, 0);
    assert_eq!(
        w.begin_cached(6, wrong, &root, None)
            .unwrap()
            .unwrap()
            .restored,
        0
    );
    w.finish(6).unwrap();
    w.vram_reset_ns(wrong);
    w.vram_reset_ns(NS);
    assert_eq!(w.free_ratio(), 1.0);
}
#[test]
fn tiered_shared_save_and_ram_fallback() {
    let mut w = cache_worker(PrefixCacheMode::VramRam, 2);
    let t = vec![13; 8193];
    let a = w.begin_cached(1, NS, &t[..4096], None).unwrap().unwrap();
    assert!(a.checkpoint.is_some());
    let b = w.begin_cached(2, NS, &t, a.checkpoint).unwrap().unwrap();
    assert_eq!(b.restored, 4096);
    assert_eq!(w.vram_stats().hits, 1);
    let ram = b.checkpoint.unwrap();
    assert_eq!(ram.len_tokens(), 8192);
    w.finish(1).unwrap();
    w.finish(2).unwrap();
    w.vram_reset_ns(NS);
    for id in 3..6 {
        let c = w
            .begin_cached(id, NS, &t, Some(ram.clone()))
            .unwrap()
            .unwrap();
        assert_eq!(c.restored, 8192);
        assert_eq!(w.token(id, 11).unwrap(), 11);
        w.finish(id).unwrap();
    }
    assert_eq!(w.vram_stats().hits, 1);
}
#[test]
fn disabled_ram_has_no_checkpoint_file() {
    for mode in [PrefixCacheMode::Off, PrefixCacheMode::Vram] {
        let mut w = cache_worker(mode, 1);
        for id in 1..=2 {
            let a = w.begin_cached(id, NS, &[1; 4096], None).unwrap().unwrap();
            assert!(a.checkpoint.is_none());
            assert_eq!(
                a.restored,
                if id == 2 && mode.vram_enabled() {
                    4096
                } else {
                    0
                }
            );
            w.finish(id).unwrap();
        }
        assert_eq!(w.reclaim_dead_checkpoints().unwrap(), 0);
        assert_eq!(w.checkpoint_stats().budget_bytes, 0);
        #[cfg(target_os = "linux")]
        for fd in std::fs::read_dir(format!("/proc/{}/fd", w.pid()))
            .unwrap()
            .flatten()
        {
            if let Ok(link) = fd.path().read_link() {
                assert!(!link.to_string_lossy().contains("hdlab-checkpoints"))
            }
        }
    }
}
#[test]
fn vram_floor_anti_wipe_and_pin_cap() {
    let mut w = cache_worker(PrefixCacheMode::Vram, 1);
    let t = vec![1; 64 * 600];
    assert!(w.begin(1, NS, &t).unwrap());
    let key = w.finish_with_prefix(1, &t, true).unwrap().unwrap();
    assert!(!w.vram_pin(901, key, NS, Instant::now() + Duration::from_secs(60)));
    assert_eq!(w.vram_stats().reclaimable_pages, 602);
    assert!(!w.begin(2, NS, &vec![2; 64 * 1000]).unwrap());
    assert_eq!(w.vram_stats().evictions, 0);
    assert!(w.begin(3, NS, &vec![2; 64 * 400]).unwrap());
    assert_eq!(w.vram_stats().evictions, 1);
    w.finish(3).unwrap();
    let tight = vec![2; 64 * 900];
    assert!(w.begin(4, NS, &tight).unwrap());
    assert!(w.finish_with_prefix(4, &tight, true).unwrap().is_none());
    assert_eq!(w.free_ratio(), 1.);
}

#[test]
fn decode_evicts_only_when_reservation_exhausts_pool() {
    let mut w = cache_worker(PrefixCacheMode::Vram, 1);
    let root = vec![1; 64 * 100];
    w.begin(1, NS, &root).unwrap();
    w.finish_with_prefix(1, &root, true).unwrap();
    let prompt = vec![3; 64 * 869];
    assert!(w.begin(2, NS, &prompt).unwrap());
    assert_eq!(w.kv().free_pages(), 53);
    for _ in 0..53 * 64 {
        assert_eq!(w.token(2, 5).unwrap(), 5);
    }
    assert_eq!(w.kv().free_pages(), 0);
    assert_eq!(w.vram_stats().evictions, 0);
    assert_eq!(w.token(2, 6).unwrap(), 6);
    assert_eq!(w.vram_stats().evictions, 1);
    w.finish(2).unwrap();
    assert_eq!(w.free_ratio(), 1.);
}

#[test]
fn anti_wipe_excludes_active_shared_holders() {
    let mut w = cache_worker(PrefixCacheMode::Vram, 2);
    let prompt = vec![3; 64 * 600];
    let a = w.begin_cached(1, NS, &prompt, None).unwrap().unwrap();
    assert!(a.vram_id.is_some());
    assert_eq!(w.vram_stats().reclaimable_pages, 2);
    assert!(!w.begin(2, NS, &vec![4; 64 * 1400]).unwrap());
    assert_eq!(w.vram_stats().evictions, 0);
    w.finish(1).unwrap();
    assert!(w.begin(3, NS, &vec![4; 64 * 1400]).unwrap());
    assert_eq!(w.vram_stats().evictions, 1);
    w.finish(3).unwrap();
}

#[test]
fn vram_save_evicts_idle_entry_but_keeps_pin() {
    let mut w = cache_worker(PrefixCacheMode::Vram, 1);
    let mut save = |id, token| {
        let prompt = [token; 64];
        assert!(w.begin(id, NS, &prompt).unwrap());
        w.finish_with_prefix(id, &prompt, true).unwrap().unwrap()
    };
    let pinned = save(1, 1);
    let idle = save(2, 2);
    assert!(w.vram_pin(901, pinned, NS, Instant::now() + Duration::from_secs(60)));
    let kv = w.kv();
    let prompt = vec![3; ((kv.free_pages() - kv.high()) * 64) as usize];
    assert!(w.begin(3, NS, &prompt).unwrap());
    assert_eq!(w.vram_stats().evictions, 0);
    let new = w.finish_with_prefix(3, &prompt, true).unwrap().unwrap();
    assert_eq!(w.vram_stats().evictions, 1);
    assert!(w.vram_contains(901, pinned, NS));
    assert!(!w.vram_contains(901, idle, NS));
    assert!(w.vram_contains(901, new, NS));
    w.vram_reset_ns(NS);
    assert_eq!(w.free_ratio(), 1.);
}

#[test]
fn vram_intermediate_checkpoints_hit_partial_32k_prefix() {
    let mut profile = hdlab_core::planner::Profile::load(include_str!(
        "../../configs/glimmer15_fitq10_dflash2_24gb_coexist.toml"
    ))
    .unwrap();
    profile.prefix_cache_mode = Some(PrefixCacheMode::Vram);
    profile.prefix_cache_step = Some(2048);
    let cap = profile.n_active;
    let mut w = Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        909,
        1,
        cap,
        Launch::Profile {
            profile: Box::new(profile),
            checkpoint: None,
        },
        Default::default(),
    )
    .unwrap();
    // Request 1: 32K prompt (30,200 shared doc + 2,568 question A).
    let mut p1: Vec<u32> = (0..32_768).map(|i| 1 + (i as u32 % 7)).collect();
    let r1 = w.begin_cached(1, NS, &p1, None).unwrap().unwrap();
    assert_eq!(r1.restored, 0);
    w.finish(1).unwrap();

    // Request 2: exact same first 30,200 tokens (92.2%), different question B suffix.
    let mut p2 = p1.clone();
    for t in &mut p2[30_200..] {
        *t = 9;
    }
    let r2 = w.begin_cached(2, NS, &p2, None).unwrap().unwrap();
    // Matches the 28,672 intermediate checkpoint (28672 / 32768 = 87.5% hit instead of 0%!).
    assert_eq!(r2.restored, 28_672);
    assert_eq!(w.vram_stats().hits, 1);
    w.finish(2).unwrap();
    // Request 3: identical prefix through 30,720 tokens -> hits 30,720 (93.75%!).
    p1[31_000] = 10;
    let r3 = w.begin_cached(3, NS, &p1, None).unwrap().unwrap();
    assert_eq!(r3.restored, 30_720);
    w.finish(3).unwrap();
    w.vram_reset_ns(NS);
}


#[test]
fn vram_intermediate_step_floors_chunk_and_captures_resumed_boundary() {
    let mut profile = hdlab_core::planner::Profile::load(include_str!(
        "../../configs/glimmer15_fitq10_dflash2_24gb_coexist.toml"
    ))
    .unwrap();
    profile.prefix_cache_mode = Some(PrefixCacheMode::Vram);
    // Tiny explicit step (64) must be floored to prefill_chunk_tokens (1024).
    profile.prefix_cache_step = Some(64);
    let cap = profile.n_active;
    let mut w = Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        910,
        1,
        cap,
        Launch::Profile {
            profile: Box::new(profile),
            checkpoint: None,
        },
        Default::default(),
    )
    .unwrap();
    // Prefill 4096 tokens: saves intermediate checkpoints at 1024, 2048, 3072 (not 64!).
    let p1: Vec<u32> = (0..4_200).map(|i| 1 + (i as u32 % 7)).collect();
    let r1 = w.begin_cached(1, NS, &p1, None).unwrap().unwrap();
    assert_eq!(r1.restored, 0);
    w.finish(1).unwrap();

    // Diverge at token 1,500 -> hits 1,024 (NOT 1,472, proving step=64 was floored to 1024!).
    let mut p2 = p1.clone();
    for t in &mut p2[1_500..] {
        *t = 8;
    }
    let r2 = w.begin_cached(2, NS, &p2, None).unwrap().unwrap();
    assert_eq!(r2.restored, 1_024);
    w.finish(2).unwrap();

    // Extend p2 across a single boundary (restored=1024 -> cut=2048+... -> saves 2048 even if cut-restored <= 2*step).
    let mut p3 = p2[..2_300].to_vec();
    p3[2_200] = 9;
    let r3 = w.begin_cached(3, NS, &p3, None).unwrap().unwrap();
    assert_eq!(r3.restored, 2_048);
    w.finish(3).unwrap();
    w.vram_reset_ns(NS);
}

#[cfg(target_os = "linux")]
fn worker_memfd_allocated_bytes(pid: u32, needle: &str) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    for fd in std::fs::read_dir(format!("/proc/{pid}/fd")).ok()?.flatten() {
        if let Ok(link) = fd.path().read_link()
            && link.to_string_lossy().contains(needle)
            && let Ok(meta) = std::fs::metadata(fd.path())
        {
            return Some(meta.blocks() * 512);
        }
    }
    None
}

#[test]
fn glimmer_2tier_vram_global_ram_state_128k_pool() {
    let mut profile = hdlab_core::planner::Profile::load(include_str!(
        "../../configs/glimmer15_fitq10_dflash2_24gb_coexist.toml"
    ))
    .unwrap();
    // n_active=2 -> 2,048 VRAM pages = exact 128K coexist pool.
    profile.n_active = 2;
    profile.n_verify_cap = 2;
    profile.prefix_cache_mode = Some(PrefixCacheMode::Vram);
    profile.prefix_cache_step = None; // Exercise automatic 2K step unlocked by 0 VRAM state pages.
    let mut w = Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        911,
        1,
        profile.n_active,
        Launch::Profile {
            profile: Box::new(profile),
            checkpoint: None,
        },
        Default::default(),
    )
    .unwrap();
    assert_eq!(w.kv().free_pages(), 2048);
    assert_eq!(w.vram_stats().state_vram_pages, 0);
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            worker_memfd_allocated_bytes(w.pid(), "hdlab-vram-states"),
            Some(0)
        );
        assert_eq!(
            worker_memfd_allocated_bytes(w.pid(), "hdlab-checkpoints"),
            None
        );
    }

    // Request 1: 32K prompt -> 16 dense 2K checkpoints (2K..32K) sharing 512 global KV pages,
    // consuming 0 VRAM pages for SWA + draft state rings!
    let p1: Vec<u32> = (0..32_768).map(|i| 1 + (i as u32 % 11)).collect();
    let r1 = w.begin_cached(1, NS, &p1, None).unwrap().unwrap();
    assert_eq!(r1.restored, 0);
    assert!(r1.checkpoint.is_none());
    let st = w.vram_stats();
    assert_eq!(st.state_vram_pages, 0);
    assert_eq!(st.entries, 16);
    assert_eq!(
        st.pages, 512,
        "16 dense 2K snapshots must consume 0 extra VRAM state pages"
    );
    assert_eq!(st.state_ram_slots, 16);
    let slot_bytes = st.state_ram_bytes / 16;
    assert!(slot_bytes >= 4096);
    assert_eq!(w.checkpoint_stats().live_bytes, 16 * slot_bytes);
    #[cfg(target_os = "linux")]
    assert!(worker_memfd_allocated_bytes(w.pid(), "hdlab-vram-states").unwrap() >= 16 * slot_bytes);
    w.finish(1).unwrap();
    assert_eq!(w.vram_stats().reclaimable_pages, 512);
    assert_eq!(w.effective_free_ratio(), 1.0);

    // Request 2: partial 32K prefix (92.2% shared) -> restores 28,672 from 2-tier cache.
    let mut p2 = p1.clone();
    for t in &mut p2[30_200..] {
        *t = 19;
    }
    let r2 = w.begin_cached(2, NS, &p2, None).unwrap().unwrap();
    assert_eq!(r2.restored, 28_672);
    assert_eq!(w.token(2, 42).unwrap(), 42);
    w.finish(2).unwrap();

    // Request 3 & 4: non-page-aligned partial tail (30,720 + 17 = 30,737 tokens)
    // uses only 1 private VRAM tail page + 1 RAM state slot (0 VRAM state pages).
    let mut p3 = p1[..30_737].to_vec();
    p3[30_725] = 23;
    let r3 = w.begin_cached(3, NS, &p3, None).unwrap().unwrap();
    assert_eq!(r3.restored, 30_720);
    let tail_key = w.finish_with_prefix(3, &p3, true).unwrap().unwrap();
    assert!(w.vram_contains(911, tail_key, NS));
    let mut p4 = p3.clone();
    p4.extend([29, 31, 37, 41, 43]);
    let r4 = w.begin_cached(4, NS, &p4, None).unwrap().unwrap();
    assert_eq!(r4.restored, 30_737);
    assert_eq!(w.token(4, 77).unwrap(), 77);
    w.finish(4).unwrap();

    // Tight RAM budget: cap to 6 state slots -> LRU eviction + punch_hole reclamation.
    let tight_budget = 6 * slot_bytes;
    w.set_checkpoint_budget(tight_budget);
    let p5: Vec<u32> = (0..32_768).map(|i| 50 + (i as u32 % 13)).collect();
    let r5 = w.begin_cached(5, NS, &p5, None).unwrap().unwrap();
    assert_eq!(r5.restored, 0);
    w.finish(5).unwrap();
    let st_tight = w.vram_stats();
    assert!(
        st_tight.state_ram_bytes <= tight_budget,
        "state_ram_bytes={} exceeded budget={tight_budget}",
        st_tight.state_ram_bytes
    );
    assert!(st_tight.state_ram_slots <= 6);
    assert!(st_tight.evictions > 0);
    assert!(w.checkpoint_stats().evictions > 0);
    #[cfg(target_os = "linux")]
    {
        let disk_bytes = worker_memfd_allocated_bytes(w.pid(), "hdlab-vram-states").unwrap();
        assert!(
            disk_bytes <= tight_budget,
            "memfd physical blocks ({disk_bytes}) exceeded tight_budget ({tight_budget})"
        );
    }
    // With 6 RAM state slots (< 8), intermediate cadence auto-adapts from 2K -> 4K,
    // and linear-ancestor-first LRU preserves the longest recent 4K checkpoints (through 32K).
    let mut p6 = p5.clone();
    for t in &mut p6[30_800..] {
        *t = 99;
    }
    let r6 = w.begin_cached(6, NS, &p6, None).unwrap().unwrap();
    assert_eq!(r6.restored, 28_672);
    w.finish(6).unwrap();

    // Anti-wipe check: pin r5 tip, lower budget to 1 slot (unsatisfiable while pinned holds 1 +
    // another slot exists), verify pinned entry survives and new save cleanly falls back.
    let tip_key = r5.vram_id.expect("r5 tip saved");
    assert!(w.vram_pin(911, tip_key, NS, Instant::now() + Duration::from_secs(60)));
    w.set_checkpoint_budget(slot_bytes);
    let skipped_anti_wipe = w.checkpoint_stats().skipped_budget;
    let p_anti: Vec<u32> = (0..4096).map(|i| 70 + (i as u32 % 5)).collect();
    let r_anti = w.begin_cached(9, NS, &p_anti, None).unwrap().unwrap();
    assert!(r_anti.vram_id.is_none());
    w.finish(9).unwrap();
    assert!(w.vram_contains(911, tip_key, NS));
    assert!(w.checkpoint_stats().skipped_budget > skipped_anti_wipe);
    w.set_checkpoint_budget(tight_budget);

    // Clean fallback when RAM is pressure-paused or budget is 0: requests succeed without error.
    let skipped_before = w.checkpoint_stats().skipped_budget;
    w.set_checkpoint_pressure_paused(true);
    let p7: Vec<u32> = (0..4096).map(|i| 80 + (i as u32 % 5)).collect();
    let r7 = w.begin_cached(7, NS, &p7, None).unwrap().unwrap();
    assert_eq!(r7.restored, 0);
    assert!(r7.vram_id.is_none());
    w.finish(7).unwrap();
    assert!(w.checkpoint_stats().skipped_budget > skipped_before);

    w.set_checkpoint_pressure_paused(false);
    w.set_checkpoint_budget(0);
    let skipped_before_zero = w.checkpoint_stats().skipped_budget;
    let r8 = w.begin_cached(8, NS, &p7, None).unwrap().unwrap();
    assert_eq!(r8.restored, 0);
    assert!(r8.vram_id.is_none());
    w.finish(8).unwrap();
    assert!(w.checkpoint_stats().skipped_budget > skipped_before_zero);

    // Full cleanup releases all VRAM pages and punches every RAM state page back to 0.
    w.set_checkpoint_budget(tight_budget);
    w.vram_reset_ns(NS);
    assert_eq!(w.free_ratio(), 1.0);
    let cleared = w.vram_stats();
    assert_eq!(cleared.pages, 0);
    assert_eq!(cleared.entries, 0);
    assert_eq!(cleared.state_ram_slots, 0);
    assert_eq!(cleared.state_ram_bytes, 0);
    #[cfg(target_os = "linux")]
    assert_eq!(
        worker_memfd_allocated_bytes(w.pid(), "hdlab-vram-states"),
        Some(0)
    );
}

#[test]
fn glimmer_2tier_vram_ram_coexistence() {
    let mut profile = hdlab_core::planner::Profile::load(include_str!(
        "../../configs/glimmer15_fitq10_dflash2_24gb_coexist.toml"
    ))
    .unwrap();
    profile.n_active = 2;
    profile.n_verify_cap = 2;
    profile.prefix_cache_mode = Some(PrefixCacheMode::VramRam);
    profile.prefix_cache_step = Some(4096);
    let mut w = Worker::spawn_launch(
        Path::new(env!("CARGO_BIN_EXE_hdlab-worker")),
        912,
        1,
        profile.n_active,
        Launch::Profile {
            profile: Box::new(profile),
            checkpoint: None,
        },
        Default::default(),
    )
    .unwrap();
    assert_eq!(w.vram_stats().state_vram_pages, 0);
    let prompt: Vec<u32> = (0..8193).map(|i| 1 + (i as u32 % 17)).collect();
    let r1 = w.begin_cached(1, NS, &prompt, None).unwrap().unwrap();
    let ram_cp = r1.checkpoint.expect("full RAM checkpoint in VramRam mode");
    assert_eq!(ram_cp.len_tokens(), 8192);
    assert!(w.vram_stats().state_ram_slots >= 2);
    w.finish(1).unwrap();

    // Hit 2-tier VRAM cache first.
    let r2 = w
        .begin_cached(2, NS, &prompt, Some(ram_cp.clone()))
        .unwrap()
        .unwrap();
    assert_eq!(r2.restored, 8192);
    assert_eq!(w.vram_stats().hits, 1);
    w.finish(2).unwrap();

    // Resetting VRAM punches ONLY the 2-tier StatePool; full-RAM Bundles stay intact.
    w.vram_reset_ns(NS);
    assert_eq!(w.vram_stats().state_ram_slots, 0);
    assert_eq!(w.vram_stats().state_ram_bytes, 0);
    let r3 = w
        .begin_cached(3, NS, &prompt, Some(ram_cp.clone()))
        .unwrap()
        .unwrap();
    assert_eq!(r3.restored, 8192);
    assert_eq!(w.token(3, 55).unwrap(), 55);
    w.finish(3).unwrap();

    drop(r2);
    drop(r3);
    drop(ram_cp);
    assert!(w.reclaim_dead_checkpoints().unwrap() > 0);
    w.vram_reset_ns(NS);
    assert_eq!(w.free_ratio(), 1.0);
    assert_eq!(w.checkpoint_stats().live_bytes, 0);
}
