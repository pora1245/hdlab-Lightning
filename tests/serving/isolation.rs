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
    assert!(times[9899] < Duration::from_micros(15));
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
    let mut strict = replica(201);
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
    assert!(checkpoint.matches(&strict, NS, &prompt));
    assert!(!checkpoint.matches(&fast, NS, &prompt));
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
        let mut worker = Worker::spawn_configured(
            path,
            702,
            usize::from(degree),
            2,
            Execution {
                cp_kv_degree: degree,
                attn_kv_shard_mode: AttnKvShardMode::CpKvSplit,
                ..Execution::default()
            },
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
        assert!(!checkpoint.matches(&other, NS, &prompt));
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
