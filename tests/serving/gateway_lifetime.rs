#![deny(warnings)]
use hdlab_core::state::Namespace;
use hdlab_worker::Worker;
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

#[cfg(windows)]
mod windows_process;

#[test]
fn parent_death_discards_rings() {
    let exe = Path::new(env!("CARGO_BIN_EXE_hdlab-worker"));
    if std::env::var_os("HDLAB_TEST_GATEWAY_CHILD").is_some() {
        let mut worker = Worker::spawn(exe, 800, 2, 1).unwrap();
        worker
            .begin(
                77,
                Namespace {
                    cache_salt: 7,
                    namespace_epoch: 8,
                    nonce: 9,
                },
                &b"pending".map(u32::from),
            )
            .unwrap();
        println!("mock-worker-pid={}", worker.pid());
        std::io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(10));
        panic!("watchdog failed to terminate test gateway")
    }
    // This test has its own process. Adopt and reap only its own grandchild.
    #[cfg(unix)]
    assert_eq!(unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) }, 0);
    let mut parent = Command::new(std::env::current_exe().unwrap())
        .env("HDLAB_TEST_GATEWAY_CHILD", "1")
        .arg("--nocapture")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let pid: u32 = BufReader::new(parent.stdout.take().unwrap())
        .lines()
        .find_map(|l| {
            l.unwrap()
                .split_once("mock-worker-pid=")
                .and_then(|(_, v)| v.parse().ok())
        })
        .expect("mock ready");
    #[cfg(windows)]
    let worker = windows_process::observe(pid);
    parent.kill().unwrap();
    parent.wait().unwrap();
    #[cfg(windows)]
    windows_process::assert_exited(&worker, 1000);
    #[cfg(unix)]
    {
        let pid = pid as i32;
        let start = std::time::Instant::now();
        let mut status = 0;
        loop {
            let n = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
            if n == pid {
                break;
            }
            assert!(n == 0 && start.elapsed() < Duration::from_secs(1));
            std::thread::yield_now();
        }
        assert!(libc::WIFSIGNALED(status));
        assert_eq!(libc::WTERMSIG(status), libc::SIGKILL);
    }
    let fresh = Worker::spawn(exe, 801, 2, 1).unwrap();
    assert_ne!(fresh.pid(), pid);
    fresh.ping().unwrap();
}
