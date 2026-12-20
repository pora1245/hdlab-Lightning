#![deny(warnings)]
use hdlab_worker::{CHILD_FLAG, Worker};
fn main() -> anyhow::Result<()> {
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        // SAFETY: Startup is still single-threaded, before any worker or CUDA calls.
        unsafe { std::env::set_var("CUDA_MODULE_LOADING", "EAGER") };
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some(CHILD_FLAG) => hdlab_worker::child(&args[1..]),
        Some("--self-test") => {
            let mut worker = Worker::spawn(&std::env::current_exe()?, 1, 2, 2)?;
            worker.ping()?;
            worker.restart(2)?;
            worker.ping()?;
            println!("worker handshake and restart passed");
            Ok(())
        }
        _ => anyhow::bail!("use --self-test or launch through the gateway"),
    }
}
