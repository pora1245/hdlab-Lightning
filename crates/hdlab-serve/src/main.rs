#![deny(warnings)]
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{
    launch::Launch,
    planner::{Profile, parse_kv_tokens, parse_vram_bytes},
    state::{ExecMode, Execution},
};
use hdlab_serve::{Gateway, vision::Bounds};
use std::{path::PathBuf, time::Duration};

struct Options {
    loras: Vec<String>,
    launch: Launch,
    model: Option<String>,
    key: Option<String>,
    listen: String,
}
impl Options {
    fn usage() -> &'static str {
        "Usage: hdlab-serve --profile FILE --checkpoint DIR [OPTIONS]\n\nOptions:\n  --profile FILE          Model profile TOML\n  --checkpoint DIR        Model checkpoint directory\n  --max-vram SIZE         GPU VRAM cap (e.g. 16g, 20g, 18000m, or max; alias: --vram)\n  --context SIZE          KV pool token cap (e.g. 64k, 128k, 256k, 1m, or max; aliases: --ctx, --max-kv-tokens)\n  --slots N               Concurrent active request slots (1..256)\n  --listen ADDR           Bind address (default: 127.0.0.1:8080 or HDLAB_LISTEN)\n  --model NAME            Served OpenAI model alias\n  --api-key KEY           Bearer API key (or HDLAB_API_KEY)\n  --exec-mode MODE        strict | fast\n  --lora SPEC             LoRA adapter spec (repeatable)\n  --mock                  Run offline mock worker (requires --api-key)\n  --self-test             Run two-replica mock smoke test\n  -h, --help              Show this help message"
    }
    fn wants_help(args: &[String]) -> bool {
        let mut iter = args.iter();
        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "-h" | "--help" => return true,
                "--mock" | "--self-test" => {}
                "--lora" | "--profile" | "--checkpoint" | "--context" | "--ctx"
                | "--max-kv-tokens" | "--max-vram" | "--vram" | "--slots" | "--listen"
                | "--model" | "--api-key" | "--exec-mode" => {
                    let _ = iter.next();
                }
                _ => {}
            }
        }
        false
    }
    fn parse(args: &[String]) -> Result<Self> {
        let mut loras = Vec::new();
        let mut mock = false;
        let mut profile = None;
        let mut checkpoint = None;
        let mut context = None;
        let mut max_vram = None;
        let mut slots = None;
        let mut model = None;
        let mut key = std::env::var("HDLAB_API_KEY").ok();
        let mut listen = std::env::var("HDLAB_LISTEN").unwrap_or_else(|_| "127.0.0.1:8080".into());
        let mut mode = None;
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            if flag == "--mock" {
                mock = true;
                continue;
            }
            let value = args
                .next()
                .with_context(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--lora" => {
                    ensure!(!value.contains(','));
                    loras.push(value.clone())
                }
                "--profile" => profile = Some(Profile::load(&std::fs::read_to_string(value)?)?),
                "--checkpoint" => checkpoint = Some(PathBuf::from(value)),
                "--context" | "--ctx" | "--max-kv-tokens" => {
                    context = Some(parse_kv_tokens(value)?);
                }
                "--max-vram" | "--vram" => {
                    max_vram = Some(parse_vram_bytes(value)?);
                }
                "--slots" => {
                    let n: u32 = value
                        .trim()
                        .parse()
                        .with_context(|| format!("invalid --slots {value:?}"))?;
                    ensure!((1..=256).contains(&n), "--slots must be between 1 and 256");
                    slots = Some(n);
                }
                "--listen" => listen = value.clone(),
                "--model" => model = Some(value.clone()),
                "--api-key" => key = Some(value.clone()),
                "--exec-mode" => {
                    mode = Some(match value.as_str() {
                        "strict" => ExecMode::Strict,
                        "fast" => ExecMode::Fast,
                        _ => bail!("expected --exec-mode strict|fast"),
                    })
                }
                _ => bail!("unknown option {flag}"),
            }
        }
        ensure!(
            !mock || checkpoint.is_none(),
            "--mock conflicts with --checkpoint"
        );
        ensure!(
            !mock || (context.is_none() && max_vram.is_none() && slots.is_none()),
            "--mock conflicts with --context/--max-vram/--slots"
        );
        ensure!(
            mock || (checkpoint.is_some() && profile.is_some()),
            "supply --profile FILE --checkpoint DIR [--max-vram SIZE] [--context SIZE] [--slots N] [--listen ADDR], --mock or --self-test"
        );
        ensure!(
            !mock || key.is_some(),
            "--mock requires --api-key or HDLAB_API_KEY"
        );
        ensure!(
            key.as_ref().is_none_or(|k| !k.trim().is_empty()),
            "empty API key"
        );
        let mut launch = if let Some(mut profile) = profile {
            if let Some(mode) = mode {
                profile.execution.exec_mode = mode;
            }
            if let Some(n) = slots {
                profile.n_active = n;
                profile.n_verify_cap = profile.n_verify_cap.min(n);
                profile.draft_auto_max_active = profile.draft_auto_max_active.min(n);
            }
            ensure!(
                !profile.dspark() || checkpoint.is_some(),
                "DSpark requires --checkpoint"
            );
            Launch::Profile {
                profile: Box::new(profile),
                checkpoint,
            }
        } else {
            Launch::Mock(Execution {
                exec_mode: mode.unwrap_or_default(),
                ..Default::default()
            })
        };
        launch.resolve_env_with_overrides(context, max_vram)?;
        Ok(Self {
            launch,
            model,
            key,
            listen,
            loras,
        })
    }
}

fn main() -> Result<()> {
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        // SAFETY: Startup is still single-threaded, before any worker or CUDA calls.
        unsafe { std::env::set_var("CUDA_MODULE_LOADING", "EAGER") };
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    let exe = std::env::current_exe()?;
    if args.first().map(String::as_str) == Some(hdlab_worker::CHILD_FLAG) {
        return hdlab_worker::child(&args[1..]);
    }
    if Options::wants_help(&args) {
        println!("{}", Options::usage());
        return Ok(());
    }
    match args.first().map(String::as_str) {
        Some("--self-test") => {
            let g = Gateway::mock(&exe, &["self-test"], 2, 2, Bounds::default())?;
            g.supervise();
            println!("two mock replicas ready");
            return Ok(());
        }
        _ => {}
    }
    let options = Options::parse(&args)?;
    if !options.loras.is_empty() {
        let spec = options.loras.join(",");
        hdlab_serve::lora::registry(&spec)?;
        // SAFETY: single-threaded startup before tracing, worker spawn and Tokio.
        unsafe { std::env::set_var("HDLAB_LORA_REGISTRY", spec) }
    }
    let _trace = hdlab_worker::timetable::init(false)?;
    let keys = options.key.as_deref().into_iter().collect::<Vec<_>>();
    let gateway = Gateway::from_launch(&exe, &keys, 1, options.launch, options.model)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let monitor = gateway.clone();
        let supervisor = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                let g = monitor.clone();
                if tokio::task::spawn_blocking(move || g.supervise())
                    .await
                    .is_err()
                {
                    break;
                }
            }
        });
        let listener = tokio::net::TcpListener::bind(options.listen).await?;
        #[cfg(unix)]
        let terminate = {
            let mut term =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
            async move { term.recv().await }
        };
        #[cfg(windows)]
        let terminate = {
            let mut close = tokio::signal::windows::ctrl_close()?;
            let mut shutdown = tokio::signal::windows::ctrl_shutdown()?;
            async move {
                tokio::select! {
                    _ = close.recv() => {},
                    _ = shutdown.recv() => {},
                }
            }
        };
        axum::serve(listener, gateway.clone().router())
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = terminate => {},
                    _ = tokio::signal::ctrl_c() => {},
                    _ = async {
                        while !hdlab_worker::timetable::stopping() {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                        }
                    }, if hdlab_worker::timetable::enabled() => {},
                }
                gateway.begin_drain();
                supervisor.abort();
            })
            .await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn dspark_manifest_and_depth() -> Result<()> {
        let source = include_str!("../../../configs/qwen38_fitq10_tp1_p2_mtp.toml");
        for name in ["dspark", "block-tap"] {
            let source = source.replace("external-mtp", name);
            assert!(Profile::load(&source).is_err());
            let mut p = Profile::load(&format!("{source}\ndrafter_path = 'draft.fitq'"))?;
            let kv = hdlab_worker::profile::profile_kv(&p)?;
            assert_eq!(
                (kv.target, kv.draft, kv.separate_draft),
                (14016, 0, 18 * 4112 * 10560)
            );
            let limits = p.throttle(6).unwrap().limits;
            assert_eq!(
                (limits.depth(1, 0, false), limits.depth(16, 0, false)),
                (6, 0)
            );
            p.n_active = 1;
            p.n_verify_cap = 1;
            assert_eq!(p.throttle(6).unwrap().limits.depth(1, 0, false), 6);
            let launch = Launch::Profile {
                profile: Box::new(p),
                checkpoint: Some("target".into()),
            };
            let v: Value = serde_json::from_slice(&launch.manifest()?)?;
            assert_eq!(v["drafter"], "block-tap");
            assert_eq!(v["drafter_path"], "draft.fitq");
        }
        Ok(())
    }

    #[test]
    fn live_cli_manifest_is_independent_of_http_credentials_and_alias() {
        let profile = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/qwen38_fitq10_tp1_p2_mtp.toml"
        );
        let args = [
            "--profile",
            profile,
            "--checkpoint",
            "/tmp/checkpoint with spaces",
            "--model",
            "alias",
            "--api-key",
            "key-for-test",
            "--listen",
            "127.0.0.1:3190",
            "--exec-mode",
            "fast",
        ]
        .map(String::from);
        let options = Options::parse(&args).unwrap();
        assert_eq!(options.listen, "127.0.0.1:3190");
        assert_eq!(options.model.as_deref(), Some("alias"));
        let encoded = options.launch.encode().unwrap();
        assert!(!encoded.contains("key-for-test") && !encoded.contains("alias"));
        let child = Launch::decode(&encoded).unwrap();
        let v: Value = serde_json::from_slice(&child.manifest().unwrap()).unwrap();
        assert!(v.get("mock").is_none());
        assert_eq!(v.as_object().unwrap().len(), 20);
        assert_eq!(v["dspark_skip_multi_ingest"], false);
        assert_eq!(v["router_precision"], "fp32");
        assert_eq!(v["linear_state_dtype"], "fp32");
        assert_eq!(v["hw_fp8"], false);
        assert_eq!(v["model"], "qwen38-fn");
        assert_eq!(v["checkpoint_dir"], "/tmp/checkpoint with spaces");
        assert_eq!(v["ple_table"], "int8row");
        assert_eq!(v["exec_mode"], "fast");
        assert_eq!(v["kv_format"], "rht_int8_kv");
        assert_eq!(v["v_rot_enabled"], true);
        assert_eq!(v["rht_sign_mask_version"], 1);
        assert_eq!(v["draft_kv_format"], "rht_int8_kv");
        assert_eq!(v["draft_window_cap"], 4096);
        assert_eq!(v["draft_sink_tokens"], 16);
        assert_eq!(v["draft_kv_offload"], false);
        assert_eq!(v["cp_kv_degree"], 1);
        assert_eq!(v["attn_kv_shard_mode"], "tp_sharded");
        assert_eq!(v["vision"], false);
        assert_eq!(v["drafter"], "external-mtp");
        assert_eq!(v["available_bytes"], 0);
        let mock = Options::parse(&["--mock", "--api-key", "k"].map(String::from)).unwrap();
        let mut fixture: Value = serde_json::from_slice(&mock.launch.manifest().unwrap()).unwrap();
        assert_eq!(
            fixture.as_object_mut().unwrap().remove("mock"),
            Some(true.into())
        );
        assert!(
            fixture
                .as_object()
                .unwrap()
                .keys()
                .eq(v.as_object().unwrap().keys())
        );
        assert!(Options::parse(&args[..2]).is_err());
        assert!(Options::parse(&["--mock", "--checkpoint", "dir"].map(String::from)).is_err());
        assert!(
            Options::parse(&["--mock", "--api-key", "k", "--context", "64k"].map(String::from))
                .is_err()
        );
    }

    #[test]
    fn cli_context_vram_and_slots_flags() -> Result<()> {
        let a100 = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        );
        // Shrink 64-slot A100 profile to 4 slots + 20 GiB cap + 128K KV on one command line
        let opts = Options::parse(
            &[
                "--profile",
                a100,
                "--checkpoint",
                "/tmp/ckpt",
                "--slots",
                "4",
                "--max-vram",
                "20g",
                "--context",
                "128k",
            ]
            .map(String::from),
        )?;
        let p = opts.launch.profile().unwrap();
        assert_eq!(p.n_active, 4);
        assert_eq!(p.n_verify_cap, 4);
        assert_eq!(p.draft_auto_max_active, 4);
        assert_eq!(p.available_bytes, Some(20 * hdlab_core::planner::GIB));
        assert_eq!(p.max_kv_tokens, Some(131_072));

        // --ctx max and --vram max clear caps cleanly
        let opts_max = Options::parse(
            &[
                "--profile",
                a100,
                "--checkpoint",
                "/tmp/ckpt",
                "--ctx",
                "max",
                "--vram",
                "max",
            ]
            .map(String::from),
        )?;
        let pm = opts_max.launch.profile().unwrap();
        assert_eq!(pm.max_kv_tokens, Some(0));
        assert_eq!(pm.available_bytes, None);

        // Below minimum pool is rejected
        assert!(
            Options::parse(
                &[
                    "--profile",
                    a100,
                    "--checkpoint",
                    "/tmp/ckpt",
                    "--slots",
                    "4",
                    "--context",
                    "8k",
                ]
                .map(String::from),
            )
            .is_err()
        );
        assert!(
            Options::parse(&["--mock", "--api-key", "k", "--max-vram", "16g"].map(String::from))
                .is_err()
        );
        assert!(
            Options::parse(&["--mock", "--api-key", "k", "--slots", "4"].map(String::from))
                .is_err()
        );
        assert!(!Options::wants_help(&["--model", "-h"].map(String::from)));
        assert!(Options::wants_help(&["--model", "foo", "--help"].map(String::from)));
        assert!(Options::wants_help(&["-h"].map(String::from)));
        Ok(())
    }
}
