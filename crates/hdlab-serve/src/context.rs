//! Interactive and hardware-aware KV pool context sizing for `hdlab-serve`.
//!
//! When `max_kv_tokens` is unset in the profile, env, and CLI, we avoid blindly
//! pre-allocating 100% of leftover GPU VRAM (which can reach 1M-2M+ tokens on
//! 24-32 GiB GPUs with compact INT8 KV caches). On an interactive foreground
//! terminal we show exact per-tier KV costs and recommend a practical capacity;
//! in non-interactive or background runs we apply the same recommendation and
//! log how to override it (`--context <size|max>`, `HDLAB_MAX_KV_TOKENS`, or TOML).
use anyhow::{Result, bail};
use hdlab_core::{
    launch::Launch,
    planner::{GIB, KvContextSpec, Profile, parse_kv_context_spec},
};
use hdlab_worker::profile::profile_kv;
use std::{
    io::{BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    time::Duration,
};

const MIB: u64 = 1 << 20;
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);
const STANDARD_TIERS: [u64; 6] = [
    32 * 1024,
    64 * 1024,
    128 * 1024,
    256 * 1024,
    512 * 1024,
    1024 * 1024,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSummary {
    pub name: String,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RawGpu {
    index: u32,
    uuid: String,
    name: String,
    free_bytes: u64,
    total_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Headroom {
    /// GPU VRAM or checkpoint footprint is unknown.
    Unknown,
    /// Clean 12-16 GiB GPU where host-RAM embedding offload reduces on-GPU weights.
    HostOffload,
    /// Free VRAM is tight (occupied by another workload or weights leave minimal margin).
    Tight,
    /// Reliable estimated free VRAM remaining for KV pages.
    Available(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextOption {
    /// `0` denotes explicit `max` (fill remaining VRAM).
    pub tokens: u64,
    pub kv_bytes: Option<u64>,
    pub recommended: bool,
    pub description: String,
}

#[derive(Clone, Debug)]
pub struct ContextPlan {
    pub model: String,
    pub quant: String,
    pub kv_format: String,
    pub active_slots: u32,
    pub kv_bytes_per_token: u64,
    pub min_pool_tokens: u64,
    pub gpu: Option<GpuSummary>,
    pub est_weights_bytes: Option<u64>,
    pub est_max_tokens: Option<u64>,
    pub recommended_tokens: u64,
    pub options: Vec<ContextOption>,
}

/// Top-level entry point called by `hdlab-serve` after `Options::parse` and
/// before launching the GPU worker.
pub fn resolve_launch_context(
    launch: &mut Launch,
    request: Option<KvContextSpec>,
) -> Result<()> {
    let Launch::Profile {
        profile,
        checkpoint,
    } = launch
    else {
        return Ok(());
    };
    // Already explicitly configured via CLI, env, or TOML.
    if profile.max_kv_tokens.is_some() {
        return Ok(());
    }
    let interactive = std::io::stdin().is_terminal()
        && std::io::stderr().is_terminal()
        && stdin_is_foreground_tty();
    let gpu = probe_gpu(profile.tp);
    let mut stdin = std::io::stdin().lock();
    let mut stderr = std::io::stderr().lock();
    resolve_context(
        profile,
        checkpoint.as_deref(),
        request,
        interactive,
        gpu,
        &mut stdin,
        &mut stderr,
    )
}

#[cfg(unix)]
fn stdin_is_foreground_tty() -> bool {
    unsafe extern "C" {
        fn tcgetpgrp(fd: std::ffi::c_int) -> std::ffi::c_int;
        fn getpgrp() -> std::ffi::c_int;
    }
    // SAFETY: POSIX `tcgetpgrp(0)` and `getpgrp()` have no memory preconditions.
    // Prevents `hdlab-serve ... &` from stopping on SIGTTIN when reading stdin.
    let fg = unsafe { tcgetpgrp(0) };
    let pg = unsafe { getpgrp() };
    fg > 0 && fg == pg
}

#[cfg(not(unix))]
fn stdin_is_foreground_tty() -> bool {
    true
}

pub fn resolve_context<R: BufRead, W: Write>(
    profile: &mut Profile,
    checkpoint: Option<&Path>,
    request: Option<KvContextSpec>,
    interactive: bool,
    gpu: Option<GpuSummary>,
    input: &mut R,
    out: &mut W,
) -> Result<()> {
    if profile.max_kv_tokens.is_some() {
        return Ok(());
    }
    let plan = ContextPlan::build(profile, checkpoint, gpu)?;
    match request {
        Some(KvContextSpec::Max) => {
            profile.max_kv_tokens = Some(0);
            profile.validate()?;
            Ok(())
        }
        Some(KvContextSpec::Tokens(tokens)) => {
            profile.max_kv_tokens = Some(tokens);
            profile.validate()?;
            Ok(())
        }
        Some(KvContextSpec::Recommended) => {
            profile.max_kv_tokens = Some(plan.recommended_tokens);
            profile.validate()?;
            let kv_bytes = plan
                .recommended_tokens
                .saturating_mul(plan.kv_bytes_per_token);
            writeln!(
                out,
                "hdlab-serve: using recommended KV pool {} tokens (~{} KV).",
                fmt_tokens(plan.recommended_tokens),
                fmt_bytes(kv_bytes),
            )?;
            Ok(())
        }
        Some(KvContextSpec::Ask) if !interactive => {
            bail!(
                "--context ask requires an interactive foreground terminal (use --context {} or --context max in non-interactive runs)",
                fmt_cli_hint(plan.recommended_tokens),
            );
        }
        Some(KvContextSpec::Ask) | None if interactive => {
            let chosen = prompt_user(&plan, input, out)?;
            profile.max_kv_tokens = Some(chosen);
            profile.validate()?;
            if chosen == 0 {
                writeln!(
                    out,
                    "hdlab-serve: using KV pool = max (fill remaining VRAM). Tip: pass --context max (or set max_kv_tokens = 0 in TOML) to skip this prompt."
                )?;
            } else {
                let kv_bytes = chosen.saturating_mul(plan.kv_bytes_per_token);
                writeln!(
                    out,
                    "hdlab-serve: using KV pool cap = {} ({} tokens, ~{} KV). Tip: pass --context {} (or set max_kv_tokens = {} in TOML) to skip this prompt.",
                    fmt_tokens(chosen),
                    chosen,
                    fmt_bytes(kv_bytes),
                    fmt_cli_hint(chosen),
                    chosen,
                )?;
            }
            Ok(())
        }
        Some(KvContextSpec::Ask) => unreachable!(),
        None => {
            profile.max_kv_tokens = Some(plan.recommended_tokens);
            profile.validate()?;
            let kv_bytes = plan
                .recommended_tokens
                .saturating_mul(plan.kv_bytes_per_token);
            writeln!(
                out,
                "hdlab-serve: context capacity not set (non-interactive); using recommended {} tokens (~{} KV). Pass --context <size|max> (or set HDLAB_MAX_KV_TOKENS / max_kv_tokens in TOML) to override.",
                fmt_tokens(plan.recommended_tokens),
                fmt_bytes(kv_bytes),
            )?;
            Ok(())
        }
    }
}

impl ContextPlan {
    pub fn build(
        profile: &Profile,
        checkpoint: Option<&Path>,
        gpu: Option<GpuSummary>,
    ) -> Result<Self> {
        let kv_bytes_per_token = profile_kv(profile)?.kv_tok()?;
        let min_pool_tokens = profile.min_kv_pool_tokens();
        let est_weights_bytes = estimate_checkpoint_bytes(checkpoint, profile);

        let effective_total = match (gpu.as_ref().map(|g| g.total_bytes), profile.available_bytes) {
            (Some(t), Some(cap)) => Some(t.min(cap)),
            (Some(t), None) => Some(t),
            (None, Some(cap)) => Some(cap),
            (None, None) => None,
        };
        let effective_free = match (gpu.as_ref().map(|g| g.free_bytes), profile.available_bytes) {
            (Some(f), Some(cap)) => Some(f.min(cap)),
            (Some(f), None) => Some(f),
            (None, Some(cap)) => Some(cap),
            (None, None) => None,
        };

        let headroom = classify_headroom(
            effective_free,
            effective_total,
            est_weights_bytes,
            profile.guard_bytes,
        );
        let est_max_tokens = match headroom {
            Headroom::Available(bytes) => {
                let pages = bytes / kv_bytes_per_token.max(1) / 64;
                Some(pages.saturating_mul(64))
            }
            _ => None,
        };

        let recommended_tokens = compute_recommended_tokens(
            profile.n_active,
            min_pool_tokens,
            kv_bytes_per_token,
            effective_total,
            headroom,
        );

        let options = build_options(
            profile.n_active,
            min_pool_tokens,
            recommended_tokens,
            kv_bytes_per_token,
            effective_total,
            headroom,
            est_max_tokens,
        );

        Ok(Self {
            model: profile.model.clone(),
            quant: profile.quant.clone(),
            kv_format: format!("{:?}", profile.execution.kv_format).to_ascii_lowercase(),
            active_slots: profile.n_active,
            kv_bytes_per_token,
            min_pool_tokens,
            gpu,
            est_weights_bytes,
            est_max_tokens,
            recommended_tokens,
            options,
        })
    }

    pub fn recommended_index(&self) -> usize {
        self.options
            .iter()
            .position(|o| o.recommended)
            .unwrap_or(0)
    }
}

fn classify_headroom(
    effective_free: Option<u64>,
    effective_total: Option<u64>,
    est_weights_bytes: Option<u64>,
    guard_bytes: u64,
) -> Headroom {
    let Some(free) = effective_free else {
        return Headroom::Unknown;
    };
    let Some(weights) = est_weights_bytes else {
        // Without checkpoint size, still detect if another workload holds most of the GPU.
        if let Some(total) = effective_total
            && free < total / 2
        {
            return Headroom::Tight;
        }
        return Headroom::Unknown;
    };
    let overhead = guard_bytes.max(512 * MIB).saturating_add(512 * MIB);
    let needed = weights.saturating_add(overhead);
    if free > needed.saturating_add(256 * MIB) {
        let avail = free - needed;
        // On clean <= 16 GiB GPUs, host-RAM embedding offload expands real GPU
        // headroom beyond `free - raw_file_size`; keep recommendation monotonic
        // with `HostOffload` when raw `avail` looks tiny on an otherwise idle card.
        if let Some(total) = effective_total
            && total <= 16 * GIB
            && free >= total.saturating_mul(7) / 10
            && avail < 2 * GIB
        {
            return Headroom::HostOffload;
        }
        return Headroom::Available(avail);
    }
    // On clean <= 16 GiB GPUs, automatic host-RAM embedding offload reduces the
    // on-GPU weight footprint below raw checkpoint bytes.
    if let Some(total) = effective_total
        && total <= 16 * GIB
        && free >= total.saturating_mul(7) / 10
    {
        return Headroom::HostOffload;
    }
    Headroom::Tight
}

fn compute_recommended_tokens(
    n_active: u32,
    min_pool_tokens: u64,
    kv_bytes_per_token: u64,
    effective_total: Option<u64>,
    headroom: Headroom,
) -> u64 {
    // 1. Practical workload baseline from configured concurrency.
    let mut target = match n_active {
        0..=2 => 64 * 1024,
        3..=8 => 128 * 1024,
        9..=32 => 256 * 1024,
        _ => 512 * 1024,
    };

    // 2. Keep consumer GPUs lean (avoid over-allocating huge KV pools on 12-32 GiB).
    if let Some(total) = effective_total {
        if total <= 16 * GIB {
            target = target.min(64 * 1024);
        } else if total <= 32 * GIB {
            let cap = if n_active <= 8 {
                128 * 1024
            } else {
                256 * 1024
            };
            target = target.min(cap);
        }
    }

    // 3. Monotonically clamp by headroom state so tighter VRAM never recommends MORE.
    match headroom {
        Headroom::Tight => {
            target = STANDARD_TIERS[0];
        }
        Headroom::HostOffload => {
            target = target.min(64 * 1024);
        }
        Headroom::Available(avail) => {
            let mut max_rec_kv = avail / 2;
            if let Some(total) = effective_total {
                max_rec_kv = max_rec_kv.min(total / 4);
            }
            let fitted = STANDARD_TIERS
                .iter()
                .copied()
                .filter(|&t| t <= target && t.saturating_mul(kv_bytes_per_token) <= max_rec_kv)
                .max();
            target = fitted.unwrap_or(STANDARD_TIERS[0]);
        }
        Headroom::Unknown => {
            if let Some(total) = effective_total {
                let max_rec_kv = total / 4;
                let fitted = STANDARD_TIERS
                    .iter()
                    .copied()
                    .filter(|&t| {
                        t <= target && t.saturating_mul(kv_bytes_per_token) <= max_rec_kv
                    })
                    .max();
                target = fitted.unwrap_or(STANDARD_TIERS[0]);
            }
        }
    }

    // 4. Never recommend below the profile's required minimum pool.
    target.max(min_pool_tokens)
}

fn build_options(
    n_active: u32,
    min_pool_tokens: u64,
    recommended_tokens: u64,
    kv_bytes_per_token: u64,
    effective_total: Option<u64>,
    headroom: Headroom,
    est_max_tokens: Option<u64>,
) -> Vec<ContextOption> {
    let mut tiers = Vec::new();
    if min_pool_tokens > STANDARD_TIERS[0] && !STANDARD_TIERS.contains(&min_pool_tokens) {
        tiers.push(min_pool_tokens);
    }
    for &t in &STANDARD_TIERS {
        if t < min_pool_tokens {
            continue;
        }
        // Omit 1M preset button on <= 24 GiB cards (users can still type `1m` or choose `max`).
        if t >= 1024 * 1024 && effective_total.is_some_and(|tot| tot <= 24 * GIB) {
            continue;
        }
        if t != recommended_tokens {
            if matches!(headroom, Headroom::Tight) && t > recommended_tokens.saturating_mul(2) {
                continue;
            }
            if let Some(est_max) = est_max_tokens
                && t > est_max.saturating_mul(115) / 100
            {
                continue;
            }
            if let Some(total) = effective_total
                && t.saturating_mul(kv_bytes_per_token) > total / 2
            {
                continue;
            }
        }
        tiers.push(t);
    }
    if !tiers.contains(&recommended_tokens) {
        tiers.push(recommended_tokens);
    }
    tiers.sort_unstable();
    tiers.dedup();

    let mut options: Vec<ContextOption> = tiers
        .into_iter()
        .map(|t| {
            let kv_bytes = t.saturating_mul(kv_bytes_per_token);
            let recommended = t == recommended_tokens;
            let description = if recommended {
                match headroom {
                    Headroom::Tight => "recommended (tight free VRAM)".into(),
                    Headroom::HostOffload => {
                        format!("recommended (compact for <=16 GiB GPU, shared across up to {n_active} slots)")
                    }
                    Headroom::Available(avail) if kv_bytes <= avail / 2 => {
                        format!(
                            "recommended (shared KV pool for up to {n_active} slots, leaves VRAM headroom)"
                        )
                    }
                    _ => format!("recommended (shared KV pool for up to {n_active} slots)"),
                }
            } else if t == min_pool_tokens && min_pool_tokens > STANDARD_TIERS[0] {
                format!("minimum pool for {n_active} active slots")
            } else if t < recommended_tokens {
                "compact - leaves extra VRAM for other GPU workloads".into()
            } else if t >= 512 * 1024 {
                "ultra-long context / heavy multi-document cache".into()
            } else {
                "extended - larger prefix cache / multi-document context".into()
            };
            ContextOption {
                tokens: t,
                kv_bytes: Some(kv_bytes),
                recommended,
                description,
            }
        })
        .collect();

    let max_desc = match est_max_tokens.filter(|&m| m >= min_pool_tokens) {
        Some(est) => format!(
            "fill all remaining GPU VRAM (est. ~{} tokens)",
            fmt_tokens(est)
        ),
        None => "fill all remaining GPU VRAM (legacy auto-fill)".into(),
    };
    options.push(ContextOption {
        tokens: 0,
        kv_bytes: None,
        recommended: false,
        description: max_desc,
    });
    options
}

fn prompt_user<R: BufRead, W: Write>(
    plan: &ContextPlan,
    input: &mut R,
    out: &mut W,
) -> Result<u64> {
    writeln!(out)?;
    writeln!(out, "hdlab-serve: context capacity (KV pool) is not set.")?;
    writeln!(
        out,
        "  model: {} ({}, {} = {:.1} KiB/tok, active_slots = {}, min = {})",
        plan.model,
        plan.quant,
        plan.kv_format,
        plan.kv_bytes_per_token as f64 / 1024.0,
        plan.active_slots,
        fmt_tokens(plan.min_pool_tokens),
    )?;
    if let Some(gpu) = &plan.gpu {
        let (gpu_label, suffix) = if gpu.count > 1 {
            (format!("{}x {}", gpu.count, gpu.name), " free per GPU")
        } else {
            (gpu.name.clone(), " free")
        };
        match plan.est_weights_bytes {
            Some(w) => writeln!(
                out,
                "  gpu:   {} ({} / {}{}, checkpoint ~{})",
                gpu_label,
                fmt_bytes(gpu.free_bytes),
                fmt_bytes(gpu.total_bytes),
                suffix,
                fmt_bytes(w),
            )?,
            None => writeln!(
                out,
                "  gpu:   {} ({} / {}{})",
                gpu_label,
                fmt_bytes(gpu.free_bytes),
                fmt_bytes(gpu.total_bytes),
                suffix,
            )?,
        }
    }
    writeln!(out)?;
    writeln!(out, "Select KV pool capacity (Press Enter for recommended):")?;
    for (idx, opt) in plan.options.iter().enumerate() {
        let num = idx + 1;
        if opt.tokens == 0 {
            writeln!(out, "  [{num}] {:>4} {:<16} - {}", "max", "", opt.description)?;
        } else {
            let kv = format!("(~{} KV)", fmt_bytes(opt.kv_bytes.unwrap_or(0)));
            let star = if opt.recommended { "*" } else { " " };
            writeln!(
                out,
                " {star}[{num}] {:>4} {:<16} - {}",
                fmt_tokens(opt.tokens),
                kv,
                opt.description
            )?;
        }
    }

    let default_num = plan.recommended_index() + 1;
    let mut line = String::new();
    loop {
        write!(
            out,
            "Choice [{default_num}] (1-{}, custom like 48k / 96k / 1m, or max): ",
            plan.options.len()
        )?;
        out.flush()?;
        line.clear();
        let n = input.read_line(&mut line)?;
        if n == 0 {
            writeln!(
                out,
                "\nhdlab-serve: EOF on stdin; using recommended {}.",
                fmt_tokens(plan.recommended_tokens)
            )?;
            return Ok(plan.recommended_tokens);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(plan.recommended_tokens);
        }
        if let Ok(choice) = trimmed.parse::<usize>()
            && (1..=plan.options.len()).contains(&choice)
        {
            return Ok(plan.options[choice - 1].tokens);
        }
        match parse_kv_context_spec(trimmed) {
            Ok(KvContextSpec::Max) => return Ok(0),
            Ok(KvContextSpec::Recommended) => return Ok(plan.recommended_tokens),
            Ok(KvContextSpec::Tokens(tokens)) => {
                if tokens < plan.min_pool_tokens {
                    if tokens < 100 {
                        writeln!(
                            out,
                            "  enter 1-{}, a token size >= {} (e.g. 64k, 128k), or max.",
                            plan.options.len(),
                            fmt_tokens(plan.min_pool_tokens),
                        )?;
                    } else {
                        writeln!(
                            out,
                            "  {} tokens is below this profile's minimum ({} = {} tokens); try again.",
                            tokens,
                            fmt_tokens(plan.min_pool_tokens),
                            plan.min_pool_tokens,
                        )?;
                    }
                    continue;
                }
                return Ok(tokens);
            }
            Ok(KvContextSpec::Ask) | Err(_) => {
                writeln!(
                    out,
                    "  invalid input {trimmed:?}; enter 1-{}, a size like 64k / 128k / 1m, or max.",
                    plan.options.len(),
                )?;
            }
        }
    }
}

fn estimate_checkpoint_bytes(checkpoint: Option<&Path>, profile: &Profile) -> Option<u64> {
    let dir = checkpoint?;
    let prefer_safetensors = profile.quant == "bf16";
    let mut main_bytes = sum_weight_files(dir, prefer_safetensors);
    // If main checkpoint files couldn't be measured (e.g. missing dir), return
    // None rather than reporting only an auxiliary drafter/vision file size.
    if main_bytes == 0 {
        return None;
    }
    if profile.tp > 1 {
        main_bytes /= u64::from(profile.tp);
    }
    let mut extra = 0_u64;
    for path in [
        profile.drafter_path.as_deref(),
        profile
            .vision
            .then_some(profile.vision_path.as_deref())
            .flatten(),
    ]
    .into_iter()
    .flatten()
    {
        let p = Path::new(path);
        // Only skip files directly inside `dir` (which `sum_weight_files` already counted).
        if p.parent() != Some(dir) {
            extra = extra.saturating_add(path_weight_bytes(p, prefer_safetensors));
        }
    }
    Some(main_bytes.saturating_add(extra))
}

fn path_weight_bytes(path: &Path, prefer_safetensors: bool) -> u64 {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.is_file() {
            return meta.len();
        }
        if meta.is_dir() {
            return sum_weight_files(path, prefer_safetensors);
        }
    }
    0
}

fn sum_weight_files(dir: &Path, prefer_safetensors: bool) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut fitq = 0_u64;
    let mut safetensors = 0_u64;
    for entry in entries.flatten() {
        let path: PathBuf = entry.path();
        let ext = path.extension().and_then(|e| e.to_str());
        if !matches!(ext, Some("fitq" | "safetensors")) {
            continue;
        }
        // Use `fs::metadata` (not `entry.metadata()`) so symlinked Hugging Face cache files resolve.
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        match ext {
            Some("fitq") => fitq = fitq.saturating_add(meta.len()),
            Some("safetensors") => safetensors = safetensors.saturating_add(meta.len()),
            _ => {}
        }
    }
    if prefer_safetensors {
        if safetensors > 0 { safetensors } else { fitq }
    } else if fitq > 0 {
        fitq
    } else {
        safetensors
    }
}

fn probe_gpu(tp: u32) -> Option<GpuSummary> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,uuid,name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok());
        let _ = tx.send(out);
    });
    let buf = rx.recv_timeout(NVIDIA_SMI_TIMEOUT).ok()??;
    let gpus = parse_nvidia_smi_csv(&buf);
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let order = std::env::var("CUDA_DEVICE_ORDER").ok();
    select_gpus(&gpus, tp, visible.as_deref(), order.as_deref())
}

fn parse_nvidia_smi_csv(text: &str) -> Vec<RawGpu> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(3, ',');
        let (Some(idx), Some(uuid), Some(rest)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let mut tail = rest.rsplitn(3, ',');
        let (Some(total), Some(free), Some(name)) = (tail.next(), tail.next(), tail.next()) else {
            continue;
        };
        let (Ok(index), Ok(free_mib), Ok(total_mib)) = (
            idx.trim().parse::<u32>(),
            free.trim().parse::<u64>(),
            total.trim().parse::<u64>(),
        ) else {
            continue;
        };
        out.push(RawGpu {
            index,
            uuid: uuid.trim().to_string(),
            name: name.trim().to_string(),
            free_bytes: free_mib.saturating_mul(MIB),
            total_bytes: total_mib.saturating_mul(MIB),
        });
    }
    out
}

fn select_gpus(
    gpus: &[RawGpu],
    tp: u32,
    visible_devices: Option<&str>,
    device_order: Option<&str>,
) -> Option<GpuSummary> {
    if gpus.is_empty() {
        return None;
    }
    let pci_order = device_order
        .map(|s| s.trim().eq_ignore_ascii_case("PCI_BUS_ID"))
        .unwrap_or(false);
    let homogeneous = gpus
        .iter()
        .all(|g| g.name == gpus[0].name && g.total_bytes == gpus[0].total_bytes);
    let index_order_safe = gpus.len() == 1 || pci_order || homogeneous;

    let selected: Vec<&RawGpu> = match visible_devices.map(str::trim) {
        Some("") | Some("-1") => return None,
        Some(list) => {
            let mut picks = Vec::new();
            for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if item.starts_with("GPU-") || item.starts_with("MIG-") {
                    let found = gpus.iter().find(|g| g.uuid.starts_with(item))?;
                    picks.push(found);
                } else {
                    if !index_order_safe {
                        return None;
                    }
                    let idx: u32 = item.parse().ok()?;
                    let found = gpus.iter().find(|g| g.index == idx)?;
                    picks.push(found);
                }
            }
            picks
        }
        None => {
            if !index_order_safe {
                return None;
            }
            gpus.iter().collect()
        }
    };

    let want = usize::try_from(tp.max(1)).ok()?;
    if selected.len() < want {
        return None;
    }
    let slice = &selected[..want];
    let free_bytes = slice.iter().map(|g| g.free_bytes).min()?;
    let total_bytes = slice.iter().map(|g| g.total_bytes).min()?;
    Some(GpuSummary {
        name: slice[0].name.clone(),
        free_bytes,
        total_bytes,
        count: tp.max(1),
    })
}

pub fn fmt_tokens(tokens: u64) -> String {
    if tokens >= 1024 * 1024 && tokens.is_multiple_of(1024 * 1024) {
        format!("{}M", tokens / (1024 * 1024))
    } else if tokens >= 1024 * 1024 {
        format!("{:.1}M", tokens as f64 / (1024.0 * 1024.0))
    } else if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}K", tokens / 1024)
    } else if tokens >= 1024 {
        format!("{:.1}K", tokens as f64 / 1024.0)
    } else {
        tokens.to_string()
    }
}

fn fmt_cli_hint(tokens: u64) -> String {
    if tokens >= 1024 * 1024 && tokens.is_multiple_of(1024 * 1024) {
        format!("{}m", tokens / (1024 * 1024))
    } else if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}k", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

pub fn fmt_bytes(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else {
        format!("{:.0} MiB", bytes as f64 / MIB as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn load_profile(toml: &str) -> Profile {
        let mut p = Profile::load(toml).unwrap();
        p.max_kv_tokens = None;
        p
    }

    fn gpu(name: &str, free_gib: u64, total_gib: u64) -> GpuSummary {
        GpuSummary {
            name: name.into(),
            free_bytes: free_gib * GIB,
            total_bytes: total_gib * GIB,
            count: 1,
        }
    }

    #[test]
    fn recommendations_scale_cleanly_by_gpu_and_concurrency() {
        let glimmer_4 = load_profile(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_5080.toml"
        ));
        let glimmer_64 = load_profile(include_str!(
            "../../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        ));
        let gemma_bf16 = load_profile(include_str!(
            "../../../configs/gemma4_31b_bf16_tp1.toml"
        ));

        let plan_12 = ContextPlan::build(&glimmer_4, None, Some(gpu("RTX 3060", 12, 12))).unwrap();
        assert_eq!(plan_12.recommended_tokens, 64 * 1024);
        assert!(plan_12.options.iter().all(|o| o.tokens < 1024 * 1024));

        let plan_16 = ContextPlan::build(&glimmer_4, None, Some(gpu("RTX 5080", 16, 16))).unwrap();
        assert_eq!(plan_16.recommended_tokens, 64 * 1024);

        let plan_24 = ContextPlan::build(&glimmer_4, None, Some(gpu("RTX 3090", 24, 24))).unwrap();
        assert_eq!(plan_24.recommended_tokens, 128 * 1024);
        assert!(plan_24.options.iter().all(|o| o.tokens < 1024 * 1024));

        let plan_32 = ContextPlan::build(&glimmer_4, None, Some(gpu("RTX 5090", 32, 32))).unwrap();
        assert_eq!(plan_32.recommended_tokens, 128 * 1024);

        let plan_80 = ContextPlan::build(&glimmer_64, None, Some(gpu("A100 80GB", 79, 80))).unwrap();
        assert_eq!(plan_80.recommended_tokens, 512 * 1024);
        assert_eq!(plan_80.options[0].tokens, 66 * 4096);

        let plan_gemma =
            ContextPlan::build(&gemma_bf16, None, Some(gpu("A100 80GB", 79, 80))).unwrap();
        assert_eq!(plan_gemma.recommended_tokens, 128 * 1024);
    }

    #[test]
    fn tight_headroom_is_monotonic_and_never_claims_headroom() {
        let glimmer_4 = load_profile(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_5080.toml"
        ));
        let weights = Some(14 * GIB);
        let guard = glimmer_4.guard_bytes;

        // Abundant free VRAM (23 GiB free / 24 GiB total) -> Available -> 128K
        let h_ok = classify_headroom(Some(23 * GIB), Some(24 * GIB), weights, guard);
        assert!(matches!(h_ok, Headroom::Available(_)));
        let r_ok = compute_recommended_tokens(4, 24 * 1024, 6864, Some(24 * GIB), h_ok);
        assert_eq!(r_ok, 128 * 1024);

        // Tight free VRAM (15.5 GiB free -> ~0.5 GiB headroom -> 32K)
        let h_low = classify_headroom(
            Some(15 * GIB + 512 * MIB),
            Some(24 * GIB),
            weights,
            guard,
        );
        let r_low = compute_recommended_tokens(4, 24 * 1024, 6864, Some(24 * GIB), h_low);
        assert_eq!(r_low, 32 * 1024);

        // Even tighter (15.0 GiB or 4.0 GiB free because another process uses GPU) -> Tight -> stays 32K (never jumps up!)
        for free in [15 * GIB, 4 * GIB] {
            let h_tight = classify_headroom(Some(free), Some(24 * GIB), weights, guard);
            assert_eq!(h_tight, Headroom::Tight);
            let r_tight = compute_recommended_tokens(4, 24 * 1024, 6864, Some(24 * GIB), h_tight);
            assert_eq!(r_tight, 32 * 1024);
            let opts = build_options(4, 24 * 1024, r_tight, 6864, Some(24 * GIB), h_tight, None);
            let rec_opt = opts.iter().find(|o| o.recommended).unwrap();
            assert!(rec_opt.description.contains("tight"));
            assert!(!rec_opt.description.contains("VRAM headroom"));
        }

        // Monotonic sweep on 16 GiB GPU with 14 GiB weights (decreasing free VRAM never increases recommendation)
        let mut prev = u64::MAX;
        for free_mib in [16000_u64, 15872, 15360, 14000, 12000, 10000, 6000] {
            let h = classify_headroom(Some(free_mib * MIB), Some(16 * GIB), weights, guard);
            let r = compute_recommended_tokens(4, 24 * 1024, 6864, Some(16 * GIB), h);
            assert!(r <= prev, "non-monotonic at {free_mib} MiB: {r} > {prev}");
            prev = r;
        }

        // Clean 12 GiB GPU with 12 GiB checkpoint -> HostOffload -> 64K (not Tight 32K)
        let h_offload = classify_headroom(Some(11 * GIB), Some(12 * GIB), Some(12 * GIB), guard);
        assert_eq!(h_offload, Headroom::HostOffload);
        let r_offload = compute_recommended_tokens(4, 24 * 1024, 6864, Some(12 * GIB), h_offload);
        assert_eq!(r_offload, 64 * 1024);

        // DeepSeek TP3 profile works cleanly with ContextPlan and validate()
        let mut dsv = load_profile(include_str!(
            "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
        ));
        let plan_dsv = ContextPlan::build(
            &dsv,
            None,
            Some(GpuSummary {
                name: "RTX PRO 6000".into(),
                free_bytes: 90 * GIB,
                total_bytes: 96 * GIB,
                count: 3,
            }),
        )
        .unwrap();
        assert_eq!(plan_dsv.recommended_tokens, 256 * 1024);
        dsv.max_kv_tokens = Some(plan_dsv.recommended_tokens);
        dsv.validate().unwrap();
    }

    #[test]
    fn symlinked_checkpoint_subdir_drafter_and_format_dedup() {
        let tmp = std::env::temp_dir().join(format!(
            "hdlab-ctx-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let ckpt = tmp.join("ckpt");
        let blobs = tmp.join("blobs");
        let sub = ckpt.join("drafter");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&sub).unwrap();

        let target_blob = blobs.join("main.bin");
        std::fs::write(&target_blob, vec![0_u8; 4096]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target_blob, ckpt.join("model.fitq")).unwrap();
        #[cfg(not(unix))]
        std::fs::write(ckpt.join("model.fitq"), vec![0_u8; 4096]).unwrap();
        // Both .fitq and .safetensors in same dir -> fitq profile counts only .fitq (no double count)
        std::fs::write(ckpt.join("unused.safetensors"), vec![0_u8; 8192]).unwrap();
        // Drafter inside a subdirectory of checkpoint MUST still be counted
        let drafter_file = sub.join("drafter.fitq");
        std::fs::write(&drafter_file, vec![0_u8; 1024]).unwrap();

        let mut p = load_profile(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_5080.toml"
        ));
        p.drafter_path = Some(drafter_file.to_string_lossy().into_owned());
        assert_eq!(estimate_checkpoint_bytes(Some(&ckpt), &p), Some(4096 + 1024));

        // Empty main checkpoint dir + external drafter -> None (never misreport drafter as whole checkpoint)
        let empty = tmp.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(estimate_checkpoint_bytes(Some(&empty), &p), None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn interactive_prompt_enter_menu_custom_retry_and_eof() {
        let base = load_profile(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_5080.toml"
        ));

        let mut p = base.clone();
        let mut input = Cursor::new("\n");
        let mut out = Vec::new();
        resolve_context(
            &mut p,
            None,
            None,
            true,
            Some(gpu("RTX 3090", 24, 24)),
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(p.max_kv_tokens, Some(128 * 1024));
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("--context 128k"));

        let mut p = base.clone();
        let mut input = Cursor::new("1\n");
        let mut out = Vec::new();
        resolve_context(
            &mut p,
            None,
            None,
            true,
            Some(gpu("RTX 3090", 24, 24)),
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(p.max_kv_tokens, Some(32 * 1024));

        let mut p = base.clone();
        let mut input = Cursor::new("nope\n8k\n96k\n");
        let mut out = Vec::new();
        resolve_context(
            &mut p,
            None,
            None,
            true,
            Some(gpu("RTX 3090", 24, 24)),
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(p.max_kv_tokens, Some(96 * 1024));
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("invalid input"));
        assert!(rendered.contains("below this profile's minimum"));

        let mut p = base.clone();
        let mut input = Cursor::new("max\n");
        let mut out = Vec::new();
        resolve_context(
            &mut p,
            None,
            None,
            true,
            Some(gpu("RTX 3090", 24, 24)),
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(p.max_kv_tokens, Some(0));

        let mut p = base;
        let mut input = Cursor::new("");
        let mut out = Vec::new();
        resolve_context(
            &mut p,
            None,
            None,
            true,
            Some(gpu("RTX 3060", 12, 12)),
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(p.max_kv_tokens, Some(64 * 1024));
    }

    #[test]
    fn non_interactive_uses_recommendation_and_rejects_ask() {
        let base = load_profile(include_str!(
            "../../../configs/glimmer15_fitq10_tp1_5080.toml"
        ));
        let mut p = base.clone();
        let mut input = Cursor::new("");
        let mut out = Vec::new();
        resolve_context(
            &mut p,
            None,
            None,
            false,
            Some(gpu("RTX 3090", 24, 24)),
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(p.max_kv_tokens, Some(128 * 1024));
        let msg = String::from_utf8(out).unwrap();
        assert!(msg.contains("non-interactive"));
        assert!(msg.contains("128K"));

        let mut p = base;
        let mut input = Cursor::new("");
        let mut out = Vec::new();
        assert!(
            resolve_context(
                &mut p,
                None,
                Some(KvContextSpec::Ask),
                false,
                None,
                &mut input,
                &mut out,
            )
            .is_err()
        );
    }

    #[test]
    fn nvidia_smi_csv_and_cuda_visible_devices_selection() {
        let csv = "\
0, GPU-aaaa-1111, NVIDIA GeForce RTX 3060, 12000, 12288
1, GPU-bbbb-2222, NVIDIA RTX PRO 6000, 95000, 97887
";
        let gpus = parse_nvidia_smi_csv(csv);
        assert_eq!(gpus.len(), 2);

        assert!(select_gpus(&gpus, 1, Some("0"), None).is_none());
        assert!(select_gpus(&gpus, 1, None, None).is_none());

        let g0 = select_gpus(&gpus, 1, Some("0"), Some("PCI_BUS_ID")).unwrap();
        assert_eq!(g0.name, "NVIDIA GeForce RTX 3060");
        assert_eq!(g0.total_bytes, 12288 * MIB);

        let g1 = select_gpus(&gpus, 1, Some("GPU-bbbb"), None).unwrap();
        assert_eq!(g1.name, "NVIDIA RTX PRO 6000");

        let single = select_gpus(&gpus[..1], 1, None, None).unwrap();
        assert_eq!(single.name, "NVIDIA GeForce RTX 3060");
    }
}
