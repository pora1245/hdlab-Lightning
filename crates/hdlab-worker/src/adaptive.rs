//! Single-worker feedback. Compare a full serial round with one batched decode.
use hdlab_core::planner::Profile;
use std::collections::BTreeMap;

const LOW_LIMIT: u8 = 3;
const PROBE_INTERVAL: u8 = 16;
const WARMUP: u64 = 4;

fn setting<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok()?.parse().ok()
}

#[derive(Clone, Copy)]
pub struct DraftGate {
    limit: Option<u32>,
    adaptive: bool,
}

impl DraftGate {
    pub fn new(profile: &Profile) -> Self {
        let adaptive = std::env::var("HDLAB_DRAFT_AUTO_GATE").as_deref() != Ok("0");
        Self {
            limit: setting("HDLAB_DRAFT_MAX_ACTIVE")
                .or(adaptive.then_some(profile.draft_auto_max_active)),
            adaptive,
        }
    }

    pub fn bypass_draft(self, active: u32) -> bool {
        self.limit.is_some_and(|limit| active > limit)
    }

    pub fn enabled(self) -> bool {
        self.adaptive
    }
}

#[derive(Default)]
struct Ema {
    samples: u64,
    value: f64,
}
impl Ema {
    fn add(&mut self, x: f64) {
        self.value = if self.samples == 0 {
            x
        } else {
            self.value + 0.25 * (x - self.value)
        };
        self.samples += 1;
    }
}

#[derive(Default)]
struct Depth {
    cost: Ema,
    accept: Ema,
    drafts: u64,
    low: u8,
    skipped: u8,
}

#[derive(Default)]
struct Load {
    plain: Ema,
    plain_slots: u64,
    rounds: u64,
    depths: BTreeMap<u32, Depth>,
}

pub(crate) struct AdaptiveDraftController {
    gate: DraftGate,
    fallback: f64,
    explicit: Option<f64>,
    empirical: bool,
    override_k: Option<u32>,
    row_budget: u32,
    caps: BTreeMap<u32, u32>,
    loads: BTreeMap<u32, Load>,
}

impl AdaptiveDraftController {
    pub fn new(p: &Profile) -> Self {
        let cost = |name, default: f32| {
            setting::<f32>(name)
                .filter(|x| x.is_finite() && *x >= 0.)
                .unwrap_or(default) as f64
        };
        Self {
            gate: DraftGate::new(p),
            fallback: cost("HDLAB_DRAFT_PROPOSAL_COST", p.draft_proposal_cost)
                + cost("HDLAB_DRAFT_VERIFY_COST", p.draft_verify_cost)
                - 1.,
            explicit: p.draft_min_accept_ema.map(f64::from),
            empirical: std::env::var("HDLAB_DRAFT_EMPIRICAL_COST").as_deref() != Ok("0"),
            override_k: setting::<u32>("HDLAB_DRAFT_K_OVERRIDE").map(|k| k.clamp(1, p.draft_max_k)),
            row_budget: setting::<u32>("HDLAB_DRAFT_VERIFY_ROW_BUDGET")
                .unwrap_or(p.draft_verify_row_budget),
            // Optional deployment table indexed by concurrency, starting at c=1.
            caps: std::env::var("HDLAB_DRAFT_K_BY_ACTIVE")
                .unwrap_or_default()
                .split(',')
                .enumerate()
                .filter_map(|(i, v)| {
                    Some((
                        i as u32 + 1,
                        v.trim().parse::<u32>().ok()?.clamp(1, p.draft_max_k),
                    ))
                })
                .collect(),
            loads: BTreeMap::new(),
        }
    }

    fn minimum(&self, active: u32, k: u32) -> f64 {
        if let Some(value) = self.explicit {
            return value;
        }
        if self.empirical
            && let Some(load) = self.loads.get(&active)
            && let Some(d) = load.depths.get(&k)
            && load.plain.samples >= WARMUP
            && d.cost.samples >= WARMUP
            && load.plain.value > 0.
        {
            return d.cost.value / load.plain.value - 1.;
        }
        self.fallback
    }

    pub fn depth(&mut self, active: u32, cap: u32, full: bool) -> u32 {
        if self.gate.bypass_draft(active) || cap == 0 {
            return 0;
        }
        let requested = self.override_k.or_else(|| self.caps.get(&active).copied());
        let mut cap = cap.min(requested.unwrap_or(cap));
        if self.override_k.is_none() && self.row_budget > 0 && active > 0 {
            // Each request needs one verification row in addition to its K proposals.
            let budget_k = (self.row_budget / active).saturating_sub(1);
            if budget_k == 0 {
                return 0;
            }
            cap = cap.min(budget_k);
        }
        if !self.gate.enabled() {
            return cap;
        }
        let minimum = self.minimum(active, cap);
        let load = self.loads.entry(active).or_default();
        // Interleave baseline passes, then refresh periodically. Partial
        // batches cannot measure the cost of a c-wide plain decode.
        if full
            && self.empirical
            && self.explicit.is_none()
            && load.rounds > 0
            && (load.plain.samples < WARMUP || load.rounds.is_multiple_of(32))
        {
            return 0;
        }
        let mut k = cap;
        // Collect paired samples before allowing guessed costs to suppress a cell.
        if full
            && self.empirical
            && self.explicit.is_none()
            && load
                .depths
                .get(&cap)
                .is_none_or(|d| d.cost.samples < WARMUP)
        {
            return cap;
        }
        if requested.is_none()
            && let Some(d) = load.depths.get(&cap)
            && d.accept.samples > 0
            && d.accept.value < minimum + 1.
            && d.low < LOW_LIMIT
            && !load.rounds.is_multiple_of(8)
        {
            let short = (minimum.floor() as u32).saturating_add(1);
            k = cap.min(if d.accept.value <= minimum {
                short
            } else {
                short.max(cap.div_ceil(2))
            });
        }
        let d = load.depths.entry(k).or_default();
        if d.low == LOW_LIMIT {
            d.skipped += 1;
            if d.skipped < PROBE_INTERVAL {
                return 0;
            }
            d.skipped = 0;
        }
        k
    }

    pub fn plain(&mut self, active: u32, width: usize, seconds: f64) {
        let load = self.loads.entry(active).or_default();
        load.plain_slots += width as u64;
        if width == active as usize {
            load.rounds += 1;
            if self.empirical {
                load.plain.add(seconds);
            }
        }
    }

    pub fn observe(&mut self, active: u32, k: u32, width: usize, accepted: u32, seconds: f64) {
        let load = self.loads.entry(active).or_default();
        let d = load.depths.entry(k).or_default();
        d.drafts += width as u64;
        if width == active as usize {
            load.rounds += 1;
            if self.empirical {
                d.cost.add(seconds);
            }
        }
        if d.low == LOW_LIMIT {
            d.accept = Ema::default();
        }
        d.accept.add(accepted as f64 / width as f64);
        let minimum = self.minimum(active, k);
        let d = self
            .loads
            .get_mut(&active)
            .unwrap()
            .depths
            .get_mut(&k)
            .unwrap();
        d.low = if d.accept.value <= minimum {
            (d.low + 1).min(LOW_LIMIT)
        } else {
            0
        };
    }
}

impl Drop for AdaptiveDraftController {
    fn drop(&mut self) {
        use std::fmt::Write;
        if self.loads.is_empty() {
            return;
        }
        let mut line = String::from("dspark_adaptive_summary");
        for (&c, l) in &self.loads {
            let _ = write!(
                line,
                " active={c} plain={} plain_samples={} ema_plain_us={:.2}",
                l.plain_slots,
                l.plain.samples,
                l.plain.value * 1e6
            );
            for (&k, d) in &l.depths {
                let _ = write!(
                    line,
                    " k={k} draft={} spec_samples={} ema_spec_us={:.2} ema_accept={:.3} breakeven={:.3}",
                    d.drafts,
                    d.cost.samples,
                    d.cost.value * 1e6,
                    d.accept.value,
                    self.minimum(c, k)
                );
            }
        }
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_drop_is_silent() {
        if std::env::var_os("HDLAB_TEST_IDLE_DROP").is_some() {
            drop(AdaptiveDraftController::new(&profile()));
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "adaptive::tests::idle_drop_is_silent",
                "--nocapture",
            ])
            .env("HDLAB_TEST_IDLE_DROP", "1")
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(!String::from_utf8_lossy(&output.stderr).contains("dspark_adaptive_summary"));
    }

    fn profile() -> Profile {
        Profile::load(include_str!(
            "../../../configs/qwen38_fitq10_tp1_c1_dspark.toml"
        ))
        .unwrap()
    }

    #[test]
    fn verify_row_budget_limits_depth() {
        let p = Profile::load(include_str!(
            "../../../configs/glimmer15_fitq10_dflash2_tp1_a100.toml"
        ))
        .unwrap();
        let mut c = AdaptiveDraftController::new(&p);
        assert_eq!(c.row_budget, 256);
        for (active, expected) in [
            (0, 15),
            (1, 15),
            (16, 15),
            (32, 7),
            (64, 3),
            (128, 0),
            (256, 0),
        ] {
            assert_eq!(
                c.depth(active, p.draft_max_k, true),
                expected,
                "active={active}"
            );
        }

        // Isolate the row limit from the profile's 64-request gate.
        c.gate.limit = None;
        assert_eq!(c.depth(128, 15, true), 1);
        assert_eq!(c.depth(129, 15, true), 0);
        assert_eq!(c.depth(256, 15, true), 0);
        assert_eq!(c.depth(257, 15, true), 0);
        c.caps.insert(32, 10);
        assert_eq!(c.depth(32, 15, false), 7);
        c.caps.insert(32, 4);
        assert_eq!(c.depth(32, 15, false), 4);
        c.override_k = Some(12);
        assert_eq!(c.depth(32, 15, false), 12);
        assert_eq!(c.depth(32, 5, false), 5);
    }

    #[test]
    fn zero_verify_row_budget_preserves_legacy_depth() {
        let p = Profile::load(include_str!(
            "../../../configs/glimmer15_int4_dflash2_tp1_e1.toml"
        ))
        .unwrap();
        let mut c = AdaptiveDraftController::new(&p);
        assert_eq!(c.row_budget, 0);
        assert_eq!(c.depth(2, 15, true), 0);
        c.gate.limit = None;
        assert_eq!(c.depth(256, 15, true), 15);
        c.caps.insert(256, 8);
        assert_eq!(c.depth(256, 15, true), 8);
    }

    #[test]
    fn verify_row_budget_environment() {
        const VAR: &str = "HDLAB_DRAFT_VERIFY_ROW_BUDGET";
        if let Some(expected) = setting::<u32>("HDLAB_TEST_EXPECTED_BUDGET") {
            let mut p = profile();
            p.draft_verify_row_budget = 256;
            assert_eq!(AdaptiveDraftController::new(&p).row_budget, expected);
            return;
        }
        for (value, expected) in [
            ("invalid", 256),
            ("-1", 256),
            ("4294967296", 256),
            ("0", 0),
            ("128", 128),
        ] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "adaptive::tests::verify_row_budget_environment"])
                .env(VAR, value)
                .env("HDLAB_TEST_EXPECTED_BUDGET", expected.to_string())
                .status()
                .unwrap();
            assert!(status.success(), "{VAR}={value}");
        }
    }

    #[test]
    fn overrides_and_sweep_matrix() {
        if std::env::var_os("HDLAB_TEST_SWEEP").is_none() {
            for k in [2, 3, 4, 6, 99] {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "adaptive::tests::overrides_and_sweep_matrix"])
                    .env("HDLAB_TEST_SWEEP", "1")
                    .env("HDLAB_DRAFT_MAX_ACTIVE", "4")
                    .env("HDLAB_DRAFT_K_OVERRIDE", k.to_string())
                    .env("HDLAB_DRAFT_PROPOSAL_COST", "0.75")
                    .env("HDLAB_DRAFT_VERIFY_COST", "1.75")
                    .env("HDLAB_DRAFT_EMPIRICAL_COST", "0")
                    .status()
                    .unwrap();
                assert!(status.success());
            }
            return;
        }
        let mut c = AdaptiveDraftController::new(&profile());
        assert!(!c.empirical);
        let k = setting::<u32>("HDLAB_DRAFT_K_OVERRIDE").unwrap().min(6);
        for active in 1..=4 {
            assert_eq!(c.minimum(active, k), 1.5);
            assert_eq!(c.depth(active, 6, true), k);
            assert_eq!(c.depth(active, 1, true), 1);
        }
        assert_eq!(c.depth(5, 6, true), 0);
    }

    #[test]
    fn paired_costs_are_specific_to_active_and_depth() {
        let mut c = AdaptiveDraftController::new(&profile());
        assert_eq!(c.depth(2, 6, true), 0);
        c.gate.limit = Some(4);
        c.override_k = Some(4);
        c.plain(2, 1, 100.);
        c.observe(2, 4, 1, 0, 100.);
        for _ in 0..WARMUP {
            assert_eq!(c.minimum(2, 4), 1.);
            c.plain(2, 2, 2.);
            c.observe(2, 4, 2, 6, 5.);
        }
        assert_eq!(c.minimum(2, 4), 1.5);
        assert_eq!(c.minimum(2, 3), 1.);
        assert_eq!(c.minimum(1, 4), 1.);
        c.observe(2, 4, 2, 6, 9.);
        assert_eq!(c.minimum(2, 4), 2.);
        c.explicit = Some(0.5);
        assert_eq!(c.minimum(2, 4), 0.5);
    }

    #[test]
    fn paired_warmup_precedes_suppression() {
        let mut c = AdaptiveDraftController::new(&profile());
        c.gate.limit = Some(4);
        c.caps.insert(4, 3);
        for _ in 0..2 * WARMUP {
            match c.depth(4, 6, true) {
                0 => c.plain(4, 4, 1.),
                3 => c.observe(4, 3, 4, 0, 5.),
                _ => panic!("unexpected K"),
            }
        }
        assert_eq!(c.minimum(4, 3), 4.);
        assert_eq!(c.depth(4, 6, true), 0);
        assert_eq!(c.depth(1, 6, true), 6);
    }

    #[test]
    fn strict_tie_skips_then_probes_and_recovers() {
        let mut c = AdaptiveDraftController::new(&profile());
        c.empirical = false;
        c.override_k = Some(6);
        for _ in 0..LOW_LIMIT {
            c.observe(1, 6, 1, 1, 0.);
        }
        for _ in 1..PROBE_INTERVAL {
            assert_eq!(c.depth(1, 6, true), 0);
        }
        assert_eq!(c.depth(1, 6, true), 6);
        c.observe(1, 6, 1, 2, 0.);
        assert_eq!(c.depth(1, 6, true), 6);
    }

    #[test]
    fn ema_scales_and_respects_request_cap() {
        let mut c = AdaptiveDraftController::new(&profile());
        c.empirical = false;
        c.observe(1, 6, 1, 0, 0.);
        assert_eq!(c.depth(1, 6, true), 2);
        c.observe(1, 6, 1, 6, 0.);
        assert_eq!(c.depth(1, 6, true), 3);
        c.observe(1, 6, 1, 6, 0.);
        assert_eq!(c.depth(1, 6, true), 6);
        assert_eq!(c.depth(1, 1, true), 1);
    }
    #[test]
    fn zero_setting_preserves_legacy_depth() {
        // Use a subprocess so other tests never see a mutated environment.
        if std::env::var("HDLAB_DRAFT_AUTO_GATE").as_deref() != Ok("0") {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "adaptive::tests::zero_setting_preserves_legacy_depth",
                ])
                .env("HDLAB_DRAFT_AUTO_GATE", "0")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let p = Profile::load(include_str!(
            "../../../configs/qwen38_fitq10_tp1_c1_dspark.toml"
        ))
        .unwrap();
        let mut c = AdaptiveDraftController::new(&p);
        assert!(!c.gate.enabled());
        for _ in 0..32 {
            c.observe(16, 4, 16, 0, 0.);
            assert_eq!(c.depth(16, 4, true), 4);
        }
    }
}
