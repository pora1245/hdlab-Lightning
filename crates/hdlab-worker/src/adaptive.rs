//! Single-worker feedback. Compare a full serial round with one batched decode.
use hdlab_core::planner::Profile;
use std::collections::BTreeMap;

const LOW_LIMIT: u8 = 3;
const PROBE_INTERVAL: u8 = 32;
const WARMUP: u64 = 4;

fn near_full(width: usize, active: u32) -> bool {
    width != 0 && (width == active as usize || (active >= 4 && width * 4 >= active as usize * 3))
}

fn load_bucket(active: u32) -> u32 {
    match active {
        0..=4 => active,
        5..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        _ => 64,
    }
}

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

    pub fn single_slot_only(self) -> bool {
        self.enabled() && self.limit.is_some_and(|l| l <= 1)
    }

    pub fn enabled(self) -> bool {
        self.adaptive
    }
}

pub(crate) fn skip_multi_ingest(p: &Profile) -> bool {
    p.dspark()
        && p.draft != "dflash2"
        && DraftGate::new(p).single_slot_only()
        && std::env::var("HDLAB_DSPARK_KEEP_MULTI_INGEST").as_deref() != Ok("1")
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
}

#[derive(Default)]
struct Load {
    plain: Ema,
    plain_slots: u64,
    rounds: u64,
    skipped: u8,
    suppressed: bool,
    probe_cap: Option<u32>,
    depths: BTreeMap<u32, Depth>,
}

pub(crate) struct AdaptiveDraftController {
    gate: DraftGate,
    fallback: f64,
    explicit: Option<f64>,
    empirical: bool,
    override_k: Option<u32>,
    max_k: u32,
    row_budget: u32,
    caps: BTreeMap<u32, u32>,
    // Separate explicit concurrency caps, automatic buckets and adapter workloads.
    loads: BTreeMap<(u32, bool, bool), Load>,
    current_lora: bool,
    last_single_seq: Option<u64>,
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
            max_k: p.draft_max_k,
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
            current_lora: false,
            last_single_seq: None,
        }
    }

    pub fn select(&mut self, active: u32, seq_id: Option<u64>, has_lora: bool) {
        self.current_lora = has_lora;
        if active == 1 {
            let changed = seq_id.is_some() && seq_id != self.last_single_seq;
            self.last_single_seq = seq_id;
            let key = self.load_key(active);
            if changed && let Some(load) = self.loads.get_mut(&key) {
                // Acceptance follows the request. Timing samples remain useful across requests.
                load.suppressed = false;
                load.skipped = 0;
                load.probe_cap = None;
                for d in load.depths.values_mut() {
                    d.low = 0;
                    d.accept = Ema::default();
                }
            }
        }
    }

    fn load_key(&self, active: u32) -> (u32, bool, bool) {
        if self.override_k.is_some() || self.caps.contains_key(&active) {
            (active, true, self.current_lora)
        } else {
            (load_bucket(active), false, self.current_lora)
        }
    }

    fn minimum(&self, active: u32, k: u32) -> f64 {
        self.minimum_for(self.load_key(active), k)
    }

    fn minimum_for(&self, key: (u32, bool, bool), k: u32) -> f64 {
        if let Some(value) = self.explicit {
            return value;
        }
        if self.empirical
            && let Some(load) = self.loads.get(&key)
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
        let budget_k = if self.override_k.is_none() && self.row_budget > 0 && active > 0 {
            // Each request needs one verification row in addition to its K proposals.
            (self.row_budget / active).saturating_sub(1)
        } else {
            u32::MAX
        };
        if budget_k == 0 {
            return 0;
        }
        let full_cap = self.max_k.min(budget_k);
        let cap = cap.min(requested.unwrap_or(cap)).min(budget_k);
        if !self.gate.enabled() {
            return cap;
        }
        let minimum = self.minimum(active, cap);
        let key = self.load_key(active);
        let load = self.loads.entry(key).or_default();
        let paired = full && self.empirical && self.explicit.is_none();
        let auto = self.empirical && self.explicit.is_none() && requested.is_none();
        let trailing = auto && cap < 4 && full_cap >= 4;
        if trailing && load.suppressed {
            // Never spend a bucket recovery probe on a tiny trailing remaining_tokens cap.
            return 0;
        }
        let mut k = cap;
        if auto {
            // Before full bucket suppression, try one shorter depth after cap fails.
            // Once bucket-suppressed, probe cap directly so parallel block drafters
            // (whose shorter k can have worse accept/cost than cap) recover in one probe.
            if !load.suppressed
                && cap >= 4
                && load.depths.get(&cap).is_some_and(|d| d.low == LOW_LIMIT)
            {
                k = cap.div_ceil(2);
            }
        } else if !self.empirical
            && requested.is_none()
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
        let warming = paired && (load.plain.samples < WARMUP || d.cost.samples < WARMUP);
        let is_suppressed = (!warming && d.low == LOW_LIMIT) || (auto && load.suppressed);
        if is_suppressed {
            if trailing {
                // A suppressed trailing depth skips itself without suppressing the full bucket.
                return 0;
            }
            if auto {
                load.suppressed = true;
            }
            // Skipped rounds already refresh the baseline. Never mask a probe
            // with the periodic plain pass, even when their periods coincide.
            load.skipped += 1;
            if load.skipped < PROBE_INTERVAL {
                return 0;
            }
            load.skipped = 0;
            load.probe_cap = (auto && k != cap).then_some(cap);
            return k;
        }
        if paired
            && load.rounds > 0
            && (load.plain.samples < WARMUP || load.rounds.is_multiple_of(32))
        {
            return 0;
        }
        k
    }

    pub fn plain(&mut self, active: u32, width: usize, seconds: f64) {
        let key = self.load_key(active);
        let load = self.loads.entry(key).or_default();
        load.plain_slots += width as u64;
        if near_full(width, active) {
            load.rounds += 1;
            if self.empirical {
                load.plain.add(seconds / width as f64);
            }
        }
    }

    pub fn observe(&mut self, active: u32, k: u32, width: usize, accepted: u32, seconds: f64) {
        if width == 0 {
            return;
        }
        let auto = self.empirical
            && self.explicit.is_none()
            && self.override_k.is_none()
            && !self.caps.contains_key(&active);
        let key = self.load_key(active);
        let load = self.loads.entry(key).or_default();
        let probe_cap = load.probe_cap.take();
        let probing_suppressed = auto && load.suppressed;
        let d = load.depths.entry(k).or_default();
        d.drafts += width as u64;
        if near_full(width, active) {
            load.rounds += 1;
            if self.empirical {
                d.cost.add(seconds / width as f64);
            }
        }
        if d.low == LOW_LIMIT || probing_suppressed {
            d.accept = Ema::default();
        }
        d.accept.add(accepted as f64 / width as f64);
        // Automatic depths need a measured comparison before counting losses.
        // Probes during bucket suppression evaluate immediately using the probe cost
        // so recovery never stalls behind cold-cost warmup or partial widths.
        let minimum = if probing_suppressed {
            if load.plain.samples >= WARMUP && load.plain.value > 0. {
                let spec_cost = if d.cost.samples > 0 {
                    d.cost.value
                } else {
                    seconds / width as f64
                };
                spec_cost / load.plain.value - 1.
            } else {
                self.fallback
            }
        } else {
            if auto && (load.plain.samples < WARMUP || d.cost.samples < WARMUP) {
                return;
            }
            self.minimum(active, k)
        };
        let load = self.loads.get_mut(&key).unwrap();
        let d = load.depths.get_mut(&k).unwrap();
        if d.accept.value <= minimum {
            d.low = if probing_suppressed {
                LOW_LIMIT
            } else {
                (d.low + 1).min(LOW_LIMIT)
            };
        } else {
            d.low = 0;
            if probing_suppressed {
                load.suppressed = false;
                load.skipped = 0;
                if k >= 4
                    && let Some(short_d) = load.depths.get_mut(&k.div_ceil(2))
                {
                    short_d.low = 0;
                }
            } else if let Some(cap) = probe_cap
                && d.accept.value > minimum + 1.0
                && let Some(cap_d) = load.depths.get_mut(&cap)
            {
                cap_d.low = 0;
            }
        }
    }
}

impl Drop for AdaptiveDraftController {
    fn drop(&mut self) {
        use std::fmt::Write;
        if self.loads.is_empty() {
            return;
        }
        let mut line = String::from("dspark_adaptive_summary");
        for (&(c, explicit, has_lora), l) in &self.loads {
            let _ = write!(
                line,
                " active={c} lora={has_lora} plain={} plain_samples={} ema_plain_us={:.2}",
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
                    self.minimum_for((c, explicit, has_lora), k)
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
    fn skip_ingest_only_for_single_slot_dspark() {
        if let Some(expected) = setting::<bool>("HDLAB_TEST_SKIP_INGEST") {
            let mut p = profile();
            assert_eq!(skip_multi_ingest(&p), expected);
            p.draft_auto_max_active = 2;
            assert!(!skip_multi_ingest(&p));
            p.draft_auto_max_active = 1;
            for draft in ["off", "dflash2"] {
                p.draft = draft.into();
                assert!(!skip_multi_ingest(&p));
            }
            return;
        }
        for (gate, keep, expected) in [("1", "0", true), ("0", "0", false), ("1", "1", false)] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "adaptive::tests::skip_ingest_only_for_single_slot_dspark",
                ])
                .env_remove("HDLAB_DRAFT_MAX_ACTIVE")
                .env("HDLAB_DRAFT_AUTO_GATE", gate)
                .env("HDLAB_DSPARK_KEEP_MULTI_INGEST", keep)
                .env("HDLAB_TEST_SKIP_INGEST", expected.to_string())
                .status()
                .unwrap();
            assert!(status.success());
        }
    }

    #[test]
    fn code_after_prose_reuses_costs_but_resets_acceptance() {
        let mut c = AdaptiveDraftController::new(&profile());
        c.select(1, Some(10), false);
        let key = c.load_key(1);
        for _ in 0..WARMUP {
            c.plain(1, 1, 1.);
            for k in [2, 4] {
                c.observe(1, k, 1, 0, 3.);
            }
        }
        let load = c.loads.get_mut(&key).unwrap();
        load.suppressed = true;
        load.skipped = 5;
        load.probe_cap = Some(4);
        for d in load.depths.values_mut() {
            d.low = LOW_LIMIT;
        }
        c.select(1, Some(10), false);
        assert!(c.loads[&key].suppressed);
        c.select(1, Some(11), false);
        let load = &c.loads[&key];
        assert!(!load.suppressed && load.skipped == 0 && load.probe_cap.is_none());
        assert_eq!((load.plain.samples, load.plain.value), (WARMUP, 1.));
        for d in load.depths.values() {
            assert_eq!((d.low, d.accept.samples, d.accept.value), (0, 0, 0.));
            assert_eq!((d.cost.samples, d.cost.value), (WARMUP, 3.));
        }
        assert_eq!(c.depth(1, 4, true), 4);
    }

    #[test]
    fn lora_feedback_is_isolated() {
        let mut c = AdaptiveDraftController::new(&profile());
        for (lora, plain, cost) in [(false, 1., 2.), (true, 3., 9.)] {
            c.select(1, Some(42), lora);
            for _ in 0..WARMUP {
                c.plain(1, 1, plain);
                c.observe(1, 4, 1, 4, cost);
            }
            let key = c.load_key(1);
            c.loads.get_mut(&key).unwrap().suppressed = lora;
        }
        for (lora, plain, cost) in [(false, 1., 2.), (true, 3., 9.)] {
            c.select(1, Some(42), lora);
            let load = &c.loads[&c.load_key(1)];
            assert_eq!(load.suppressed, lora);
            assert_eq!(
                (load.plain.value, load.depths[&4].cost.value),
                (plain, cost)
            );
            assert_eq!(c.minimum(1, 4), cost / plain - 1.);
        }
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

    fn high_batch() -> AdaptiveDraftController {
        let mut c = AdaptiveDraftController::new(&profile());
        c.gate.limit = Some(16);
        c.empirical = true;
        c
    }

    fn prose_round(c: &mut AdaptiveDraftController, step: usize) -> u32 {
        let k = c.depth(16, 7, true);
        // Integer batch totals average 1.6 accepted tokens per slot.
        let accepted = if step % 5 < 3 { 26 } else { 25 };
        match k {
            0 => c.plain(16, 16, 0.026),
            7 => c.observe(16, k, 16, accepted, 0.110),
            4 => c.observe(16, k, 16, accepted, 0.075),
            _ => panic!("unexpected depth {k}"),
        }
        k
    }

    #[test]
    fn high_batch_unprofitable_korean_prose_suppresses_cleanly() {
        let mut c = high_batch();
        let depths: Vec<_> = (0..120).map(|step| prose_round(&mut c, step)).collect();
        assert_eq!(
            &depths[..16],
            &[7, 0, 0, 0, 0, 7, 7, 7, 7, 7, 4, 4, 4, 4, 4, 4]
        );
        for (i, &k) in depths[16..].iter().enumerate() {
            assert_eq!(
                k,
                if (i + 1).is_multiple_of(PROBE_INTERVAL as usize) {
                    7
                } else {
                    0
                }
            );
        }
        assert_eq!(depths[20..].iter().filter(|&&k| k == 0).count(), 97);
    }

    #[test]
    fn suppressed_high_batch_recovers_when_workload_turns_greedy() {
        for accepted in [3, 6] {
            let mut c = high_batch();
            for step in 0..16 {
                prose_round(&mut c, step);
            }
            for _ in 1..PROBE_INTERVAL {
                assert_eq!(c.depth(16, 7, true), 0);
                c.plain(16, 16, 0.026);
            }
            assert_eq!(c.depth(16, 7, true), 7);
            c.observe(16, 7, 16, accepted * 16, 0.075);
            assert_eq!(c.depth(16, 7, true), 7);
        }
    }

    #[test]
    fn high_concurrency_bucketing_avoids_integer_warmup_thrash() {
        let mut c = high_batch();
        for step in 0..16 {
            prose_round(&mut c, step);
        }
        for active in [12, 14, 15, 16] {
            assert_eq!(c.depth(active, 7, true), 0);
            c.plain(active, active as usize, 0.026 * f64::from(active) / 16.);
            assert!((c.minimum(active, 4) - (75. / 26. - 1.)).abs() < 1e-12);
        }
        assert_eq!(c.loads.len(), 1);
        assert_eq!(c.depth(8, 7, true), 7);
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

    #[test]
    fn bucket_suppression_ignores_trailing_caps_and_recovers_partial_probe() {
        let mut p = profile();
        p.draft_max_k = 15;
        p.draft_verify_row_budget = 128;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);

        for _ in 0..WARMUP {
            c.plain(16, 16, 16.0 * 0.0016);
        }
        // WARMUP-th sample already evaluates the first loss (low=1), so WARMUP+LOW_LIMIT-1 hits LOW_LIMIT.
        for _ in 0..(WARMUP + LOW_LIMIT as u64 - 1) {
            assert_eq!(c.depth(16, 15, true), 7);
            c.observe(16, 7, 16, 16, 16.0 * 0.0045);
        }
        for _ in 0..(WARMUP + LOW_LIMIT as u64 - 1) {
            assert_eq!(c.depth(16, 15, true), 4);
            c.observe(16, 4, 16, 16, 16.0 * 0.0041);
        }
        assert_eq!(c.depth(16, 15, true), 0);

        // Trailing small remaining_tokens caps stay suppressed without spending the probe slot.
        for _ in 0..40 {
            assert_eq!(c.depth(16, 2, true), 0);
            assert_eq!(c.depth(16, 1, true), 0);
        }
        for _ in 0..(PROBE_INTERVAL - 2) {
            assert_eq!(c.depth(16, 15, true), 0);
            c.plain(16, 16, 16.0 * 0.0016);
        }
        assert_eq!(c.depth(16, 15, true), 7);
        // Even on a partial-width batch (< 75%), high accept clears suppression immediately.
        c.observe(16, 7, 10, 35, 10.0 * 0.0045);
        assert_eq!(c.depth(16, 15, true), 7);
    }

    #[test]
    fn suppressed_probe_recovers_cold_depth_in_same_bucket_without_warmup_stall() {
        let mut p = profile();
        p.draft_max_k = 15;
        p.draft_verify_row_budget = 128;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);

        // Suppress bucket 16 at C=12 (budget_k = 9, short = 5).
        for _ in 0..WARMUP {
            c.plain(12, 12, 12.0 * 0.0020);
        }
        for _ in 0..(WARMUP + LOW_LIMIT as u64) {
            c.observe(12, 9, 12, 12, 12.0 * 0.0060);
        }
        for _ in 0..(WARMUP + LOW_LIMIT as u64) {
            c.observe(12, 5, 12, 12, 12.0 * 0.0055);
        }
        assert_eq!(c.depth(12, 15, true), 0);

        // Workload moves to C=16 (same bucket 16, k=7 has 0 cost samples).
        for _ in 0..(PROBE_INTERVAL - 2) {
            assert_eq!(c.depth(16, 15, true), 0);
            c.plain(16, 16, 16.0 * 0.0016);
        }
        assert_eq!(c.depth(16, 15, true), 7);
        c.observe(16, 7, 16, 56, 16.0 * 0.0045);
        assert_eq!(c.depth(16, 15, true), 7);
    }

    #[test]
    fn near_full_boundaries_and_p1_edge_cases() {
        assert!(!near_full(0, 0));
        assert!(!near_full(1, 0));
        assert!(near_full(1, 1));
        assert!(!near_full(1, 2));
        assert!(near_full(2, 2));
        assert!(!near_full(2, 3));
        assert!(near_full(3, 4));
        assert!(!near_full(2, 4));
        assert!(near_full(12, 16));
        assert!(!near_full(11, 16));

        // P1-1: a warmed, losing trailing depth (cap=2) must NOT flip load.suppressed
        // for the bucket after full cap=7 is active.
        let mut p = profile();
        p.draft_max_k = 15;
        p.draft_verify_row_budget = 128;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);
        for _ in 0..WARMUP {
            c.plain(16, 16, 16.0 * 0.0016);
        }
        for _ in 0..(WARMUP + LOW_LIMIT as u64 - 1) {
            c.observe(16, 2, 16, 16, 16.0 * 0.0042); // accept=1.0 <= 1.625 -> depths[2].low = LIMIT
        }
        assert_eq!(c.depth(16, 2, true), 0);
        assert!(!c.loads[&(16, false, false)].suppressed);
        assert_eq!(c.depth(16, 15, true), 7);

        // P1-2: when draft_max_k < 4 (e.g. 3), suppression must still probe every 32 rounds.
        let mut p3 = profile();
        p3.draft_max_k = 3;
        p3.draft_verify_row_budget = 0;
        p3.draft_auto_max_active = 16;
        let mut c3 = AdaptiveDraftController::new(&p3);
        for _ in 0..WARMUP {
            c3.plain(8, 8, 8.0 * 0.002);
        }
        for _ in 0..(WARMUP + LOW_LIMIT as u64 - 1) {
            c3.observe(8, 3, 8, 8, 8.0 * 0.006);
        }
        for _ in 1..PROBE_INTERVAL {
            assert_eq!(c3.depth(8, 3, true), 0);
        }
        assert_eq!(c3.depth(8, 3, true), 3);

        // P1-3: explicit active=5 and auto active=6 (same bucket 8, same k=4) are fully isolated.
        let mut pi = profile();
        pi.draft_max_k = 15;
        pi.draft_verify_row_budget = 0;
        pi.draft_auto_max_active = 16;
        let mut ci = AdaptiveDraftController::new(&pi);
        ci.caps.insert(5, 4);
        for _ in 0..WARMUP {
            ci.plain(6, 6, 6.0 * 0.002);
            ci.plain(5, 5, 5.0 * 0.002);
        }
        for _ in 0..(WARMUP + LOW_LIMIT as u64 - 1) {
            ci.observe(6, 15, 6, 6, 6.0 * 0.008);
            ci.observe(6, 8, 6, 6, 6.0 * 0.007);
        }
        assert_eq!(ci.depth(6, 15, true), 0);
        let auto_suppressed_before = ci.loads[&(8, false, false)].suppressed;
        let auto_skipped_before = ci.loads[&(8, false, false)].skipped;
        assert!(auto_suppressed_before);
        // Explicit active=5 runs k=4 with winning and losing samples; auto bucket state is untouched.
        assert_eq!(ci.depth(5, 15, true), 4);
        ci.observe(5, 4, 5, 20, 5.0 * 0.004);
        for _ in 0..(WARMUP + LOW_LIMIT as u64) {
            ci.observe(5, 4, 5, 0, 5.0 * 0.008);
        }
        assert_eq!(
            ci.loads[&(8, false, false)].suppressed,
            auto_suppressed_before
        );
        assert_eq!(ci.loads[&(8, false, false)].skipped, auto_skipped_before);
        assert!(!ci.loads[&(8, false, false)].depths.contains_key(&4));
    }
}
