//! Single-worker feedback. Compare a full speculative round with one batched decode.
use hdlab_core::planner::Profile;
// @card capability_drafter
use std::collections::BTreeMap;

const LOW_LIMIT: u8 = 3;
const PROBE_INTERVAL: u8 = 32;
const TRAILING_PROBE_INTERVAL: u8 = 64;
const WARMUP: u64 = 4;
const REPROBE_INTERVAL: u16 = 32;
/// Maximum eligible speculative observations (within a given `(full_cap, width_class)`) a warmed
/// candidate depth may remain unprobed even when plausibility heuristics veto it.
const MAX_IDLE_ROUNDS: u16 = 128;

/// For caps spanning multiple 8-row verification tiles (e.g. k=15 -> M=16 rows),
/// compete the full cap against the 1-tile depth k=7 (M=8 rows) by empirical
/// throughput `(1 + accept_ema) / cost_ema`, with a half-tile fallback k=3 (M=4)
/// if both lose to plain decode. Smaller caps keep the legacy `cap -> cap.div_ceil(2)` ladder.
fn tile_primary_pair(is_dflash2: bool, cap: u32) -> Option<(u32, u32)> {
    (is_dflash2 && cap >= 12).then_some((cap, 7))
}

fn tile_fallback_depth(cap: u32) -> u32 {
    if cap >= 12 { 3 } else { cap.div_ceil(2) }
}

fn has_warmed_cost(d: &Depth) -> bool {
    d.cost.samples >= WARMUP || d.partial_cost.samples >= WARMUP
}

fn cost_for(d: &Depth, prefer_near_full: bool) -> &Ema {
    if prefer_near_full {
        if d.cost.samples >= WARMUP {
            &d.cost
        } else if d.partial_cost.samples >= WARMUP {
            &d.partial_cost
        } else {
            &d.cost
        }
    } else if d.partial_cost.samples >= WARMUP {
        &d.partial_cost
    } else if d.cost.samples >= WARMUP {
        &d.cost
    } else {
        &d.partial_cost
    }
}

fn plain_for(load: &Load, prefer_near_full: bool) -> &Ema {
    if prefer_near_full {
        if load.plain.samples >= WARMUP {
            &load.plain
        } else if load.partial_plain.samples >= WARMUP {
            &load.partial_plain
        } else {
            &load.plain
        }
    } else if load.partial_plain.samples >= WARMUP {
        &load.partial_plain
    } else if load.plain.samples >= WARMUP {
        &load.plain
    } else {
        &load.partial_plain
    }
}

fn accept_for(d: &Depth, full: bool) -> &Ema {
    if full || d.partial_accept.samples == 0 {
        &d.accept
    } else {
        &d.partial_accept
    }
}

fn low_for(d: &Depth, full: bool) -> u8 {
    if full || d.partial_accept.samples == 0 {
        d.low
    } else {
        d.partial_low
    }
}

fn throughput(d: &Depth, prefer_near_full: bool) -> f64 {
    let c = cost_for(d, prefer_near_full);
    if c.samples > 0 && c.value > 0. {
        (1.0 + accept_for(d, prefer_near_full).value) / c.value
    } else {
        0.0
    }
}

pub(crate) fn near_full(width: usize, active: u32) -> bool {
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

// @end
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
                .map(|n| profile.draft_max_active(Some(n)))
                .or(adaptive.then(|| profile.draft_max_active(None))),
            adaptive,
        }
    }

    pub fn gateway(profile: &Profile) -> Self {
        let mut gate = Self::new(profile);
        // Worker-side selection knows both the lane and the actual cohort.
        if profile.spec_planning() {
            gate.limit = None;
        }
        gate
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
        && !p.spec_planning()
        && p.draft != "dflash2"
        && DraftGate::new(p).single_slot_only()
        && std::env::var("HDLAB_DSPARK_KEEP_MULTI_INGEST").as_deref() != Ok("1")
}

// @card capability_drafter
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
    partial_cost: Ema,
    accept: Ema,
    partial_accept: Ema,
    drafts: u64,
    low: u8,
    partial_low: u8,
    /// Set once this depth proves profitable (`low == 0` with timing+accept evidence); cleared
    /// only when it reaches `LOW_LIMIT` or on single-request reset, preserving full hysteresis
    /// even while another cap holds the shared bucket suppressed.
    healthy_proven: bool,
    partial_healthy_proven: bool,
}

#[derive(Default)]
struct CapState {
    skipped: u8,
    probe_state: u8,
    reprobe_rounds: u8,
}

#[derive(Default)]
struct Load {
    plain: Ema,
    partial_plain: Ema,
    plain_slots: u64,
    rounds: u64,
    partial_rounds: u64,
    since_plain_full: u8,
    since_plain_partial: u8,
    skipped: u8,
    suppressed: bool,
    probe_cap: Option<u32>,
    preferred_k: Option<u32>,
    probe_challenger: Option<u32>,
    probe_suppressed: Option<(u32, u32, bool)>, // (k, state_cap, width_class)
    trailing_k: Option<u32>,
    trailing_cap: Option<u32>,
    last_depth_ctx: Option<(u32, u32, u32, bool)>, // (k, req_cap, full_cap, width_class)
    /// Per-(full_cap, width_class, candidate_k) exploration debt, preserved across `select()`
    /// and recovery transitions, cleared ONLY when that depth is observed in that class.
    idle_debt: BTreeMap<(u32, bool, u32), u16>,
    /// Per-(state_cap, width_class) non-trailing suppression skip & rotation cursor.
    cap_states: BTreeMap<(u32, bool), CapState>,
    /// Per-(trailing_cap, width_class) trailing suppression skip, rotation & rechallenge state.
    trailing_states: BTreeMap<(u32, bool), CapState>,
    /// Per-(req_cap, width_class) non-empirical shortened-depth round counter (0..=7).
    non_emp_short: BTreeMap<(u32, bool), u8>,
    depths: BTreeMap<u32, Depth>,
}

fn is_proven_healthy(d: &Depth, full: bool) -> bool {
    if full || d.partial_accept.samples == 0 {
        d.healthy_proven && d.low < LOW_LIMIT
    } else {
        d.partial_healthy_proven && d.partial_low < LOW_LIMIT
    }
}

fn debt_of(load: &Load, full_cap: u32, width_cls: bool, cand: u32) -> u16 {
    load.idle_debt
        .get(&(full_cap, width_cls, cand))
        .copied()
        .unwrap_or(0)
}

pub(crate) struct AdaptiveDraftController {
    gate: DraftGate,
    fallback: f64,
    explicit: Option<f64>,
    empirical: bool,
    override_k: Option<u32>,
    max_k: u32,
    is_dflash2: bool,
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
            is_dflash2: p.draft == "dflash2",
            // @card model_deepseek_v41_flash
            row_budget: p
                .deepseek_v41()
                .then(|| setting::<u32>("HDLAB_DRAFT_VERIFY_ROW_BUDGET"))
                .flatten()
                .unwrap_or(p.draft_verify_row_budget),
            // @end row_budget: p.draft_verify_row_budget,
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
            let full_cap = self.full_cap(active);
            if changed && let Some(load) = self.loads.get_mut(&key) {
                // If the previous request killed preferred_k without ever testing its sibling
                // primary (e.g. repeated short requests), rotate preferred_k immediately.
                if let Some((hi, lo)) = tile_primary_pair(self.is_dflash2, full_cap) {
                    let pref = load
                        .preferred_k
                        .filter(|&pk| pk == hi || pk == lo)
                        .unwrap_or(hi);
                    let alt = if pref == hi { lo } else { hi };
                    let pref_dead = load.depths.get(&pref).is_some_and(|d| d.low == LOW_LIMIT);
                    let alt_untested = load.depths.get(&alt).is_none_or(|d| d.accept.samples == 0);
                    if pref_dead && alt_untested {
                        load.preferred_k = Some(alt);
                    }
                }
                // Acceptance follows the request. Timing samples, learned GPU preferred_k,
                // and per-depth exploration debt (`idle_debt`) persist across requests so
                // repeated short sequences (even 1..4 rounds) cannot starve a faster sibling.
                load.suppressed = false;
                load.skipped = 0;
                load.probe_cap = None;
                load.probe_challenger = None;
                load.probe_suppressed = None;
                load.trailing_k = None;
                load.trailing_cap = None;
                load.last_depth_ctx = None;
                load.cap_states.clear();
                load.trailing_states.clear();
                load.non_emp_short.clear();
                for d in load.depths.values_mut() {
                    d.low = 0;
                    d.partial_low = 0;
                    d.healthy_proven = false;
                    d.partial_healthy_proven = false;
                    d.accept = Ema::default();
                    d.partial_accept = Ema::default();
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

    fn full_cap(&self, active: u32) -> u32 {
        let budget_k = if self.override_k.is_none() && self.row_budget > 0 && active > 0 {
            // Each request needs one verification row in addition to its K proposals.
            (self.row_budget / active).saturating_sub(1)
        } else {
            u32::MAX
        };
        self.max_k.min(budget_k)
    }

    pub fn depth(&mut self, active: u32, cap: u32, full: bool) -> u32 {
        if self.gate.bypass_draft(active) || cap == 0 {
            return 0;
        }
        let requested = self.override_k.or_else(|| self.caps.get(&active).copied());
        let full_cap = self.full_cap(active);
        if full_cap == 0 {
            return 0;
        }
        let cap = cap.min(requested.unwrap_or(cap)).min(full_cap);
        if !self.gate.enabled() {
            return cap;
        }
        let minimum = self.minimum(active, cap);
        let key = self.load_key(active);
        let load = self.loads.entry(key).or_default();
        load.probe_cap = None;
        load.probe_challenger = None;
        load.probe_suppressed = None;
        load.trailing_k = None;
        load.trailing_cap = None;
        load.last_depth_ctx = None;
        let paired = full && self.empirical && self.explicit.is_none();
        let auto = self.empirical && self.explicit.is_none() && requested.is_none();
        let trailing = auto && cap < full_cap;
        let tile_pair = tile_primary_pair(self.is_dflash2, full_cap);

        let mut k = cap;
        let mut arm_challenger: Option<u32> = None;
        if auto {
            if let Some((hi, lo)) = tile_pair {
                if cap < hi {
                    // Trailing remaining_tokens cap near max_tokens / reasoning budget:
                    // never climb above the learned GPU tile depth into a 2-tile k=8..14 wall,
                    // while still routing through unified local loss gating & baseline refresh.
                    let limit = load
                        .preferred_k
                        .filter(|&pk| pk == hi || pk == lo)
                        .unwrap_or(lo);
                    k = cap.min(limit);
                } else {
                    let fb = tile_fallback_depth(hi);
                    let tile_proven_healthy = [hi, lo, fb].into_iter().any(|tk| {
                        load.depths
                            .get(&tk)
                            .is_some_and(|d| is_proven_healthy(d, full))
                    });
                    if load.suppressed && !tile_proven_healthy {
                        // Independent per-(full_cap, width) recovery rotation across pref -> alt -> fb.
                        let pref = load
                            .preferred_k
                            .filter(|&pk| pk == hi || pk == lo)
                            .unwrap_or(hi);
                        let alt = if pref == hi { lo } else { hi };
                        let pstate = load
                            .cap_states
                            .get(&(full_cap, full))
                            .map_or(0, |cs| cs.probe_state);
                        k = match pstate {
                            0 | 1 => pref,
                            2 => alt,
                            _ => fb,
                        };
                    } else {
                        let hi_cost_n = load.depths.get(&hi).map_or(0, |d| cost_for(d, full).samples);
                        let lo_cost_n = load.depths.get(&lo).map_or(0, |d| cost_for(d, full).samples);
                        if hi_cost_n < WARMUP {
                            k = hi;
                        } else if lo_cost_n < WARMUP {
                            k = lo;
                        } else {
                            let hi_d = &load.depths[&hi];
                            let lo_d = &load.depths[&lo];
                            let hi_acc = accept_for(hi_d, full);
                            let lo_acc = accept_for(lo_d, full);
                            let hi_alive = low_for(hi_d, full) < LOW_LIMIT;
                            let lo_alive = low_for(lo_d, full) < LOW_LIMIT;
                            let hi_cost = cost_for(hi_d, full).value;
                            let lo_cost = cost_for(lo_d, full).value;
                            let fb_d = load.depths.get(&fb);
                            let fb_alive = fb_d.is_none_or(|d| low_for(d, full) < LOW_LIMIT);
                            let fb_seen = fb_d.is_some_and(has_warmed_cost);
                            let fb_cost = fb_d.map_or(0., |d| cost_for(d, full).value);
                            let hi_debt = debt_of(load, full_cap, full, hi);
                            let lo_debt = debt_of(load, full_cap, full, lo);
                            let fb_debt = debt_of(load, full_cap, full, fb);
                            let fb_ready_tps = fb_d.and_then(|d| {
                                (has_warmed_cost(d)
                                    && accept_for(d, full).samples > 0
                                    && low_for(d, full) < LOW_LIMIT)
                                    .then(|| throughput(d, full))
                            });
                            let hi_plausible = |lo_acc: f64| {
                                lo_acc >= 3.5 || (lo_cost > 0. && hi_cost <= lo_cost * 1.5)
                            };
                            let lo_plausible = |hi_tps: f64| {
                                lo_cost <= 0. || (1.0 + f64::from(lo)) / lo_cost > hi_tps
                            };
                            let fb_plausible = |incumbent_tps: f64| {
                                fb_seen
                                    && fb_cost > 0.
                                    && (1.0 + f64::from(fb)) / fb_cost > incumbent_tps
                            };
                            // Check for any candidate past MAX_IDLE_ROUNDS BEFORE request-local
                            // warmup branches so even 1..4-round C=1 requests honor bounded liveness.
                            // At samples==0, wait one extra round (MAX_IDLE_ROUNDS + 1) so 2..4-round
                            // requests measure preferred_k on step 1 and compare both on step 2.
                            let any_sampled = hi_acc.samples > 0 || lo_acc.samples > 0;
                            let force_limit = if any_sampled {
                                MAX_IDLE_ROUNDS
                            } else {
                                MAX_IDLE_ROUNDS + 1
                            };
                            let mut overdue: Option<(u32, u16)> = None;
                            for (cand, debt) in [(hi, hi_debt), (lo, lo_debt)] {
                                if debt >= force_limit
                                    && overdue.is_none_or(|(_, best)| debt > best)
                                {
                                    overdue = Some((cand, debt));
                                }
                            }
                            if fb_seen
                                && fb_debt >= force_limit
                                && overdue.is_none_or(|(_, best)| fb_debt > best)
                            {
                                overdue = Some((fb, fb_debt));
                            }
                            let pick_fb_primary = || -> Option<u32> {
                                if lo_debt.min(hi_debt) >= REPROBE_INTERVAL
                                    || lo_debt.max(hi_debt) >= 2 * REPROBE_INTERVAL
                                {
                                    Some(if lo_debt >= hi_debt { lo } else { hi })
                                } else {
                                    None
                                }
                            };
                            let pick_primary_challenger =
                                |incumbent: u32,
                                 incumbent_tps: f64,
                                 sibling: u32,
                                 sibling_debt: u16,
                                 sibling_plausible: bool|
                                 -> (u32, Option<u32>) {
                                    let sib_due = (sibling_debt >= REPROBE_INTERVAL
                                        && sibling_plausible)
                                        || sibling_debt >= MAX_IDLE_ROUNDS;
                                    let fb_due = fb_seen
                                        && ((fb_debt >= REPROBE_INTERVAL
                                            && fb_plausible(incumbent_tps))
                                            || fb_debt >= MAX_IDLE_ROUNDS);
                                    match (sib_due, fb_due) {
                                        (true, true) => {
                                            let pick = if sibling_debt >= fb_debt {
                                                sibling
                                            } else {
                                                fb
                                            };
                                            (pick, Some(pick))
                                        }
                                        (true, false) => (sibling, Some(sibling)),
                                        (false, true) => (fb, Some(fb)),
                                        (false, false) => (incumbent, None),
                                    }
                                };

                            if let Some((probe_k, _)) = overdue {
                                k = probe_k;
                                arm_challenger = Some(probe_k);
                            } else if !lo_alive {
                                if hi_alive && hi_acc.samples > 0 {
                                    let hi_tps = throughput(hi_d, full);
                                    if fb_ready_tps.is_some_and(|ft| ft > hi_tps) {
                                        if let Some(probe_k) = pick_fb_primary() {
                                            k = probe_k;
                                            arm_challenger = Some(probe_k);
                                        } else {
                                            k = fb;
                                        }
                                    } else if hi_acc.samples >= WARMUP {
                                        let (picked, armed) = pick_primary_challenger(
                                            hi,
                                            hi_tps,
                                            lo,
                                            lo_debt,
                                            lo_plausible(hi_tps),
                                        );
                                        k = picked;
                                        arm_challenger = armed;
                                    } else {
                                        k = hi;
                                    }
                                } else if hi_alive && !fb_alive {
                                    // Never suppress a request without first testing an unobserved live hi.
                                    k = hi;
                                    arm_challenger = Some(hi);
                                } else if fb_alive {
                                    if let Some(probe_k) = pick_fb_primary() {
                                        k = probe_k;
                                        arm_challenger = Some(probe_k);
                                    } else {
                                        k = fb;
                                    }
                                } else {
                                    k = fb;
                                }
                            } else if !hi_alive {
                                let lo_tps = throughput(lo_d, full);
                                if fb_ready_tps.is_some_and(|ft| lo_acc.samples > 0 && ft > lo_tps)
                                {
                                    if let Some(probe_k) = pick_fb_primary() {
                                        k = probe_k;
                                        arm_challenger = Some(probe_k);
                                    } else {
                                        k = fb;
                                    }
                                } else if lo_acc.samples >= WARMUP {
                                    let (picked, armed) = pick_primary_challenger(
                                        lo,
                                        lo_tps,
                                        hi,
                                        hi_debt,
                                        lo_acc.value >= f64::from(lo) * 0.65
                                            || (lo_cost > 0. && hi_cost <= lo_cost * 1.5),
                                    );
                                    k = picked;
                                    arm_challenger = armed;
                                } else {
                                    k = lo;
                                }
                            } else {
                                // Both primary tile depths are alive: compete directly on tok/s
                                // (including a warmed profitable k=3 fallback if it beats both).
                                let hi_has = hi_acc.samples > 0;
                                let lo_has = lo_acc.samples > 0;
                                match (hi_has, lo_has) {
                                    (false, false) => {
                                        k = load
                                            .preferred_k
                                            .filter(|&pk| pk == hi || pk == lo)
                                            .unwrap_or(hi);
                                    }
                                    (true, true) => {
                                        let hi_tps = throughput(hi_d, full);
                                        let lo_tps = throughput(lo_d, full);
                                        let (winner, runner_up, best_tps, runner_debt) =
                                            if hi_tps >= lo_tps {
                                                (hi, lo, hi_tps, lo_debt)
                                            } else {
                                                (lo, hi, lo_tps, hi_debt)
                                            };
                                        load.preferred_k = Some(winner);
                                        if fb_ready_tps.is_some_and(|ft| ft > best_tps) {
                                            if let Some(probe_k) = pick_fb_primary() {
                                                k = probe_k;
                                                arm_challenger = Some(probe_k);
                                            } else {
                                                k = fb;
                                            }
                                        } else {
                                            let sibling_plausible = if runner_up == hi {
                                                hi_plausible(lo_acc.value)
                                            } else {
                                                lo_plausible(hi_tps)
                                            };
                                            let (picked, armed) = pick_primary_challenger(
                                                winner,
                                                best_tps,
                                                runner_up,
                                                runner_debt,
                                                sibling_plausible,
                                            );
                                            k = picked;
                                            arm_challenger = armed;
                                        }
                                    }
                                    (true, false) => {
                                        let hi_tps = throughput(hi_d, full);
                                        if fb_ready_tps.is_some_and(|ft| ft > hi_tps) {
                                            if let Some(probe_k) = pick_fb_primary() {
                                                k = probe_k;
                                                arm_challenger = Some(probe_k);
                                            } else {
                                                k = fb;
                                            }
                                        } else if hi_acc.samples >= WARMUP
                                            && hi_acc.value < f64::from(lo) * 0.5
                                        {
                                            k = lo;
                                            arm_challenger = Some(lo);
                                        } else if hi_acc.samples >= WARMUP {
                                            let (picked, armed) = pick_primary_challenger(
                                                hi,
                                                hi_tps,
                                                lo,
                                                lo_debt,
                                                lo_plausible(hi_tps),
                                            );
                                            k = picked;
                                            arm_challenger = armed;
                                        } else {
                                            k = hi;
                                        }
                                    }
                                    (false, true) => {
                                        let lo_tps = throughput(lo_d, full);
                                        if fb_ready_tps.is_some_and(|ft| ft > lo_tps) {
                                            if let Some(probe_k) = pick_fb_primary() {
                                                k = probe_k;
                                                arm_challenger = Some(probe_k);
                                            } else {
                                                k = fb;
                                            }
                                        } else if lo_acc.samples >= WARMUP
                                            && lo_acc.value >= f64::from(lo) * 0.65
                                        {
                                            k = hi;
                                            arm_challenger = Some(hi);
                                        } else if lo_acc.samples >= WARMUP {
                                            let (picked, armed) = pick_primary_challenger(
                                                lo,
                                                lo_tps,
                                                hi,
                                                hi_debt,
                                                hi_plausible(lo_acc.value),
                                            );
                                            k = picked;
                                            arm_challenger = armed;
                                        } else {
                                            k = lo;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if cap >= 4 {
                let short = cap.div_ceil(2);
                let cap_dead = load
                    .depths
                    .get(&cap)
                    .is_some_and(|d| low_for(d, full) == LOW_LIMIT);
                let short_d = load.depths.get(&short);
                let short_alive = short_d.is_none_or(|d| low_for(d, full) < LOW_LIMIT);
                let short_proven_healthy = short_d.is_some_and(|d| is_proven_healthy(d, full));
                if load.suppressed && !trailing && !(cap_dead && short_proven_healthy) {
                    // Legacy suppressed recovery rotates cap (3x) -> cap.div_ceil(2) per (full_cap, width).
                    let cap_proven = load
                        .depths
                        .get(&cap)
                        .is_some_and(|d| is_proven_healthy(d, full));
                    if !cap_proven {
                        let pstate = load
                            .cap_states
                            .get(&(full_cap, full))
                            .map_or(0, |cs| cs.probe_state);
                        k = if pstate < 3 { cap } else { short };
                    }
                } else if cap_dead {
                    if !trailing {
                        let short_warmed = short_d.is_some_and(has_warmed_cost);
                        let cap_debt = debt_of(load, full_cap, full, cap);
                        if short_alive && short_warmed && cap_debt >= REPROBE_INTERVAL {
                            k = cap;
                            arm_challenger = Some(cap);
                        } else {
                            k = short;
                        }
                    } else if short_alive && (!load.suppressed || short_proven_healthy) {
                        // Trailing legacy parent/shorter ladder works both unsuppressed and
                        // while the full bucket is suppressed (preserving healthy shorter depth).
                        let cap_due = load
                            .trailing_states
                            .get(&(cap, full))
                            .is_some_and(|ts| ts.reprobe_rounds >= PROBE_INTERVAL);
                        if cap_due {
                            k = cap;
                            arm_challenger = Some(cap);
                        } else {
                            k = short;
                        }
                    } else {
                        k = short;
                    }
                }
            }
        } else if !self.empirical
            && requested.is_none()
            && let Some(d) = load.depths.get(&cap)
            && accept_for(d, full).samples > 0
            && accept_for(d, full).value < minimum + 1.
            && low_for(d, full) < LOW_LIMIT
            && load.non_emp_short.get(&(cap, full)).copied().unwrap_or(0) < 7
        {
            let short = (minimum.floor() as u32).saturating_add(1);
            let candidate = cap.min(if accept_for(d, full).value <= minimum {
                short
            } else {
                short.max(cap.div_ceil(2))
            });
            // Never stall behind a suppressed shortened depth while parent cap is still alive.
            if load
                .depths
                .get(&candidate)
                .is_none_or(|sd| low_for(sd, full) < LOW_LIMIT)
            {
                k = candidate;
            }
        }

        let plain_samples = plain_for(load, full).samples;
        let d = load.depths.entry(k).or_default();
        let proven_healthy = is_proven_healthy(d, full);
        let warming = (paired || auto)
            && (plain_samples < WARMUP || cost_for(d, full).samples < WARMUP);
        let is_suppressed = arm_challenger.is_none()
            && ((!warming && low_for(d, full) == LOW_LIMIT)
                || (auto && load.suppressed && !proven_healthy));
        if is_suppressed {
            if trailing {
                // Independent per-(trailing_cap, width_class) trailing recovery: never consumes
                // full-cap counters, rotates parent/shorter on legacy >= 4, and uses 64-call
                // cadence when the full bucket is suppressed vs 32-call for local trailing loss.
                let interval = if load.suppressed {
                    TRAILING_PROBE_INTERVAL
                } else {
                    PROBE_INTERVAL
                };
                let ts = load.trailing_states.entry((cap, full)).or_default();
                ts.skipped = ts.skipped.saturating_add(1);
                if ts.skipped < interval {
                    return 0;
                }
                ts.skipped = 0;
                let probe_k = if tile_pair.is_some() {
                    k
                } else if cap >= 4 {
                    let picked = if ts.probe_state == 0 {
                        cap
                    } else {
                        cap.div_ceil(2)
                    };
                    ts.probe_state = if ts.probe_state == 0 { 1 } else { 0 };
                    picked
                } else {
                    cap
                };
                load.trailing_k = Some(probe_k);
                load.trailing_cap = Some(cap);
                load.last_depth_ctx = Some((probe_k, cap, full_cap, full));
                if load.suppressed {
                    load.probe_suppressed = Some((probe_k, cap, full));
                }
                return probe_k;
            }
            if auto {
                load.suppressed = true;
            }
            // In automatic mode, key recovery by (full_cap, width) with shared-bucket
            // handoff; in explicit-depth mode, key independently by (effective k, width).
            let state_cap = if auto { full_cap } else { k };
            let due = if auto {
                load.skipped = load.skipped.saturating_add(1);
                let cs = load.cap_states.entry((state_cap, full)).or_default();
                cs.skipped = cs.skipped.saturating_add(1);
                cs.skipped >= PROBE_INTERVAL
                    || (load.skipped >= PROBE_INTERVAL && cs.skipped >= PROBE_INTERVAL / 2)
            } else {
                let cs = load.cap_states.entry((state_cap, full)).or_default();
                cs.skipped = cs.skipped.saturating_add(1);
                cs.skipped >= PROBE_INTERVAL
            };
            if !due {
                return 0;
            }
            load.cap_states.entry((state_cap, full)).or_default().skipped = 0;
            if auto {
                load.skipped = 0;
            }
            load.probe_cap = (auto && k != cap).then_some(cap);
            load.probe_suppressed = Some((k, state_cap, full));
            load.last_depth_ctx = Some((k, cap, full_cap, full));
            return k;
        }

        // Independent per-width baseline refresh counters prevent one width class from
        // discharging the other class's periodic plain refresh.
        let need_plain = if paired {
            load.rounds > 0 && (load.plain.samples < WARMUP || load.since_plain_full >= 32)
        } else if self.empirical && self.explicit.is_none() {
            let total_rounds = load.rounds + load.partial_rounds;
            total_rounds > 0
                && (plain_for(load, false).samples < WARMUP || load.since_plain_partial >= 32)
        } else {
            false
        };
        if need_plain {
            return 0;
        }
        load.probe_challenger = arm_challenger;
        load.trailing_k = trailing.then_some(k);
        load.trailing_cap = trailing.then_some(cap);
        load.last_depth_ctx = Some((k, cap, full_cap, full));
        k
    }

    pub fn plain(&mut self, active: u32, width: usize, seconds: f64) {
        let key = self.load_key(active);
        let load = self.loads.entry(key).or_default();
        load.probe_cap = None;
        load.probe_challenger = None;
        load.probe_suppressed = None;
        load.trailing_k = None;
        load.trailing_cap = None;
        load.last_depth_ctx = None;
        load.plain_slots += width as u64;
        if near_full(width, active) {
            load.rounds += 1;
            load.since_plain_full = 0;
            if self.empirical {
                load.plain.add(seconds / width as f64);
            }
        } else if width > 0 {
            load.partial_rounds += 1;
            load.since_plain_partial = 0;
            if self.empirical {
                load.partial_plain.add(seconds / width as f64);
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
        let full_cap = self.full_cap(active);
        let key = self.load_key(active);
        let load = self.loads.entry(key).or_default();
        let probe_cap = load.probe_cap.take();
        let probing_challenger = load.probe_challenger.take() == Some(k);
        let probe_suppressed_meta = load.probe_suppressed.take().filter(|&(pk, _, _)| pk == k);
        let is_trailing = load.trailing_k.take() == Some(k);
        let trailing_cap = load.trailing_cap.take();
        let depth_ctx = load.last_depth_ctx.take().filter(|&(dk, _, _, _)| dk == k);
        let is_near_full = near_full(width, active);
        let (req_cap, ctx_full_cap, width_cls) = depth_ctx
            .map(|(_, rc, fc, w)| (rc, fc, w))
            .unwrap_or((k, full_cap, is_near_full));

        let probing_suppressed =
            auto && !is_trailing && load.suppressed && probe_suppressed_meta.is_some();
        let probing_trailing_suppressed =
            auto && is_trailing && load.suppressed && probe_suppressed_meta.is_some();
        let immediate_probe = probing_suppressed || probing_trailing_suppressed;
        let per_slot_seconds = seconds / width as f64;

        // Track per-width baseline refresh debt independently.
        if is_near_full {
            load.since_plain_full = load.since_plain_full.saturating_add(1);
        } else {
            load.since_plain_partial = load.since_plain_partial.saturating_add(1);
        }

        // Update non-empirical per-(req_cap, width) shortened-depth counter.
        if !self.empirical && self.override_k.is_none() && !self.caps.contains_key(&active) {
            if k == req_cap {
                load.non_emp_short.insert((req_cap, width_cls), 0);
            } else {
                let e = load.non_emp_short.entry((req_cap, width_cls)).or_default();
                *e = e.saturating_add(1);
            }
        }

        let d = load.depths.entry(k).or_default();
        d.drafts += width as u64;
        if is_near_full {
            load.rounds += 1;
            if self.empirical {
                d.cost.add(per_slot_seconds);
            }
        } else {
            load.partial_rounds += 1;
            if self.empirical {
                d.partial_cost.add(per_slot_seconds);
            }
        }
        let sample = accepted as f64 / width as f64;
        let was_dead = low_for(d, width_cls) == LOW_LIMIT;
        let (acc_ema, cur_low) = if width_cls {
            (&mut d.accept, d.low)
        } else {
            (&mut d.partial_accept, d.partial_low)
        };
        if was_dead
            || immediate_probe
            || (probing_challenger && cur_low > 0 && acc_ema.samples <= 1)
        {
            *acc_ema = Ema::default();
        }
        if probing_challenger && acc_ema.samples > 0 && sample > acc_ema.value {
            // A challenger idle for REPROBE_INTERVAL+ rounds has a stale EMA: weight upward
            // jumps faster (alpha=0.5) so genuine workload shifts promote promptly, while
            // downward noisy draws retain smooth alpha=0.25 damping.
            acc_ema.value += 0.5 * (sample - acc_ema.value);
            acc_ema.samples += 1;
        } else {
            acc_ema.add(sample);
        }

        // Clear ONLY this observed depth's own debt in its own (full_cap, width_cls) class,
        // and advance unrelated candidates' debt independently (never wiped on recovery).
        let tile_pair = tile_primary_pair(self.is_dflash2, ctx_full_cap);
        if is_trailing {
            if let Some(tcap) = trailing_cap {
                if k == tcap {
                    if let Some(ts) = load.trailing_states.get_mut(&(tcap, width_cls)) {
                        ts.reprobe_rounds = 0;
                    }
                } else if auto
                    && !immediate_probe
                    && tile_pair.is_none()
                    && tcap >= 4
                    && k == tcap.div_ceil(2)
                    && load
                        .depths
                        .get(&tcap)
                        .is_some_and(|td| low_for(td, width_cls) == LOW_LIMIT)
                {
                    let ts = load.trailing_states.entry((tcap, width_cls)).or_default();
                    ts.reprobe_rounds = ts.reprobe_rounds.saturating_add(1);
                }
            }
        } else {
            load.idle_debt.insert((ctx_full_cap, width_cls, k), 0);
            if auto && !immediate_probe {
                if let Some((hi, lo)) = tile_pair {
                    let fb = tile_fallback_depth(hi);
                    let both_primaries_warmed = load.depths.get(&hi).is_some_and(has_warmed_cost)
                        && load.depths.get(&lo).is_some_and(has_warmed_cost);
                    if both_primaries_warmed {
                        for other in [hi, lo] {
                            if other != k {
                                let e = load
                                    .idle_debt
                                    .entry((ctx_full_cap, width_cls, other))
                                    .or_default();
                                *e = e.saturating_add(1);
                            }
                        }
                        let fb_seen = load.depths.get(&fb).is_some_and(has_warmed_cost);
                        if fb_seen && k != fb {
                            let e = load
                                .idle_debt
                                .entry((ctx_full_cap, width_cls, fb))
                                .or_default();
                            *e = e.saturating_add(1);
                        }
                    }
                } else if ctx_full_cap >= 4
                    && k == ctx_full_cap.div_ceil(2)
                    && load
                        .depths
                        .get(&ctx_full_cap)
                        .is_some_and(|fc| low_for(fc, width_cls) == LOW_LIMIT)
                {
                    let e = load
                        .idle_debt
                        .entry((ctx_full_cap, width_cls, ctx_full_cap))
                        .or_default();
                    *e = e.saturating_add(1);
                }
            }
        }

        // Automatic depths need a measured comparison before counting losses.
        // Probes during bucket suppression evaluate immediately using a width-compatible cost
        // and baseline so recovery never stalls behind cold-cost warmup or stale full-width costs.
        let minimum = if immediate_probe {
            let plain_base = if is_near_full {
                (load.plain.samples >= WARMUP && load.plain.value > 0.).then_some(load.plain.value)
            } else if load.partial_plain.samples >= WARMUP && load.partial_plain.value > 0. {
                Some(load.partial_plain.value)
            } else if load.plain.samples >= WARMUP && load.plain.value > 0. {
                Some(load.plain.value)
            } else {
                None
            };
            if let Some(plain_val) = plain_base {
                let d_ref = &load.depths[&k];
                let spec_cost = if is_near_full && d_ref.cost.samples > 0 {
                    d_ref.cost.value
                } else {
                    per_slot_seconds
                };
                spec_cost / plain_val - 1.
            } else {
                self.fallback
            }
        } else {
            let plain_ema = plain_for(load, is_near_full);
            let cost_ema = cost_for(&load.depths[&k], is_near_full);
            let accept_warming = auto
                && !probing_challenger
                && !was_dead
                && tile_pair.is_some()
                && accept_for(&load.depths[&k], width_cls).samples < WARMUP;
            if auto && (plain_ema.samples < WARMUP || cost_ema.samples < WARMUP || accept_warming) {
                return;
            }
            if let Some(value) = self.explicit {
                value
            } else if self.empirical
                && plain_ema.samples >= WARMUP
                && cost_ema.samples >= WARMUP
                && plain_ema.value > 0.
            {
                cost_ema.value / plain_ema.value - 1.
            } else {
                self.fallback
            }
        };

        let load = self.loads.get_mut(&key).unwrap();
        let d_val = accept_for(&load.depths[&k], width_cls).value;
        if d_val <= minimum {
            if probing_suppressed {
                let d = load.depths.get_mut(&k).unwrap();
                if width_cls {
                    d.low = LOW_LIMIT;
                    d.healthy_proven = false;
                } else {
                    d.partial_low = LOW_LIMIT;
                    d.partial_healthy_proven = false;
                }
                if let Some((_, p_state_cap, p_width)) = probe_suppressed_meta {
                    if let Some((hi, lo)) = tile_pair {
                        let pref = load
                            .preferred_k
                            .filter(|&pk| pk == hi || pk == lo)
                            .unwrap_or(hi);
                        let alt = if pref == hi { lo } else { hi };
                        let alt_untested = load
                            .depths
                            .get(&alt)
                            .is_none_or(|d| accept_for(d, p_width).samples == 0);
                        let cs = load.cap_states.entry((p_state_cap, p_width)).or_default();
                        cs.probe_state = match cs.probe_state {
                            0 => {
                                if alt_untested || alt == lo {
                                    2
                                } else {
                                    1
                                }
                            }
                            1 => 2,
                            2 => 3,
                            _ => 0,
                        };
                    } else if p_state_cap >= 4 {
                        let cs = load.cap_states.entry((p_state_cap, p_width)).or_default();
                        cs.probe_state = (cs.probe_state + 1) % 4;
                    }
                }
            } else if probing_trailing_suppressed {
                let d = load.depths.get_mut(&k).unwrap();
                if width_cls {
                    d.low = LOW_LIMIT;
                    d.healthy_proven = false;
                } else {
                    d.partial_low = LOW_LIMIT;
                    d.partial_healthy_proven = false;
                }
            } else if probing_challenger && !was_dead && sample > minimum {
                // Probe's own draw beat breakeven despite a stale low EMA: don't add a loss.
            } else {
                let d = load.depths.get_mut(&k).unwrap();
                let (low_ref, healthy_ref) = if width_cls {
                    (&mut d.low, &mut d.healthy_proven)
                } else {
                    (&mut d.partial_low, &mut d.partial_healthy_proven)
                };
                *low_ref = if probing_challenger && was_dead {
                    LOW_LIMIT
                } else {
                    (*low_ref + 1).min(LOW_LIMIT)
                };
                if *low_ref == LOW_LIMIT {
                    *healthy_ref = false;
                }
            }
        } else {
            {
                let d = load.depths.get_mut(&k).unwrap();
                if width_cls {
                    d.low = 0;
                    d.healthy_proven = true;
                } else {
                    d.partial_low = 0;
                    d.partial_healthy_proven = true;
                    if was_dead && d.low == LOW_LIMIT {
                        // A partial probe reviving a previously full-width-dead depth also
                        // clears the inherited full-width dead mark (e.g. partial recovery probe).
                        d.low = 0;
                    }
                }
                if immediate_probe && !is_near_full {
                    // Refresh partial_cost to the recovering probe timing so subsequent
                    // sustained partial-width rounds compare against current costs.
                    d.partial_cost = Ema {
                        samples: 1,
                        value: per_slot_seconds,
                    };
                }
            }
            if probing_suppressed {
                // Never clear unrelated depths' idle_debt on recovery: only an actual
                // eligible observation of a depth discharges its exploration debt.
                load.suppressed = false;
                load.skipped = 0;
                if let Some((_, p_state_cap, p_width)) = probe_suppressed_meta {
                    load.cap_states.remove(&(p_state_cap, p_width));
                }
                if let Some((hi, lo)) = tile_pair {
                    let fb = tile_fallback_depth(hi);
                    if k == hi || k == lo {
                        load.preferred_k = Some(k);
                        for reset_k in [hi, lo, fb] {
                            if let Some(rd) = load.depths.get_mut(&reset_k) {
                                if reset_k != k {
                                    if rd.low == LOW_LIMIT {
                                        rd.accept = Ema::default();
                                        rd.healthy_proven = false;
                                    }
                                    if rd.partial_low == LOW_LIMIT {
                                        rd.partial_accept = Ema::default();
                                        rd.partial_healthy_proven = false;
                                    }
                                }
                                rd.low = 0;
                                rd.partial_low = 0;
                            }
                        }
                    }
                } else if k == ctx_full_cap && k >= 4 {
                    if let Some(short_d) = load.depths.get_mut(&k.div_ceil(2)) {
                        short_d.low = 0;
                        short_d.partial_low = 0;
                    }
                }
            } else if probing_trailing_suppressed {
                // Trailing recovery marks THIS trailing depth healthy_proven (so subsequent
                // trailing calls run directly via is_proven_healthy) WITHOUT erasing full-cap
                // suppression state or full-cap recovery progress!
                if let Some((_, tcap, p_width)) = probe_suppressed_meta {
                    load.trailing_states.remove(&(tcap, p_width));
                }
            } else if let Some(cap) = probe_cap
                && d_val > minimum + 1.0
                && let Some(cap_d) = load.depths.get_mut(&cap)
            {
                cap_d.low = 0;
                cap_d.partial_low = 0;
            }
        }

        // Update learned GPU hardware preference for multi-K tile ladder.
        if auto
            && !is_trailing
            && !immediate_probe
            && let Some((hi, lo)) = tile_pair
            && (k == hi || k == lo)
        {
            let ready = load.depths.get(&hi).is_some_and(has_warmed_cost)
                && load.depths.get(&lo).is_some_and(has_warmed_cost);
            if ready {
                let hi_d = &load.depths[&hi];
                let lo_d = &load.depths[&lo];
                if accept_for(hi_d, width_cls).samples > 0
                    && accept_for(lo_d, width_cls).samples > 0
                {
                    let hi_profitable = low_for(hi_d, width_cls) == 0;
                    let lo_profitable = low_for(lo_d, width_cls) == 0;
                    let best = match (hi_profitable, lo_profitable) {
                        (true, false) => hi,
                        (false, true) => lo,
                        _ => {
                            if throughput(hi_d, width_cls) >= throughput(lo_d, width_cls) {
                                hi
                            } else {
                                lo
                            }
                        }
                    };
                    load.preferred_k = Some(best);
                }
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
            if l.partial_plain.samples > 0 {
                let _ = write!(
                    line,
                    " partial_plain_samples={} ema_partial_plain_us={:.2}",
                    l.partial_plain.samples,
                    l.partial_plain.value * 1e6
                );
            }
            if let Some(pk) = l.preferred_k {
                let _ = write!(line, " preferred_k={pk}");
            }
            for (&k, d) in &l.depths {
                let min_full = self.minimum_for((c, explicit, has_lora), k);
                let _ = write!(
                    line,
                    " k={k} draft={} spec_samples={} ema_spec_us={:.2} ema_accept={:.3} breakeven={:.3}",
                    d.drafts,
                    d.cost.samples,
                    d.cost.value * 1e6,
                    d.accept.value,
                    min_full
                );
                if d.partial_cost.samples > 0 {
                    let p_plain = if l.partial_plain.samples >= WARMUP && l.partial_plain.value > 0. {
                        Some(l.partial_plain.value)
                    } else if l.plain.samples >= WARMUP && l.plain.value > 0. {
                        Some(l.plain.value)
                    } else {
                        None
                    };
                    let min_partial = p_plain
                        .filter(|_| self.explicit.is_none() && self.empirical)
                        .map_or(self.explicit.unwrap_or(self.fallback), |pv| {
                            d.partial_cost.value / pv - 1.
                        });
                    let _ = write!(
                        line,
                        " partial_spec_samples={} ema_partial_spec_us={:.2} partial_breakeven={:.3}",
                        d.partial_cost.samples,
                        d.partial_cost.value * 1e6,
                        min_partial
                    );
                }
            }
        }
        eprintln!("{line}");
    }
}
// @end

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
            assert_eq!(AdaptiveDraftController::new(&p).row_budget, 256);
            let mut ds = Profile::load(include_str!(
                "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
            ))
            .unwrap();
            ds.draft_verify_row_budget = 256;
            assert_eq!(AdaptiveDraftController::new(&ds).row_budget, expected);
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
    fn native_dspark_measures_suppresses_and_recovers_each_load() {
        let p = Profile::load(include_str!(
            "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
        ))
        .unwrap();
        assert!(!skip_multi_ingest(&p));
        let mut c = AdaptiveDraftController::new(&p);
        assert_eq!(c.depth(9, 5, true), 0);
        for active in [1, 2, 3, 4, 8] {
            let width = active as usize;
            let plain = f64::from(active) * 0.001;
            c.select(active, None, false);
            // One accepted token cannot cover a round costing three decodes.
            for expected in [5, 0, 0, 0, 0, 5, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3] {
                let k = c.depth(active, 15, true);
                assert_eq!(k, expected);
                if k == 0 {
                    c.plain(active, width, plain);
                } else {
                    c.observe(active, k, width, active, plain * 3.);
                }
            }
            assert!((c.minimum(active, 5) - 2.).abs() < 1e-9);
            for _ in 1..PROBE_INTERVAL {
                assert_eq!(c.depth(active, 5, true), 0);
                c.plain(active, width, plain);
            }
            assert_eq!(c.depth(active, 5, true), 5);
            c.observe(active, 5, width, active * 5, plain * 3.);
            assert_eq!(c.depth(active, 5, true), 5);
        }
        assert_eq!(c.loads.len(), 5);
        for active in 5..8 {
            assert_eq!(c.load_key(active), c.load_key(8));
        }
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
        c.max_k = 7;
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

    fn dflash2_universal_profile() -> Profile {
        let mut p = profile();
        p.draft = "dflash2".into();
        p.draft_max_k = 15;
        p.draft_verify_row_budget = 64;
        p.draft_auto_max_active = 4;
        p
    }

    #[test]
    fn multi_k_mid_gpu_picks_k7_even_when_k15_beats_plain() {
        // RTX 3060 FITQ 2.0 CODE profile:
        // plain = 22ms (45.5 tok/s)
        // k=15  = 60ms, accept=3.5 -> 75.0 tok/s (beats plain!)
        // k=7   = 28ms, accept=2.4 -> 121.4 tok/s (much faster than k=15!)
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        let mut picked = Vec::new();
        for step in 0..80 {
            let k = c.depth(1, 15, true);
            picked.push(k);
            match k {
                0 => c.plain(1, 1, 0.022),
                15 => c.observe(1, 15, 1, if step % 2 == 0 { 4 } else { 3 }, 0.060),
                7 => c.observe(1, 7, 1, if step % 5 < 2 { 3 } else { 2 }, 0.028),
                _ => panic!("unexpected k={k}"),
            }
        }
        // After cold discovery (12 steps), steady state must overwhelmingly pick k=7.
        let steady = &picked[15..];
        let k7_count = steady.iter().filter(|&&k| k == 7).count();
        let k15_count = steady.iter().filter(|&&k| k == 15).count();
        assert!(k7_count >= 55, "expected k=7 dominance on mid GPU, got k7={k7_count} k15={k15_count} seq={picked:?}");
        assert!(k15_count <= 3, "expected minimal k=15 probes, got k15={k15_count}");
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));
    }

    #[test]
    fn multi_k_fast_gpu_picks_k15_over_k7() {
        // RTX 5080 / A100 profile:
        // plain = 12ms (83.3 tok/s)
        // k=15  = 22ms, accept=5.0 -> 272.7 tok/s (wins!)
        // k=7   = 19ms, accept=3.0 -> 210.5 tok/s
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        let mut picked = Vec::new();
        for _ in 0..80 {
            let k = c.depth(1, 15, true);
            picked.push(k);
            match k {
                0 => c.plain(1, 1, 0.012),
                15 => c.observe(1, 15, 1, 5, 0.022),
                7 => c.observe(1, 7, 1, 3, 0.019),
                _ => panic!("unexpected k={k}"),
            }
        }
        let steady = &picked[15..];
        let k15_count = steady.iter().filter(|&&k| k == 15).count();
        let k7_count = steady.iter().filter(|&&k| k == 7).count();
        assert!(k15_count >= 55, "expected k=15 dominance on fast GPU, got k15={k15_count} k7={k7_count} seq={picked:?}");
        assert!(k7_count <= 3, "expected minimal k=7 probes, got k7={k7_count}");
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15));
    }

    #[test]
    fn multi_k_new_request_reuses_gpu_costs_and_preferred_k() {
        // Request 1 discovers k=7 wins on RTX 3060 KO prose (plain=22ms, k15=62ms acc=1.5, k7=28ms acc=1.5).
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(100), false);
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.022),
                15 => c.observe(1, 15, 1, 2, 0.062),
                7 => c.observe(1, 7, 1, 2, 0.028),
                _ => panic!("unexpected k={k}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));

        // Request 2 must start immediately on k=7 with zero wasted slow k=15 steps.
        c.select(1, Some(101), false);
        let mut req2 = Vec::new();
        for _ in 0..20 {
            let k = c.depth(1, 15, true);
            req2.push(k);
            match k {
                0 => c.plain(1, 1, 0.022),
                7 => c.observe(1, 7, 1, 2, 0.028),
                other => panic!("unexpected k={other} on warm 3060 request 2: {req2:?}"),
            }
        }
        assert!(req2.iter().filter(|&&k| k == 7).count() >= 19);
    }

    #[test]
    fn multi_k_workload_shift_switches_dynamically() {
        // Fast GPU starts on high-accept code (k=15 wins), then shifts to low-accept prose
        // where k=15 barely beats plain while k=7 is faster, then shifts back to boilerplate code.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.012),
                15 => c.observe(1, 15, 1, 6, 0.026),
                7 => c.observe(1, 7, 1, 3, 0.018),
                _ => panic!("unexpected k={k}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15));

        // New request with low acceptance (accept=2 on both k=15 and k=7): k=7 (3/18ms=167) > k=15 (3/26ms=115).
        c.select(1, Some(2), false);
        let mut prose_ks = Vec::new();
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            prose_ks.push(k);
            match k {
                0 => c.plain(1, 1, 0.012),
                15 => c.observe(1, 15, 1, 2, 0.026),
                7 => c.observe(1, 7, 1, 2, 0.018),
                _ => panic!("unexpected k={k}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7), "prose_ks={prose_ks:?}");

        // Next request is boilerplate code (accept=6 on k=7, accept=12 on k=15): fast-shift must promote k=15!
        c.select(1, Some(3), false);
        let mut code_ks = Vec::new();
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            code_ks.push(k);
            match k {
                0 => c.plain(1, 1, 0.012),
                15 => c.observe(1, 15, 1, 12, 0.026),
                7 => c.observe(1, 7, 1, 6, 0.018),
                _ => panic!("unexpected k={k}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15), "code_ks={code_ks:?}");
    }

    #[test]
    fn multi_k_falls_back_to_tile_aligned_k3_then_plain_and_recovers() {
        // Very noisy text where k=15 and k=7 both lose to plain, k=3 also loses -> suppress -> recover at preferred k=7.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        let mut saw_k3 = false;
        let mut saw_k8 = false;
        let mut suppressed_count = 0;
        for _ in 0..60 {
            let k = c.depth(1, 15, true);
            if k == 3 {
                saw_k3 = true;
            }
            if k == 8 {
                saw_k8 = true;
            }
            match k {
                0 => {
                    if c.loads[&c.load_key(1)].suppressed {
                        suppressed_count += 1;
                    }
                    c.plain(1, 1, 0.022);
                }
                15 => c.observe(1, 15, 1, 0, 0.062),
                7 => c.observe(1, 7, 1, 0, 0.032),
                3 => c.observe(1, 3, 1, 0, 0.026),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(saw_k3, "expected tile-aligned k=3 fallback");
        assert!(!saw_k8, "must never emit unaligned k=8 (M=9 rows)");
        assert!(suppressed_count >= 10, "expected bucket suppression after k=3 fails");
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));

        // Drive until recovery probe (must probe preferred k=7 on this GPU) and succeed!
        let mut recovered = false;
        for _ in 0..=PROBE_INTERVAL {
            let k = c.depth(1, 15, true);
            if k == 0 {
                c.plain(1, 1, 0.022);
            } else {
                assert_eq!(k, 7, "recovery probe must use hardware-preferred k=7");
                c.observe(1, 7, 1, 3, 0.032);
                recovered = true;
                break;
            }
        }
        assert!(recovered);
        assert!(!c.loads[&c.load_key(1)].suppressed);
        assert_eq!(c.depth(1, 15, true), 7);
    }

    #[test]
    fn multi_k_trailing_caps_clamp_to_preferred_tile_and_ignore_cold_start_dip() {
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.024),
                15 => c.observe(1, 15, 1, 2, 0.055),
                7 => c.observe(1, 7, 1, 2, 0.032),
                _ => panic!("unexpected k={k}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));

        // Trailing caps 14..8 near max_tokens must clamp to k=7 (never climb into slow 2-tile k=8..14).
        for rem in [14, 13, 12, 11, 10, 9, 8, 7] {
            assert_eq!(c.depth(1, rem, true), 7, "rem={rem}");
        }
        for rem in [6, 4, 2, 1] {
            assert_eq!(c.depth(1, rem, true), rem, "rem={rem}");
        }

        // Request 2 starts with 2 hard boundary tokens (0, 0) then recovers (1, 2): must NOT suppress k=7 or jump to k=15!
        c.select(1, Some(2), false);
        for acc in [0, 0, 1, 2, 2, 2] {
            let k = c.depth(1, 15, true);
            if k == 0 {
                c.plain(1, 1, 0.024);
            } else {
                assert_eq!(k, 7, "must stay on k=7 during cold-start dip");
                c.observe(1, 7, 1, acc, 0.032);
            }
        }
        assert!(!c.loads[&c.load_key(1)].suppressed);
    }
    #[test]
    fn multi_k_single_zero_challenger_probe_preserves_ema_and_never_locks_k3() {
        // Reproduces live RTX 3060 FITQ 2.0 bug (hi_cost/lo_cost = 42/35.5 = 1.18 > 1.15):
        // Part A: Same-request warmed lo EMA=2.0 hit by a single 0-accept challenger probe
        // must blend smoothly to 1.5 (not wipe to 0) and keep lo.low == 0.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..30 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 3, 0.042),
                7 => c.observe(1, 7, 1, 2, 0.0355),
                other => panic!("unexpected k={other} during warmup"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15));
        assert!((c.loads[&c.load_key(1)].depths[&7].accept.value - 2.0).abs() < 1e-9);
        // Advance until periodic k=7 challenger probe on the SAME request and feed 0.
        let mut probed_same_req = false;
        for _ in 0..40 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 3, 0.042),
                7 => {
                    c.observe(1, 7, 1, 0, 0.0355);
                    probed_same_req = true;
                    break;
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(probed_same_req, "expected same-request periodic k=7 probe");
        let lo_after = &c.loads[&c.load_key(1)].depths[&7];
        assert!((lo_after.accept.value - 1.5).abs() < 1e-9, "got {}", lo_after.accept.value);
        assert_eq!(lo_after.low, 0);

        // Part B: New request starts on preferred k=15; cold k=7 challenger draws 0.
        // Must increment lo.low to 1 (not LOW_LIMIT) and never drop profitable k=15 into k=3.
        c.select(1, Some(2), false);
        let mut saw_k7_probe = false;
        let mut k15_after_probe = 0;
        for _ in 0..100 {
            let k = c.depth(1, 15, true);
            assert_ne!(k, 3, "single noisy k=7 probe must NEVER drop profitable k=15 into k=3");
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => {
                    if saw_k7_probe {
                        k15_after_probe += 1;
                    }
                    c.observe(1, 15, 1, 3, 0.042);
                }
                7 => {
                    if !saw_k7_probe {
                        saw_k7_probe = true;
                        c.observe(1, 7, 1, 0, 0.0355);
                        assert_eq!(c.loads[&c.load_key(1)].depths[&7].low, 1);
                    } else {
                        c.observe(1, 7, 1, 1, 0.0355);
                    }
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(saw_k7_probe && k15_after_probe >= 50);
    }

    #[test]
    fn multi_k_retains_live_hi_with_single_loss_and_recovers_from_both_dead_k3() {
        // P1-1 regression: hi has 1 loss (low=1, still alive) when lo dies (low=LOW_LIMIT).
        // Must retain hi (preserving LOW_LIMIT hysteresis) so hi can recover to 100 tok/s.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..14 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 0, 0.040),
                7 => c.observe(1, 7, 1, 0, 0.0355),
                3 => c.observe(1, 3, 1, 1, 0.032),
                other => panic!("unexpected k={other}"),
            }
        }
        let key = c.load_key(1);
        assert_eq!(c.loads[&key].depths[&15].low, 1);
        assert_eq!(c.loads[&key].depths[&7].low, LOW_LIMIT);
        let mut hi_recovered = 0;
        for _ in 0..60 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => {
                    hi_recovered += 1;
                    c.observe(1, 15, 1, 3, 0.040);
                }
                7 => c.observe(1, 7, 1, 0, 0.0355),
                3 => c.observe(1, 3, 1, 1, 0.032),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(hi_recovered >= 45, "live hi with low=1 must recover, got hi_recovered={hi_recovered}");
        assert_eq!(c.loads[&key].depths[&15].low, 0);

        // Both-dead k=3 recovery (explicitly assert BOTH hi.low == LOW_LIMIT && lo.low == LOW_LIMIT):
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        c2.select(1, Some(1), false);
        for _ in 0..30 {
            let k = c2.depth(1, 15, true);
            match k {
                0 => c2.plain(1, 1, 0.035),
                15 => c2.observe(1, 15, 1, 0, 0.042),
                7 => c2.observe(1, 7, 1, 0, 0.0355),
                3 => {
                    c2.observe(1, 3, 1, 1, 0.032);
                    break;
                }
                other => panic!("unexpected k={other}"),
            }
        }
        let k2 = c2.load_key(1);
        assert_eq!(c2.loads[&k2].depths[&15].low, LOW_LIMIT, "hi must be dead before k=3 recovery");
        assert_eq!(c2.loads[&k2].depths[&7].low, LOW_LIMIT, "lo must be dead before k=3 recovery");
        // Now normal text resumes (k=7 gets 3 acc = 112.7 tok/s > k=3's 62.5 tok/s).
        let mut k3_steps = 0;
        let mut k7_steps = 0;
        for _ in 0..80 {
            let k = c2.depth(1, 15, true);
            match k {
                0 => c2.plain(1, 1, 0.035),
                3 => {
                    k3_steps += 1;
                    c2.observe(1, 3, 1, 1, 0.032);
                }
                7 => {
                    k7_steps += 1;
                    c2.observe(1, 7, 1, 3, 0.0355);
                }
                15 => c2.observe(1, 15, 1, 3, 0.042),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k3_steps > 0 && k3_steps <= 35, "expected bounded k=3, got {k3_steps}");
        assert!(k7_steps >= 20, "expected escape from k=3 to k=7, got {k7_steps}");
    }

    #[test]
    fn multi_k_faster_k3_stays_incumbent_over_slower_profitable_primary() {
        // P1-2 regression: plain=35ms (28.6), k=15=66ms acc=1 (30.3), k=7=55ms acc=1 (36.4),
        // k=3=32ms acc=1 (62.5 tok/s). Even after a k=7 probe beats plain, k=3 must remain
        // incumbent until a primary depth actually beats k=3's throughput.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        // Hard passage kills both k=15 and k=7, enters k=3.
        for _ in 0..30 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 0, 0.066),
                7 => c.observe(1, 7, 1, 0, 0.055),
                3 => c.observe(1, 3, 1, 1, 0.032),
                other => panic!("unexpected k={other}"),
            }
        }
        // Now k=7 and k=15 both beat plain (acc=1) but are much slower than k=3 (62.5 tok/s).
        let mut k3_count = 0;
        let mut primary_count = 0;
        for _ in 0..120 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                3 => {
                    k3_count += 1;
                    c.observe(1, 3, 1, 1, 0.032);
                }
                7 => {
                    primary_count += 1;
                    c.observe(1, 7, 1, 1, 0.055);
                }
                15 => {
                    primary_count += 1;
                    c.observe(1, 15, 1, 1, 0.066);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k3_count >= 100, "faster k=3 must remain incumbent, got k3={k3_count} primary={primary_count}");
        assert!(primary_count >= 2 && primary_count <= 6, "expected periodic probes only, got {primary_count}");

        // Once k=7 jumps to acc=4 (5/55ms = 90.9 tok/s > 62.5), k=7 must take over!
        let mut promoted_k7 = 0;
        for _ in 0..80 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                3 => c.observe(1, 3, 1, 1, 0.032),
                7 => {
                    promoted_k7 += 1;
                    c.observe(1, 7, 1, 4, 0.055);
                }
                15 => c.observe(1, 15, 1, 1, 0.066),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(promoted_k7 >= 30, "k=7 at 90.9 tok/s must displace 62.5 tok/s k=3, got {promoted_k7}");
    }

    #[test]
    fn multi_k_partial_width_fallback_and_stale_preferred_lo_discover_hi() {
        // P1-3 regression: partial-width k=3 rounds (fb.cost.samples == 0) must still decrement
        // challenger_countdown and trigger primary re-probe within REPROBE_INTERVAL rounds.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..30 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 0, 0.084),
                7 => c.observe(2, 7, 2, 0, 0.071),
                3 => break,
                other => panic!("unexpected k={other}"),
            }
        }
        let mut saw_probe = false;
        for _ in 0..40 {
            let k = c.depth(2, 15, false);
            match k {
                0 => c.plain(2, 1, 0.035),
                3 => c.observe(2, 3, 1, 1, 0.032), // partial width=1 < active=2 -> cost.samples stays 0!
                7 | 15 => {
                    saw_probe = true;
                    c.observe(2, k, 1, 3, 0.035);
                    break;
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(saw_probe, "partial-width k=3 must not freeze primary re-probing");

        // P1-4 regression: preferred_k=7 dies on new request while hi=15 is untested;
        // both fallback alternating probes and suppressed recovery rotation must evaluate hi=15.
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        c2.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c2.depth(1, 15, true);
            match k {
                0 => c2.plain(1, 1, 0.035),
                15 => c2.observe(1, 15, 1, 2, 0.045),
                7 => c2.observe(1, 7, 1, 2, 0.0355),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c2.loads[&c2.load_key(1)].preferred_k, Some(7));
        // Request 2: k=7 and k=3 both lose, while k=15 is profitable (accept=4).
        c2.select(1, Some(2), false);
        let mut hi_hits = 0;
        for _ in 0..160 {
            let k = c2.depth(1, 15, true);
            match k {
                0 => c2.plain(1, 1, 0.035),
                7 => c2.observe(1, 7, 1, 0, 0.0355),
                3 => c2.observe(1, 3, 1, 0, 0.040),
                15 => {
                    hi_hits += 1;
                    c2.observe(1, 15, 1, 4, 0.045);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(hi_hits >= 30, "suppressed recovery rotation must discover profitable untested hi=15, got {hi_hits}");
    }

    #[test]
    fn multi_k_retains_live_hi_at_low_two_and_alternating_fb_probes_both_primaries() {
        // Explicit hi.low == 2 retention when lo is dead (hi stays incumbent until LOW_LIMIT).
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..14 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 0, 0.040),
                7 => c.observe(1, 7, 1, 0, 0.0355),
                3 => c.observe(1, 3, 1, 1, 0.032),
                other => panic!("unexpected k={other}"),
            }
        }
        let key = c.load_key(1);
        assert_eq!(c.loads[&key].depths[&15].low, 1);
        assert_eq!(c.loads[&key].depths[&7].low, LOW_LIMIT);
        // Feed one more loss to hi -> hi.low == 2 (still < LOW_LIMIT = 3); must STILL select hi=15!
        assert_eq!(c.depth(1, 15, true), 15);
        c.observe(1, 15, 1, 0, 0.040);
        assert_eq!(c.loads[&key].depths[&15].low, 2);
        assert_eq!(c.depth(1, 15, true), 15, "hi at low==2 must remain incumbent before LOW_LIMIT");
        c.observe(1, 15, 1, 3, 0.040);
        assert_eq!(c.loads[&key].depths[&15].low, 0);

        // Fallback alternation (fb_probe_hi): k=3 stays profitable while k=7 is dead and k=15 is untested.
        // Must visit BOTH lo=7 and hi=15 within ~70 fallback rounds and discover profitable hi=15.
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        c2.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c2.depth(1, 15, true);
            match k {
                0 => c2.plain(1, 1, 0.035),
                15 => c2.observe(1, 15, 1, 2, 0.045),
                7 => c2.observe(1, 7, 1, 2, 0.0355),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c2.loads[&c2.load_key(1)].preferred_k, Some(7));
        c2.select(1, Some(2), false);
        let mut probed_lo_from_fb = false;
        let mut discovered_hi = 0;
        let mut entered_fb = false;
        for _ in 0..100 {
            let k = c2.depth(1, 15, true);
            match k {
                0 => c2.plain(1, 1, 0.035),
                7 => {
                    if entered_fb {
                        probed_lo_from_fb = true;
                    }
                    c2.observe(1, 7, 1, 0, 0.0355);
                }
                3 => {
                    entered_fb = true;
                    c2.observe(1, 3, 1, 1, 0.032);
                }
                15 => {
                    discovered_hi += 1;
                    c2.observe(1, 15, 1, 4, 0.045);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(entered_fb && probed_lo_from_fb, "fallback must probe lo first before rotating to hi");
        assert!(discovered_hi >= 15, "fb_probe_hi alternation must discover untested profitable hi=15, got {discovered_hi}");
    }

    #[test]
    fn multi_k_interleaved_trailing_caps_never_block_fallback_recovery() {
        // Round 2 P1-1 Part A: Both primaries dead; alternating cap=15 (k=3, acc=1) and
        // trailing cap=7 (k=7, acc=3) at partial width=1 must revive lo=7 immediately.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..30 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 0, 0.084),
                7 => c.observe(2, 7, 2, 0, 0.071),
                3 => {
                    c.observe(2, 3, 2, 2, 0.064);
                    break;
                }
                other => panic!("unexpected k={other}"),
            }
        }
        let key = c.load_key(2);
        assert_eq!(c.loads[&key].depths[&15].low, LOW_LIMIT);
        assert_eq!(c.loads[&key].depths[&7].low, LOW_LIMIT);

        let mut recovered_cap15 = false;
        for _ in 0..64 {
            let k15 = c.depth(2, 15, false);
            if k15 == 7 || k15 == 15 {
                recovered_cap15 = true;
                c.observe(2, k15, 1, 3, 0.0355);
                break;
            }
            assert_eq!(k15, 3);
            c.observe(2, 3, 1, 1, 0.032);

            let k7 = c.depth(2, 7, false);
            if k7 == 0 {
                c.plain(2, 1, 0.035);
            } else {
                assert_eq!(k7, 7);
                c.observe(2, 7, 1, 3, 0.0355);
            }
        }
        assert!(recovered_cap15, "profitable trailing cap=7 must revive dead lo=7");
        assert_eq!(c.loads[&key].depths[&7].low, 0);

        // Round 2 P1-1 Part B: Unprofitable trailing cap=7 (acc=0) interleaved with cap=15 (k=3)
        // must NOT rearm an expired challenger_countdown; cap=15 must still probe and recover hi=15.
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..30 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                15 => c2.observe(2, 15, 2, 0, 0.084),
                7 => c2.observe(2, 7, 2, 0, 0.071),
                3 => {
                    c2.observe(2, 3, 2, 2, 0.064);
                    break;
                }
                other => panic!("unexpected k={other}"),
            }
        }
        let mut recovered_hi = false;
        for _ in 0..100 {
            let k15 = c2.depth(2, 15, false);
            match k15 {
                0 => c2.plain(2, 1, 0.035),
                3 => c2.observe(2, 3, 1, 1, 0.032),
                7 => c2.observe(2, 7, 1, 0, 0.0355),
                15 => {
                    c2.observe(2, 15, 1, 4, 0.042);
                    recovered_hi = true;
                    break;
                }
                other => panic!("unexpected k={other}"),
            }
            let k7 = c2.depth(2, 7, false);
            if k7 == 0 {
                c2.plain(2, 1, 0.035);
            } else {
                assert_eq!(k7, 7);
                c2.observe(2, 7, 1, 0, 0.0355);
            }
        }
        assert!(recovered_hi, "unprofitable trailing cap=7 must never reset fallback countdown or block hi=15 recovery");
    }

    #[test]
    fn legacy_ladder_intermediate_trailing_caps_never_suppress_healthy_full_cap() {
        // Round 2 P1-2 regression: DFlash-2 active=32, row_budget=256 -> full_cap=7 (legacy ladder).
        // Repeated failing trailing caps [4, 3, 2, 1] must never suppress healthy full-cap k=7.
        let mut p = dflash2_universal_profile();
        p.draft_verify_row_budget = 256;
        p.draft_auto_max_active = 64;
        let mut c = AdaptiveDraftController::new(&p);
        for _ in 0..16 {
            let k = c.depth(32, 7, true);
            match k {
                0 => c.plain(32, 32, 32.0 * 0.035),
                7 => c.observe(32, 7, 32, 32 * 3, 32.0 * 0.0355),
                other => panic!("unexpected k={other} during warmup"),
            }
        }
        let key = c.load_key(32);
        assert_eq!(c.loads[&key].depths[&7].low, 0);
        assert!(!c.loads[&key].suppressed);

        // Run 12 failing trailing sequences [4, 3, 2, 1] at full width to kill depths 4 and 2.
        for _ in 0..12 {
            for cap in [4u32, 3, 2, 1] {
                let k = c.depth(32, cap, true);
                if k == 0 {
                    c.plain(32, 32, 32.0 * 0.035);
                } else {
                    c.observe(32, k, 32, 0, 32.0 * 0.040);
                }
            }
        }
        assert!(!c.loads[&key].suppressed, "failing trailing caps < full_cap must never suppress full bucket");
        assert_eq!(c.loads[&key].depths[&7].low, 0);
        // Trailing cap=4 now skips itself cleanly (0), while full-cap k=7 stays active!
        assert_eq!(c.depth(32, 4, true), 0);
        assert!(!c.loads[&key].suppressed);
        let mut full_k7_hits = 0;
        for _ in 0..10 {
            let k = c.depth(32, 7, true);
            if k == 0 {
                c.plain(32, 32, 32.0 * 0.035);
            } else {
                assert_eq!(k, 7);
                full_k7_hits += 1;
                c.observe(32, 7, 32, 32 * 3, 32.0 * 0.0355);
            }
        }
        assert!(full_k7_hits >= 9, "healthy full-cap k=7 must remain active, got {full_k7_hits}");
    }

    #[test]
    fn suppressed_alternate_recovery_updates_preferred_k_across_requests_and_rotates_cheaper_lo() {
        // Round 2 P1-3 regression: Request 1 sets preferred_k=Some(7). Request 2 suppresses and
        // recovers via alt=15 with accept=10 (where lo_plausible is false). preferred_k must
        // update to Some(15) and persist across subsequent requests without re-suppressing.
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 2, 0.045),
                7 => c.observe(1, 7, 1, 2, 0.0355),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));

        c.select(1, Some(2), false);
        let mut hi_hits_req2 = 0;
        for _ in 0..200 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                7 => c.observe(1, 7, 1, 0, 0.0355),
                3 => c.observe(1, 3, 1, 0, 0.040),
                15 => {
                    hi_hits_req2 += 1;
                    c.observe(1, 15, 1, 10, 0.045);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(hi_hits_req2 >= 80, "expected alt hi=15 recovery, got {hi_hits_req2}");
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15), "recovered alt must replace dead preferred_k");

        // Subsequent requests must start directly on k=15 with zero suppression,
        // allowing at most bounded liveness probes of k=7 every MAX_IDLE_ROUNDS=128 rounds.
        let mut req_k15_total = 0;
        let mut req_k7_probes = 0;
        let mut req_k3_probes = 0;
        for req in 3..=6 {
            c.select(1, Some(req), false);
            for step in 0..32 {
                let k = c.depth(1, 15, true);
                assert!(!c.loads[&c.load_key(1)].suppressed, "req {req} must not re-suppress");
                if step == 0 {
                    assert_eq!(k, 15, "req {req} must start immediately on preferred k=15");
                }
                match k {
                    0 => c.plain(1, 1, 0.035),
                    15 => {
                        req_k15_total += 1;
                        c.observe(1, 15, 1, 10, 0.045);
                    }
                    7 => {
                        req_k7_probes += 1;
                        c.observe(1, 7, 1, 0, 0.0355);
                    }
                    3 => {
                        req_k3_probes += 1;
                        c.observe(1, 3, 1, 0, 0.040);
                    }
                    other => panic!("req {req} unexpectedly picked k={other}"),
                }
            }
        }
        assert!(
            req_k15_total >= 115 && req_k7_probes <= 2 && req_k3_probes <= 2,
            "got k15={req_k15_total} k7={req_k7_probes} k3={req_k3_probes}"
        );

        // Opus P2-1 + Astra P2-1 regression: at C=2 with both primaries sampled and
        // preferred_k=15 STILL preferred at suppression, Probe 1 must test k=15 (and fail),
        // advancing suppressed_probe_state=2, then Probe 2 must rotate to cheaper lo=7 and recover!
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..30 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                15 => c2.observe(2, 15, 2, 2, 0.132), // 66ms/slot, acc=1.0 > 0.886 -> hi wins
                7 => c2.observe(2, 7, 2, 0, 0.110),   // 55ms/slot, acc=0 -> lo dies while hi lives
                3 => c2.observe(2, 3, 2, 0, 0.080),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c2.loads[&c2.load_key(2)].preferred_k, Some(15));
        // Now kill hi=15 and fb=3 while lo=7 is already dead so preferred_k remains Some(15) at suppression!
        for _ in 0..40 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => {
                    c2.plain(2, 2, 0.070);
                    if c2.loads[&c2.load_key(2)].suppressed {
                        break;
                    }
                }
                15 => c2.observe(2, 15, 2, 0, 0.132),
                7 => c2.observe(2, 7, 2, 0, 0.110),
                3 => c2.observe(2, 3, 2, 0, 0.080),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(c2.loads[&c2.load_key(2)].suppressed);
        assert_eq!(c2.loads[&c2.load_key(2)].preferred_k, Some(15), "preferred_k must still be 15 at suppression");
        // Probe 1 must try preferred k=15 and fail (0.5/slot < 0.886); Probe 2 must rotate to k=7 (1.0/slot > 0.571).
        let mut saw_failed_k15_probe = false;
        let mut lo_recovered = false;
        for _ in 0..100 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                15 => {
                    assert!(!saw_failed_k15_probe, "must rotate to k=7 after first failed k=15 probe");
                    saw_failed_k15_probe = true;
                    c2.observe(2, 15, 2, 1, 0.132); // 0.5/slot < 0.886
                    assert_eq!(c2.loads[&c2.load_key(2)].cap_states[&(15, true)].probe_state, 2);
                }
                7 => {
                    assert!(saw_failed_k15_probe, "must probe preferred k=15 before rotating to k=7");
                    c2.observe(2, 7, 2, 2, 0.110); // 1.0/slot > 0.571
                    if !c2.loads[&c2.load_key(2)].suppressed {
                        lo_recovered = true;
                        break;
                    }
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(saw_failed_k15_probe && lo_recovered, "suppressed recovery must fail k=15 then rotate to lo=7");
        assert_eq!(c2.loads[&c2.load_key(2)].preferred_k, Some(7));
    }

    #[test]
    fn v4_p1_1_fallback_recovers_after_noisy_loss_and_from_suppression() {
        // Repro A: k=3 is fastest (30.77 tok/s vs k=7 29.41 & k=15 28.99), gets one noisy 0 -> low=1.
        // Bounded challenger rotation must re-probe k=3 and let it reclaim incumbency!
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..40 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 0, 0.138),
                7 => c.observe(2, 7, 2, 0, 0.136),
                3 => c.observe(2, 3, 2, 2, 0.130),
                other => panic!("unexpected k={other}"),
            }
        }
        let mut injected_noisy_zero = false;
        for _ in 0..160 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 2, 0.138),
                7 => c.observe(2, 7, 2, 2, 0.136),
                3 => {
                    let key = c.load_key(2);
                    let both_alive = c.loads[&key].depths[&15].low == 0
                        && c.loads[&key].depths[&7].low == 0;
                    if both_alive && !injected_noisy_zero {
                        injected_noisy_zero = true;
                        c.observe(2, 3, 2, 0, 0.130);
                        break;
                    }
                    c.observe(2, 3, 2, 2, 0.130);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(injected_noisy_zero);
        assert_eq!(c.loads[&c.load_key(2)].depths[&3].low, 1);

        let mut k3_hits = 0;
        for _ in 0..400 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 2, 0.138),
                7 => c.observe(2, 7, 2, 2, 0.136),
                3 => {
                    k3_hits += 1;
                    c.observe(2, 3, 2, 2, 0.130);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k3_hits >= 100, "profitable k=3 must recover after noisy loss, got k3_hits={k3_hits}");

        // Repro B: suppressed fallback starvation — only k=3 (40ms, acc=1) is profitable while
        // k=15 (90ms, acc=1) and k=7 (80ms, acc=1) both lose to plain (35ms).
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..50 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => {
                    c2.plain(2, 2, 0.070);
                    if c2.loads[&c2.load_key(2)].suppressed {
                        break;
                    }
                }
                15 => c2.observe(2, 15, 2, 0, 0.180),
                7 => c2.observe(2, 7, 2, 0, 0.160),
                3 => c2.observe(2, 3, 2, 0, 0.080),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(c2.loads[&c2.load_key(2)].suppressed);
        let mut k3_recovered_hits = 0;
        for _ in 0..300 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                15 => c2.observe(2, 15, 2, 2, 0.180),
                7 => c2.observe(2, 7, 2, 2, 0.160),
                3 => {
                    k3_recovered_hits += 1;
                    c2.observe(2, 3, 2, 2, 0.080);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(!c2.loads[&c2.load_key(2)].suppressed, "suppressed recovery must rotate to profitable k=3");
        assert!(k3_recovered_hits >= 100, "expected sustained k=3 execution after recovery, got {k3_recovered_hits}");
    }

    #[test]
    fn v4_p1_2_and_p1_3_partial_width_cold_start_and_suppressed_stale_cost_recovery() {
        // P1-2 Variant 1: Cold partial-width start (C=2, width=1, full=false).
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        let mut k7_hits = 0;
        let mut plain_hits = 0;
        for _ in 0..60 {
            let k = c.depth(2, 15, false);
            match k {
                0 => {
                    plain_hits += 1;
                    c.plain(2, 1, 0.035);
                }
                15 => c.observe(2, 15, 1, 0, 0.066),
                7 => {
                    k7_hits += 1;
                    c.observe(2, 7, 1, 3, 0.055);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(plain_hits >= 4, "partial-width cold start must acquire plain baseline");
        assert!(k7_hits >= 30, "partial-width cold start must not lock on k=15, got k7_hits={k7_hits}");

        // P1-2 Variant 2: Cold near-full partial-width start (C=4, width=3, full=false).
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        let mut plain2 = 0;
        let mut k7_hits2 = 0;
        for _ in 0..60 {
            let k = c2.depth(4, 15, false);
            match k {
                0 => {
                    plain2 += 1;
                    c2.plain(4, 3, 3.0 * 0.035);
                }
                15 => c2.observe(4, 15, 3, 0, 3.0 * 0.066),
                7 => {
                    k7_hits2 += 1;
                    c2.observe(4, 7, 3, 9, 3.0 * 0.055);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(plain2 >= 4 && k7_hits2 >= 30, "C=4 width=3 cold start must warm baseline and pick k=7");

        // P1-3: Suppressed at full width (k=15 100ms, k=7 85ms), then sustained width=1
        // where actual costs drop to 65ms/55ms and acc=1 beats width-compatible breakeven!
        let mut c3 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..50 {
            let k = c3.depth(2, 15, true);
            match k {
                0 => {
                    c3.plain(2, 2, 0.070);
                    if c3.loads[&c3.load_key(2)].suppressed {
                        break;
                    }
                }
                15 => c3.observe(2, 15, 2, 0, 0.200),
                7 => c3.observe(2, 7, 2, 0, 0.170),
                3 => c3.observe(2, 3, 2, 0, 0.150),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(c3.loads[&c3.load_key(2)].suppressed);
        let mut recovered_partial_drafts = 0;
        for _ in 0..200 {
            let k = c3.depth(2, 15, false);
            match k {
                0 => c3.plain(2, 1, 0.035),
                15 => {
                    recovered_partial_drafts += 1;
                    c3.observe(2, 15, 1, 1, 0.065);
                }
                7 => {
                    recovered_partial_drafts += 1;
                    c3.observe(2, 7, 1, 1, 0.055);
                }
                3 => c3.observe(2, 3, 1, 0, 0.075),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(!c3.loads[&c3.load_key(2)].suppressed, "partial probe must evaluate against current width-compatible cost");
        assert!(recovered_partial_drafts >= 100, "sustained width=1 must stay recovered, got {recovered_partial_drafts}");
    }

    #[test]
    fn v4_p1_4_trailing_only_workloads_recover_locally_and_when_suppressed() {
        // Subcase A: Legacy local trailing suppression (C=2, full_cap=7, k=7 healthy, cap=4 & k=2 dead -> then profitable).
        let mut p = dflash2_universal_profile();
        p.draft_verify_row_budget = 16;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);
        for _ in 0..12 {
            let k = c.depth(2, 7, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                7 => c.observe(2, 7, 2, 6, 0.071),
                other => panic!("unexpected k={other}"),
            }
        }
        for _ in 0..15 {
            let k = c.depth(2, 4, true);
            if k == 0 {
                c.plain(2, 2, 0.070);
            } else {
                c.observe(2, k, 2, 0, 0.080);
            }
        }
        assert!(!c.loads[&c.load_key(2)].suppressed);
        let mut cap4_recovered = 0;
        for _ in 0..80 {
            let k = c.depth(2, 4, true);
            if k == 0 {
                c.plain(2, 2, 0.070);
            } else {
                cap4_recovered += 1;
                c.observe(2, k, 2, 6, 0.072);
            }
        }
        assert!(cap4_recovered >= 30, "locally suppressed trailing cap=4 must recover, got {cap4_recovered}");

        // Subcase B: Already-suppressed bucket receiving sustained trailing cap=7 stream.
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..50 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => {
                    c2.plain(2, 2, 0.070);
                    if c2.loads[&c2.load_key(2)].suppressed {
                        break;
                    }
                }
                15 => c2.observe(2, 15, 2, 0, 0.132),
                7 => c2.observe(2, 7, 2, 0, 0.110),
                3 => c2.observe(2, 3, 2, 0, 0.080),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(c2.loads[&c2.load_key(2)].suppressed);
        let mut trailing_hits = 0;
        for _ in 0..120 {
            let k = c2.depth(2, 7, true);
            if k == 0 {
                c2.plain(2, 2, 0.070);
            } else {
                trailing_hits += 1;
                c2.observe(2, k, 2, 6, 0.071);
            }
        }
        assert_eq!(c2.loads[&c2.load_key(2)].depths[&7].low, 0, "sustained trailing stream must recover via independent trailing probe");
        assert!(trailing_hits >= 40, "expected trailing recovery, got {trailing_hits}");
    }

    #[test]
    fn v4_p1_5_legacy_ladder_profitable_shorter_depth_reprobes_full_cap() {
        // Opus P1-1 == Astra P1-5: DFlash-2 active=32, row_budget=256 -> full_cap=7.
        // Kill k=7 while k=4 stays profitable (33ms < plain 35ms), then restore k=7 acceptance=6.
        let mut p = dflash2_universal_profile();
        p.draft_verify_row_budget = 256;
        p.draft_auto_max_active = 64;
        let mut c = AdaptiveDraftController::new(&p);
        for _ in 0..30 {
            let k = c.depth(32, 7, true);
            match k {
                0 => c.plain(32, 32, 32.0 * 0.035),
                7 => c.observe(32, 7, 32, 0, 32.0 * 0.0355),
                4 => c.observe(32, 4, 32, 32 * 2, 32.0 * 0.033),
                other => panic!("unexpected k={other}"),
            }
        }
        let key = c.load_key(32);
        assert_eq!(c.loads[&key].depths[&7].low, LOW_LIMIT);
        assert_eq!(c.loads[&key].depths[&4].low, 0);

        let mut k7_recovered = 0;
        for _ in 0..80 {
            let k = c.depth(32, 7, true);
            match k {
                0 => c.plain(32, 32, 32.0 * 0.035),
                4 => c.observe(32, 4, 32, 32 * 4, 32.0 * 0.033),
                7 => {
                    k7_recovered += 1;
                    c.observe(32, 7, 32, 32 * 6, 32.0 * 0.0355);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k7_recovered >= 35, "legacy ladder shorter depth must periodically re-probe full cap=7, got {k7_recovered}");
        assert_eq!(c.loads[&key].depths[&7].low, 0);
    }

    #[test]
    fn v4_p1_6_shared_bucket_fair_recovery_across_alternating_caps() {
        // Astra P1-6: draft_max_k=15, row_budget=128 -> C=12 (full_cap=9) & C=16 (full_cap=7)
        // share bucket 16. C=12 suppresses bucket; alternating C=12 and C=16 must let healthy C=16 recover!
        let mut p = profile();
        p.draft_max_k = 15;
        p.draft_verify_row_budget = 128;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);
        for _ in 0..16 {
            let k = c.depth(16, 15, true);
            if k == 0 {
                c.plain(16, 16, 16.0 * 0.035);
            } else {
                c.observe(16, k, 16, 16 * 3, 16.0 * 0.055);
            }
        }
        for _ in 0..20 {
            let k = c.depth(12, 15, true);
            if k == 0 {
                c.plain(12, 12, 12.0 * 0.035);
                if c.loads[&c.load_key(12)].suppressed {
                    break;
                }
            } else {
                c.observe(12, k, 12, 0, 12.0 * 0.060);
            }
        }
        assert!(c.loads[&c.load_key(12)].suppressed);
        let mut c16_drafts = 0;
        for _ in 0..120 {
            let k12 = c.depth(12, 15, true);
            if k12 == 0 {
                c.plain(12, 12, 12.0 * 0.035);
            } else {
                c.observe(12, k12, 12, 0, 12.0 * 0.060);
            }
            let k16 = c.depth(16, 15, true);
            if k16 == 0 {
                c.plain(16, 16, 16.0 * 0.035);
            } else {
                c16_drafts += 1;
                c.observe(16, k16, 16, 16 * 3, 16.0 * 0.055);
            }
        }
        assert!(c16_drafts >= 40, "fair cap rotation must let healthy C=16 recover, got c16_drafts={c16_drafts}");
    }

    #[test]
    fn v4_p1_7_and_p1_8_short_c1_requests_and_plausibility_veto_bounded_liveness() {
        // Astra P1-7: Repeated short 48-round C=1 requests where preferred_k=7 and k=3 get 0,
        // while untested k=15 gets 4 -> must test k=15 before suppressing and promote it!
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 2, 0.045),
                7 => c.observe(1, 7, 1, 2, 0.036),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));
        let mut k15_short_hits = 0;
        for req in 2..=12 {
            c.select(1, Some(req), false);
            for _ in 0..48 {
                let k = c.depth(1, 15, true);
                match k {
                    0 => c.plain(1, 1, 0.035),
                    7 => c.observe(1, 7, 1, 0, 0.036),
                    3 => c.observe(1, 3, 1, 0, 0.040),
                    15 => {
                        k15_short_hits += 1;
                        c.observe(1, 15, 1, 4, 0.045);
                    }
                    other => panic!("unexpected k={other}"),
                }
            }
        }
        assert!(k15_short_hits >= 400, "short C=1 requests must discover profitable k=15, got {k15_short_hits}");
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15));

        // Short 20-round C=1 requests where k=7 dies and k=3 stays alive (ending before 32-round timer):
        // select() rotation must discover untested k=15 on Request 2!
        let mut c_short_fb = AdaptiveDraftController::new(&dflash2_universal_profile());
        c_short_fb.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c_short_fb.depth(1, 15, true);
            match k {
                0 => c_short_fb.plain(1, 1, 0.035),
                15 => c_short_fb.observe(1, 15, 1, 2, 0.045),
                7 => c_short_fb.observe(1, 7, 1, 2, 0.036),
                other => panic!("unexpected k={other}"),
            }
        }
        let mut short_fb_hi_hits = 0;
        for req in 2..=6 {
            c_short_fb.select(1, Some(req), false);
            for _ in 0..20 {
                let k = c_short_fb.depth(1, 15, true);
                match k {
                    0 => c_short_fb.plain(1, 1, 0.035),
                    7 => c_short_fb.observe(1, 7, 1, 0, 0.036),
                    3 => c_short_fb.observe(1, 3, 1, 1, 0.032),
                    15 => {
                        short_fb_hi_hits += 1;
                        c_short_fb.observe(1, 15, 1, 4, 0.045);
                    }
                    other => panic!("unexpected k={other}"),
                }
            }
        }
        assert!(short_fb_hi_hits >= 60, "select() must rotate dead preferred_k with untested sibling, got {short_fb_hi_hits}");

        // Astra P1-8: hi_plausible heuristic is false (k=15 costs 66ms > 40*1.5, k=7 accepts 3 < 3.5),
        // yet k=15 actually accepts 8 (136.36 tok/s > 100 tok/s). MAX_IDLE_ROUNDS must force bounded
        // exploration and promote k=15!
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..30 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                15 => c2.observe(2, 15, 2, 4, 0.132),
                7 => c2.observe(2, 7, 2, 4, 0.080),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c2.loads[&c2.load_key(2)].preferred_k, Some(7));
        let mut k15_promoted_hits = 0;
        for _ in 0..600 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                7 => c2.observe(2, 7, 2, 6, 0.080),
                15 => {
                    k15_promoted_hits += 1;
                    c2.observe(2, 15, 2, 16, 0.132);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k15_promoted_hits >= 250, "bounded veto override must discover faster k=15, got {k15_promoted_hits}");
        assert_eq!(c2.loads[&c2.load_key(2)].preferred_k, Some(15));
    }

    #[test]
    fn v5_p1_01_independent_exploration_debt_with_warmed_fb_and_exact_gap_bound() {
        // Astra P1-01A + Opus P1-A Variant 1: Warm k=3 (32ms -> plausible ceiling 125 > 100),
        // k=7 incumbent at 100 tok/s (40ms, acc=3), k=15 implausible (75ms, stale, now acc=8 = 120 tok/s).
        // k=3 probes must NEVER clear k=15's idle_rounds -> k=15 MUST be probed within MAX_IDLE_ROUNDS and win!
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..40 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 0, 0.180), // stale 90ms
                7 => c.observe(2, 7, 2, 0, 0.080),   // 40ms
                3 => c.observe(2, 3, 2, 2, 0.064),   // 32ms -> warmed fb!
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(has_warmed_cost(&c.loads[&c.load_key(2)].depths[&3]));
        // Recover k=7 at 40ms acc=3 (100 tok/s), k=3 drops to acc=0, k=15 shifts to 75ms acc=8 (120 tok/s).
        let mut k15_hits = 0;
        let mut max_k15_spec_gap = 0usize;
        let mut cur_gap = 0usize;
        for _ in 0..450 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                7 => {
                    cur_gap += 1;
                    c.observe(2, 7, 2, 6, 0.080);
                }
                3 => {
                    cur_gap += 1;
                    c.observe(2, 3, 2, 0, 0.064);
                }
                15 => {
                    max_k15_spec_gap = max_k15_spec_gap.max(cur_gap);
                    cur_gap = 0;
                    k15_hits += 1;
                    c.observe(2, 15, 2, 16, 0.150);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k15_hits >= 100, "k=3 probes must never starve k=15, got k15_hits={k15_hits}");
        assert!(max_k15_spec_gap <= MAX_IDLE_ROUNDS as usize + 1, "spec gap exceeded bound: {max_k15_spec_gap}");

        // Astra P1-01B: Warm k=3 at stale 60ms (ceiling 66.7 < k=7's 150 tok/s), while k=15 stays plausible.
        // k=15 probes must NEVER clear k=3's idle_rounds -> k=3 improves to 22ms acc=3 (181.8 tok/s) and wins!
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..40 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                15 => c2.observe(2, 15, 2, 0, 0.100), // 50ms <= 40*1.5 -> plausible!
                7 => c2.observe(2, 7, 2, 0, 0.080),   // 40ms
                3 => c2.observe(2, 3, 2, 2, 0.120),   // stale 60ms -> fb_plausible false once k=7 hits 150 tok/s
                other => panic!("unexpected k={other}"),
            }
        }
        // Revive k=7 at 40ms acc=5 (150 tok/s); k=3 improves to 22ms acc=3 (181.8 tok/s).
        let mut k3_promoted = 0;
        for _ in 0..800 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => c2.plain(2, 2, 0.070),
                7 => c2.observe(2, 7, 2, 10, 0.080),
                15 => c2.observe(2, 15, 2, 4, 0.100),
                3 => {
                    k3_promoted += 1;
                    c2.observe(2, 3, 2, 6, 0.044);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k3_promoted >= 80, "k=15 probes must never starve improved k=3, got {k3_promoted}");
    }

    #[test]
    fn v5_p1_02_and_p1_03_width_transition_and_alternating_width_recovery() {
        // Astra P1-02 / Opus P1-B: C=4 runs 24 rounds at width=2 (partial_cost warm, cost cold),
        // then switches permanently to width=3 (near_full=true) where k=15 jumps to acc=8!
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..24 {
            let k = c.depth(4, 15, false);
            match k {
                0 => c.plain(4, 2, 2.0 * 0.035),
                15 => c.observe(4, 15, 2, 6, 2.0 * 0.060),
                7 => c.observe(4, 7, 2, 6, 2.0 * 0.040),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(4)].depths[&15].cost.samples, 0);
        let mut k15_after_shift = 0;
        for _ in 0..350 {
            // Test BOTH full=false (direct caller mismatch) and near_full=true:
            let k = c.depth(4, 15, false);
            match k {
                0 => c.plain(4, 3, 3.0 * 0.035),
                7 => c.observe(4, 7, 3, 9, 3.0 * 0.040),
                15 => {
                    k15_after_shift += 1;
                    c.observe(4, 15, 3, 24, 3.0 * 0.060);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k15_after_shift >= 120, "width=2 -> width=3 transition must not freeze challenger, got {k15_after_shift}");

        // Astra P1-03: Suppress C=2 bucket, then alternate width=1 (always losing) and width=2
        // (profitable acc=3 at 50ms). Per-(cap, width) recovery must probe width=2 and recover!
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..50 {
            let k = c2.depth(2, 15, true);
            match k {
                0 => {
                    c2.plain(2, 2, 0.070);
                    if c2.loads[&c2.load_key(2)].suppressed {
                        break;
                    }
                }
                15 => c2.observe(2, 15, 2, 0, 0.130),
                7 => c2.observe(2, 7, 2, 0, 0.110),
                3 => c2.observe(2, 3, 2, 0, 0.080),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(c2.loads[&c2.load_key(2)].suppressed);
        let mut w2_drafts = 0;
        for _ in 0..100 {
            let k1 = c2.depth(2, 15, false);
            if k1 == 0 {
                c2.plain(2, 1, 0.035);
            } else {
                c2.observe(2, k1, 1, 0, 0.080);
            }
            let k2 = c2.depth(2, 15, true);
            if k2 == 0 {
                c2.plain(2, 2, 0.070);
            } else {
                w2_drafts += 1;
                c2.observe(2, k2, 2, 6, 0.100);
            }
        }
        assert!(w2_drafts >= 40, "alternating width=1 must not monopolize suppressed probes from width=2, got {w2_drafts}");
    }

    #[test]
    fn v5_p1_04_05_06_trailing_loss_gating_cold_partial_baseline_and_rechallenge() {
        // Astra P1-04: Unsuppressed DFlash-2 trailing cap=5 losing at 60ms must be locally gated (not drafted forever)!
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        for _ in 0..25 {
            let k = c.depth(2, 15, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                15 => c.observe(2, 15, 2, 6, 0.084),
                7 => c.observe(2, 7, 2, 4, 0.071),
                other => panic!("unexpected k={other}"),
            }
        }
        let mut k5_drafts = 0;
        let mut k5_plains = 0;
        for _ in 0..120 {
            let k = c.depth(2, 5, true);
            if k == 0 {
                k5_plains += 1;
                c.plain(2, 2, 0.070);
            } else {
                k5_drafts += 1;
                c.observe(2, k, 2, 0, 0.120);
            }
        }
        assert!(!c.loads[&c.load_key(2)].suppressed, "failing trailing cap=5 must not suppress full bucket");
        assert!(k5_plains >= 90 && k5_drafts <= 20, "failing tile trailing cap=5 must be locally gated, got drafts={k5_drafts} plains={k5_plains}");

        // Astra P1-05: Cold partial-width legacy trailing cap=4 (C=2, row_budget=16 -> full_cap=7, width=1)
        // must acquire a partial plain baseline and gate losing k=4!
        let mut p = dflash2_universal_profile();
        p.draft_verify_row_budget = 16;
        p.draft_auto_max_active = 16;
        let mut c2 = AdaptiveDraftController::new(&p);
        let mut cold_plains = 0;
        for _ in 0..80 {
            let k = c2.depth(2, 4, false);
            if k == 0 {
                cold_plains += 1;
                c2.plain(2, 1, 0.035);
            } else {
                c2.observe(2, k, 1, 0, 0.060);
            }
        }
        assert!(c2.loads[&c2.load_key(2)].partial_plain.samples >= WARMUP, "cold partial trailing must warm partial_plain");
        assert!(cold_plains >= 50, "cold partial trailing losing k=4/k=2 must gate to plain, got {cold_plains}");

        // Astra P1-06: Legacy trailing cap=4 dies while k=2 stays alive; when k=4 becomes profitable again,
        // trailing parent rechallenge must revive k=4 (not be eaten by is_suppressed)!
        let mut c3 = AdaptiveDraftController::new(&p);
        for _ in 0..12 {
            let k = c3.depth(2, 7, true);
            if k == 0 {
                c3.plain(2, 2, 0.070);
            } else {
                c3.observe(2, k, 2, 6, 0.071);
            }
        }
        for _ in 0..20 {
            let k = c3.depth(2, 4, true);
            match k {
                0 => c3.plain(2, 2, 0.070),
                4 => c3.observe(2, 4, 2, 0, 0.120),
                2 => c3.observe(2, 2, 2, 4, 0.070),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c3.loads[&c3.load_key(2)].depths[&4].low, LOW_LIMIT);
        let mut k4_revived = 0;
        for _ in 0..80 {
            let k = c3.depth(2, 4, true);
            match k {
                0 => c3.plain(2, 2, 0.070),
                2 => c3.observe(2, 2, 2, 4, 0.070),
                4 => {
                    k4_revived += 1;
                    c3.observe(2, 4, 2, 6, 0.120);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(k4_revived >= 30, "trailing legacy parent k=4 must recover from healthy k=2, got {k4_revived}");
    }

    #[test]
    fn v5_p1_07_08_09_legacy_short_recovery_sparse_cap_and_three_tile_caps() {
        // Astra P1-07A / Opus P1-C: Legacy full_cap=7 suppressed -> k=7 keeps losing, k=4 becomes profitable -> recovers!
        let mut p = dflash2_universal_profile();
        p.draft_verify_row_budget = 16;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);
        for _ in 0..30 {
            let k = c.depth(2, 7, true);
            if k == 0 {
                c.plain(2, 2, 0.070);
                if c.loads[&c.load_key(2)].suppressed {
                    break;
                }
            } else {
                c.observe(2, k, 2, 0, 0.120);
            }
        }
        assert!(c.loads[&c.load_key(2)].suppressed);
        let mut k4_recovered = 0;
        for _ in 0..220 {
            let k = c.depth(2, 7, true);
            match k {
                0 => c.plain(2, 2, 0.070),
                7 => c.observe(2, 7, 2, 0, 0.120),
                4 => {
                    k4_recovered += 1;
                    c.observe(2, 4, 2, 6, 0.080);
                }
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(!c.loads[&c.load_key(2)].suppressed && k4_recovered >= 50, "legacy suppressed recovery must rotate to k=4, got {k4_recovered}");

        // Astra P1-07B: Shared bucket (row_budget=128) where C=16 has dead k=7 and HEALTHY k=4,
        // while C=12 suppresses bucket -> healthy C=16 (k=4) must NEVER be excluded!
        let mut p2 = profile();
        p2.draft_max_k = 15;
        p2.draft_verify_row_budget = 128;
        p2.draft_auto_max_active = 16;
        let mut c2 = AdaptiveDraftController::new(&p2);
        for _ in 0..25 {
            let k = c2.depth(16, 15, true);
            match k {
                0 => c2.plain(16, 16, 16.0 * 0.035),
                7 => c2.observe(16, 7, 16, 0, 16.0 * 0.060),
                4 => c2.observe(16, 4, 16, 16 * 3, 16.0 * 0.045),
                other => panic!("unexpected k={other}"),
            }
        }
        for _ in 0..20 {
            let k = c2.depth(12, 15, true);
            if k == 0 {
                c2.plain(12, 12, 12.0 * 0.035);
                if c2.loads[&c2.load_key(12)].suppressed {
                    break;
                }
            } else {
                c2.observe(12, k, 12, 0, 12.0 * 0.060);
            }
        }
        let mut c16_k4_hits = 0;
        for _ in 0..60 {
            let k12 = c2.depth(12, 15, true);
            if k12 == 0 { c2.plain(12, 12, 12.0 * 0.035); } else { c2.observe(12, k12, 12, 0, 12.0 * 0.060); }
            let k16 = c2.depth(16, 15, true);
            match k16 {
                0 => c2.plain(16, 16, 16.0 * 0.035),
                4 => { c16_k4_hits += 1; c2.observe(16, 4, 16, 16 * 3, 16.0 * 0.045); }
                7 => c2.observe(16, 7, 16, 0, 16.0 * 0.060),
                other => panic!("unexpected k={other}"),
            }
        }
        assert!(c16_k4_hits >= 50, "healthy shorter C=16 k=4 must bypass C=12 suppression, got {c16_k4_hits}");

        // Astra P1-08 + P2-02: Cold sparse C=16 appears ONLY once every 48 calls alongside C=12 (never warmed!).
        // Must receive a recovery probe on its 32nd appearance and recover!
        let mut c3 = AdaptiveDraftController::new(&p2);
        for _ in 0..25 {
            let k = c3.depth(12, 15, true);
            if k == 0 {
                c3.plain(12, 12, 12.0 * 0.035);
                if c3.loads[&c3.load_key(12)].suppressed {
                    break;
                }
            } else {
                c3.observe(12, k, 12, 0, 12.0 * 0.060);
            }
        }
        assert!(c3.loads[&c3.load_key(12)].suppressed);
        let mut sparse_c16_probed = false;
        for cycle in 0..40 {
            for step in 0..48 {
                if step == 40 {
                    let k16 = c3.depth(16, 15, true);
                    if k16 == 0 {
                        c3.plain(16, 16, 16.0 * 0.035);
                    } else {
                        assert_eq!(k16, 7);
                        c3.observe(16, 7, 16, 16 * 3, 16.0 * 0.055);
                        sparse_c16_probed = true;
                        break;
                    }
                } else {
                    let k12 = c3.depth(12, 15, true);
                    if k12 == 0 {
                        c3.plain(12, 12, 12.0 * 0.035);
                    } else {
                        c3.observe(12, k12, 12, 0, 12.0 * 0.060);
                    }
                }
            }
            if sparse_c16_probed {
                assert!(cycle < PROBE_INTERVAL as usize, "sparse C=16 must probe within PROBE_INTERVAL appearances");
                break;
            }
        }
        assert!(sparse_c16_probed, "sparse cold C=16 must never be starved by C=12");

        // Astra P1-09: Three tile caps C=11 (15), C=12 (14), C=13 (12) cycling in bucket 16 (row_budget=180).
        // Suppress with C=16 (full_cap=10), then repeat C=11, C=12, C=13 -> C=13 MUST probe k=12!
        let mut p3 = dflash2_universal_profile();
        p3.draft_verify_row_budget = 180;
        p3.draft_auto_max_active = 16;
        let mut c4 = AdaptiveDraftController::new(&p3);
        for _ in 0..30 {
            let k = c4.depth(16, 15, true);
            if k == 0 {
                c4.plain(16, 16, 16.0 * 0.035);
                if c4.loads[&c4.load_key(16)].suppressed {
                    break;
                }
            } else {
                c4.observe(16, k, 16, 0, 16.0 * 0.060);
            }
        }
        assert!(c4.loads[&c4.load_key(16)].suppressed);
        let mut saw_c13_k12 = false;
        for _ in 0..200 {
            for active in [11u32, 12, 13] {
                let k = c4.depth(active, 15, true);
                if k == 0 {
                    c4.plain(active, active as usize, f64::from(active) * 0.035);
                } else {
                    if active == 13 && k == 12 {
                        saw_c13_k12 = true;
                        c4.observe(active, k, active as usize, active * 4, f64::from(active) * 0.050);
                        break;
                    }
                    c4.observe(active, k, active as usize, 0, f64::from(active) * 0.060);
                }
            }
            if saw_c13_k12 {
                break;
            }
        }
        assert!(saw_c13_k12, "per-cap probe_state must prevent phase-lock and probe C=13 k=12");
    }

    #[test]
    fn v5_p1_10_and_p1_11_short_c1_exploration_debt_and_non_empirical_partial_clock() {
        // Astra P1-10: Repeated 20-round C=1 requests where preferred k=7 gets 3 at 36ms (profitable
        // but slower) and k=15 gets 8 at 45ms (faster). Preserved idle_rounds must discover k=15!
        let mut c = AdaptiveDraftController::new(&dflash2_universal_profile());
        c.select(1, Some(1), false);
        for _ in 0..25 {
            let k = c.depth(1, 15, true);
            match k {
                0 => c.plain(1, 1, 0.035),
                15 => c.observe(1, 15, 1, 2, 0.045),
                7 => c.observe(1, 7, 1, 2, 0.036),
                other => panic!("unexpected k={other}"),
            }
        }
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(7));
        let mut k15_short_hits = 0;
        for req in 2..=25 {
            c.select(1, Some(req), false);
            for _ in 0..20 {
                let k = c.depth(1, 15, true);
                match k {
                    0 => c.plain(1, 1, 0.035),
                    7 => c.observe(1, 7, 1, 3, 0.036),
                    15 => {
                        k15_short_hits += 1;
                        c.observe(1, 15, 1, 8, 0.045);
                    }
                    other => panic!("unexpected k={other}"),
                }
            }
        }
        assert!(k15_short_hits >= 300, "preserved idle_rounds across short C=1 requests must discover faster k=15, got {k15_short_hits}");
        assert_eq!(c.loads[&c.load_key(1)].preferred_k, Some(15));

        // Astra P1-11: Non-empirical mode (empirical=false) at C=2, cap=6, min=1.5.
        // One full-width k=6 with acc=1, then sustained width=1: partial_rounds must advance the 8-round clock!
        let mut p = profile();
        p.draft_max_k = 6;
        p.draft_auto_max_active = 4;
        let mut c2 = AdaptiveDraftController::new(&p);
        c2.empirical = false;
        c2.fallback = 1.5;
        c2.observe(2, 6, 2, 2, 0.050); // acc=1.0 <= 1.5 -> picks short=2
        let mut k6_recovered = 0;
        for _ in 0..40 {
            let k = c2.depth(2, 6, false);
            if k == 6 {
                k6_recovered += 1;
                c2.observe(2, 6, 1, 5, 0.050);
            } else {
                c2.observe(2, k, 1, 2, 0.030);
            }
        }
        assert!(k6_recovered >= 15, "non-empirical 8-round clock must advance at partial width, got {k6_recovered}");
    }

    #[test]
    fn v6_mixed_width_profitability_explicit_partial_refresh_and_non_emp_short_recovery() {
        // P1-01: Mixed-width traffic (C=2, full_cap=7): profitable full-width (acc=2.5) must NOT
        // mask sustained losses at partial-width (acc=0.25 -> gated cleanly while full-width stays active).
        let mut p = dflash2_universal_profile();
        p.draft_verify_row_budget = 16;
        p.draft_auto_max_active = 16;
        let mut c = AdaptiveDraftController::new(&p);
        let mut partial_drafts = 0;
        let mut partial_plains = 0;
        let mut full_drafts = 0;
        for step in 0..160 {
            if step % 3 == 0 {
                // Partial width (width=1): 22ms plain, 43ms k=7, 0 accept -> must gate!
                let k = c.depth(2, 7, false);
                if k == 0 {
                    partial_plains += 1;
                    c.plain(2, 1, 0.022);
                } else {
                    partial_drafts += 1;
                    c.observe(2, k, 1, 0, 0.043);
                }
            } else {
                // Full width (width=2): 28ms/slot plain, 56ms/slot k=7, acc=3 -> profitable!
                let k = c.depth(2, 7, true);
                if k == 0 {
                    c.plain(2, 2, 0.056);
                } else {
                    full_drafts += 1;
                    c.observe(2, k, 2, 6, 0.112);
                }
            }
        }
        assert!(full_drafts >= 90, "full width must remain profitable, got {full_drafts}");
        assert!(partial_plains >= 35 && partial_drafts <= 20, "losing partial width must gate independently, got drafts={partial_drafts} plains={partial_plains}");

        // P1-02: Explicit depth override (override_k=7) with empirical gating must still refresh
        // partial_plain baseline so a latency drop + 0-accept shift suppresses cleanly!
        let mut c2 = AdaptiveDraftController::new(&dflash2_universal_profile());
        c2.override_k = Some(7);
        for _ in 0..6 {
            c2.plain(4, 1, 0.022); // stale 22ms/slot partial plain
        }
        let mut explicit_partial_plains = 0;
        for _ in 0..120 {
            let k = c2.depth(4, 7, false);
            if k == 0 {
                explicit_partial_plains += 1;
                c2.plain(4, 2, 2.0 * 0.013); // actual 13ms/slot!
            } else {
                c2.observe(4, k, 2, 0, 2.0 * 0.020); // 20ms/slot, 0 accept -> must suppress!
            }
        }
        assert!(explicit_partial_plains >= 20, "explicit-depth partial baseline must refresh and gate, got {explicit_partial_plains}");

        // P1-03: Non-empirical mode (empirical=false): when shortened k=2 dies, parent cap=6
        // must be retried directly instead of stalling behind suppressed k=2!
        let mut p3 = profile();
        p3.draft_max_k = 6;
        p3.draft_auto_max_active = 4;
        let mut c3 = AdaptiveDraftController::new(&p3);
        c3.empirical = false;
        c3.fallback = 1.0;
        // 4 zero-accept rounds: k=6 drops to k=2, k=2 hits LOW_LIMIT.
        for _ in 0..4 {
            let k = c3.depth(2, 6, true);
            c3.observe(2, k, 2, 0, 0.030);
        }
        assert_eq!(c3.loads[&c3.load_key(2)].depths[&2].low, LOW_LIMIT);
        // Very next call must retry live parent cap=6 immediately (not stall 133+ rounds on dead k=2)!
        assert_eq!(c3.depth(2, 6, true), 6);
    }
}

// DeepSeek's linear verifier uses a different cost surface from DDTree.
// Keep all request-dependent learning inside a lease.
use crate::Input;
use hdlab_core::{
    sampling::Draw,
    spec_budget::{GlobalVerifyBudgetPlanner, WidthBucketSelector},
    spec_nolearn::{CalibratedConfidence, NoLearnDraftCascade},
    spec_relax::{
        AdaptiveRelaxGuard, FuzzySdAcceptor, ThinkingRelaxController, TypicalPosteriorAcceptor,
    },
};

#[derive(Default)]
pub(crate) struct Candidates {
    pub ids: Vec<u32>,
    pub confidence: Vec<f32>,
    pub copy: bool,
    pub learned_depth: usize,
    pub proposal_ms: f64,
}

struct SourceStats {
    calibration: CalibratedConfidence,
    widths: WidthBucketSelector,
}
impl SourceStats {
    fn new(cap: usize, copy: bool) -> Self {
        Self {
            calibration: Default::default(),
            widths: WidthBucketSelector::new(cap, copy),
        }
    }
}
struct SpecSlot {
    forecast: Vec<f32>,
    cascade: NoLearnDraftCascade,
    learned: SourceStats,
    history: SourceStats,
    copy: SourceStats,
    thinking: ThinkingRelaxController,
    guard: AdaptiveRelaxGuard,
}

pub(crate) struct SpecPlanner {
    pub profile: Profile,
    slots: Vec<Option<SpecSlot>>,
    gate: DraftGate,
}
impl SpecPlanner {
    pub fn new(p: &Profile, count: usize) -> Self {
        Self {
            profile: p.clone(),
            slots: (0..count).map(|_| None).collect(),
            gate: DraftGate::new(p),
        }
    }
    pub fn reset(&mut self, slot: usize) {
        self.slots[slot] = Some(SpecSlot {
            forecast: Vec::new(),
            cascade: NoLearnDraftCascade::new(&self.profile),
            learned: SourceStats::new(self.profile.draft_max_k as usize, false),
            history: SourceStats::new(self.profile.draft_max_k as usize, false),
            copy: SourceStats::new(63, true),
            thinking: Default::default(),
            guard: Default::default(),
        });
    }
    pub fn release(&mut self, slot: usize) {
        self.slots[slot] = None;
    }
    pub fn ingest(&mut self, slot: usize, ids: &[u32]) {
        let s = self.slots[slot].as_mut().expect("active speculation lease");
        for &id in ids {
            s.cascade.push(id);
            s.thinking.push(id, &self.profile.spec_boundaries);
        }
    }
    pub fn propose(&self, input: &Input, active: u32) -> Candidates {
        let p = &self.profile;
        let s = self.slots[input.desc.slot_id as usize].as_ref().unwrap();
        let cap = input.depth.min(p.draft_max_k) as usize;
        if cap == 0 {
            return Candidates::default();
        }
        let priority = input.desc.role != 0;
        let enabled = p.dspark() && !self.gate.bypass_draft(active);
        let learned_cap = if priority && p.drafter_ko.is_some() {
            cap.min(15)
        } else {
            cap
        };
        let learned_depth = if enabled {
            s.learned.widths.explore(learned_cap, false)
        } else {
            0
        };
        self.history_proposal(input, learned_depth > 0)
            .unwrap_or_else(|| Candidates {
                learned_depth,
                ..Default::default()
            })
    }

    fn history_proposal(&self, input: &Input, learned: bool) -> Option<Candidates> {
        let p = &self.profile;
        let s = self.slots[input.desc.slot_id as usize].as_ref().unwrap();
        let cap = input.depth.min(p.draft_max_k) as usize;
        let copy_cap = input
            .depth
            .min(p.draft_verify_row_budget.checked_sub(1).unwrap_or(u32::MAX))
            as usize;
        let mut proposal = s
            .cascade
            .propose_before_stop(cap, copy_cap, None, &input.eos)?;
        let copy = proposal.copy;
        if learned && !copy && (proposal.match_len < 4 || proposal.confidence < 0.8) {
            return None;
        }
        let stats = if copy { &s.copy } else { &s.history };
        let width = stats.widths.explore(proposal.tokens.len(), copy);
        if width == 0 {
            return None;
        }
        proposal.tokens.truncate(width);
        Some(Candidates {
            ids: proposal.tokens,
            confidence: vec![proposal.confidence; width],
            copy,
            ..Default::default()
        })
    }
    fn survival(&self, input: &Input, draft: &Candidates) -> Vec<f64> {
        let slot = self.slots[input.desc.slot_id as usize].as_ref().unwrap();
        // A sampled suffix must never influence its own verification eligibility.
        if input.probabilistic && draft.learned_depth > 0 {
            let mut forecast = slot.forecast.clone();
            forecast.resize(draft.learned_depth, 0.75);
            return slot.learned.calibration.survival(&forecast);
        }
        let stats = if draft.copy {
            &slot.copy
        } else if draft.learned_depth > 0 {
            &slot.learned
        } else {
            &slot.history
        };
        stats.calibration.survival(&draft.confidence)
    }

    fn live_curve(&self, input: &Input, draft: &mut Candidates) -> Vec<f64> {
        let tau = f64::from(self.profile.dead_row_tau);
        if !self.profile.varlen_verify_budget && tau <= 0. {
            return Vec::new();
        }
        let mut curve = self.survival(input, draft);
        // Copy blocks are indivisible. Trimming below 31 would prevent further feedback.
        if tau > 0. && !draft.copy {
            let live = curve.iter().take_while(|&&s| s >= tau).count();
            draft.ids.truncate(live);
            draft.confidence.truncate(live);
            curve.truncate(live);
        }
        curve
    }

    pub fn allocate(&self, inputs: &[Input], drafts: &mut [Candidates]) -> Vec<usize> {
        let p = &self.profile;
        let mut curves = Vec::new();
        for (input, draft) in inputs.iter().zip(drafts.iter_mut()) {
            let mut curve = self.live_curve(input, draft);
            // Never let a sampled suffix choose its own fallback.
            if !input.probabilistic
                && draft.learned_depth > 0
                && draft.ids.is_empty()
                && let Some(fallback) = self.history_proposal(input, false)
            {
                *draft = fallback;
                curve = self.live_curve(input, draft);
            }
            if p.varlen_verify_budget {
                curves.push(curve);
            }
        }
        let mut depths = if p.varlen_verify_budget {
            let ctx = inputs
                .iter()
                .map(|i| i.desc.committed_pos)
                .max()
                .unwrap_or_default();
            GlobalVerifyBudgetPlanner::new(p.draft_verify_row_budget, p.chunk_tokens, inputs.len())
                .allocate_with_copies(
                    &curves,
                    |i| drafts[i].copy.then_some(inputs[i].desc.role != 0),
                    ctx,
                    |c, rows, max_ctx| {
                        // Same units as AdaptiveDraftController: one plain decode
                        // step, or proposal + verification plus incremental tiles.
                        if rows == c {
                            return 1.;
                        }
                        let tiles = rows.div_ceil(16) - c.div_ceil(16);
                        f64::from(p.draft_proposal_cost)
                            + f64::from(p.draft_verify_cost)
                            + 0.08 * tiles as f64 * (1. + max_ctx as f64 / 131072.)
                    },
                )
        } else {
            let cap = if p.draft_verify_row_budget == 0 {
                p.chunk_tokens
            } else {
                p.draft_verify_row_budget
            };
            drafts
                .iter()
                .map(|d| d.ids.len().min(cap.saturating_sub(1) as usize))
                .collect()
        };
        for (k, d) in depths.iter_mut().zip(drafts) {
            *k = (*k).min(d.ids.len());
            if d.copy {
                *k = match *k {
                    63 => 63,
                    31.. => 31,
                    _ => 0,
                };
            }
            d.ids.truncate(*k);
            d.confidence.truncate(*k);
        }
        depths
    }
    // Low 63 bits follow the hypothetical accepted prefix. The high bit
    // identifies a worker-provided mask, including an entirely strict round.
    pub fn relax_rows(&self, input: &Input, ids: &[u32]) -> u64 {
        let p = &self.profile;
        let mut mask = 1u64 << 63;
        if !p.relax_enabled()
            || !input.chain_reply
            || input.desc.sampler.lang_guard_flags != 0
            || input.use_cached_mask
            || !input.mask.is_empty()
        {
            return mask;
        }
        let s = self.slots[input.desc.slot_id as usize].as_ref().unwrap();
        if p.relax_auto_backoff && !s.guard.ready() {
            return mask;
        }
        let mut thinking = s.thinking.clone();
        for (j, &id) in ids.iter().take(63).enumerate() {
            if input.eos.contains(&id) {
                break;
            }
            if thinking.eligible(p.relax_thinking_only, false)
                && !p.spec_boundaries.control(id)
            {
                mask |= 1 << j;
            }
            thinking.push(id, &p.spec_boundaries);
        }
        mask
    }
    pub fn plain(&mut self, input: &Input, ms: f64) {
        if input.chain_reply {
            let s = self.slots[input.desc.slot_id as usize].as_mut().unwrap();
            // A plain step emits one token and supplies the common baseline.
            s.learned.widths.observe(0, 1, ms);
            s.history.widths.observe(0, 1, ms);
        }
    }
    pub fn feedback(
        &mut self,
        input: &Input,
        draft: &Candidates,
        draws: &mut [Draw],
        relaxed_prefix: impl IntoIterator<Item = bool>,
        ms: f64,
    ) {
        let slot = input.desc.slot_id as usize;
        let (pending, accepted) = draws.split_last_mut().unwrap();
        let n = accepted.len();
        let eligible = self.relax_rows(input, &draft.ids);
        let p = &self.profile;
        let s = self.slots[slot].as_mut().unwrap();
        let stats = if draft.copy {
            &mut s.copy
        } else if draft.learned_depth > 0 {
            &mut s.learned
        } else {
            &mut s.history
        };
        stats.calibration.observe(&draft.confidence, n);
        if input.probabilistic && draft.learned_depth > 0 {
            s.forecast.clear();
            s.forecast
                .extend(draft.confidence.iter().take(n + 1).copied());
        }
        stats
            .widths
            .observe(draft.ids.len(), n, ms + draft.proposal_ms);
        for d in accepted.iter() {
            s.cascade.push(d.token);
            s.thinking.push(d.token, &p.spec_boundaries);
        }
        let mut correction = None;
        if let Some(&id) = draft.ids.get(n) {
            pending.top.sort_by(|a, b| b.1.total_cmp(&a.1));
            if p.token_recycle {
                let top: Vec<_> = pending.top.iter().take(4).map(|&(id, _)| id).collect();
                s.cascade.rejected(&top);
            }
            let b = &p.spec_boundaries;
            // A native relaxed correction is still pending, outside committed KV.
            let mut relaxed = pending.token == id;
            if !relaxed
                && eligible & (1 << n) != 0
                && !input.eos.contains(&pending.token)
                && !input.eos.contains(&id)
                && !b.control(id)
                && !b.control(pending.token)
                && let Some(&(_, logp)) = pending.top.iter().find(|&&(t, _)| t == id)
                && relax(p, &pending.top, id, logp, draft.learned_depth == 0)
            {
                // Only the pending token is outside KV. Keep the strict RNG cursor
                // and replay this token as the next root, never commit the suffix.
                pending.token = id;
                pending.logprob = logp;
                relaxed = true;
            }
            correction = Some(relaxed);
        }
        // Only the backend knows whether the strict stochastic draw matched.
        s.guard.observe_prefix(relaxed_prefix, correction);
    }
}

fn relax(p: &Profile, top: &[(u32, f64)], id: u32, logp: f64, deterministic_cpu: bool) -> bool {
    if ThinkingRelaxController::within_delta(top, id, p.relax_topk, p.relax_logit_delta) {
        return true;
    }
    if !p.draft_typical && (!deterministic_cpu || p.draft_fuzzy_js == 0.) {
        return false;
    }
    let mut target: Vec<_> = top.iter().map(|&(_, l)| l.exp()).collect();
    target.push((1. - target.iter().sum::<f64>()).max(0.));
    if p.draft_typical {
        let h = -target
            .iter()
            .filter(|&&x| x > 0.)
            .map(|x| x * x.ln())
            .sum::<f64>();
        let typical = TypicalPosteriorAcceptor {
            eps: p.draft_typical_eps.into(),
            alpha: p.draft_typical_alpha.into(),
        };
        if typical.accepts(logp.exp(), h) {
            return true;
        }
    }
    if deterministic_cpu && p.draft_fuzzy_js > 0. {
        // Only deterministic history proposals have known q (a point mass).
        // Learned confidence-head scores are not draft probabilities.
        let mut proposal = vec![0.; target.len()];
        let Some(index) = top.iter().position(|&(t, _)| t == id) else {
            return false;
        };
        proposal[index] = 1.;
        let js = f64::from(p.draft_fuzzy_js);
        return FuzzySdAcceptor {
            max_js: js,
            max_tv: (2. * js).sqrt().min(1.),
        }
        .accepts(&target, &proposal);
    }
    false
}

#[test]
fn sampled_budget_never_looks_ahead_at_random_suffix() {
    let mut p = Profile::load(include_str!(
        "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))
    .unwrap();
    p.draft_verify_row_budget = 5;
    p.varlen_verify_budget = true;
    let mut spec = SpecPlanner::new(&p, 2);
    let inputs = [0, 1].map(|slot_id| {
        spec.reset(slot_id as usize);
        let mut input = Input::new(hdlab_sys::SlotStepDescC {
            slot_id,
            ..Default::default()
        });
        input.probabilistic = true;
        input
    });
    let allocate = |scores: [f32; 2]| {
        let mut drafts = scores.map(|c| Candidates {
            learned_depth: 3,
            ids: vec![5; 3],
            confidence: vec![1., c, c],
            ..Default::default()
        });
        spec.allocate(&inputs, &mut drafts)
    };
    assert_eq!(allocate([0.2, 0.99]), allocate([0.99, 0.2]));
}

// @card model_deepseek_v41_flash
#[cfg(test)]
mod spec_tests {
    use super::*;

    fn profile() -> Profile {
        Profile::load(include_str!(
            "../../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
        ))
        .unwrap()
    }

    #[test]
    fn concurrent_copy_streams_use_whole_blocks() {
        for (budget, count, winners) in [(48, 2, 1), (256, 9, 7)] {
            let mut p = profile();
            p.copy_verify = true;
            p.varlen_verify_budget = true;
            p.draft_verify_row_budget = budget;
            let mut planner = SpecPlanner::new(&p, count);
            let inputs: Vec<_> = (0..count)
                .map(|i| {
                    planner.reset(i);
                    planner.ingest(i, &[3, 4, 5].repeat(6));
                    let mut input = Input::new(hdlab_sys::SlotStepDescC {
                        slot_id: i as u32,
                        role: u32::from(i == count - 1),
                        ..Default::default()
                    });
                    input.depth = 31;
                    input
                })
                .collect();
            let mut drafts: Vec<_> = inputs
                .iter()
                .map(|i| planner.propose(i, count as u32))
                .collect();
            let depths = planner.allocate(&inputs, &mut drafts);
            assert_eq!(depths.iter().filter(|&&d| d > 0).count(), winners);
            assert!(depths.iter().sum::<usize>() + count <= budget as usize);
            assert!(depths[count - 1] >= 31);
            assert!(depths.iter().all(|&k| matches!(k, 0 | 31 | 63)));
        }
    }

    #[test]
    fn copy_miss_keeps_next_block_eligible() {
        let mut p = profile();
        p.copy_verify = true;
        p.dead_row_tau = 0.05;
        p.varlen_verify_budget = true;
        p.draft_verify_row_budget = 64;
        let mut planner = SpecPlanner::new(&p, 1);
        planner.reset(0);
        planner.ingest(0, &[3, 4, 5].repeat(6));
        let mut input = Input::new(Default::default());
        input.depth = 63;
        let inputs = [input];
        let mut drafts = [planner.propose(&inputs[0], 1)];
        assert!(drafts[0].copy);
        assert_eq!(planner.allocate(&inputs, &mut drafts), [63]);

        // Only the pending correction was drawn, so no copy tokens were accepted.
        let mut draws = [Draw {
            token: 12,
            logprob: -1.,
            top: vec![],
            next_offset: 0,
        }];
        planner.feedback(&inputs[0], &drafts[0], &mut draws, [], 1.);
        let mut retry = [planner.propose(&inputs[0], 1)];
        assert!(retry[0].copy);
        assert!(planner.survival(&inputs[0], &retry[0])[30] < f64::from(p.dead_row_tau));
        assert!(matches!(planner.allocate(&inputs, &mut retry)[0], 31 | 63));
    }

    #[test]
    fn trimmed_greedy_draft_uses_live_suffix_prefix() {
        let mut p = profile();
        p.suffix_draft = true;
        p.prompt_lookup = false;
        p.dead_row_tau = 0.25;
        p.varlen_verify_budget = true;
        let mut planner = SpecPlanner::new(&p, 1);
        planner.reset(0);
        planner.ingest(0, &[1, 2, 3, 4, 5, 6, 7, 1, 2]);
        let mut input = Input::new(Default::default());
        input.depth = 5;
        let mut drafts = [planner.propose(&input, 1)];
        assert_eq!(drafts[0].learned_depth, 5);
        drafts[0].ids = vec![9; 5];
        drafts[0].confidence = vec![0.1; 5];

        // The two-token match has confidence 2/3, dropping below tau at row four.
        assert_eq!(planner.allocate(&[input], &mut drafts), [3]);
        assert_eq!(drafts[0].learned_depth, 0);
        assert_eq!(drafts[0].ids, [3, 4, 5]);
        assert_eq!(drafts[0].confidence.len(), 3);
    }

    #[test]
    fn plain_decode_beats_low_survival() {
        let mut p = profile();
        p.varlen_verify_budget = true;
        let mut planner = SpecPlanner::new(&p, 1);
        planner.reset(0);
        let inputs = [Input::new(Default::default())];
        for (probability, k) in [(0.1, 0), (0.9, 3)] {
            let mut drafts = [Candidates {
                learned_depth: 3,
                ids: vec![7; 3],
                confidence: vec![probability; 3],
                ..Default::default()
            }];
            assert_eq!(planner.allocate(&inputs, &mut drafts), [k]);
        }
    }

    #[test]
    fn history_only_preempts_learned_on_strong_matches() {
        let mut p = profile();
        p.token_recycle = true;
        p.prompt_lookup = true;
        p.suffix_draft = true;
        let mut planner = SpecPlanner::new(&p, 1);
        let mut input = Input::new(Default::default());
        input.depth = 5;
        input.chain_reply = true;
        for h in [vec![7, 8, 7], vec![1, 2, 3, 1, 2]] {
            planner.reset(0);
            planner.ingest(0, &h);
            let mut drafts = [planner.propose(&input, p.n_active)];
            assert_eq!(drafts[0].learned_depth, 5);
            // An empty deterministic learned result allows the weak fallback.
            planner.allocate(std::slice::from_ref(&input), &mut drafts);
            assert_eq!(drafts[0].learned_depth, 0);
            assert!(!drafts[0].ids.is_empty());
        }
        planner.reset(0);
        planner.ingest(0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]);
        let proposal = planner.propose(&input, 1);
        assert_eq!(proposal.ids, [5, 6, 7, 8, 9]);
        assert_eq!(proposal.learned_depth, 0);
        let mut draws = [Draw {
            token: 12,
            logprob: -1.,
            top: vec![],
            next_offset: 0,
        }];
        planner.feedback(&input, &proposal, &mut draws, [], 1.);
        let s = planner.slots[0].as_ref().unwrap();
        assert_eq!(s.learned.widths.explore(5, false), 5);
        assert_eq!(s.history.widths.explore(5, false), 3);
        let cold = s.learned.calibration.survival(&proposal.confidence);
        assert_eq!(cold, s.copy.calibration.survival(&proposal.confidence));
        assert!(s.history.calibration.survival(&proposal.confidence)[0] < cold[0]);
    }

    #[test]
    fn native_relaxation_tracks_slot_boundaries_and_backoff() {
        let mut p = profile();
        p.relax_topk = 2;
        p.relax_thinking_only = true;
        p.relax_auto_backoff = true;
        p.spec_boundaries.begin_thinking_token = Some(1);
        p.spec_boundaries.end_thinking_token = Some(2);
        p.spec_boundaries.tools = vec![3];
        let mut planner = SpecPlanner::new(&p, 2);
        planner.reset(0);
        planner.reset(1);
        planner.ingest(0, &[1]);
        let mut input = Input::new(Default::default());
        input.chain_reply = true;
        input.eos = vec![4];
        let strict = 1u64 << 63;
        assert_eq!(
            planner.relax_rows(&input, &[5, 2, 6, 1, 7, 3, 8]),
            strict | 17
        );
        assert_eq!(planner.relax_rows(&input, &[4, 5]), strict);
        assert_eq!(planner.relax_rows(&input, &[5; 63]), u64::MAX);
        input.use_cached_mask = true;
        assert_eq!(planner.relax_rows(&input, &[5]), strict);
        input.use_cached_mask = false;
        input.desc.slot_id = 1;
        assert_eq!(planner.relax_rows(&input, &[5]), strict);
        input.desc.slot_id = 0;
        for _ in 0..4 {
            planner.slots[0]
                .as_mut()
                .unwrap()
                .guard
                .observe_round(0, Some(true));
        }
        assert_eq!(planner.relax_rows(&input, &[5]), strict);
    }

    #[test]
    fn native_backoff_uses_accept_flags_at_any_temperature() {
        let mut p = profile();
        p.relax_topk = 2;
        p.relax_thinking_only = false;
        p.relax_auto_backoff = true;
        let mut planner = SpecPlanner::new(&p, 1);
        let draft = Candidates {
            ids: vec![8; 4],
            confidence: vec![0.8; 4],
            ..Default::default()
        };
        for temperature in [0., 0.8] {
            for relaxed in [false, true] {
                planner.reset(0);
                let mut input = Input::new(Default::default());
                input.desc.sampler.temperature = temperature;
                input.chain_reply = true;
                let mut draws = vec![
                    Draw {
                        token: 8,
                        logprob: -1.,
                        top: vec![],
                        next_offset: 0,
                    };
                    5
                ];
                planner.feedback(&input, &draft, &mut draws, [relaxed; 4], 1.);
                assert_eq!(planner.relax_rows(&input, &[8]) & 1, u64::from(!relaxed));
            }
        }
    }

    #[test]
    fn fuzzy_requires_known_distribution_and_stops_are_strict() {
        let mut p = profile();
        p.relax_thinking_only = false;
        p.draft_fuzzy_js = 0.2;
        let top = [(8, -0.01), (9, -5.)];
        assert!(!relax(&p, &top, 8, -0.01, false));
        assert!(relax(&p, &top, 8, -0.01, true));
        p.relax_topk = 2;
        assert!(relax(&p, &top, 8, -0.01, false));
        let mut planner = SpecPlanner::new(&p, 1);
        for (stops, expected) in [(vec![], 8), (vec![8], 9), (vec![9], 9)] {
            planner.reset(0);
            let mut input = Input::new(Default::default());
            input.chain_reply = true;
            input.eos = stops;
            let mut draws = [Draw {
                token: 9,
                logprob: -5.,
                top: top.to_vec(),
                next_offset: 0,
            }];
            let draft = Candidates {
                ids: vec![8],
                confidence: vec![0.99],
                learned_depth: 1,
                ..Default::default()
            };
            planner.feedback(&input, &draft, &mut draws, [], 1.);
            assert_eq!(draws[0].token, expected);
        }
    }
}
// @end
