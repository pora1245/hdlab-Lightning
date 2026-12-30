//! Allocation over monotone cumulative survival curves.
use std::{cmp::Reverse, collections::BinaryHeap};

pub struct GlobalVerifyBudgetPlanner {
    pub rows: usize,
}
impl GlobalVerifyBudgetPlanner {
    pub fn new(limit: u32, chunk: u32, active: usize) -> Self {
        let rows = if limit == 0 {
            256.max(active.saturating_mul(16))
        } else {
            limit as usize
        };
        Self {
            rows: rows.min(chunk as usize),
        }
    }
    /// At any fixed total the next row has the same incremental cost
    /// for every slot. Merge the decreasing marginals and retain the best
    /// ratio across *all* totals, including across graph tile cost jumps.
    pub fn allocate(
        &self,
        survival: &[Vec<f64>],
        max_ctx: u64,
        cost: impl Fn(usize, usize, u64) -> f64,
    ) -> Vec<usize> {
        self.allocate_with_copies(survival, |_| None, max_ctx, cost)
    }

    /// Some(priority) marks a copy stream. Reserve anchors first, then
    /// indivisible copy blocks by lane and expected gain per additional row.
    pub fn allocate_with_copies(
        &self,
        survival: &[Vec<f64>],
        copy_priority: impl Fn(usize) -> Option<bool>,
        max_ctx: u64,
        cost: impl Fn(usize, usize, u64) -> f64,
    ) -> Vec<usize> {
        let c = survival.len();
        let mut heap = BinaryHeap::new();
        let mut order = Vec::new();
        let mut depth = vec![0; c];
        let mut expected = c as f64;
        let mut used = c;
        let mut bundles = BinaryHeap::new();
        let bundle = |i: usize, start: usize, end: usize, priority: bool| {
            let block = survival[i].get(start..end)?;
            let gain = block.iter().sum::<f64>() / block.len() as f64;
            (gain > 0. && gain <= 1.).then_some((
                priority,
                gain.to_bits(),
                Reverse(end),
                Reverse(i),
            ))
        };
        for i in 0..c {
            if let Some(priority) = copy_priority(i) {
                bundles.extend(bundle(i, 0, 31, priority));
            }
        }
        while let Some((priority, _, Reverse(end), Reverse(i))) = bundles.pop() {
            let start = depth[i];
            if used + (end - start) <= self.rows {
                expected += survival[i][start..end].iter().sum::<f64>();
                depth[i] = end;
                used += end - start;
                if end == 31 {
                    bundles.extend(bundle(i, 31, 63, priority));
                }
            }
        }
        let mut best = expected / cost(c, used, max_ctx);
        let mut take = 0;
        let score = |i: usize, j: usize| {
            survival[i]
                .get(j)
                .copied()
                .filter(|p| *p > 0. && *p <= 1.)
                .map(|p| (p.to_bits(), Reverse(i)))
        };
        for i in 0..c {
            if copy_priority(i).is_none() {
                heap.extend(score(i, 0));
            }
        }
        while order.len() < self.rows.saturating_sub(used) {
            let Some((bits, Reverse(i))) = heap.pop() else {
                break;
            };
            expected += f64::from_bits(bits);
            order.push(i);
            depth[i] += 1;
            heap.extend(score(i, depth[i]));
            let rate = expected / cost(c, used + order.len(), max_ctx);
            if rate > best {
                take = order.len();
                best = rate;
            }
        }
        for &i in &order[take..] {
            depth[i] -= 1;
        }
        depth
    }
}

const BUCKETS: [usize; 6] = [0, 3, 7, 15, 31, 63];
pub struct WidthBucketSelector {
    buckets: Vec<usize>,
    rate: Vec<Option<f64>>,
    rounds: usize,
}
impl Default for WidthBucketSelector {
    fn default() -> Self {
        Self::new(63, false)
    }
}
impl WidthBucketSelector {
    pub fn new(max_k: usize, copy: bool) -> Self {
        let mut buckets: Vec<_> = BUCKETS
            .into_iter()
            .filter(|&k| k <= max_k && (!copy || k >= 31))
            .collect();
        if !copy && buckets.last() != Some(&max_k) {
            buckets.push(max_k);
        }
        Self {
            rate: vec![None; buckets.len()],
            buckets,
            rounds: 0,
        }
    }

    pub fn observe(&mut self, k: usize, accepted: usize, round_ms: f64) {
        if !round_ms.is_finite() || round_ms <= 0. {
            return;
        }
        if let Some((i, _)) = self
            .buckets
            .iter()
            .enumerate()
            .min_by_key(|&(_, &width)| width.abs_diff(k))
        {
            let rate = accepted as f64 / round_ms;
            self.rate[i] = Some(self.rate[i].map_or(rate, |old| 0.8 * old + 0.2 * rate));
            self.rounds += 1;
        }
    }
    fn active(&self, cap: usize, copy: bool) -> std::ops::Range<usize> {
        let first = self.buckets.partition_point(|&b| copy && b < 31);
        let mut last = self.buckets.partition_point(|&b| b <= cap);
        // Clamp a partial trailing tile to the request cap. Copies always
        // require a complete block, including near a stop boundary.
        if !copy && last < self.buckets.len() && last > 0 && self.buckets[last - 1] < cap {
            last += 1;
        }
        first..last
    }
    pub fn select(&self, cap: usize, copy: bool) -> usize {
        let active = self.active(cap, copy);
        active
            .clone()
            .filter(|&i| self.rate[i].is_some())
            .max_by(|&a, &b| self.rate[a].partial_cmp(&self.rate[b]).unwrap())
            .or_else(|| active.last())
            .map_or(0, |i| self.buckets[i].min(cap))
    }
    /// Probe unwarmed buckets and periodically rechallenge a warmed incumbent.
    pub fn explore(&self, cap: usize, copy: bool) -> usize {
        if !copy && cap < 3 {
            return cap;
        }
        let active = self.active(cap, copy);
        if !active.is_empty() && self.rounds > 0 && self.rounds.is_multiple_of(32) {
            return self.buckets[active.start + (self.rounds / 32) % active.len()].min(cap);
        }
        if let Some(i) = active.rev().find(|&i| self.rate[i].is_none()) {
            return self.buckets[i].min(cap);
        }
        self.select(cap, copy)
    }
}

pub struct MicroCohortGrouper;
impl MicroCohortGrouper {
    pub fn group(depths: &[usize]) -> Vec<(usize, Vec<usize>)> {
        let mut groups = BUCKETS.map(|k| (k, Vec::new()));
        for (i, &k) in depths.iter().enumerate() {
            groups[BUCKETS.partition_point(|&b| b < k)].1.push(i);
        }
        groups.into_iter().filter(|(_, g)| !g.is_empty()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn greedy_beats_uniform_and_respects_anchor_cost() {
        let s = vec![vec![0.99, 0.95, 0.9, 0.85], vec![0.2, 0.1]];
        let p = GlobalVerifyBudgetPlanner::new(6, 512, 2);
        let k = p.allocate(&s, 100, |c, r, m| {
            assert_eq!((c, m), (2, 100));
            10. + r as f64
        });
        assert_eq!(k, [4, 0]);
        assert!(s[0][2] + s[0][3] > s[1].iter().sum());
        assert_eq!(p.allocate(&s, 0, |_, r, _| r as f64), [0, 0]);
        assert_eq!(
            GlobalVerifyBudgetPlanner::new(1, 64, 2).allocate(&s, 0, |_, _, _| 1.),
            [0, 0]
        );
        assert_eq!(GlobalVerifyBudgetPlanner::new(0, 512, 20).rows, 320);
    }
    #[test]
    fn copy_bundles_do_not_starve() {
        for (rows, streams, allocated) in [(48, 2, 1), (256, 9, 7)] {
            let p = GlobalVerifyBudgetPlanner { rows };
            let curves = vec![vec![0.99; 31]; streams];
            let k = p.allocate_with_copies(&curves, |i| Some(i == streams - 1), 0, |_, _, _| 1.);
            assert_eq!(k[streams - 1], 31);
            assert_eq!(k.iter().filter(|&&n| n == 31).count(), allocated);
            assert_eq!(k.iter().sum::<usize>(), 31 * allocated);
        }
        let curves = [vec![0.7; 63], vec![0.95; 63], vec![0.5; 10]];
        for (rows, expected) in [(39, [0, 31, 5]), (70, [0, 63, 4])] {
            let p = GlobalVerifyBudgetPlanner { rows };
            assert_eq!(
                p.allocate_with_copies(&curves, |i| (i < 2).then_some(false), 0, |_, _, _| 1.),
                expected
            );
        }
    }

    #[test]
    fn configured_caps_and_partial_observations() {
        for cap in [5, 6] {
            assert_eq!(WidthBucketSelector::default().explore(cap, false), cap);
            let mut b = WidthBucketSelector::new(cap, false);
            assert_eq!(b.explore(cap, false), cap);
            b.observe(cap, 3, 2.);
            assert_eq!(b.select(cap, false), cap);
            assert_eq!(*b.rate.last().unwrap(), Some(1.5));
        }
        let mut b = WidthBucketSelector::new(15, false);
        b.observe(4, 2, 1.);
        b.observe(10, 5, 2.);
        assert_eq!(b.rounds, 2);
        assert_eq!(b.rate, [None, Some(2.), Some(2.5), None]);
        assert_eq!(b.select(15, false), 7);
    }

    #[test]
    fn tile_jump_and_cohorts() {
        let p = GlobalVerifyBudgetPlanner { rows: 4 };
        assert_eq!(
            p.allocate(&[vec![0.9; 3]], 1, |_, r, _| if r == 1 { 1. } else { 2. }),
            [3]
        );
        assert_eq!(
            MicroCohortGrouper::group(&[31, 0, 1, 3, 4, 8, 16, 32, 63]),
            vec![
                (0, vec![1]),
                (3, vec![2, 3]),
                (7, vec![4]),
                (15, vec![5]),
                (31, vec![0, 6]),
                (63, vec![7, 8])
            ]
        );
    }
    #[test]
    fn speed_beats_raw_acceptance() {
        let mut b = WidthBucketSelector::default();
        for k in BUCKETS {
            b.observe(k, k, if k >= 31 { 8. } else { 1. });
        }
        assert_eq!(b.select(63, false), 15);
        assert_eq!(b.select(63, true), 63);
        b.observe(31, 31, 0.1);
        assert_eq!(b.select(31, false), 31);
    }
}
