//! Absolute, exclusive endpoints. The live Target ID is outside this plan.
use crate::planner::Profile;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CedMode {
    Off,
    Exact,
    Fast,
}

impl Profile {
    pub fn ced_mode(&self) -> CedMode {
        // @card model_deepseek_v41_flash
        if !self.deepseek_v41()
            || self.yoco_replay_tokens != 0
            || matches!(self.draft.as_str(), "eagle3" | "dflash2")
            || self.drafter_ko.is_some()
            || self.drafter_batch.is_some()
        {
            return CedMode::Off;
        }
        self.prefill_ced_mode.unwrap_or(CedMode::Exact)
        // @end CedMode::Off
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CedPlan {
    pub split: usize,
    pub tail: usize,
}
impl CedPlan {
    pub fn new(end: usize, mode: CedMode, draft: bool) -> Self {
        if mode == CedMode::Off {
            return Self::default();
        }
        let window = 128usize;
        let need = if mode == CedMode::Exact {
            (40 - 20) * (window - 1) + 1
        } else {
            window
        };
        let tail = (need.div_ceil(window) + usize::from(draft)) * window;
        Self {
            split: (end / window * window).saturating_sub(tail),
            tail,
        }
    }
    pub fn publishable(self, end: usize) -> bool {
        self.split == 0 || end >= self.split + self.tail
    }
}

// @card model_deepseek_v41_flash
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absolute_endpoint_and_cache() {
        for line in include_str!("../../../tests/models/ced_vectors.csv").lines() {
            let v: Vec<usize> = line.split(',').map(|x| x.parse().unwrap()).collect();
            for (k, mode, draft, tail) in [
                (1, CedMode::Exact, false, 2560),
                (2, CedMode::Exact, true, 2688),
                (3, CedMode::Fast, false, 128),
                (4, CedMode::Fast, true, 256),
            ] {
                let plan = CedPlan::new(v[0], mode, draft);
                assert_eq!((plan.split, plan.tail), (v[k], tail));
                if plan.split > 0 {
                    assert!(!plan.publishable(plan.split + tail - 1));
                    assert!(plan.publishable(plan.split + tail));
                }
            }
        }
    }
}
// @end
