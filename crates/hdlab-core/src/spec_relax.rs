//! Feedback for native accepted prefixes and optional uncommitted corrections.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize, Debug)]
pub struct Boundaries {
    pub begin_thinking_token: Option<u32>,
    pub end_thinking_token: Option<u32>,
    pub tools: Vec<u32>,
}
impl Boundaries {
    pub fn control(&self, t: u32) -> bool {
        Some(t) == self.begin_thinking_token
            || Some(t) == self.end_thinking_token
            || self.tools.contains(&t)
    }
}
#[derive(Clone, Default)]
pub struct ThinkingRelaxController {
    thinking: bool,
    tool: bool,
}
impl ThinkingRelaxController {
    pub fn push(&mut self, t: u32, b: &Boundaries) {
        if b.tools.contains(&t) {
            self.tool = true;
            self.thinking = false;
        } else if Some(t) == b.end_thinking_token {
            self.thinking = false;
        } else if Some(t) == b.begin_thinking_token && b.end_thinking_token.is_some() {
            self.thinking = true;
            self.tool = false;
        }
    }
    pub fn eligible(&self, thinking_only: bool, grammar: bool) -> bool {
        !grammar && !self.tool && (!thinking_only || self.thinking)
    }
    /// A log probability difference equals the corresponding logit gap.
    pub fn within_delta(top: &[(u32, f64)], draft: u32, k: u32, delta: f32) -> bool {
        top.first().is_some_and(|&(_, best)| {
            top.iter()
                .take(k as usize)
                .any(|&(t, score)| t == draft && (0.0..=f64::from(delta)).contains(&(best - score)))
        })
    }
}

pub struct AdaptiveRelaxGuard {
    strict_ema: f64,
    after_relax: bool,
    failures: u8,
    cooldown: u8,
}
impl Default for AdaptiveRelaxGuard {
    fn default() -> Self {
        Self {
            strict_ema: 1.,
            after_relax: false,
            failures: 0,
            cooldown: 0,
        }
    }
}
impl AdaptiveRelaxGuard {
    pub fn ready(&self) -> bool {
        self.cooldown == 0
    }
    pub fn observe_round(&mut self, accepted: usize, correction: Option<bool>) {
        self.observe_prefix(std::iter::repeat_n(false, accepted), correction);
    }

    /// Consume every committed result, including consecutive native relaxed
    /// accepts. Cooldown advances once per round, even for a full K-token match.
    pub fn observe_prefix(
        &mut self,
        relaxed: impl IntoIterator<Item = bool>,
        correction: Option<bool>,
    ) {
        for relaxed in relaxed {
            self.observe_token(!relaxed, relaxed);
        }
        if let Some(relaxed) = correction {
            self.observe_token(false, relaxed);
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            if self.cooldown == 0 {
                self.strict_ema = 0.5;
            }
        } else if self.failures >= 3 || self.strict_ema < 0.25 {
            self.cooldown = 16;
            self.failures = 0;
            self.after_relax = false;
        }
    }
    fn observe_token(&mut self, strict: bool, relaxed: bool) {
        self.strict_ema = 0.875 * self.strict_ema + 0.125 * f64::from(strict);
        if strict {
            self.failures = 0
        } else if self.after_relax {
            self.failures = self.failures.saturating_add(1);
        }
        self.after_relax = relaxed;
    }
}

pub struct TypicalPosteriorAcceptor {
    pub eps: f64,
    pub alpha: f64,
}
impl TypicalPosteriorAcceptor {
    pub fn accepts(&self, p: f64, entropy: f64) -> bool {
        entropy.is_finite()
            && entropy >= 0.
            && (0.0..=1.).contains(&p)
            && p > self.eps.min(self.alpha * (-entropy).exp())
    }
}

pub struct FuzzySdAcceptor {
    pub max_js: f64,
    pub max_tv: f64,
}
impl FuzzySdAcceptor {
    /// Both inputs must be probabilities, never confidence-head scores.
    /// Inputs use a common support. Include omitted mass as a residual bin.
    pub fn accepts(&self, p: &[f64], q: &[f64]) -> bool {
        let valid = |x: &[f64]| {
            x.iter().all(|v| (0.0..=1.).contains(v)) && (x.iter().sum::<f64>() - 1.).abs() < 1e-5
        };
        if p.len() != q.len() || !valid(p) || !valid(q) {
            return false;
        }
        let mut js = 0.;
        let mut tv = 0.;
        for (&a, &b) in p.iter().zip(q) {
            let m = (a + b) / 2.;
            if a > 0. {
                js += 0.5 * a * (a / m).ln();
            }
            if b > 0. {
                js += 0.5 * b * (b / m).ln();
            }
            tv += 0.5 * (a - b).abs();
        }
        js <= self.max_js && tv <= self.max_tv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_at_boundaries() {
        let b = Boundaries {
            begin_thinking_token: Some(1),
            end_thinking_token: Some(2),
            tools: vec![3],
        };
        let mut c = ThinkingRelaxController::default();
        assert!(!c.eligible(true, false));
        c.push(1, &b);
        assert!(c.eligible(true, false) && !c.eligible(true, true));
        let top = [(4, -1.), (5, -1.25)];
        assert!(ThinkingRelaxController::within_delta(&top, 5, 2, 0.25));
        assert!(!ThinkingRelaxController::within_delta(&top, 5, 1, 1.));
        assert!(!ThinkingRelaxController::within_delta(&top, 5, 2, 0.1));
        c.push(2, &b);
        assert!(!c.eligible(true, false));
        c.push(1, &b);
        c.push(3, &b);
        assert!(!c.eligible(false, false));
    }
    #[test]
    fn collapse_and_recovery() {
        let mut g = AdaptiveRelaxGuard::default();
        for _ in 0..4 {
            g.observe_round(0, Some(true));
        }
        assert!(!g.ready());
        for _ in 0..16 {
            assert!(!g.ready());
            g.observe_round(63, None);
        }
        assert!(g.ready());
        for _ in 0..11 {
            g.observe_round(0, Some(false));
        }
        assert!(!g.ready());
    }
    #[test]
    fn consecutive_native_accepts_tick_one_round() {
        let mut g = AdaptiveRelaxGuard::default();
        g.observe_prefix([false, true, true, true, true], None);
        assert!(!g.ready());
        for _ in 0..15 {
            g.observe_prefix([false; 8], None);
            assert!(!g.ready());
        }
        g.observe_round(1, None);
        assert!(g.ready());
    }
    #[test]
    fn posterior_and_divergence() {
        let t = TypicalPosteriorAcceptor {
            eps: 0.2,
            alpha: 0.3,
        };
        assert!(!t.accepts(0.2, 0.));
        assert!(t.accepts(0.1, 2.));
        let f = FuzzySdAcceptor {
            max_js: 0.01,
            max_tv: 0.1,
        };
        assert!(f.accepts(&[0.5, 0.5], &[0.51, 0.49]));
        assert!(!f.accepts(&[1., 0.], &[0., 1.]));
        assert!(!f.accepts(&[0.5], &[0.5]));
    }
}
