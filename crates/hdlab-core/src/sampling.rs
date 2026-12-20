use anyhow::{Context, Result, ensure};
pub use hdlab_sys::SamplerC;

/// Valid SamplerC::stop_flags bits: bit 0 = EOS, bit 1 = stop token IDs, bit 2 = stop strings.
pub const STOP_FLAGS_MASK: u32 = 0b111;

pub fn validate(s: &SamplerC, vocab: usize, limit: u32) -> Result<()> {
    ensure!(
        s.temperature.is_finite()
            && s.temperature >= 0.0
            && s.top_p > 0.0
            && s.top_p <= 1.0
            && (0.0..=1.0).contains(&s.min_p)
    );
    ensure!(
        s.repetition_penalty.is_finite()
            && s.repetition_penalty > 0.0
            && s.presence_penalty.is_finite()
            && s.frequency_penalty.is_finite()
    );
    ensure!(
        s.top_k as usize <= vocab
            && s.logprobs_k <= limit
            && s.logprobs_k as usize <= vocab
            && s.logprobs_requested <= 1
            && (s.stop_flags & !STOP_FLAGS_MASK) == 0
            && s.lang_guard_flags <= 1
    );
    Ok(())
}
#[derive(Debug, Clone, PartialEq)]
pub struct Draw {
    pub token: u32,
    pub logprob: f64,
    pub top: Vec<(u32, f64)>,
    pub next_offset: u64,
}
fn uniform(seed: u64, offset: u64) -> f64 {
    // SplitMix64 evaluated at an absolute draw index.
    let mut z = seed.wrapping_add(offset.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((z ^ (z >> 31)) >> 11) as f64 / 9007199254740992.0
}
pub fn allowed(mask: &[u32], token: u32) -> bool {
    mask.get(token as usize / 32)
        .is_some_and(|word| word & (1 << (token % 32)) != 0)
}
/// Pure proposal. Install next_offset only if this target draw commits.
pub fn sample(s: &SamplerC, logits: &[f32], history: &[u32], mask: Option<&[u32]>) -> Result<Draw> {
    let mut counts = vec![0u32; logits.len()];
    for &id in history {
        let c = counts
            .get_mut(id as usize)
            .context("invalid history token")?;
        *c = c.checked_add(1).context("penalty counter overflow")?;
    }
    sample_counted(s, logits, &counts, mask)
}

/// Reuse committed per-ID counts, including the last processed input once.
pub fn sample_counted(
    s: &SamplerC,
    logits: &[f32],
    counts: &[u32],
    mask: Option<&[u32]>,
) -> Result<Draw> {
    ensure!(counts.len() == logits.len());
    validate(s, logits.len(), u32::MAX)?;
    ensure!(logits.len() <= u32::MAX as usize);
    if let Some(m) = mask {
        ensure!(m.len() == logits.len().div_ceil(32));
        let rem = logits.len() % 32;
        ensure!(rem == 0 || m[m.len() - 1] >> rem == 0);
    }
    let mut scores = Vec::new();
    for (i, &value) in logits.iter().enumerate() {
        ensure!(value.is_finite());
        let id = i as u32;
        if mask.is_some_and(|m| !allowed(m, id)) {
            continue;
        }
        let mut x = f64::from(value);
        let count = counts[i];
        if count > 0 {
            let penalty = f64::from(s.repetition_penalty);
            x = if x > 0. { x / penalty } else { x * penalty };
            x -= f64::from(s.presence_penalty) + count as f64 * f64::from(s.frequency_penalty);
        }
        scores.push((id, x));
    }
    ensure!(!scores.is_empty(), "grammar or guard excluded every token");
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let max = scores[0].1;
    let next_offset = if s.temperature == 0. {
        let logs = s.logprobs_requested != 0 || s.logprobs_k != 0;
        let log_mass = if logs {
            scores.iter().map(|v| (v.1 - max).exp()).sum::<f64>().ln()
        } else {
            0.
        };
        let logprob = |score: f64| (score - max - log_mass).clamp(-f64::from(f32::MAX), 0.);
        return Ok(Draw {
            token: scores[0].0,
            logprob: logprob(max),
            top: scores
                .iter()
                .take(s.logprobs_k as usize)
                .map(|&(id, x)| (id, logprob(x)))
                .collect(),
            next_offset: s.rng_offset,
        });
    } else {
        if s.top_k != 0 {
            scores.truncate(s.top_k as usize)
        }
        for (_, p) in &mut scores {
            *p = ((*p - max) / f64::from(s.temperature)).exp()
        }
        scores.retain(|&(_, p)| p > 0. && p >= f64::from(s.min_p));
        if s.top_p < 1. {
            let goal = scores.iter().map(|v| v.1).sum::<f64>() * f64::from(s.top_p);
            let mut mass = 0.;
            let n = scores
                .iter()
                .position(|&(_, p)| {
                    mass += p;
                    mass >= goal
                })
                .unwrap_or(scores.len() - 1)
                + 1;
            scores.truncate(n);
        }
        s.rng_offset.checked_add(1).context("RNG exhausted")?
    };
    let mass = scores.iter().map(|v| v.1).sum::<f64>();
    let logprob = |p: f64| (p.ln() - mass.ln()).clamp(-f64::from(f32::MAX), 0.);
    let mut selector = uniform(s.rng_seed, s.rng_offset) * mass;
    let &(token, p) = scores
        .iter()
        .find(|v| {
            selector -= v.1;
            selector < 0.
        })
        .unwrap_or(scores.last().unwrap());
    let mut top = Vec::new();
    if s.logprobs_requested != 0 {
        top.extend(
            scores
                .iter()
                .take(s.logprobs_k as usize)
                .map(|&(id, p)| (id, logprob(p))),
        );
    }
    Ok(Draw {
        token,
        logprob: if s.logprobs_requested != 0 {
            logprob(p)
        } else {
            0.
        },
        top,
        next_offset,
    })
}

#[derive(Clone, Debug)]
pub struct StopMatcher {
    stops: Vec<Vec<u8>>,
    pending: Vec<u8>,
    stopped: bool,
}
impl StopMatcher {
    pub fn new(stops: &[String]) -> Result<Self> {
        ensure!(stops.iter().all(|s| !s.is_empty()));
        Ok(Self {
            stops: stops.iter().map(|v| v.as_bytes().to_vec()).collect(),
            pending: vec![],
            stopped: false,
        })
    }
    pub fn stopped(&self) -> bool {
        self.stopped
    }
    pub fn push(&mut self, bytes: &[u8]) -> Result<String> {
        if self.stopped {
            return Ok(String::new());
        }
        self.pending.extend_from_slice(bytes);
        let hit = self
            .stops
            .iter()
            .filter_map(|s| self.pending.windows(s.len()).position(|w| w == s))
            .min();
        if let Some(i) = hit {
            self.stopped = true;
            self.pending.truncate(i);
            return Ok(String::from_utf8(std::mem::take(&mut self.pending))?);
        }
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => return Err(e.into()),
        };
        let mut end = valid;
        for stop in &self.stops {
            let n = (1..=self.pending.len().min(stop.len() - 1))
                .rev()
                .find(|&n| self.pending.ends_with(&stop[..n]))
                .unwrap_or(0);
            end = end.min(self.pending.len() - n);
        }
        Ok(String::from_utf8(self.pending.drain(..end).collect())?)
    }
    /// A length or token stop may cut a byte token inside a UTF-8 scalar.
    pub fn finish_valid(&mut self) -> String {
        self.stopped = true;
        let bytes = std::mem::take(&mut self.pending);
        let n = std::str::from_utf8(&bytes).map_or_else(|e| e.valid_up_to(), str::len);
        String::from_utf8(bytes[..n].to_vec()).unwrap()
    }
    pub fn finish(&mut self) -> Result<String> {
        self.stopped = true;
        Ok(String::from_utf8(std::mem::take(&mut self.pending))?)
    }
}

/// Streaming script policy. Syntax, code and tool payloads are explicit
/// exemptions supplied by the parser, never an override of a grammar mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    Latin,
    Han,
    Cyrillic,
    Hangul,
}
#[derive(Clone, Debug, Default)]
pub struct LangGuard {
    pub script: Option<Script>,
    partial: Vec<u8>,
}
fn char_allowed(mut script: Option<Script>, ch: char) -> Result<Option<Script>> {
    let detected = match ch as u32 {
        0x41..=0x5a | 0x61..=0x7a | 0xc0..=0xd6 | 0xd8..=0xf6 | 0xf8..=0x24f => Script::Latin,
        0x4e00..=0x9fff => Script::Han,
        0x400..=0x52f => Script::Cyrillic,
        0x1100..=0x11ff | 0x3130..=0x318f | 0xa960..=0xa97f | 0xac00..=0xd7a3 | 0xd7b0..=0xd7ff => {
            Script::Hangul
        }
        _ if ch.is_alphabetic() => anyhow::bail!("unsupported script"),
        _ => return Ok(script),
    };
    ensure!(
        *script.get_or_insert(detected) == detected,
        "disallowed script switch"
    );
    Ok(script)
}
impl LangGuard {
    pub fn advance_generation(
        &mut self,
        bytes: &[u8],
        grammar: bool,
        reasoning: bool,
    ) -> Result<()> {
        if reasoning {
            self.partial.clear();
            return Ok(());
        }
        self.advance(bytes, grammar)
    }

    pub fn advance(&mut self, bytes: &[u8], exempt: bool) -> Result<()> {
        if bytes.starts_with(&[0xff]) || bytes == b"</think>" {
            ensure!(
                exempt || self.partial.is_empty(),
                "control token inside incomplete UTF-8 scalar"
            );
            if exempt {
                self.partial.clear();
            }
            return Ok(());
        }
        let mut next = self.clone();
        next.partial.extend_from_slice(bytes);
        let len = match std::str::from_utf8(&next.partial) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => return Err(e.into()),
        };
        if !exempt {
            for ch in std::str::from_utf8(&next.partial[..len])?.chars() {
                next.script = char_allowed(next.script, ch)?;
            }
        }
        next.partial.drain(..len);
        if !exempt && !next.partial.is_empty() {
            // from_utf8 validated the prefix. Each missing byte supplies six low bits.
            let lead = next.partial[0];
            let width = lead.leading_ones() as usize;
            let prefix = next.partial[1..]
                .iter()
                .fold(u32::from(lead & (0x7f >> width)), |cp, b| {
                    (cp << 6) | u32::from(b & 0x3f)
                });
            let bits = 6 * (width - next.partial.len());
            let floor = [0, 0, 0x80, 0x800, 0x10000][width];
            let min_cp = (prefix << bits).max(floor);
            let max_cp = (((prefix + 1) << bits) - 1).min(0x10ffff);
            ensure!(
                (min_cp..=max_cp)
                    .filter_map(char::from_u32)
                    .any(|ch| char_allowed(next.script, ch).is_ok()),
                "unreachable allowed UTF-8 prefix"
            );
        }
        *self = next;
        Ok(())
    }
    pub(crate) fn incomplete(&self) -> bool {
        !self.partial.is_empty()
    }
    pub fn intersect(&self, mask: &mut [u32], vocab: &[Vec<u8>], exempt: bool) -> Result<()> {
        ensure!(mask.len() == vocab.len().div_ceil(32));
        for (i, token) in vocab.iter().enumerate() {
            if allowed(mask, i as u32) && self.clone().advance(token, exempt).is_err() {
                mask[i / 32] &= !(1 << (i % 32))
            }
        }
        ensure!(mask.iter().any(|&w| w != 0), "empty guard mask");
        Ok(())
    }
}

#[test]
fn extreme_logprobs_fit_f32() {
    let mut params = SamplerC {
        temperature: 1e-38,
        top_p: 1.,
        repetition_penalty: 1.,
        logprobs_requested: 1,
        logprobs_k: 2,
        ..Default::default()
    };
    for logits in [&[10., 0.][..], &[10., 0., -5.]] {
        let draw = sample(&params, logits, &[], None).unwrap();
        assert_eq!(draw.logprob, 0.);
        assert_eq!(draw.top, [(0, 0.)]);
    }
    for (logits, penalty) in [([3e38, -3e38], 1.), ([10., 0.], 1e-38), ([0., -10.], 1e38)] {
        params.repetition_penalty = penalty;
        for temperature in [0., 1.] {
            params.temperature = temperature;
            let draw = sample(&params, &logits, &[0, 1], None).unwrap();
            assert_eq!(draw.logprob, 0.);
            assert_eq!(draw.top[0], (0, 0.));
            if temperature == 0. {
                assert_eq!(draw.top[1], (1, -f64::from(f32::MAX)));
            } else {
                assert_eq!(draw.top.len(), 1);
            }
        }
    }
}

#[test]
fn full_top_p_keeps_subnormal_tail() {
    let params = SamplerC {
        temperature: 1.,
        top_p: 1.,
        repetition_penalty: 1.,
        logprobs_requested: 1,
        logprobs_k: 3,
        ..Default::default()
    };
    let draw = sample(&params, &[0., 0., -745.], &[], None).unwrap();
    assert_eq!(draw.top[2], (2, (-745_f64).exp().ln() - 2_f64.ln()));
}

#[test]
fn greedy_full_mass_without_top_list() {
    for k in [0, 2] {
        let params = SamplerC {
            temperature: 0.,
            top_p: 1.,
            repetition_penalty: 1.,
            logprobs_requested: 1,
            logprobs_k: k,
            top_k: 1,
            ..Default::default()
        };
        let draw = sample(&params, &[0., 0.], &[], None).unwrap();
        assert_eq!(
            draw,
            sample(&params, &[0., 0., 8.], &[], Some(&[3])).unwrap()
        );
        assert_eq!(draw.token, 0);
        assert_eq!(draw.top.len(), k as usize);
        assert!((draw.logprob + std::f64::consts::LN_2).abs() < 1e-7);
    }
}

#[test]
fn arithmetic_signs_are_script_neutral() {
    let vocab = crate::grammar::Vocabulary::byte_level().unwrap();
    for (expression, suffix) in [("3×4", "는 12입니다"), ("8÷2", "")] {
        for script in [None, Some(Script::Hangul)] {
            let mut guard = LangGuard {
                script,
                ..Default::default()
            };
            for part in [expression, suffix, "한"] {
                for byte in part.bytes() {
                    let mut mask = [u32::MAX; 9];
                    vocab
                        .guard_mask(&guard, &mut mask, &[vocab.eos], true)
                        .unwrap();
                    assert!(allowed(&mask, u32::from(byte)));
                    guard.advance(&[byte], false).unwrap();
                }
                if part == expression {
                    assert_eq!(guard.script, script);
                }
            }
            assert_eq!(guard.script, Some(Script::Hangul));
        }
    }
}

#[test]
fn hangul_guard_isolated_from_reasoning() {
    let mut guard = LangGuard {
        script: Some(Script::Hangul),
        ..Default::default()
    };
    guard.advance(&[0xed], false).unwrap();
    for piece in ["English + π", "</thi", "nk>", "</think>\n\n"] {
        guard
            .advance_generation(piece.as_bytes(), false, true)
            .unwrap();
        assert!(!guard.incomplete());
    }
    guard
        .advance_generation("한".as_bytes(), false, false)
        .unwrap();
    assert!(guard.advance_generation(b"A", false, false).is_err());
}

#[test]
fn partial_scalar_must_reach_allowed_script_without_controls() {
    let mut guard = LangGuard {
        script: Some(Script::Hangul),
        ..Default::default()
    };
    for prefix in [&[0xd0][..], &[0xe5], &[0xe4, 0xb8]] {
        assert!(guard.advance(prefix, false).is_err());
        assert!(!guard.incomplete());
    }
    guard.advance(&[0xed, 0x95], false).unwrap();
    for token in [b"</think>".as_slice(), b"\xffcontrol"] {
        assert!(guard.advance(token, false).is_err());
        assert!(guard.incomplete());
        let mut exempt = guard.clone();
        exempt.advance(token, true).unwrap();
        assert!(!exempt.incomplete());
    }
    guard.advance(&[0x9c], false).unwrap();
    guard.script = Some(Script::Latin);
    assert!(guard.advance(&[0xeb], false).is_err());
}

#[test]
fn every_allowed_lead_has_a_continuation_without_eos() {
    let vocab = crate::grammar::Vocabulary::byte_level().unwrap();
    for script in [
        None,
        Some(Script::Latin),
        Some(Script::Han),
        Some(Script::Cyrillic),
        Some(Script::Hangul),
    ] {
        let guard = LangGuard {
            script,
            ..Default::default()
        };
        let mut mask = [u32::MAX; 9];
        vocab
            .guard_mask(&guard, &mut mask, &[vocab.eos], true)
            .unwrap();
        for id in 0..256 {
            if allowed(&mask, id) {
                let mut next = guard.clone();
                next.advance(&[id as u8], false).unwrap();
                if next.incomplete() {
                    let mut continuation = [u32::MAX; 9];
                    vocab
                        .guard_mask(&next, &mut continuation, &[vocab.eos], true)
                        .unwrap();
                    assert!((0x80..=0xbf).any(|i| allowed(&continuation, i)));
                }
            }
        }
    }
}
