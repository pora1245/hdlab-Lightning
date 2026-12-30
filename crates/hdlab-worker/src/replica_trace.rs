//! Trace-only replay of short, unique, uncached prompts. Keep the exact
//! model inputs and row ownership fixed when testing LM head placement.
use super::{Context, Duration, Input, Instant, Result, ensure};

pub(super) struct Replay {
    widths: Vec<usize>,
    tokens: usize,
    step: usize,
    order: Vec<u64>,
    waiting: Option<Instant>,
}

impl Replay {
    pub fn from_env(slots: usize) -> Result<Option<Self>> {
        let Some(value) = std::env::var_os("HDLAB_REPLICA_TRACE_BATCHES") else {
            return Ok(None);
        };
        // @card model_deepseek_v41_flash
        ensure!(
            std::env::var("HDLAB_DSV41_TRACE_REPLICA_LOGITS").as_deref() == Ok("1"),
            "fixed batches require replica logits tracing"
        );
        // @end ensure!(false, "fixed batches require replica logits tracing");
        Ok(Some(Self::parse(
            value.to_str().context("invalid trace schedule")?,
            slots,
        )?))
    }

    fn parse(spec: &str, slots: usize) -> Result<Self> {
        let (rows, tokens) = spec.split_once(':').context("expected widths:tokens")?;
        let mut widths = rows
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        let tokens = tokens.parse()?;
        ensure!(
            tokens > 0 && widths.iter().all(|&n| n > 0 && n <= slots),
            "invalid trace dimensions"
        );
        widths.reverse();
        Ok(Self {
            widths,
            tokens,
            step: 0,
            order: Vec::new(),
            waiting: None,
        })
    }

    pub fn ready(&mut self, pending: usize) -> Result<bool> {
        let width = *self.widths.last().context("extra replica batch")?;
        ensure!(pending <= width, "unexpected replica requests");
        if pending == width {
            self.waiting = None;
            return Ok(true);
        }
        ensure!(
            self.waiting.get_or_insert_with(Instant::now).elapsed() < Duration::from_secs(30),
            "incomplete replica batch {pending}/{width}"
        );
        Ok(false)
    }

    pub fn align(&mut self, prefill: bool, inputs: &mut [Input]) -> Result<()> {
        ensure!(
            self.widths.last() == Some(&inputs.len()) && prefill == (self.step == 0),
            "split or out-of-order replica batch"
        );
        if prefill {
            inputs.sort_unstable_by(|a, b| a.ids.cmp(&b.ids));
            ensure!(
                inputs.windows(2).all(|w| w[0].ids != w[1].ids),
                "duplicate replica prompts"
            );
            self.order = inputs.iter().map(|i| i.desc.seq_id).collect();
        } else {
            inputs.sort_unstable_by_key(|i| self.order.iter().position(|&id| id == i.desc.seq_id));
            ensure!(
                inputs
                    .iter()
                    .map(|i| i.desc.seq_id)
                    .eq(self.order.iter().copied()),
                "changed replica cohort"
            );
        }
        if self.step == self.tokens {
            self.widths.pop();
            self.step = 0;
        } else {
            self.step += 1;
        }
        Ok(())
    }
}

#[test]
fn reorder_and_hold_until_complete() -> Result<()> {
    let mut r = Replay::parse("2,1:2", 2)?;
    let row = |id, token| {
        let mut i = Input::new(super::SlotStepDescC::default());
        i.desc.seq_id = id;
        i.ids.push(token);
        i
    };
    assert!(!r.ready(1)? && r.ready(2)?);
    let mut batch = [row(7, 40), row(9, 20)];
    r.align(true, &mut batch)?;
    for _ in 0..2 {
        batch = [row(7, 1), row(9, 2)];
        r.align(false, &mut batch)?;
        assert_eq!(batch[0].desc.seq_id, 9);
    }
    assert!(r.ready(1)?);
    assert!(r.align(false, &mut [row(1, 3)]).is_err());
    assert!(Replay::parse("3:2", 2).is_err());
    Ok(())
}
