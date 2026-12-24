//! Request-local costs for the qualified 32 GiB M1 Pro, never shared with
//! generic DFlash2 calibration. One draft adds a second target position.
use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct M1Windows {
    pub merged: usize,
    pub target_only: usize,
    pub stopped: bool,
    pub prefill_without_taps: bool,
}

#[derive(Default)]
struct Sample {
    n: usize,
    us: u64,
    tokens: usize,
    complete: usize,
}

/// What a one-draft window saves over decoding its tokens one step at a
/// time, in 20ths of a step. On the qualified pair such a window costs 1.52
/// to 1.76 steps, whatever the context length, K/V precision or expert cache
/// size, while the step itself varies from 56 to 126 ms. Counting steps
/// therefore needs no time prior. At 1.65 steps per window, an accepted draft
/// saves 0.35 steps and a miss loses 0.65: 7 to 13, even at 65% acceptance.
const HIT: i32 = 7;
const MISS: i32 = 13;
/// A net loss of three steps stops the draft for this request.
const STOP: i32 = -60;
/// Earlier gains count for at most six steps, so a reply that turns
/// unpredictable is noticed soon.
const CREDIT: i32 = 120;

/// The step cost the width changes above one draft still compare with.
const WIDTH_STEP_US: [f64; 2] = [74_000.0, 85_000.0];

pub(super) struct Budget {
    width: usize,
    ceiling: usize,
    block: Sample,
    saved: i32,
    pub stats: M1Windows,
}

impl Budget {
    pub fn new(prompt: usize, limit: usize, ceiling: usize, fixed: Option<usize>) -> Self {
        // Cold proposal catch-up does not amortize on short answers.
        // The 8K screen spent more than four seconds in the first 16
        // windows. Do not pay this up front for a bounded continuation.
        let stopped = fixed.is_none()
            && (limit <= 24 || (prompt >= 2048 && limit <= 64) || (prompt >= 4096 && limit <= 128));
        Self {
            width: usize::from(!stopped),
            ceiling: ceiling.min(3),
            block: Sample::default(),
            saved: 0,
            stats: M1Windows {
                merged: 0,
                target_only: 0,
                stopped,
                prefill_without_taps: false,
            },
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// Stopping is final: resuming would first replay the skipped tokens
    /// into the draft, which the recorded replies did not earn back.
    pub fn observe(
        &mut self,
        elapsed: u64,
        committed: usize,
        accepted: usize,
        context: usize,
        left: usize,
    ) {
        if self.stats.stopped {
            self.stats.target_only += 1;
            return;
        }
        if self.width == 1 {
            let gain = if accepted > 0 { HIT } else { -MISS };
            self.saved = (self.saved + gain).min(CREDIT);
            if self.saved <= STOP {
                self.width = 0;
                self.stats.stopped = true;
                return;
            }
        }
        let b = &mut self.block;
        b.n += 1;
        b.us = b.us.saturating_add(elapsed);
        b.tokens += committed;
        b.complete += usize::from(accepted == self.width);
        if b.n != 8 {
            return;
        }
        let b = std::mem::take(&mut self.block);
        let cost = b.us as f64 / b.tokens.max(1) as f64;
        let step = WIDTH_STEP_US[usize::from(context >= 8192)];
        if cost > step * 1.03 {
            self.width = (self.width - 1).max(1);
            return;
        }
        // A deeper token is useful only after a complete acceptance.
        // Charge the observed marginal cost and discount small samples.
        let p = b.complete as f64 / (b.n + 1) as f64;
        let wider =
            (b.us as f64 + 55_000.0 * b.n as f64) / (b.tokens as f64 + b.complete as f64 * p);
        if left >= 16 && self.width < self.ceiling && wider < 0.95 * cost.min(step) {
            self.width += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Observes one-draft windows, `1` accepted and `0` missed, until the
    /// draft stops. Returns how many it saw.
    fn feed(b: &mut Budget, outcomes: &str, us: u64, context: usize) -> usize {
        for (i, c) in outcomes.chars().enumerate() {
            if b.stats.stopped {
                return i;
            }
            let accepted = usize::from(c == '1');
            b.observe(us, 1 + accepted, accepted, context, 400);
        }
        outcomes.len()
    }

    #[test]
    fn short_answers_never_start_the_draft() {
        assert!(Budget::new(8090, 48, 7, None).stats.stopped);
        assert!(!Budget::new(8090, 48, 7, Some(1)).stats.stopped);
        assert!(Budget::new(4096, 128, 7, None).stats.stopped);
        assert!(!Budget::new(4096, 129, 7, None).stats.stopped);
        assert!(!Budget::new(4096, 128, 7, Some(2)).stats.stopped);
    }

    #[test]
    fn a_run_of_misses_stops_for_good() {
        let mut b = Budget::new(32, 512, 7, None);
        assert_eq!(feed(&mut b, "00000000", 110_000, 64), 5);
        for _ in 0..100 {
            b.observe(60_000, 1, 0, 80, 300);
        }
        assert_eq!((b.width(), b.stats.target_only), (0, 100));
    }

    #[test]
    fn two_misses_do_not_stop_a_profitable_draft() {
        // At a block boundary, inside a block, and as the opening windows.
        for outcomes in [
            "1111111111111111001111111111",
            "1111111111111110011111111111",
            "0011111111111111",
        ] {
            let mut b = Budget::new(32, 512, 1, None);
            assert_eq!(feed(&mut b, outcomes, 115_000, 64), outcomes.len());
            assert_eq!((b.width(), b.stats.stopped), (1, false));
        }
    }

    #[test]
    fn the_stop_depends_on_acceptance_not_on_time_or_context() {
        // Recorded on the qualified M1 Pro: a report on 6881 tokens keeps its
        // draft at 81% acceptance, an essay at 51% loses it.
        let good = "1101111011".repeat(20);
        let poor = "1110111011011010110100110001100101110001011110100010100010011010011110000";
        for us in [90_000, 130_000, 220_000] {
            for context in [64, 8191, 8192, 28_000] {
                let mut b = Budget::new(32, 512, 1, None);
                assert_eq!(feed(&mut b, &good, us, context), good.len());
                assert!(!b.stats.stopped);
                let mut b = Budget::new(32, 512, 1, None);
                assert_eq!(feed(&mut b, poor, us, context), 39);
                assert!(b.stats.stopped);
            }
        }
    }

    #[test]
    fn old_gains_do_not_hide_a_later_loss() {
        let mut b = Budget::new(32, 1024, 1, None);
        feed(&mut b, &"1".repeat(400), 115_000, 64);
        // Six credited steps and three lost ones.
        assert_eq!(feed(&mut b, &"0".repeat(40), 115_000, 64), 14);
    }

    #[test]
    fn profitable_widening_respects_ceiling_and_tail() {
        // At 140 ms the discounted gain is only 3.6%, below the 5%
        // margin. Slower long-context forwards can amortize a second draft.
        for (cap, left, context, us, expected) in [
            (1, 100, 9000, 160000, 1),
            (7, 15, 9000, 160000, 1),
            (7, 100, 9000, 160000, 2),
            (7, 100, 64, 140000, 1),
        ] {
            let mut b = Budget::new(32, 512, cap, None);
            for _ in 0..8 {
                b.observe(us, 2, 1, context, left);
            }
            assert_eq!(b.width(), expected);
        }
    }

    #[test]
    fn a_costly_wide_block_returns_to_one_draft() {
        let mut b = Budget::new(32, 512, 7, None);
        for _ in 0..8 {
            b.observe(160_000, 2, 1, 9000, 400);
        }
        assert_eq!(b.width(), 2);
        for _ in 0..8 {
            b.observe(220_000, 1, 0, 9000, 380);
        }
        assert_eq!((b.width(), b.stats.stopped), (1, false));
    }
}
