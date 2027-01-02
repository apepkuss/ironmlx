//! Draft-budget selection for the qualified Qwen3.6 MoE DFlash2 B1 linear path.
//!
//! DFlash2 proposes a whole block with one draft forward, so the draft cost
//! changes little with the budget while the target verify widens with it. The
//! window-cost policy therefore picks the budget whose complete window (draft,
//! verify, projection, sampling, commit/rollback) costs the least per committed
//! token, from two estimates:
//! - acceptance per draft depth, pooled over every speculative window with
//!   exponential forgetting per drafted window: only new drafted evidence
//!   replaces old evidence, an ordinary window neither adds nor ages it. A
//!   rejection at depth `k` lowers only the estimate for depth `k`, so one
//!   partial accept does not disqualify a wider budget;
//! - the measured window time per budget, linearly interpolated or
//!   extrapolated across measured budgets. Timing noise only adds time (first
//!   use of a shape, contention), so a sample below the estimate replaces it
//!   while higher samples move it by an EWMA step. A drafting window right
//!   after prefill or an ordinary window also drafts over the target context
//!   those produced; that one-time cost is not the budget's steady cost, so
//!   such a window contributes acceptance but no cost sample.
//!
//! Exploration is bounded. Each cost regime starts with a short calibration at
//! the widest budget, budget 1, their midpoint and the ordinary window, two
//! cost samples each: the first window at a width can include a one-off
//! process-wide cost (first use of a shape), which the second, lower sample
//! replaces.
//! Afterwards single-window probes of a neighbouring budget run on an interval
//! that doubles while probes do not change the choice. Probe directions
//! alternate, so a budget-0 probe cannot crowd out upward exploration.
//!
//! Budget 0 is not final. While it is chosen, recovery probes draft
//! `RECOVERY_PROBE_WINDOWS` consecutive windows at the best drafting budget
//! (the first consumes the accumulated context, the next ones measure the
//! cost) whenever an exploration credit covers their predicted worst case. Ordinary windows earn
//! `RECOVERY_SHARE` of their time as credit; each probe window spends its measured time beyond what
//! ordinary decoding would have taken for the same tokens, so a probe that pays off earns credit and the
//! next one follows at once. A probe also runs after `MAX_PROBE_INTERVAL` ordinary windows in a row,
//! whatever the credit, which bounds the raw target context the stream keeps for the draft cache. So
//! the exploration at budget 0 is at most `RECOVERY_SHARE` of the ordinary time + the measured cost of
//! one credit-started probe + the measured cost of the forced probes (at most one per interval), which
//! the credit does not cover: the price of the context bound when drafting windows are expensive.
//!
//! The Qwen MTP policy (`QwenMtpDraftPolicyState`) is unchanged and still
//! serves every other DFlash2 target and execution shape.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, Weak};

use anyhow::{anyhow, Result};

use super::speculative::{
    MtpDraftBudgetChange, MtpDraftCapContextBucket, MtpDraftPolicyRegime, MtpDraftPolicyWindow,
    QwenMtpDraftPolicyState,
};

/// Diagnostic override of the budget policy for targets qualified for the
/// window-cost policy: `legacy` keeps the shared Qwen MTP policy.
pub(crate) const BUDGET_POLICY_SETTING: &str = "IRONMLX_EXPERIMENTAL_DFLASH2_BUDGET_POLICY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DFlash2BudgetPolicyKind {
    /// The shared Qwen MTP policy.
    Legacy,
    /// The DFlash2 window-cost policy.
    WindowCost,
}

impl DFlash2BudgetPolicyKind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::WindowCost => "window-cost",
        }
    }

    /// Policy for a stream: the window-cost policy only for targets qualified
    /// for it on the linear path (no flat tree configured), unless the
    /// diagnostic override asks for the legacy policy.
    pub(crate) fn resolve(qualified_target: bool, tree_configured: bool) -> Result<Self> {
        Self::select(
            std::env::var(BUDGET_POLICY_SETTING).ok().as_deref(),
            qualified_target,
            tree_configured,
        )
    }

    fn select(
        requested: Option<&str>,
        qualified_target: bool,
        tree_configured: bool,
    ) -> Result<Self> {
        match requested.map(str::trim) {
            None | Some("") => Ok(if qualified_target && !tree_configured {
                Self::WindowCost
            } else {
                Self::Legacy
            }),
            Some("legacy") => Ok(Self::Legacy),
            Some("window-cost") if qualified_target && !tree_configured => Ok(Self::WindowCost),
            Some("window-cost") => Err(anyhow!(
                "{BUDGET_POLICY_SETTING}=window-cost needs a qualified Qwen3.6 MoE target on the linear path"
            )),
            Some(other) => Err(anyhow!(
                "{BUDGET_POLICY_SETTING} must be `legacy` or `window-cost`, got `{other}`"
            )),
        }
    }
}

/// Why a window ran at its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DFlash2WindowRole {
    Exploit,
    Calibrate,
    Probe,
}

/// Verify width of the single-request greedy DSpark windows.
///
/// The Inkling target reads its routed experts once per verified row, so each
/// verified proposal costs a sizeable share of a decode step while the
/// proposal block itself is cheap. Every window therefore proposes a block and
/// verifies only the prefix that maximizes the expected committed tokens per
/// unit of time, from two estimates:
/// - the acceptance of a proposal given the drafter's probability for it,
///   counted per probability bin for the first proposal and for later ones
///   (the drafter is overconfident, so the probability is calibrated, not
///   used directly); prompt-copy proposals carry no probability and are
///   counted per depth only;
/// - the measured window time per verify width. A sample below the estimate
///   replaces it (noise only adds time); higher samples move it slowly.
///
/// Width 0 is an ordinary decode step that still paid for the proposal. After
/// `PAUSE_AFTER` such windows in a row the proposals stop for `PAUSE_WINDOWS`
/// ordinary steps and then resume, which bounds both the wasted proposals and
/// the target context kept for the drafter.
///
/// How much a proposal and a verified row cost next to a decode step differs
/// between machines by a factor of several, so widths not yet measured follow
/// the line through the measured ones, and what a response learned (the cost
/// shape, and whether proposing kept losing) seeds the next response.
#[derive(Debug, Clone)]
pub(crate) struct DSparkWindowPolicy {
    /// (accepted, attempted) per [proposal depth, the last for all deeper
    /// ones][probability bin].
    draft: [[(f64, f64); Self::BINS.len()]; 3],
    /// (accepted, attempted) for the first and for later copied tokens.
    copy: [(f64, f64); 2],
    /// Window time by verify width, proposal included.
    cost_us: [Option<f64>; Self::MAX_WIDTH + 1],
    /// Time of an ordinary decode step, measured while paused.
    ordinary_us: Option<f64>,
    /// Tokens, time and windows since proposing was last reviewed.
    review: (f64, f64, usize),
    zero_streak: usize,
    pause: usize,
    /// Window time by verify width relative to an ordinary decode step,
    /// until this response has measured its own.
    ratio: [f64; Self::MAX_WIDTH + 1],
    /// Reviews in a row that found proposing slower than ordinary decoding.
    losing: u32,
    /// Whether reviews update what the next response starts from.
    shared: bool,
    /// Which memory this response shares: greedy and sampled responses
    /// accept different shares of the same proposals, and constrained ones
    /// (tool calls, JSON) win on text where free chat loses.
    slot: usize,
    /// Whether the last window was left out as a stall.
    stalled: bool,
}

/// What responses so far learned on this machine.
#[derive(Debug, Clone, Copy)]
struct DSparkLearned {
    /// Window time by verify width relative to an ordinary decode step.
    ratio: [f64; DSparkWindowPolicy::MAX_WIDTH + 1],
    /// Share of recent reviews that found proposing at least as fast as
    /// ordinary decoding. Whether it pays depends on the text where
    /// proposals are cheap, and on nothing where they are dear.
    winning: f64,
    /// The latest response's losing reviews in a row and what is left of
    /// the pause they called for.
    losing: u32,
    pause: usize,
}

static DSPARK_LEARNED: Mutex<[Option<DSparkLearned>; 4]> = Mutex::new([None; 4]);

impl Default for DSparkWindowPolicy {
    fn default() -> Self {
        Self {
            draft: [
                Self::prior([0.15, 0.18, 0.40, 0.56, 0.80, 0.87]),
                Self::prior([0.30, 0.40, 0.48, 0.68, 0.74, 0.89]),
                Self::prior([0.15, 0.40, 0.40, 0.72, 0.68, 0.95]),
            ],
            copy: [0.85, 0.85].map(|rate| (rate * Self::PRIOR_WEIGHT, Self::PRIOR_WEIGHT)),
            cost_us: [None; Self::MAX_WIDTH + 1],
            ordinary_us: None,
            review: (0.0, 0.0, 0),
            zero_streak: 0,
            pause: 0,
            ratio: Self::COST_RATIO,
            losing: 0,
            shared: false,
            slot: 0,
            stalled: false,
        }
    }
}

impl DSparkWindowPolicy {
    fn prior(rates: [f64; Self::BINS.len()]) -> [(f64, f64); Self::BINS.len()] {
        rates.map(|rate| (rate * Self::PRIOR_WEIGHT, Self::PRIOR_WEIGHT))
    }

    /// Widest proposal block: the drafter's later positions are cheap to
    /// propose and rarely worth verifying beyond this depth.
    pub(crate) const MAX_WIDTH: usize = 7;
    /// Proposals of a response's first window, which delays its first text.
    pub(crate) const FIRST_WINDOW_WIDTH: usize = 2;
    /// Upper probability bounds of the calibration bins.
    const BINS: [f32; 6] = [0.5, 0.7, 0.86, 0.95, 0.99, f32::INFINITY];
    const PRIOR_WEIGHT: f64 = 4.0;
    /// Window time by verify width relative to an ordinary decode step on an
    /// M5 Max: the proposal costs about 0.15 of a 13.4 ms step and each
    /// verified row about 0.25. An M1 Pro pays about 0.6 and 0.5. Replaced by
    /// what earlier responses measured, then by the stream's own windows.
    const COST_RATIO: [f64; Self::MAX_WIDTH + 1] = [1.15, 1.42, 1.67, 1.92, 2.17, 2.42, 2.67, 2.92];
    const PAUSE_AFTER: usize = 8;
    const PAUSE_WINDOWS: usize = 16;
    /// Windows between comparisons of proposing with ordinary decoding, and
    /// the ordinary steps taken when proposing was the slower of the two.
    const REVIEW_WINDOWS: usize = 16;
    const LOSING_PAUSE_WINDOWS: usize = 48;
    /// Share of winning reviews below which a pause carries over to the
    /// next response.
    const RARELY_WINNING: f64 = 0.2;
    /// Break-even acceptance above which proposals count as dear.
    const DEAR_PROPOSALS: f64 = 0.75;
    /// Ordinary steps timed before the first proposal on a machine.
    const ORDINARY_SAMPLES: usize = 3;
    /// The pause doubles with each further losing review, up to this many
    /// times.
    const LOSING_PAUSE_DOUBLINGS: u32 = 3;
    /// The same where proposals are dear and reviews have rarely found
    /// proposing faster. Each review spends windows that cost about three
    /// decode steps and yield fewer tokens, so the pause keeps doubling and
    /// each review costs well under 1%. Where some text does win (tool
    /// calls, say), the shorter limit lets the next win come soon.
    const DEAR_LOSING_PAUSE_DOUBLINGS: u32 = 6;
    /// A window this many times slower than expected stalled on something
    /// that will not recur, such as compiling a kernel.
    const STALL_RATIO: f64 = 2.0;

    /// A policy for a new greedy response, starting from what the last one
    /// learned.
    #[cfg(test)]
    pub(crate) fn resume() -> Self {
        Self::resume_for(false, false)
    }

    /// A policy for a new response, starting from what the last response of
    /// the same kind (greedy or sampled, free or constrained) learned.
    pub(crate) fn resume_for(sampled: bool, constrained: bool) -> Self {
        let slot = usize::from(sampled) + 2 * usize::from(constrained);
        let mut policy = Self {
            shared: true,
            slot,
            ..Self::default()
        };
        if sampled {
            // A sampled verify accepts a proposal with the target's
            // probability of it, not when it is the target's top token:
            // the drafter's mid-confidence proposals land far less often.
            policy.draft = [
                Self::prior([0.05, 0.10, 0.35, 0.40, 0.55, 0.90]),
                Self::prior([0.10, 0.30, 0.30, 0.60, 0.75, 0.95]),
                Self::prior([0.05, 0.15, 0.25, 0.50, 0.75, 0.95]),
            ];
        }
        let learned = Self::learned()[slot];
        match learned {
            Some(learned) => {
                policy.ratio = learned.ratio;
                // A pause outlives its response only where proposing loses
                // whatever the text: it has rarely won, or its cost leaves
                // it a win only on text the drafter gets almost all right.
                if learned.winning < Self::RARELY_WINNING
                    || Self::break_even_acceptance(&learned.ratio) > Self::DEAR_PROPOSALS
                {
                    policy.losing = learned.losing;
                    policy.pause = learned.pause;
                }
            }
            // Nothing says yet what a proposal costs next to a decode step
            // here: time a few ordinary steps before the first proposal.
            None => policy.pause = Self::ORDINARY_SAMPLES,
        }
        policy
    }

    fn learned() -> std::sync::MutexGuard<'static, [Option<DSparkLearned>; 4]> {
        DSPARK_LEARNED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The lowest per-proposal acceptance at which some verify width yields
    /// more tokens per unit of time than ordinary decoding: about 0.4 on an
    /// M5 Max and 0.85 on an M1 Pro.
    fn break_even_acceptance(ratio: &[f64; Self::MAX_WIDTH + 1]) -> f64 {
        (0..=100)
            .map(|percent| f64::from(percent) / 100.0)
            .find(|acceptance| {
                let (mut expected, mut reach) = (1.0, 1.0);
                ratio[1..].iter().any(|cost| {
                    reach *= acceptance;
                    expected += reach;
                    expected >= *cost
                })
            })
            .unwrap_or(f64::INFINITY)
    }

    fn losing_pause(losing: u32, hopeless: bool) -> usize {
        let doublings = if hopeless {
            Self::DEAR_LOSING_PAUSE_DOUBLINGS
        } else {
            Self::LOSING_PAUSE_DOUBLINGS
        };
        Self::LOSING_PAUSE_WINDOWS << losing.saturating_sub(1).min(doublings)
    }

    /// The least-squares line through the measured widths, when two or more
    /// are measured and wider windows cost more.
    fn measured_line(&self) -> Option<(f64, f64)> {
        let points: Vec<(f64, f64)> = self
            .cost_us
            .iter()
            .enumerate()
            .filter_map(|(width, cost)| cost.map(|cost| (width as f64, cost)))
            .collect();
        if points.len() < 2 {
            return None;
        }
        let n = points.len() as f64;
        let mean_x = points.iter().map(|p| p.0).sum::<f64>() / n;
        let mean_y = points.iter().map(|p| p.1).sum::<f64>() / n;
        let spread = points.iter().map(|p| (p.0 - mean_x).powi(2)).sum::<f64>();
        let slope = points
            .iter()
            .map(|p| (p.0 - mean_x) * (p.1 - mean_y))
            .sum::<f64>()
            / spread;
        let base = mean_y - slope * mean_x;
        (slope > 0.0 && base > 0.0).then_some((base, slope))
    }

    fn bin(log_probability: f32) -> usize {
        let probability = log_probability.exp();
        Self::BINS
            .iter()
            .position(|bound| probability < *bound)
            .unwrap_or(Self::BINS.len() - 1)
    }

    fn cost(&self, width: usize) -> f64 {
        if let Some(cost) = self.cost_us[width] {
            return cost;
        }
        if let Some((base, slope)) = self.measured_line() {
            return base + slope * width as f64;
        }
        // Scale the nearest measured width by the prior ratios.
        let nearest = (0..=Self::MAX_WIDTH)
            .filter(|w| self.cost_us[*w].is_some())
            .min_by_key(|w| w.abs_diff(width));
        match nearest {
            Some(w) => self.cost_us[w].unwrap_or(1.0) * self.ratio[width] / self.ratio[w],
            None => self.ratio[width],
        }
    }

    /// Whether a window's time says nothing about later windows of its width.
    /// Two slow windows in a row are a slower machine, not a stall.
    fn stalls(&mut self, width: usize, window_us: u64) -> bool {
        let expected = if self.cost_us.iter().any(Option::is_some) {
            self.cost(width)
        } else {
            match self.ordinary_us {
                Some(ordinary) => ordinary * self.ratio[width],
                None => return false,
            }
        };
        self.stalled = !self.stalled && window_us as f64 > Self::STALL_RATIO * expected;
        self.stalled
    }

    fn best_width(&self, acceptance: impl Iterator<Item = f64>) -> usize {
        let mut best = (1.0 / self.cost(0), 0);
        let (mut expected, mut reach) = (1.0, 1.0);
        for (depth, rate) in acceptance.take(Self::MAX_WIDTH).enumerate() {
            reach *= rate;
            expected += reach;
            let rate = expected / self.cost(depth + 1);
            if rate > best.0 {
                best = (rate, depth + 1);
            }
        }
        best.1
    }

    /// Proposals to verify given the drafter's log-probability of each.
    pub(crate) fn draft_width(&self, confidence: &[f32]) -> usize {
        self.best_width(confidence.iter().enumerate().map(|(depth, value)| {
            let (accepted, attempted) = self.draft[depth.min(2)][Self::bin(*value)];
            accepted / attempted
        }))
    }

    /// Copied prompt tokens to verify out of `available`, the first of which
    /// the drafter also proposed.
    pub(crate) fn copy_width(&self, available: usize) -> usize {
        self.best_width((0..available).map(|depth| {
            let (accepted, attempted) = self.copy[depth.min(1)];
            accepted / attempted
        }))
    }

    /// Whether the next window is an ordinary decode step without a proposal.
    pub(crate) fn paused(&self) -> bool {
        self.pause > 0
    }

    /// An ordinary decode step taken while paused.
    pub(crate) fn observe_paused(&mut self, window_us: u64) {
        // A review weighs this against the mean time of its windows, so
        // this follows the mean too rather than the fastest step seen.
        let sample = window_us as f64;
        self.ordinary_us = Some(match self.ordinary_us {
            Some(cost) => cost + 0.2 * (sample - cost),
            None => sample,
        });
        self.pause = self.pause.saturating_sub(1);
        // The pause a losing review called for runs across responses.
        if self.shared && self.losing > 0 {
            if let Some(learned) = Self::learned()[self.slot].as_mut() {
                learned.pause = self.pause;
            }
        }
    }

    /// Choosing the best width per window still pays for every proposal.
    /// When a run of windows yields fewer tokens per second than ordinary
    /// steps would have, stop proposing for a while.
    fn review(&mut self, tokens: usize, window_us: u64) {
        self.review.0 += tokens as f64;
        self.review.1 += window_us as f64;
        self.review.2 += 1;
        // After a losing review the next one only has to confirm it.
        let windows = if self.losing > 0 {
            Self::REVIEW_WINDOWS / 2
        } else {
            Self::REVIEW_WINDOWS
        };
        if self.review.2 < windows {
            return;
        }
        let (tokens, elapsed, _) = std::mem::take(&mut self.review);
        if self.cost_us.iter().all(Option::is_none) {
            return;
        }
        let ordinary = self
            .ordinary_us
            .unwrap_or_else(|| self.cost(0) / self.ratio[0]);
        let mut ratio = self.ratio;
        for (width, ratio) in ratio.iter_mut().enumerate() {
            *ratio = self.cost(width) / ordinary;
        }
        let measured = ratio.iter().all(|ratio| ratio.is_finite() && *ratio > 0.0);
        let won = tokens * ordinary >= elapsed;
        if won {
            self.losing = self.losing.saturating_sub(1);
        } else {
            self.zero_streak = 0;
            self.losing += 1;
            let shape = if measured { &ratio } else { &self.ratio };
            let winning = if self.shared {
                Self::learned()[self.slot].map_or(0.5, |learned| learned.winning)
            } else {
                0.5
            };
            let hopeless = winning < Self::RARELY_WINNING
                && Self::break_even_acceptance(shape) > Self::DEAR_PROPOSALS;
            self.pause = Self::losing_pause(self.losing, hopeless);
        }
        // The shape is only worth passing on once an ordinary step was timed.
        if self.shared && self.ordinary_us.is_some() && measured {
            let mut slots = Self::learned();
            let learned = &mut slots[self.slot];
            let winning = learned.map_or(0.5, |learned| learned.winning);
            *learned = Some(DSparkLearned {
                ratio,
                winning: winning + 0.2 * (f64::from(u8::from(won)) - winning),
                losing: self.losing,
                pause: self.pause,
            });
        }
    }

    /// A window that verified `width` proposals and accepted `accepted`;
    /// `confidence` is `None` for copied proposals. `steady` is false when the
    /// window also paid a one-time cost (the first use of its shape).
    pub(crate) fn observe(
        &mut self,
        confidence: Option<&[f32]>,
        width: usize,
        accepted: usize,
        window_us: u64,
        steady: bool,
    ) {
        for depth in 0..width.min(accepted + 1) {
            let stat = match confidence {
                Some(confidence) => &mut self.draft[depth.min(2)][Self::bin(confidence[depth])],
                None => &mut self.copy[depth.min(1)],
            };
            stat.0 += f64::from(u8::from(depth < accepted));
            stat.1 += 1.0;
        }
        let steady = steady && width <= Self::MAX_WIDTH && !self.stalls(width, window_us);
        if steady {
            self.review(accepted.min(width) + 1, window_us);
        }
        if confidence.is_none() {
            return;
        }
        if width == 0 {
            self.zero_streak += 1;
            if self.zero_streak >= Self::PAUSE_AFTER {
                self.zero_streak = 0;
                self.pause = Self::PAUSE_WINDOWS;
            }
        } else {
            self.zero_streak = 0;
        }
        if steady {
            let sample = window_us as f64;
            self.cost_us[width] = Some(match self.cost_us[width] {
                Some(cost) if sample > cost => cost + 0.2 * (sample - cost),
                _ => sample,
            });
        }
    }
}

/// Verify width of each window from the drafter's path probabilities.
///
/// For a target whose verify takes every width in one pass, a window costs a
/// base plus a little per verified proposal, and every window drafts the whole
/// block. The drafter reports the probability of each proposal given the ones
/// before it, so the expected tokens of every prefix are known before the
/// verify. The policy verifies the prefix that gains the most time at the
/// request's running cost per token:
/// `argmax_w tokens(w) * us_per_token - cost(w)`, the width that maximizes
/// tokens per second over the whole response rather than in one window.
///
/// The probabilities are calibrated by counted acceptances per depth and
/// probability bin, starting from counts measured on code and knowledge
/// prompts; the cost line follows this request's own windows. Widths depend on
/// the drafter alone, never on the target's draw, so sampling stays exact.
#[derive(Debug, Clone)]
pub(crate) struct PathWidthPolicy {
    /// (accepted, attempted) per [kind][bin]: a row's first proposal by its
    /// depth, the third kind for all deeper, then every other proposal.
    accept: [[(f64, f64); Self::BINS.len()]; 4],
    /// Decayed sums of 1, w, w^2, y, w*y over windows of width w and y us.
    line: Option<[f64; 5]>,
    /// Decayed tokens and time of the request's windows.
    pace: (f64, f64),
}

impl Default for PathWidthPolicy {
    fn default() -> Self {
        Self {
            accept: Self::PRIOR
                .map(|rates| rates.map(|rate| (rate * Self::PRIOR_WEIGHT, Self::PRIOR_WEIGHT))),
            line: None,
            pace: (0.0, 0.0),
        }
    }
}

impl PathWidthPolicy {
    /// Upper probability bounds of the calibration bins.
    const BINS: [f64; 12] = [
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.97,
        f64::INFINITY,
    ];
    const PRIOR: [[f64; 12]; 4] = [
        [
            0.04, 0.08, 0.12, 0.19, 0.18, 0.26, 0.35, 0.50, 0.56, 0.58, 0.73, 0.96,
        ],
        [
            0.04, 0.08, 0.15, 0.14, 0.18, 0.32, 0.37, 0.43, 0.51, 0.64, 0.74, 0.95,
        ],
        [
            0.04, 0.08, 0.10, 0.12, 0.12, 0.24, 0.48, 0.45, 0.62, 0.66, 0.76, 0.96,
        ],
        [
            0.04, 0.08, 0.13, 0.19, 0.31, 0.41, 0.45, 0.50, 0.50, 0.50, 0.50, 0.50,
        ],
    ];
    const PRIOR_WEIGHT: f64 = 16.0;
    /// Cost of a verified proposal relative to the window's base on an M5 Max.
    const SLOPE: f64 = 0.037;
    /// Windows over which the cost line and the pace forget.
    const DECAY: f64 = 0.97;
    /// Tokens of a typical window, until the request has its own pace.
    const PRIOR_TOKENS: f64 = 2.8;
    const PRIOR_WINDOWS: f64 = 6.0;

    fn bin(log_probability: f32) -> usize {
        let probability = f64::from(log_probability.exp());
        Self::BINS
            .iter()
            .position(|bound| probability < *bound)
            .unwrap_or(Self::BINS.len() - 1)
    }

    /// Window time by width: (base, per proposal), in units of the base
    /// until a window was measured.
    fn cost_line(&self) -> (f64, f64) {
        let Some([n, w, ww, y, wy]) = self.line else {
            return (1.0, Self::SLOPE);
        };
        let slope = (n * wy - w * y) / (n * ww - w * w);
        let base = (y - slope * w) / n;
        if base > 0.0 && slope > 0.0 && slope.is_finite() {
            (base, slope)
        } else {
            let base = y / (n + Self::SLOPE * w);
            (base, Self::SLOPE * base)
        }
    }

    /// The calibration row of every proposal of a tree. `parents` counts
    /// rows: 0 is the window's anchor and `i + 1` proposal `i`.
    fn kinds(parents: &[i32]) -> Vec<usize> {
        let mut depths: Vec<usize> = Vec::with_capacity(parents.len());
        let mut kinds = Vec::with_capacity(parents.len());
        for (node, &parent) in parents.iter().enumerate() {
            let depth = match usize::try_from(parent) {
                Ok(row) if row > 0 => depths[row - 1] + 1,
                _ => 0,
            };
            depths.push(depth);
            kinds.push(if parents[..node].contains(&parent) {
                3
            } else {
                depth.min(2)
            });
        }
        kinds
    }

    /// [`Self::tree_width`] of a chain.
    pub(crate) fn width(&self, confidence: &[f32]) -> usize {
        let parents: Vec<i32> = (0..confidence.len() as i32).collect();
        self.tree_width(confidence, &parents).0
    }

    /// How many of a tree's leading proposals to verify, at least one, given
    /// the row each follows and its log-probability after that row; and the
    /// probability that each row, the anchor first, is on the accepted path.
    pub(crate) fn tree_width(&self, confidence: &[f32], parents: &[i32]) -> (usize, Vec<f64>) {
        let (base, slope) = self.cost_line();
        let prior = (
            Self::PRIOR_TOKENS * Self::PRIOR_WINDOWS,
            (base + 3.5 * slope) * Self::PRIOR_WINDOWS,
        );
        let us_per_token = (self.pace.1 + prior.1) / (self.pace.0 + prior.0);
        let (mut best, mut gain) = ((f64::NEG_INFINITY, 1), 0.0);
        let mut reach = vec![1.0];
        for (node, (value, kind)) in confidence.iter().zip(Self::kinds(parents)).enumerate() {
            let (accepted, attempted) = self.accept[kind][Self::bin(*value)];
            let row = reach[parents[node] as usize] * accepted / attempted;
            reach.push(row);
            gain += row * us_per_token - slope;
            if gain > best.0 {
                best = (gain, node + 1);
            }
        }
        (best.1.min(confidence.len().max(1)), reach)
    }

    /// [`Self::observe_tree`] for a chain that kept its first `accepted`
    /// proposals.
    pub(crate) fn observe(
        &mut self,
        confidence: &[f32],
        width: usize,
        accepted: usize,
        window_us: u64,
        steady: bool,
    ) {
        let parents: Vec<i32> = (0..confidence.len() as i32).collect();
        let path: Vec<i32> = (0..=accepted.min(width) as i32).collect();
        self.observe_tree(confidence, &parents, width, width, &path, window_us, steady);
    }

    /// A window that verified the first `width` proposals and kept the rows
    /// `path`, the anchor first. `steady` is false when it also paid a
    /// one-time cost (the context after a prefill).
    /// `width` proposals of the drafter's, of `verified` in the window.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_tree(
        &mut self,
        confidence: &[f32],
        parents: &[i32],
        width: usize,
        verified: usize,
        path: &[i32],
        window_us: u64,
        steady: bool,
    ) {
        for (node, (value, kind)) in confidence
            .iter()
            .zip(Self::kinds(parents))
            .enumerate()
            .take(width)
        {
            if path.contains(&parents[node]) {
                let stat = &mut self.accept[kind][Self::bin(*value)];
                stat.0 += f64::from(u8::from(path.contains(&(node as i32 + 1))));
                stat.1 += 1.0;
            }
        }
        if !steady {
            return;
        }
        let w = verified as f64;
        let mut sample = window_us as f64;
        let sums = match &mut self.line {
            Some(sums) => sums,
            None => {
                // Two pseudo-windows carry the prior shape at this scale.
                let base = sample / (1.0 + Self::SLOPE * w);
                let wide = base * (1.0 + 7.0 * Self::SLOPE);
                self.line
                    .insert([4.0, 14.0, 98.0, 2.0 * (base + wide), 14.0 * wide])
            }
        };
        // Interference only adds time: bound what one slow window can move.
        let [n, sw, ww, y, wy] = *sums;
        let slope = (n * wy - sw * y) / (n * ww - sw * sw);
        let expected = (y - slope * sw) / n + slope * w;
        if expected > 0.0 {
            sample = sample.min(1.25 * expected);
        }
        for (sum, value) in sums.iter_mut().zip([1.0, w, w * w, sample, w * sample]) {
            *sum = *sum * Self::DECAY + value;
        }
        self.pace.0 = self.pace.0 * Self::DECAY + path.len() as f64;
        self.pace.1 = self.pace.1 * Self::DECAY + sample;
    }
}

/// How the rows of a window that several requests share are divided: the most
/// promising proposals first, whichever request they belong to, and as many
/// as raise the tokens per second of all of them together.
///
/// Widths never change a request's tokens, only how soon they come.
#[derive(Debug, Clone)]
pub(crate) struct SharedWidthPolicy {
    /// Decayed tokens and expected time of the shared windows, by requests.
    pace: [(f64, f64); Self::MAX_REQUESTS + 1],
}

impl Default for SharedWidthPolicy {
    fn default() -> Self {
        let mut pace = [(0.0, 0.0); Self::MAX_REQUESTS + 1];
        for (requests, pace) in pace.iter_mut().enumerate().skip(1) {
            let rows = (Self::PRIOR_ROWS * requests as f64) as usize;
            *pace = (
                Self::PRIOR_TOKENS * requests as f64 * Self::PRIOR_WINDOWS,
                Self::expected_us(requests, rows) * Self::PRIOR_WINDOWS,
            );
        }
        Self { pace }
    }
}

impl SharedWidthPolicy {
    pub(crate) const MAX_REQUESTS: usize = 4;
    /// Rows of the narrowest product of the window kernels.
    const BLOCK: usize = 8;
    const DECAY: f64 = 0.97;
    const PRIOR_TOKENS: f64 = 2.6;
    const PRIOR_ROWS: f64 = 3.5;
    const PRIOR_WINDOWS: f64 = 6.0;

    /// Window time on an M5 Max, measured over 2 to 4 requests and 4 to 32
    /// rows (within 0.25 ms on average): a row costs less the more there
    /// are, as they share experts, and the projections take 8, 16 or 32 at
    /// once.
    fn expected_us(requests: usize, rows: usize) -> f64 {
        let within = |from: usize, to: usize| rows.clamp(from, to) as f64 - from as f64;
        7200.0
            + 1200.0 * requests as f64
            + 460.0 * within(0, Self::BLOCK)
            + 350.0 * within(Self::BLOCK, 2 * Self::BLOCK)
            + 300.0 * within(2 * Self::BLOCK, 4 * Self::BLOCK)
            + if rows > Self::BLOCK { 500.0 } else { 0.0 }
            + if rows > 2 * Self::BLOCK { 1550.0 } else { 0.0 }
    }

    /// How many proposals of each request to verify, at least one, in at most
    /// `limit` rows. `reach` holds the probability that each row is on the
    /// accepted path, the request's anchor first.
    pub(crate) fn widths(&self, reach: &[&[f64]], limit: usize) -> Vec<usize> {
        let requests = reach.len();
        let mut widths: Vec<usize> = reach.iter().map(|r| r.len().min(2) - 1).collect();
        let mut rows = requests + widths.iter().sum::<usize>();
        let mut gain: f64 = reach.iter().filter_map(|r| r.get(1)).sum();
        let (tokens, us) = self.pace[requests.min(Self::MAX_REQUESTS)];
        let us_per_token = us / tokens;
        let score = |gain: f64, rows| gain * us_per_token - Self::expected_us(requests, rows);
        let mut best = (score(gain, rows), widths.clone());
        while rows < limit {
            let Some((at, value)) = reach
                .iter()
                .zip(&widths)
                .enumerate()
                .filter_map(|(at, (reach, &width))| Some((at, *reach.get(width + 1)?)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                break;
            };
            widths[at] += 1;
            rows += 1;
            gain += value;
            let score = score(gain, rows);
            if score > best.0 {
                best = (score, widths.clone());
            }
        }
        best.1
    }

    pub(crate) fn observe(&mut self, requests: usize, rows: usize, tokens: usize) {
        let pace = &mut self.pace[requests.min(Self::MAX_REQUESTS)];
        pace.0 = pace.0 * Self::DECAY + tokens as f64;
        pace.1 = pace.1 * Self::DECAY + Self::expected_us(requests, rows);
    }
}

#[derive(Debug, Clone)]
pub(crate) enum DFlash2DraftBudgetPolicy {
    Legacy(QwenMtpDraftPolicyState),
    WindowCost(DFlash2WindowCostPolicy),
}

impl DFlash2DraftBudgetPolicy {
    pub(crate) fn with_sequential_calibration(mut self, enabled: bool) -> Self {
        if let Self::WindowCost(policy) = &mut self {
            policy.sequential_calibration = enabled;
            policy.plan_next(false);
        }
        self
    }

    pub(crate) fn with_verify_tile_width(mut self, width: Option<usize>) -> Self {
        if let (Self::WindowCost(policy), Some(width)) = (&mut self, width) {
            // The anchor occupies one row. A wider verification requires
            // two projection/attention passes, not just one additional row.
            if (2..=policy.max_draft_tokens).contains(&width) && !policy.sequential_calibration {
                policy.tile_budget = Some(width - 1);
                policy.current = width - 1;
                policy.plan_next(false);
            }
        }
        self
    }

    #[cfg(test)]
    pub(crate) fn new(kind: DFlash2BudgetPolicyKind, max_draft_tokens: usize) -> Self {
        Self::with_memory(kind, max_draft_tokens, None)
    }

    /// Policy for one stream. With a `domain`, the window-cost policy shares
    /// what does not depend on the request with the other streams of the
    /// same target/drafter pair (see [`DFlash2PolicyDomain`]).
    pub(crate) fn with_memory(
        kind: DFlash2BudgetPolicyKind,
        max_draft_tokens: usize,
        domain: Option<DFlash2PolicyDomain>,
    ) -> Self {
        match kind {
            DFlash2BudgetPolicyKind::Legacy => {
                Self::Legacy(QwenMtpDraftPolicyState::new(max_draft_tokens))
            }
            DFlash2BudgetPolicyKind::WindowCost => Self::WindowCost(
                DFlash2WindowCostPolicy::with_memory(max_draft_tokens, domain),
            ),
        }
    }

    pub(crate) fn kind(&self) -> DFlash2BudgetPolicyKind {
        match self {
            Self::Legacy(_) => DFlash2BudgetPolicyKind::Legacy,
            Self::WindowCost(_) => DFlash2BudgetPolicyKind::WindowCost,
        }
    }

    pub(crate) fn start_inkling(&mut self) {
        if let Self::Legacy(policy) = self {
            policy.seed_initial_budget(2);
        }
    }

    pub(crate) fn current_budget(&self) -> usize {
        match self {
            Self::Legacy(policy) => policy.current_budget(),
            Self::WindowCost(policy) => policy.next_budget(),
        }
    }

    /// Role of the window that runs at [`Self::current_budget`].
    pub(crate) fn window_role(&self) -> DFlash2WindowRole {
        match self {
            Self::Legacy(policy) => {
                if policy.probe_budget() == Some(policy.current_budget()) {
                    DFlash2WindowRole::Probe
                } else {
                    DFlash2WindowRole::Exploit
                }
            }
            Self::WindowCost(policy) => policy.role,
        }
    }

    pub(crate) fn observe(&mut self, window: MtpDraftPolicyWindow) -> MtpDraftBudgetChange {
        match self {
            Self::Legacy(policy) => policy.observe_external_window(window),
            Self::WindowCost(policy) => policy.observe(window),
        }
    }

    pub(crate) fn acceptance_ewma(&self) -> Option<f64> {
        match self {
            Self::Legacy(policy) => policy.acceptance_ewma(),
            Self::WindowCost(policy) => policy.acceptance_ewma,
        }
    }

    /// The legacy policy treats a settled budget 0 as final.
    pub(crate) fn uses_ordinary_decode(&self) -> bool {
        match self {
            Self::Legacy(policy) => policy.uses_ordinary_decode(),
            Self::WindowCost(_) => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn should_maintain_mtp_cache(&self) -> bool {
        match self {
            Self::Legacy(policy) => policy.should_maintain_mtp_cache(),
            Self::WindowCost(policy) => policy.next_budget() > 0,
        }
    }
}

/// A loaded target/drafter pair. Window costs are a property of the pair,
/// the execution regime and the hardware, not of the request, so the streams
/// of one pair share them: a new request reuses the measured costs instead of
/// calibrating them again. Each stream also starts its depth acceptance from a
/// small pooled prior of the earlier streams instead of a constant.
///
/// The pair is the two loaded instances (`DFlash2Instance` of the target and
/// the drafter), not their addresses: its memory lives while both instances
/// do, a reload starts from scratch, and the memory of an unloaded pair is
/// dropped at the next access.
#[derive(Debug, Clone)]
pub(crate) struct DFlash2PolicyDomain {
    target: Weak<()>,
    draft: Weak<()>,
}

impl DFlash2PolicyDomain {
    pub(crate) fn new(target: Weak<()>, draft: Weak<()>) -> Self {
        Self { target, draft }
    }

    fn is_live(&self) -> bool {
        self.target.strong_count() > 0 && self.draft.strong_count() > 0
    }

    /// Unique among the pairs in the memory: every entry keeps weak handles
    /// to its instances, so their allocations (and addresses) cannot be
    /// reused while the entry exists.
    fn key(&self) -> (usize, usize) {
        (self.target.as_ptr() as usize, self.draft.as_ptr() as usize)
    }
}

#[derive(Default)]
struct PairMemory {
    cost: HashMap<(MtpDraftPolicyRegime, usize), Vec<CostStat>>,
    line: HashMap<(MtpDraftPolicyRegime, usize), CostLine>,
    depth: HashMap<usize, Vec<DepthStat>>,
}

struct PairEntry {
    domain: DFlash2PolicyDomain,
    memory: PairMemory,
}

#[derive(Default)]
struct SharedPolicyMemory {
    pairs: HashMap<(usize, usize), PairEntry>,
}

impl SharedPolicyMemory {
    /// The memory of a live pair, after dropping the pairs that were unloaded.
    fn pair(&mut self, domain: &DFlash2PolicyDomain) -> Option<&mut PairMemory> {
        self.pairs.retain(|_, entry| entry.domain.is_live());
        if !domain.is_live() {
            return None;
        }
        Some(
            &mut self
                .pairs
                .entry(domain.key())
                .or_insert_with(|| PairEntry {
                    domain: domain.clone(),
                    memory: PairMemory::default(),
                })
                .memory,
        )
    }
}

fn shared_memory() -> std::sync::MutexGuard<'static, SharedPolicyMemory> {
    static MEMORY: OnceLock<Mutex<SharedPolicyMemory>> = OnceLock::new();
    MEMORY
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Pairs held in the shared memory after dropping unloaded ones.
#[cfg(test)]
fn shared_pair_count() -> usize {
    let mut memory = shared_memory();
    memory.pairs.retain(|_, entry| entry.domain.is_live());
    memory.pairs.len()
}

#[derive(Debug, Clone, Copy, Default)]
struct DepthStat {
    reached: f64,
    accepted: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct CostStat {
    window_us: f64,
    samples: usize,
}

/// Least-squares fit of window cost over the drafted budget (budgets from 1)
/// in one long-context regime, exponentially weighted. Past 8192 tokens
/// the window cost is close to affine in the budget (M5 Max, 30K: about
/// 10.7 ms + 0.57 ms per budget, residual SD 0.3-0.4 ms) and does not depend
/// on the accepted tokens, so every window refines the cost of all budgets:
/// unlike per-budget estimates, a budget measured once (a probe, a first-use
/// compile, a seed shifted from a shorter context with a different slope)
/// cannot hold a cost several percent off.
///
/// From 61K the steps grow with the budget (61K: 0.45 ms up to b5, then
/// 0.75 and 0.5 ms), so a line through the windows a request spends at b6-b7
/// overestimates the unvisited b5 and the request stays on b6-b7. The fit has
/// a curvature term (shrunk towards zero, so it follows the data only once
/// windows at three or more budgets support it), and each budget's mean
/// residual from the fit, shrunk towards zero while it has few windows,
/// corrects the steps a smooth curve misses.
#[derive(Debug, Clone, Copy)]
struct CostLine {
    /// Forgotten sums of budget^k (k = 0..=4) over windows.
    budget_moments: [f64; 5],
    /// Forgotten sums of budget^k * cost (k = 0..=2).
    cost_moments: [f64; 3],
    /// Slope the fit shrinks towards while the budgets seen are close.
    prior_slope: f64,
    /// Per budget: forgotten window count and residual sum against the fit.
    residual: [(f64, f64); CostLine::RESIDUAL_BUDGETS],
    /// Budgets whose first window was seen (and left out).
    seen: u64,
}

impl CostLine {
    /// Per-window forgetting (about two requests of 256 tokens).
    const FORGET: f64 = 0.995;
    /// Weight of the prior slope, in windows at one budget from the mean.
    const PRIOR_WEIGHT: f64 = 4.0;
    /// Weight of the zero-curvature prior, in windows at one squared budget
    /// from the mean.
    const CURVATURE_PRIOR_WEIGHT: f64 = 40.0;
    /// Windows before the fit predicts.
    const MIN_WEIGHT: f64 = 4.0;
    /// Bound on a window's residual (first-use compiles, preemption): about
    /// three residual SDs.
    const CLIP_US: f64 = 1_000.0;
    /// Bound on a window's share of its budget's correction: about two SDs,
    /// so a first-use compile of a width moves its cost by under 2%.
    const RESIDUAL_CLIP_US: f64 = 750.0;
    /// Budgets with a residual correction (larger budgets use the fit).
    const RESIDUAL_BUDGETS: usize = 16;
    /// Pseudo-windows of zero residual each budget's correction starts from.
    const RESIDUAL_PRIOR: f64 = 3.0;

    fn new(prior_slope: f64) -> Self {
        Self {
            budget_moments: [0.0; 5],
            cost_moments: [0.0; 3],
            prior_slope,
            residual: [(0.0, 0.0); Self::RESIDUAL_BUDGETS],
            seen: 0,
        }
    }

    /// Intercept, slope and curvature: the weighted least squares with ridge
    /// priors on the slope (towards `prior_slope`) and the curvature (towards
    /// zero), solved in budgets centred on their mean.
    fn fit(&self) -> Option<[f64; 3]> {
        let [n, s1, s2, s3, s4] = self.budget_moments;
        if n < Self::MIN_WEIGHT {
            return None;
        }
        let [y0, y1, y2] = self.cost_moments;
        let m = s1 / n;
        // Centred moments: sum of x^k and x^k * y for x = budget - m.
        let c2 = s2 - n * m * m;
        let c3 = s3 - 3.0 * m * s2 + 2.0 * n * m.powi(3);
        let c4 = s4 - 4.0 * m * s3 + 6.0 * m * m * s2 - 3.0 * n * m.powi(4);
        let z1 = y1 - m * y0;
        let z2 = y2 - 2.0 * m * y1 + m * m * y0;
        // Normal equations in (a, s, c) for cost = a + s x + c x^2.
        let mut a = [
            [n, 0.0, c2, y0],
            [
                0.0,
                c2 + Self::PRIOR_WEIGHT,
                c3,
                z1 + Self::PRIOR_WEIGHT * self.prior_slope,
            ],
            [c2, c3, c4 + Self::CURVATURE_PRIOR_WEIGHT, z2],
        ];
        for col in 0..3 {
            let pivot = (col..3).max_by(|&l, &r| a[l][col].abs().total_cmp(&a[r][col].abs()))?;
            a.swap(col, pivot);
            if a[col][col].abs() < f64::EPSILON {
                return None;
            }
            let pivot_row = a[col];
            for (row, values) in a.iter_mut().enumerate() {
                if row != col {
                    let factor = values[col] / pivot_row[col];
                    for (value, pivot) in values.iter_mut().zip(pivot_row).skip(col) {
                        *value -= factor * pivot;
                    }
                }
            }
        }
        let (intercept, slope, curvature) =
            (a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]);
        // Back in raw budgets.
        Some([
            intercept - slope * m + curvature * m * m,
            slope - 2.0 * curvature * m,
            curvature,
        ])
    }

    fn line_at(&self, budget: usize) -> Option<f64> {
        let b = budget as f64;
        self.fit().map(|[a, s, c]| a + s * b + c * b * b)
    }

    fn correction(&self, budget: usize) -> f64 {
        self.residual.get(budget).map_or(0.0, |&(windows, sum)| {
            sum / (windows + Self::RESIDUAL_PRIOR)
        })
    }

    fn predict(&self, budget: usize) -> Option<f64> {
        self.line_at(budget)
            .map(|cost| (cost + self.correction(budget)).max(1.0))
    }

    /// Adds a window; its residual is bounded against the prediction, or
    /// against `reference` (the per-budget estimate) before the fit predicts.
    /// The first window of each budget is left out: it pays the width's
    /// first-use compiles (several ms at long context), and from the far end
    /// of the budgets even a bounded outlier bends the curvature.
    fn observe(&mut self, budget: usize, measured_us: f64, reference: Option<f64>) {
        if let Some(bit) = u32::try_from(budget)
            .ok()
            .and_then(|b| 1_u64.checked_shl(b))
        {
            if self.seen & bit == 0 {
                self.seen |= bit;
                return;
            }
        }
        let line = self.line_at(budget);
        let us = self
            .predict(budget)
            .or(reference)
            .map_or(measured_us, |predicted| {
                predicted + (measured_us - predicted).clamp(-Self::CLIP_US, Self::CLIP_US)
            });
        for (windows, sum) in &mut self.residual {
            *windows *= Self::FORGET;
            *sum *= Self::FORGET;
        }
        if let (Some(line), Some((windows, sum))) = (line, self.residual.get_mut(budget)) {
            *windows += 1.0;
            *sum += (us - line).clamp(-Self::RESIDUAL_CLIP_US, Self::RESIDUAL_CLIP_US);
        }
        let b = budget as f64;
        let mut power = 1.0;
        for moment in &mut self.budget_moments {
            *moment = moment.mul_add(Self::FORGET, power);
            power *= b;
        }
        let mut power = 1.0;
        for moment in &mut self.cost_moments {
            *moment = moment.mul_add(Self::FORGET, power * us);
            power *= b;
        }
    }
}

/// Least-squares slope of the known drafting-budget costs, or 5% of the
/// mean cost per budget when fewer than two are known.
fn table_slope(cost: &[CostStat]) -> f64 {
    let points: Vec<(f64, f64)> = cost
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, cost)| cost.samples > 0)
        .map(|(budget, cost)| (budget as f64, cost.window_us))
        .collect();
    let count = points.len() as f64;
    let mean_budget = points.iter().map(|(budget, _)| budget).sum::<f64>() / count.max(1.0);
    let mean_us = points.iter().map(|(_, us)| us).sum::<f64>() / count.max(1.0);
    if points.len() < 2 {
        return 0.05 * mean_us;
    }
    let spread: f64 = points
        .iter()
        .map(|(budget, _)| (budget - mean_budget).powi(2))
        .sum();
    let covariance: f64 = points
        .iter()
        .map(|(budget, us)| (budget - mean_budget) * (us - mean_us))
        .sum();
    (covariance / spread).max(0.0)
}

#[derive(Debug, Clone)]
pub(crate) struct DFlash2WindowCostPolicy {
    max_draft_tokens: usize,
    /// Largest draft that fits beside the anchor in one verifier tile.
    tile_budget: Option<usize>,
    /// Budget chosen for exploitation.
    current: usize,
    /// Budget of the next window: `current`, or a calibration/probe budget.
    next: usize,
    role: DFlash2WindowRole,
    regime: Option<MtpDraftPolicyRegime>,
    /// Acceptance of depth `k + 1`.
    depth: Vec<DepthStat>,
    /// The part of `depth` that is the pooled prior of earlier streams.
    prior: Vec<DepthStat>,
    /// Window cost of budget `b` in the active regime.
    cost: Vec<CostStat>,
    /// Cost line of the active regime past 8192 tokens (boxed: it is most
    /// of the policy's size).
    line: Option<Box<CostLine>>,
    /// Costs of a shorter-context regime of the same shape, shifted by the
    /// first measured window to stand in for this long-context regime's
    /// calibration.
    seed: Option<Vec<CostStat>>,
    windows_since_probe: usize,
    probe_interval: usize,
    probe_up_next: bool,
    acceptance_ewma: Option<f64>,
    /// Drafted width of the previous window; `None` before the first.
    previous_width: Option<usize>,
    /// Consecutive ordinary windows up to the last observed one.
    ordinary_run: usize,
    /// Exploration time available to recovery probes while budget 0 is chosen.
    recovery_credit_us: f64,
    /// Budget and remaining windows of the recovery probe in progress.
    recovery_budget: usize,
    recovery_windows_left: usize,
    domain: Option<DFlash2PolicyDomain>,
    sequential_calibration: bool,
}

impl DFlash2WindowCostPolicy {
    const COST_ALPHA: f64 = 0.3;
    const ACCEPTANCE_ALPHA: f64 = 0.35;
    /// Forgetting applied to depth statistics per speculative window.
    const DEPTH_DECAY: f64 = 0.95;
    /// Past 8192 tokens a request's acceptance barely drifts (its 20-window
    /// p1 spread stays within binomial noise) while window costs differ by
    /// only ~4% per budget, so a short memory mostly follows noise into
    /// budgets several percent off the best one.
    const LONG_CONTEXT_DEPTH_DECAY: f64 = 0.98;
    /// Pseudo-count of the depth prior: the previous depth's estimate, or one
    /// half for depth 1.
    const DEPTH_PRIOR_WEIGHT: f64 = 2.0;
    const FIRST_DEPTH_PRIOR: f64 = 0.5;
    /// Relative cost improvement required to leave the current budget.
    const SWITCH_MARGIN: f64 = 0.03;
    /// Past 8192 tokens the costs come from the cost line (no per-budget
    /// noise) and neighbouring budgets differ by 1-3% around the best one,
    /// which a 3% margin would never leave.
    const LONG_CONTEXT_SWITCH_MARGIN: f64 = 0.01;
    /// Cost samples per calibration budget.
    const CALIBRATION_SAMPLES: usize = 2;
    const INITIAL_PROBE_INTERVAL: usize = 8;
    const MAX_PROBE_INTERVAL: usize = 64;
    /// Share of ordinary-window time that credit-started recovery probes may spend at budget 0
    /// (probes forced by the context bound come on top); below the switch margin, so this
    /// exploration costs less than the hysteresis the policy already accepts.
    const RECOVERY_SHARE: f64 = 0.02;
    /// Windows per recovery probe: one consumes the accumulated context, the
    /// rest measure the budget's steady cost.
    const RECOVERY_PROBE_WINDOWS: usize = 2;
    /// Forgetting of the pooled depth statistics per speculative window.
    const SHARED_DEPTH_DECAY: f64 = 0.99;
    /// Depth-1 windows the pooled prior is worth in a new stream.
    const SHARED_PRIOR_WINDOWS: f64 = 4.0;

    pub(crate) fn with_memory(
        max_draft_tokens: usize,
        domain: Option<DFlash2PolicyDomain>,
    ) -> Self {
        let max_draft_tokens = max_draft_tokens.max(1);
        let mut depth = vec![DepthStat::default(); max_draft_tokens];
        if let Some(pooled) = domain.as_ref().and_then(|domain| {
            shared_memory()
                .pair(domain)?
                .depth
                .get(&max_draft_tokens)
                .cloned()
        }) {
            let scale = if pooled[0].reached > Self::SHARED_PRIOR_WINDOWS {
                Self::SHARED_PRIOR_WINDOWS / pooled[0].reached
            } else {
                1.0
            };
            for (depth, pooled) in depth.iter_mut().zip(&pooled) {
                depth.reached = pooled.reached * scale;
                depth.accepted = pooled.accepted * scale;
            }
        }
        let mut policy = Self {
            max_draft_tokens,
            tile_budget: None,
            current: max_draft_tokens,
            next: max_draft_tokens,
            role: DFlash2WindowRole::Calibrate,
            regime: None,
            seed: None,
            prior: depth.clone(),
            depth,
            cost: vec![CostStat::default(); max_draft_tokens + 1],
            line: None,
            windows_since_probe: 0,
            probe_interval: Self::INITIAL_PROBE_INTERVAL,
            probe_up_next: true,
            acceptance_ewma: None,
            previous_width: None,
            ordinary_run: 0,
            recovery_credit_us: 0.0,
            recovery_budget: 1,
            recovery_windows_left: 0,
            domain,
            sequential_calibration: false,
        };
        policy.plan_next(false);
        policy
    }

    pub(crate) fn next_budget(&self) -> usize {
        self.next.min(self.max_draft_tokens)
    }

    /// Default calibration budgets in run order: the widest budget (deepest
    /// acceptance evidence), budget 1, their midpoint (a cost line through
    /// three points) and one ordinary window (budget 0 cannot be predicted
    /// from speculative windows).
    fn calibration_budgets(&self) -> Vec<usize> {
        let max = self.max_draft_tokens;
        let mut unique = Vec::new();
        let order = if let Some(single) = self.tile_budget {
            // Measure both sides of the step. Otherwise the calibration
            // midpoint (4 drafts plus an anchor) misses the full first tile.
            unique.push(single);
            [1, max, single + 1, 0]
        } else if self.sequential_calibration {
            [0, 1, max.div_ceil(2), max]
        } else {
            [max, 1, max.div_ceil(2), 0]
        };
        for budget in order {
            if !unique.contains(&budget) {
                unique.push(budget);
            }
        }
        unique
    }

    /// A long-context regime (more than 8192 tokens) without measured costs
    /// starts from the costs of the nearest shorter-context regime of the same
    /// shape: its windows differ mainly by the attention over the context, a
    /// shift the first measured window gives, so a long request skips the
    /// calibration's low-yield windows (budget 0, budget 1 and the midpoint).
    fn long_context_seed(&self, regime: MtpDraftPolicyRegime) -> Option<Vec<CostStat>> {
        if regime.context_bucket() < MtpDraftCapContextBucket::UpTo32k
            || self.cost.iter().any(|cost| cost.samples > 0)
        {
            return None;
        }
        let domain = self.domain.as_ref()?;
        let mut memory = shared_memory();
        let pair = memory.pair(domain)?;
        [
            MtpDraftCapContextBucket::UpTo32k,
            MtpDraftCapContextBucket::UpTo8k,
            MtpDraftCapContextBucket::UpTo2k,
        ]
        .into_iter()
        .filter(|&bucket| bucket < regime.context_bucket())
        .find_map(|bucket| {
            pair.cost
                .get(&(regime.with_context_bucket(bucket), self.max_draft_tokens))
                .filter(|costs| {
                    self.calibration_budgets()
                        .into_iter()
                        .all(|budget| costs[budget].samples >= Self::CALIBRATION_SAMPLES)
                })
                .cloned()
        })
    }

    /// On the first measured window of a seeded regime, every unmeasured
    /// budget takes the seed's cost shifted by this window's difference from
    /// the seed at its width, counted as calibrated.
    fn apply_seed(&mut self, regime: MtpDraftPolicyRegime, width: usize, measured: f64) {
        let Some(seed) = self.seed.take() else {
            return;
        };
        if seed[width].samples == 0 {
            self.seed = Some(seed);
            return;
        }
        let shift = measured - seed[width].window_us;
        for (budget, seeded) in seed.iter().enumerate() {
            if seeded.samples > 0 && self.cost[budget].samples == 0 && budget != width {
                self.cost[budget] = CostStat {
                    window_us: (seeded.window_us + shift).max(1.0),
                    samples: Self::CALIBRATION_SAMPLES,
                };
            }
        }
        if let Some(domain) = &self.domain {
            if let Some(pair) = shared_memory().pair(domain) {
                let shared = pair
                    .cost
                    .entry((regime, self.max_draft_tokens))
                    .or_insert_with(|| vec![CostStat::default(); self.max_draft_tokens + 1]);
                for (budget, cost) in self.cost.iter().enumerate() {
                    if budget != width && shared[budget].samples == 0 {
                        shared[budget] = *cost;
                    }
                }
            }
        }
    }

    fn pending_calibration(&self) -> Option<usize> {
        // A conservative upper acceptance estimate avoids repeated Q8 probes
        // when a Q1-chain verifier is already much dearer than ordinary decode.
        // Narrow recovery probes remain active; new acceptance evidence can
        // reopen wider calibration without inventing unmeasured costs.
        if self.sequential_calibration
            && self.cost[0].samples >= Self::CALIBRATION_SAMPLES
            && self.cost[1].samples >= Self::CALIBRATION_SAMPLES
        {
            let first = &self.depth[0];
            let upper = (first.accepted + 2.0) / (first.reached + 2.0);
            let upper_commits = Self::expected_committed(
                &vec![upper; self.max_draft_tokens],
                self.max_draft_tokens,
            );
            if self.cost[1].window_us / upper_commits > self.cost[0].window_us * 1.10 {
                return None;
            }
        }
        self.calibration_budgets()
            .into_iter()
            .find(|&budget| self.cost[budget].samples < Self::CALIBRATION_SAMPLES)
    }

    pub(crate) fn observe(&mut self, window: MtpDraftPolicyWindow) -> MtpDraftBudgetChange {
        let before = self.next_budget();
        let observed_role = self.role;
        let regime = window.regime();
        if self.regime != Some(regime) {
            // Window costs depend on the context bucket and execution shape;
            // acceptance follows the content and is kept.
            self.regime = Some(regime);
            self.cost = self
                .domain
                .as_ref()
                .and_then(|domain| {
                    shared_memory()
                        .pair(domain)?
                        .cost
                        .get(&(regime, self.max_draft_tokens))
                        .cloned()
                })
                .unwrap_or_else(|| vec![CostStat::default(); self.max_draft_tokens + 1]);
            self.windows_since_probe = 0;
            self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
            self.recovery_windows_left = 0;
            self.seed = self.long_context_seed(regime);
            self.line = self.domain.as_ref().and_then(|domain| {
                shared_memory()
                    .pair(domain)?
                    .line
                    .get(&(regime, self.max_draft_tokens))
                    .copied()
                    .map(Box::new)
            });
        }
        let width = window.attempted_draft_tokens.min(self.max_draft_tokens);
        let measured = window.measured_window_us() as f64;
        let catch_up = width > 0 && self.previous_width.is_none_or(|previous| previous == 0);
        if !catch_up {
            self.apply_seed(regime, width, measured);
            if width > 0 && self.long_context() && self.tile_budget.is_none() {
                self.observe_line(regime, width, measured);
            }
            let cost = &mut self.cost[width];
            cost.window_us = if cost.samples == 0 || measured < cost.window_us {
                measured
            } else {
                measured.mul_add(Self::COST_ALPHA, cost.window_us * (1.0 - Self::COST_ALPHA))
            };
            cost.samples = cost.samples.saturating_add(1);
            let cost = *cost;
            if let Some(domain) = &self.domain {
                if let Some(pair) = shared_memory().pair(domain) {
                    pair.cost
                        .entry((regime, self.max_draft_tokens))
                        .or_insert_with(|| vec![CostStat::default(); self.max_draft_tokens + 1])
                        [width] = cost;
                }
            }
        }
        if width > 0 {
            let accepted = window.accepted_draft_tokens.min(width);
            self.record_depths(width, accepted);
            if let Some(domain) = &self.domain {
                if let Some(pair) = shared_memory().pair(domain) {
                    let pooled = pair
                        .depth
                        .entry(self.max_draft_tokens)
                        .or_insert_with(|| vec![DepthStat::default(); self.max_draft_tokens]);
                    Self::accumulate_depths(pooled, Self::SHARED_DEPTH_DECAY, width, accepted);
                }
            }
        }
        if self.current == 0 {
            if width == 0 {
                self.recovery_credit_us += Self::RECOVERY_SHARE * measured;
            } else if self.cost[0].samples > 0 {
                // Time beyond what ordinary windows would have taken for the
                // same tokens; negative when the probe paid off.
                self.recovery_credit_us -=
                    measured - window.committed_tokens as f64 * self.cost[0].window_us;
            }
        }
        self.ordinary_run = if width == 0 { self.ordinary_run + 1 } else { 0 };
        self.previous_width = Some(width);
        self.plan_next(observed_role == DFlash2WindowRole::Probe);
        let after = self.next_budget();
        MtpDraftBudgetChange {
            reduced: after < before,
            increased: after > before,
        }
    }

    fn accumulate_depths(depths: &mut [DepthStat], decay: f64, width: usize, accepted: usize) {
        for depth in depths.iter_mut() {
            depth.reached *= decay;
            depth.accepted *= decay;
        }
        // Positions past the first rejection were never compared.
        for (index, depth) in depths.iter_mut().enumerate().take(width) {
            depth.reached += 1.0;
            if index < accepted {
                depth.accepted += 1.0;
            } else {
                break;
            }
        }
    }

    fn record_depths(&mut self, width: usize, accepted: usize) {
        if self.long_context() {
            Self::accumulate_depths(
                &mut self.depth,
                Self::LONG_CONTEXT_DEPTH_DECAY,
                width,
                accepted,
            );
            // The pooled prior (other content) keeps fading at the short
            // rate: kept at the long rate it holds the deep depths of a
            // low-acceptance request near the previous request's acceptance.
            let excess = Self::LONG_CONTEXT_DEPTH_DECAY - Self::DEPTH_DECAY;
            for (depth, prior) in self.depth.iter_mut().zip(&self.prior) {
                depth.reached = (depth.reached - excess * prior.reached).max(0.0);
                depth.accepted = (depth.accepted - excess * prior.accepted).max(0.0);
            }
        } else {
            Self::accumulate_depths(&mut self.depth, Self::DEPTH_DECAY, width, accepted);
        }
        for prior in &mut self.prior {
            prior.reached *= Self::DEPTH_DECAY;
            prior.accepted *= Self::DEPTH_DECAY;
        }
        let acceptance = accepted as f64 / width as f64;
        self.acceptance_ewma = Some(match self.acceptance_ewma {
            Some(previous) => acceptance.mul_add(
                Self::ACCEPTANCE_ALPHA,
                previous * (1.0 - Self::ACCEPTANCE_ALPHA),
            ),
            None => acceptance,
        });
    }

    /// Estimated acceptance of each depth, each shrunk towards the estimate
    /// of the depth before it.
    fn depth_acceptance(&self) -> Vec<f64> {
        let mut prior = Self::FIRST_DEPTH_PRIOR;
        self.depth
            .iter()
            .map(|depth| {
                let estimate = (depth.accepted + Self::DEPTH_PRIOR_WEIGHT * prior)
                    / (depth.reached + Self::DEPTH_PRIOR_WEIGHT);
                prior = estimate;
                estimate
            })
            .collect()
    }

    /// Expected committed tokens of a window with `budget` drafted positions:
    /// the accepted prefix plus the target's own token.
    fn expected_committed(acceptance: &[f64], budget: usize) -> f64 {
        let mut survive = 1.0;
        let mut committed = 1.0;
        for probability in acceptance.iter().take(budget) {
            survive *= probability;
            committed += survive;
        }
        committed
    }

    /// Window cost of `budget`: measured, or interpolated/extrapolated from
    /// measured speculative budgets. Budget 0 runs a different (ordinary)
    /// window and is only ever measured.
    fn predicted_window_us(&self, budget: usize) -> Option<f64> {
        if budget > 0 && self.tile_budget.is_none() {
            if let Some(cost) = self.line.as_ref().and_then(|line| line.predict(budget)) {
                return Some(cost);
            }
        }
        let measured = |b: usize| (self.cost[b].samples > 0).then_some(self.cost[b].window_us);
        if let Some(value) = measured(budget) {
            return Some(value);
        }
        if budget == 0 {
            return None;
        }
        let points: Vec<(f64, f64)> = (1..=self.max_draft_tokens)
            .filter(|&b| {
                self.tile_budget
                    .is_none_or(|end| (b <= end) == (budget <= end))
            })
            .filter_map(|b| measured(b).map(|cost| (b as f64, cost)))
            .collect();
        let x = budget as f64;
        let below = points.iter().rev().find(|(b, _)| *b < x);
        let above = points.iter().find(|(b, _)| *b > x);
        let line =
            |(x0, y0): (f64, f64), (x1, y1): (f64, f64)| y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        match (below, above) {
            (Some(&low), Some(&high)) => Some(line(low, high)),
            (Some(_), None) if points.len() >= 2 => {
                Some(line(points[points.len() - 2], points[points.len() - 1]))
            }
            (None, Some(_)) if points.len() >= 2 => Some(line(points[0], points[1])),
            _ => None,
        }
        .map(|cost: f64| cost.max(0.0))
    }

    /// Predicted cost per committed token for every budget with a cost estimate.
    fn scores(&self) -> Vec<Option<f64>> {
        let acceptance = self.depth_acceptance();
        (0..=self.max_draft_tokens)
            .map(|budget| {
                self.predicted_window_us(budget)
                    .map(|cost| cost / Self::expected_committed(&acceptance, budget))
            })
            .collect()
    }

    fn best_budget(scores: &[Option<f64>]) -> Option<usize> {
        scores
            .iter()
            .enumerate()
            .filter_map(|(budget, score)| score.map(|score| (budget, score)))
            .min_by(|left, right| left.1.total_cmp(&right.1).then(left.0.cmp(&right.0)))
            .map(|(budget, _)| budget)
    }

    fn plan_next(&mut self, after_probe: bool) {
        if let Some(budget) = self.pending_calibration() {
            self.next = budget;
            self.role = DFlash2WindowRole::Calibrate;
            return;
        }
        let scores = self.scores();
        if let Some(best) = Self::best_budget(&scores) {
            let current_score = scores[self.current];
            let switch = match (scores[best], current_score) {
                (Some(best_score), Some(current_score)) => {
                    best != self.current
                        && best_score < current_score * (1.0 - self.switch_margin())
                }
                (Some(_), None) => true,
                _ => false,
            };
            if switch {
                if best == 0 {
                    self.recovery_credit_us = 0.0;
                }
                self.current = best;
                self.probe_interval = Self::INITIAL_PROBE_INTERVAL;
                self.recovery_windows_left = 0;
            } else if after_probe && self.current > 0 {
                self.probe_interval = (self.probe_interval * 2).min(Self::MAX_PROBE_INTERVAL);
            }
        }
        if after_probe {
            self.windows_since_probe = 0;
        } else {
            self.windows_since_probe = self.windows_since_probe.saturating_add(1);
        }
        if self.current == 0 {
            self.plan_recovery(&scores);
            return;
        }
        match self.probe_target() {
            Some(probe) if self.windows_since_probe >= self.probe_interval => {
                self.next = probe;
                self.role = DFlash2WindowRole::Probe;
            }
            _ => {
                self.next = self.current;
                self.role = DFlash2WindowRole::Exploit;
            }
        }
    }

    fn switch_margin(&self) -> f64 {
        if self.long_context() {
            Self::LONG_CONTEXT_SWITCH_MARGIN
        } else {
            Self::SWITCH_MARGIN
        }
    }

    fn long_context(&self) -> bool {
        self.regime
            .is_some_and(|regime| regime.context_bucket() >= MtpDraftCapContextBucket::UpTo32k)
    }

    /// Adds a drafting window to the regime's cost line, starting the line
    /// (slope prior from the per-budget costs, seeds included) on the first.
    fn observe_line(&mut self, regime: MtpDraftPolicyRegime, width: usize, measured: f64) {
        let reference = self.predicted_window_us(width);
        let line = self
            .line
            .get_or_insert_with(|| Box::new(CostLine::new(table_slope(&self.cost))));
        line.observe(width, measured, reference);
        let line = **line;
        if let Some(domain) = &self.domain {
            if let Some(pair) = shared_memory().pair(domain) {
                pair.line.insert((regime, self.max_draft_tokens), line);
            }
        }
    }

    /// Next window while budget 0 is chosen: the rest of a recovery probe, a
    /// new recovery probe at the best drafting budget when the credit covers
    /// its worst case (no draft accepted) or the ordinary run reached its
    /// bound, otherwise an ordinary window.
    fn plan_recovery(&mut self, scores: &[Option<f64>]) {
        if self.recovery_windows_left > 0 {
            self.recovery_windows_left -= 1;
            self.next = self.recovery_budget;
            self.role = DFlash2WindowRole::Probe;
            return;
        }
        let candidate = Self::best_budget(&scores[1..]).map_or(1, |index| index + 1);
        let worst_case_us = match (self.predicted_window_us(candidate), self.cost[0].samples) {
            (Some(window_us), samples) if samples > 0 => {
                Self::RECOVERY_PROBE_WINDOWS as f64 * (window_us - self.cost[0].window_us).max(0.0)
            }
            _ => f64::INFINITY,
        };
        self.recovery_credit_us = self.recovery_credit_us.min(worst_case_us);
        if self.recovery_credit_us >= worst_case_us || self.ordinary_run >= Self::MAX_PROBE_INTERVAL
        {
            self.recovery_budget = candidate;
            self.recovery_windows_left = Self::RECOVERY_PROBE_WINDOWS - 1;
            self.next = candidate;
            self.role = DFlash2WindowRole::Probe;
        } else {
            self.next = 0;
            self.role = DFlash2WindowRole::Exploit;
        }
    }

    /// Neighbour of a non-zero current budget, alternating direction; the
    /// widest budget is left through the one below it.
    fn probe_target(&mut self) -> Option<usize> {
        let up = (self.current < self.max_draft_tokens).then_some(self.current + 1);
        let down = self.current.checked_sub(1);
        let target = match (up, down) {
            (Some(up), Some(down)) => {
                if self.probe_up_next {
                    up
                } else {
                    down
                }
            }
            (Some(up), None) => up,
            (None, Some(down)) => down,
            (None, None) => return None,
        };
        if self.windows_since_probe >= self.probe_interval {
            self.probe_up_next = !self.probe_up_next;
        }
        Some(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic acceptance and cost source for policy simulations: a
    /// window drafting `budget` positions accepts the leading positions whose
    /// uniform draw falls below that depth's acceptance, and costs a fixed time
    /// per budget.
    pub(crate) struct Scenario {
        pub acceptance: Vec<f64>,
        pub window_us: Vec<u64>,
        context_tokens: usize,
        /// Spread of a window's cost (uniform, +/- this much).
        noise_us: u64,
        /// Extra cost of the first window of each budget (a first-use compile).
        first_use_us: u64,
        used: Vec<bool>,
        state: u64,
    }

    impl Scenario {
        pub(crate) fn new(acceptance: &[f64], window_us: &[u64], seed: u64) -> Self {
            Self {
                acceptance: acceptance.to_vec(),
                window_us: window_us.to_vec(),
                context_tokens: 256,
                noise_us: 0,
                first_use_us: 0,
                used: vec![false; window_us.len()],
                state: seed,
            }
        }

        pub(crate) fn with_noise(mut self, noise_us: u64, first_use_us: u64) -> Self {
            self.noise_us = noise_us;
            self.first_use_us = first_use_us;
            self
        }

        pub(crate) fn at_context(mut self, tokens: usize) -> Self {
            self.context_tokens = tokens;
            self
        }

        fn uniform(&mut self) -> f64 {
            self.state = self
                .state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.state >> 11) as f64 / (1_u64 << 53) as f64
        }

        pub(crate) fn window(&mut self, budget: usize) -> MtpDraftPolicyWindow {
            let mut accepted = 0;
            while accepted < budget && self.uniform() < self.acceptance[accepted] {
                accepted += 1;
            }
            let mut window_us = self.window_us[budget];
            if self.noise_us > 0 {
                let offset = (self.uniform() * 2.0 - 1.0) * self.noise_us as f64;
                window_us = (window_us as f64 + offset) as u64;
            }
            if !std::mem::replace(&mut self.used[budget], true) {
                window_us += self.first_use_us;
            }
            MtpDraftPolicyWindow::from_measured_components(
                budget,
                accepted,
                accepted + 1,
                window_us,
                self.context_tokens,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        }

        /// Expected cost per committed token of a fixed budget.
        pub(crate) fn fixed_cost_per_token(&self, budget: usize) -> f64 {
            self.window_us[budget] as f64
                / DFlash2WindowCostPolicy::expected_committed(&self.acceptance, budget)
        }
    }

    pub(crate) struct Run {
        pub budgets: Vec<usize>,
        pub roles: Vec<DFlash2WindowRole>,
        pub total_us: u64,
        pub committed: usize,
    }

    impl Run {
        pub(crate) fn cost_per_token(&self) -> f64 {
            self.total_us as f64 / self.committed as f64
        }

        pub(crate) fn histogram(&self, max: usize) -> Vec<usize> {
            let mut counts = vec![0; max + 1];
            for &budget in &self.budgets {
                counts[budget] += 1;
            }
            counts
        }
    }

    /// Drives `policy` for `windows` windows of `scenario`.
    pub(crate) fn simulate(
        policy: &mut DFlash2DraftBudgetPolicy,
        scenario: &mut Scenario,
        windows: usize,
    ) -> Run {
        let mut run = Run {
            budgets: Vec::new(),
            roles: Vec::new(),
            total_us: 0,
            committed: 0,
        };
        for _ in 0..windows {
            let budget = policy.current_budget();
            run.roles.push(policy.window_role());
            let window = scenario.window(budget);
            run.budgets.push(budget);
            run.total_us += window.total_us;
            run.committed += window.committed_tokens;
            policy.observe(window);
        }
        run
    }

    /// Window times proportional to the measured M5 Max affine4 MoE windows
    /// (ordinary 7.7 ms, b1 10.7, b3 14.4, b7 23.9 ms; others interpolated).
    /// They only shape the scenarios; the policy reads no constant time.
    const WINDOW_US: [u64; 8] = [
        7_700, 10_700, 12_550, 14_400, 16_775, 19_150, 21_525, 23_900,
    ];
    /// Per-depth acceptance measured on the code-2 prompt (fixed b7).
    const CODE: [f64; 7] = [0.90, 0.89, 0.82, 0.84, 0.96, 0.84, 1.0];
    /// Low-acceptance text: draft tokens are mostly rejected.
    const LOW: [f64; 7] = [0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30];
    /// Moderate acceptance (knowledge-like answers).
    const MID: [f64; 7] = [0.60, 0.55, 0.50, 0.50, 0.50, 0.50, 0.50];

    fn oracle(scenario: &Scenario) -> (usize, f64) {
        (0..scenario.window_us.len())
            .map(|budget| (budget, scenario.fixed_cost_per_token(budget)))
            .min_by(|left, right| left.1.total_cmp(&right.1))
            .expect("budgets")
    }

    fn window_cost(budgets: usize) -> DFlash2DraftBudgetPolicy {
        DFlash2DraftBudgetPolicy::new(DFlash2BudgetPolicyKind::WindowCost, budgets)
    }

    use ironmlx_lm::models::dflash2::DFlash2Instance;

    fn pair(target: &DFlash2Instance, draft: &DFlash2Instance) -> Option<DFlash2PolicyDomain> {
        Some(DFlash2PolicyDomain::new(
            target.downgrade(),
            draft.downgrade(),
        ))
    }

    fn stream(domain: Option<DFlash2PolicyDomain>) -> DFlash2DraftBudgetPolicy {
        DFlash2DraftBudgetPolicy::with_memory(DFlash2BudgetPolicyKind::WindowCost, 7, domain)
    }

    /// Whether a stream of `domain` calibrates after its first window (the
    /// first one has no regime yet and runs at the widest budget).
    fn calibrates(domain: Option<DFlash2PolicyDomain>, windows: usize) -> bool {
        let mut scenario = Scenario::new(&CODE, &WINDOW_US, 3);
        let mut policy = stream(domain);
        let run = simulate(&mut policy, &mut scenario, windows);
        run.roles[1..].contains(&DFlash2WindowRole::Calibrate)
    }

    #[test]
    #[serial_test::serial(dflash2_policy_memory)]
    fn a_new_stream_of_the_same_pair_reuses_measured_costs() {
        let (target, draft) = (DFlash2Instance::new(), DFlash2Instance::new());
        assert!(calibrates(pair(&target, &draft), 40));
        // Once its regime is known every cost of the pair is already measured.
        assert!(!calibrates(pair(&target, &draft), 40));
        // A different pair (another target with the same drafter) starts
        // from scratch.
        let other = DFlash2Instance::new();
        assert!(calibrates(pair(&other, &draft), 4));
    }

    #[test]
    #[serial_test::serial(dflash2_policy_memory)]
    fn the_pair_identity_moves_with_the_models() {
        struct Loaded {
            _weights: Vec<u8>,
            instance: DFlash2Instance,
        }
        let target = Loaded {
            _weights: vec![0; 64],
            instance: DFlash2Instance::new(),
        };
        let draft = DFlash2Instance::new();
        assert!(calibrates(pair(&target.instance, &draft), 40));
        let moved = Box::new(target);
        let mut held = vec![moved];
        held.reserve(1024);
        assert!(!calibrates(pair(&held[0].instance, &draft), 40));
    }

    #[test]
    #[serial_test::serial(dflash2_policy_memory)]
    fn a_reloaded_pair_calibrates_again_and_unloaded_pairs_are_dropped() {
        let before = shared_pair_count();
        let mut seen = std::collections::HashSet::new();
        let mut reused = 0;
        for _ in 0..64 {
            // Each load measures its own costs: it never sees those of the
            // previous load, even when the allocator hands it the same address.
            let (target, draft) = (DFlash2Instance::new(), DFlash2Instance::new());
            let address = (target.downgrade().as_ptr(), draft.downgrade().as_ptr());
            reused += usize::from(!seen.insert(address));
            assert!(calibrates(pair(&target, &draft), 40));
            assert!(!calibrates(pair(&target, &draft), 40));
            drop((target, draft));
        }
        // Unloaded pairs leave the memory, so the allocator reuses their
        // addresses; none of those loads inherited anything (asserted above).
        eprintln!("loads at an earlier load's addresses: {reused} of 64");
        assert!(shared_pair_count() <= before);
        // A stream that outlives its models no longer reads or writes the
        // memory.
        let (target, draft) = (DFlash2Instance::new(), DFlash2Instance::new());
        let domain = pair(&target, &draft);
        drop(target);
        assert!(calibrates(domain, 40));
        assert!(shared_pair_count() <= before);
    }

    #[test]
    fn early_partial_accepts_do_not_pin_the_budget_to_one() {
        // The first two windows reject early (7/2 then 3/0 under the legacy
        // policy). The window-cost policy keeps wider budgets in play.
        let mut scenario = Scenario::new(&CODE, &WINDOW_US, 7);
        let mut policy = window_cost(7);
        let mut forced = [2_usize, 0].into_iter();
        for _ in 0..2 {
            let budget = policy.current_budget();
            let accepted = forced.next().expect("forced").min(budget);
            policy.observe(MtpDraftPolicyWindow::from_measured_components(
                budget,
                accepted,
                accepted + 1,
                WINDOW_US[budget],
                256,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            ));
        }
        let run = simulate(&mut policy, &mut scenario, 120);
        let tail = &run.budgets[run.budgets.len() - 60..];
        let at_one = tail.iter().filter(|&&budget| budget == 1).count();
        assert!(at_one < tail.len() / 4, "budget stays at 1: {tail:?}");
        let (best, best_cost) = oracle(&scenario);
        assert!(best >= 3, "scenario optimum {best}");
        assert!(
            run.cost_per_token() <= best_cost * 1.08,
            "cost/token {:.0} vs oracle b{best} {best_cost:.0}",
            run.cost_per_token()
        );
    }

    #[test]
    fn upward_probes_are_not_crowded_out_by_zero_probes() {
        // Start where the legacy policy ends up: budget 1 with good acceptance.
        let mut scenario = Scenario::new(&CODE, &WINDOW_US, 11);
        let mut policy = window_cost(7);
        let run = simulate(&mut policy, &mut scenario, 150);
        let probes: Vec<usize> = run
            .roles
            .iter()
            .zip(&run.budgets)
            .filter(|(role, _)| **role == DFlash2WindowRole::Probe)
            .map(|(_, &budget)| budget)
            .collect();
        let zero = probes.iter().filter(|&&budget| budget == 0).count();
        assert!(zero <= probes.len() / 2 + 1, "probes {probes:?}");
        let histogram = run.histogram(7);
        assert!(
            histogram[3..].iter().sum::<usize>() > run.budgets.len() / 2,
            "budget histogram {histogram:?}"
        );
    }

    #[test]
    fn budget_zero_is_chosen_for_low_acceptance_and_re_explored() {
        // Per seed: probes keep leaving 0, their count stays bounded and the
        // cost stays near the best fixed budget. Across seeds the policy
        // spends most windows on 0 (a single seed can hit an acceptance
        // streak during which budget 1 really is cheaper).
        let mut ordinary_windows = Vec::new();
        for seed in 0..16_u64 {
            let mut scenario = Scenario::new(&LOW, &WINDOW_US, seed);
            let mut policy = window_cost(7);
            let run = simulate(&mut policy, &mut scenario, 200);
            let histogram = run.histogram(7);
            ordinary_windows.push(histogram[0]);
            let settled = run
                .budgets
                .iter()
                .position(|&budget| budget == 0)
                .expect("reaches budget 0");
            let later_probes = run.roles[settled..]
                .iter()
                .zip(&run.budgets[settled..])
                .filter(|(role, budget)| **role == DFlash2WindowRole::Probe && **budget > 0)
                .count();
            assert!(
                later_probes >= 2,
                "seed {seed}: budget 0 is final: {later_probes} probes"
            );
            let probes = run
                .roles
                .iter()
                .filter(|role| **role == DFlash2WindowRole::Probe)
                .count();
            assert!(
                probes <= run.budgets.len() / 8,
                "seed {seed}: {probes} probes"
            );
            let (_, best_cost) = oracle(&scenario);
            assert!(
                run.cost_per_token() <= best_cost * 1.08,
                "seed {seed}: histogram {histogram:?}"
            );
        }
        ordinary_windows.sort_unstable();
        assert!(
            ordinary_windows[ordinary_windows.len() / 2] > 150,
            "ordinary windows per seed {ordinary_windows:?}"
        );
    }

    #[test]
    fn budget_zero_always_returns_to_drafting_within_the_probe_bound() {
        // The stream keeps the raw target context of ordinary windows until
        // the next drafting window consumes it; this bounds that context.
        for seed in 0..8 {
            let mut scenario = Scenario::new(&[0.0; 7], &WINDOW_US, seed);
            let mut policy = window_cost(7);
            let run = simulate(&mut policy, &mut scenario, 400);
            let mut gap = 0;
            let mut longest = 0;
            for &budget in &run.budgets {
                gap = if budget == 0 { gap + 1 } else { 0 };
                longest = longest.max(gap);
            }
            assert!(
                longest <= DFlash2WindowCostPolicy::MAX_PROBE_INTERVAL + 1,
                "seed {seed}: {longest} ordinary windows without drafting"
            );
            assert!(
                run.histogram(7)[0] > 350,
                "seed {seed}: {:?}",
                run.histogram(7)
            );
        }
    }

    #[test]
    fn budget_zero_is_left_when_acceptance_recovers() {
        let mut low = Scenario::new(&LOW, &WINDOW_US, 3);
        let mut policy = window_cost(7);
        simulate(&mut policy, &mut low, 120);
        assert_eq!(policy.current_budget(), 0);
        let mut code = Scenario::new(&CODE, &WINDOW_US, 3);
        let run = simulate(&mut policy, &mut code, 200);
        let tail = &run.budgets[run.budgets.len() - 50..];
        assert!(
            tail.iter().filter(|&&budget| budget >= 2).count() > 40,
            "tail {tail:?}"
        );
    }

    #[test]
    fn a_cheaper_wide_budget_is_not_excluded_by_moderate_acceptance() {
        // Acceptance below the legacy 0.85 gate, yet budget 2 is the cheapest
        // per committed token.
        let mut scenario = Scenario::new(&MID, &WINDOW_US, 17);
        let (best, best_cost) = oracle(&scenario);
        assert!(best >= 1);
        let mut policy = window_cost(7);
        let run = simulate(&mut policy, &mut scenario, 150);
        assert!(
            run.cost_per_token() <= best_cost * 1.08,
            "cost/token {:.0} vs oracle b{best} {best_cost:.0}, histogram {:?}",
            run.cost_per_token(),
            run.histogram(7)
        );
    }

    /// Window costs past 8192 tokens (M5 Max affine4 MoE at 30K): about
    /// 0.57 ms per budget over a 10.7 ms base.
    const LONG_WINDOW_US: [u64; 8] = [
        9_000, 10_900, 11_900, 12_500, 13_000, 13_500, 14_400, 14_900,
    ];
    /// Window costs of a short prompt on the same machine.
    const SHORT_WINDOW_US: [u64; 8] =
        [6_800, 9_000, 10_000, 11_200, 11_800, 12_300, 12_600, 13_000];
    /// Per-depth acceptance of a 30K knowledge answer (fixed b7).
    const KNOWLEDGE: [f64; 7] = [0.50, 0.51, 0.60, 0.56, 0.80, 0.75, 0.83];

    #[test]
    fn the_cost_line_follows_the_larger_steps_above_budget_five() {
        // 61K-like costs: 0.45 ms steps up to b5, then 0.75 and 0.5 ms.
        let cost = [
            0.0, 13_100.0, 13_550.0, 14_000.0, 14_450.0, 14_900.0, 15_650.0, 16_150.0,
        ];
        let mut line = CostLine::new(450.0);
        for _ in 0..30 {
            for budget in [4, 6, 6, 7] {
                line.observe(budget, cost[budget], None);
            }
        }
        for budget in [4, 6, 7] {
            let predicted = line.predict(budget).expect("fitted");
            assert!(
                (predicted - cost[budget]).abs() < 60.0,
                "b{budget}: {predicted:.0} vs {:.0}",
                cost[budget]
            );
        }
        // b5, never measured, follows the convex steps (a line through the
        // b6-b7 windows would put it near 15 200).
        let b5 = line.predict(5).expect("fitted");
        assert!((b5 - cost[5]).abs() < 200.0, "b5 {b5:.0} vs {:.0}", cost[5]);
    }

    #[test]
    fn the_cost_line_bounds_a_single_outlier_window() {
        let affine = |budget: usize| 10_700.0 + 570.0 * budget as f64;
        let mut line = CostLine::new(400.0);
        for _ in 0..20 {
            for budget in [3, 4, 5] {
                line.observe(budget, affine(budget), None);
            }
        }
        // A first-use compile of an unvisited width, then a preempted window
        // at a visited one, move no budget's cost by more than ~4%.
        line.observe(1, 29_500.0, None);
        line.observe(4, affine(4) + 6_000.0, None);
        for budget in 1..=7 {
            let predicted = line.predict(budget).expect("fitted");
            assert!(
                (predicted - affine(budget)).abs() < 500.0,
                "b{budget}: {predicted:.0} vs {:.0}",
                affine(budget)
            );
        }
    }

    /// A server sequence of one pair: a short warm request, a 30K code
    /// request (first-use compiles, high acceptance), then a 30K knowledge
    /// request. Returns the knowledge request's run and its best fixed budget
    /// and cost per token.
    fn long_context_sequence(seed: u64) -> (Run, usize, f64) {
        let (target, draft) = (DFlash2Instance::new(), DFlash2Instance::new());
        let mut warm = Scenario::new(&CODE, &SHORT_WINDOW_US, seed);
        simulate(&mut stream(pair(&target, &draft)), &mut warm, 60);
        let mut code = Scenario::new(&CODE, &LONG_WINDOW_US, seed + 1_000)
            .at_context(30_000)
            .with_noise(600, 15_000);
        simulate(&mut stream(pair(&target, &draft)), &mut code, 70);
        let mut knowledge = Scenario::new(&KNOWLEDGE, &LONG_WINDOW_US, seed + 2_000)
            .at_context(30_000)
            .with_noise(600, 0);
        let (best, best_cost) = oracle(&knowledge);
        let run = simulate(&mut stream(pair(&target, &draft)), &mut knowledge, 130);
        (run, best, best_cost)
    }

    #[test]
    #[serial_test::serial(dflash2_policy_memory)]
    fn past_8192_tokens_a_knowledge_request_after_a_code_request_settles_near_the_best_budget() {
        // Fixed b3-b5 are within ~1% of each other; the costs carry the
        // code request's first-use compiles and seeds from the short warm-up,
        // and the depth prior starts from the code request's acceptance.
        let seeds = 16_u64;
        let (mut near, mut windows, mut ratio_sum) = (0, 0, 0.0);
        for seed in 0..seeds {
            let (run, best, best_cost) = long_context_sequence(seed);
            near += run.budgets[16..]
                .iter()
                .filter(|&&budget| budget.abs_diff(best) <= 1)
                .count();
            windows += run.budgets.len() - 16;
            ratio_sum += run.cost_per_token() / best_cost;
        }
        let near_share = near as f64 / windows as f64;
        let mean_ratio = ratio_sum / seeds as f64;
        assert!(
            near_share >= 0.85,
            "share near the best budget {near_share:.2}"
        );
        assert!(mean_ratio <= 1.03, "mean cost ratio {mean_ratio:.3}");
    }

    #[test]
    fn policy_selection_keeps_legacy_outside_the_qualified_linear_path() {
        use DFlash2BudgetPolicyKind::{Legacy, WindowCost};
        let select = DFlash2BudgetPolicyKind::select;
        assert_eq!(select(None, true, false).unwrap(), WindowCost);
        assert_eq!(select(Some(""), true, false).unwrap(), WindowCost);
        assert_eq!(select(None, false, false).unwrap(), Legacy);
        assert_eq!(select(None, true, true).unwrap(), Legacy);
        assert_eq!(select(Some("legacy"), true, false).unwrap(), Legacy);
        assert_eq!(
            select(Some("window-cost"), true, false).unwrap(),
            WindowCost
        );
        assert!(select(Some("window-cost"), false, false).is_err());
        assert!(select(Some("window-cost"), true, true).is_err());
        assert!(select(Some("b3"), true, false).is_err());
    }

    /// Draft-side cost of consuming one pending target-context position,
    /// from the real p4 run: a b1 window right after an ordinary stretch
    /// takes ~1.1 ms more than a steady b1 window (~64 extra positions).
    const CONTEXT_US_PER_POSITION: u64 = 17;
    /// Prompt positions consumed by the first drafting window.
    const PROMPT_POSITIONS: u64 = 100;

    /// Windows of a scripted run, with the time and tokens of each.
    struct Trace {
        budgets: Vec<usize>,
        roles: Vec<DFlash2WindowRole>,
        window_us: Vec<u64>,
        committed: Vec<usize>,
    }

    impl Trace {
        fn cost_per_token(&self, from: usize, to: usize) -> f64 {
            let us: u64 = self.window_us[from..to].iter().sum();
            let tokens: usize = self.committed[from..to].iter().sum();
            us as f64 / tokens as f64
        }

        fn longest_ordinary_run(&self) -> usize {
            let (mut run, mut longest) = (0, 0);
            for &budget in &self.budgets {
                run = if budget == 0 { run + 1 } else { 0 };
                longest = longest.max(run);
            }
            longest
        }

        /// First window at or after `change` from which at least 90% of the
        /// next 50 windows draft, with the tokens, windows and time spent
        /// between `change` and it.
        fn sustained_drafting_after(&self, change: usize) -> Option<(usize, usize, usize, u64)> {
            (change..self.budgets.len()).find_map(|start| {
                let span = &self.budgets[start..(start + 50).min(self.budgets.len())];
                let drafting = span.iter().filter(|&&budget| budget > 0).count();
                (span.len() >= 10 && drafting * 10 >= span.len() * 9).then(|| {
                    (
                        start,
                        self.committed[change..start].iter().sum(),
                        start - change,
                        self.window_us[change..start].iter().sum(),
                    )
                })
            })
        }

        fn report(&self, name: &str) -> String {
            let compact: String = self
                .budgets
                .iter()
                .map(|&budget| char::from(b'0' + budget as u8))
                .collect();
            format!(
                "{name}: histogram {:?} probes {} longest_ordinary_run {} budgets {compact}",
                {
                    let mut counts = vec![0; 8];
                    for &budget in &self.budgets {
                        counts[budget] += 1;
                    }
                    counts
                },
                self.roles
                    .iter()
                    .filter(|role| **role == DFlash2WindowRole::Probe)
                    .count(),
                self.longest_ordinary_run(),
            )
        }
    }

    /// Drives the window-cost policy for `windows` windows. `acceptance(step)`
    /// gives the per-depth acceptance and `cost(step, budget, first_use)` the
    /// window time before context consumption; drafting windows also pay for
    /// every pending context position (the previous drafting window's
    /// committed tokens plus each ordinary window since, or the prompt).
    fn run_script(
        windows: usize,
        seed: u64,
        acceptance: impl Fn(usize) -> &'static [f64],
        cost: impl Fn(usize, usize, bool) -> u64,
    ) -> Trace {
        let mut policy = window_cost(7);
        let mut rng = Scenario::new(&[0.0; 7], &WINDOW_US, seed);
        let mut used = [false; 8];
        let mut pending = PROMPT_POSITIONS;
        let mut trace = Trace {
            budgets: Vec::new(),
            roles: Vec::new(),
            window_us: Vec::new(),
            committed: Vec::new(),
        };
        for step in 0..windows {
            let budget = policy.current_budget();
            trace.roles.push(policy.window_role());
            let rates = acceptance(step);
            let mut accepted = 0;
            while accepted < budget && rng.uniform() < rates[accepted] {
                accepted += 1;
            }
            let mut window_us = cost(step, budget, !used[budget]);
            used[budget] = true;
            if budget > 0 {
                window_us += CONTEXT_US_PER_POSITION * pending;
                pending = accepted as u64 + 1;
            } else {
                pending += 1;
            }
            trace.budgets.push(budget);
            trace.window_us.push(window_us);
            trace.committed.push(accepted + 1);
            policy.observe(fixed_window(budget, accepted, window_us));
        }
        trace
    }

    fn best_fixed_cost(acceptance: &[f64]) -> f64 {
        oracle(&Scenario::new(acceptance, &WINDOW_US, 0)).1
    }

    /// Ordinary windows and cost against the best fixed budget over 32 seeds
    /// of the constant scenarios (run with `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn budget_policy_seed_sweep() {
        for (name, acceptance) in [("LOW", &LOW), ("MID", &MID), ("CODE", &CODE)] {
            let mut ordinary_windows = Vec::new();
            let mut ratios = Vec::new();
            for seed in 0..32_u64 {
                let mut scenario = Scenario::new(acceptance, &WINDOW_US, seed);
                let mut policy = window_cost(7);
                let run = simulate(&mut policy, &mut scenario, 200);
                ordinary_windows.push(run.histogram(7)[0]);
                ratios.push(run.cost_per_token() / oracle(&scenario).1);
            }
            let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
            let worst = ratios.iter().copied().fold(0.0, f64::max);
            println!(
                "{name} ordinary_windows_per_seed {ordinary_windows:?} cost_ratio mean {mean:.3} worst {worst:.3}"
            );
        }
    }

    #[test]
    fn recovery_s1_first_use_cost_spike_is_remeasured() {
        // The first window at each budget >= 2 takes 5x its steady time (the
        // first-use spikes seen in the real run); later windows are normal.
        let trace = run_script(
            300,
            21,
            |_| &CODE,
            |_, budget, first_use| {
                if first_use && budget >= 2 {
                    WINDOW_US[budget] * 5
                } else {
                    WINDOW_US[budget]
                }
            },
        );
        let ratio = trace.cost_per_token(100, 300) / best_fixed_cost(&CODE);
        eprintln!("{} cost_ratio_100_300 {ratio:.3}", trace.report("S1"));
        assert!(ratio <= 1.10, "S1: {ratio:.3} x the best fixed budget");
    }

    #[test]
    fn recovery_s2_low_then_high_acceptance_resumes_drafting() {
        let change = 200;
        let trace = run_script(
            500,
            22,
            |step| if step < change { &LOW } else { &CODE },
            |_, budget, _| WINDOW_US[budget],
        );
        // Precondition: the low-acceptance text settled the policy on budget 0.
        let before = &trace.budgets[change - 50..change];
        assert!(
            before.iter().filter(|&&budget| budget == 0).count() >= 40,
            "S2: not settled on budget 0 before the change: {before:?}"
        );
        let sustained = trace.sustained_drafting_after(change);
        let ratio = trace.cost_per_token(change, 500) / best_fixed_cost(&CODE);
        eprintln!(
            "{} sustained_drafting(start,tokens,windows,us) {sustained:?} cost_ratio_after {ratio:.3}",
            trace.report("S2")
        );
        let (_, tokens, _, _) = sustained.expect("S2: drafting never resumed");
        assert!(tokens <= 128, "S2: resumed after {tokens} tokens");
        assert!(ratio <= 1.15, "S2: {ratio:.3} x the best fixed budget");
    }

    #[test]
    fn recovery_s3_transient_cost_interference_is_forgotten() {
        // Windows 60..160 are slowed down: ordinary windows 1.5x, drafting
        // windows 2.6x (the ratios of the slow p4 run).
        let (from, to) = (60, 160);
        let trace = run_script(
            to + 300,
            23,
            |_| &MID,
            |step, budget, _| {
                let base = WINDOW_US[budget] as f64;
                let factor = match (step >= from && step < to, budget) {
                    (false, _) => 1.0,
                    (true, 0) => 1.5,
                    (true, _) => 2.6,
                };
                (base * factor) as u64
            },
        );
        let sustained = trace.sustained_drafting_after(to);
        let ratio = trace.cost_per_token(to, to + 300) / best_fixed_cost(&MID);
        eprintln!(
            "{} sustained_drafting(start,tokens,windows,us) {sustained:?} cost_ratio_after {ratio:.3}",
            trace.report("S3")
        );
        let (_, tokens, _, _) = sustained.expect("S3: drafting never resumed");
        assert!(tokens <= 128, "S3: resumed after {tokens} tokens");
        assert!(ratio <= 1.10, "S3: {ratio:.3} x the best fixed budget");
    }

    #[test]
    fn recovery_s4_sustained_low_acceptance_keeps_ordinary_decoding() {
        const NONE: [f64; 7] = [0.0; 7];
        for (name, acceptance, seed) in [("S4-low", &LOW, 24_u64), ("S4-none", &NONE, 25)] {
            let trace = run_script(600, seed, |_| acceptance, |_, budget, _| WINDOW_US[budget]);
            let ratio = trace.cost_per_token(100, 600) / WINDOW_US[0] as f64;
            eprintln!("{} cost_ratio_vs_ordinary {ratio:.3}", trace.report(name));
            assert!(ratio <= 1.03, "{name}: {ratio:.3} x ordinary decoding");
            assert!(
                trace.longest_ordinary_run() <= DFlash2WindowCostPolicy::MAX_PROBE_INTERVAL,
                "{name}: {} ordinary windows in a row",
                trace.longest_ordinary_run()
            );
        }
    }

    #[test]
    fn recovery_s5_cold_start_spikes_do_not_hold_budget_zero() {
        // A cold process: the first window at every drafted width takes 6x its
        // steady time (79.7-84.2 ms first b1/b2/b4 windows in the cold p1 run).
        // Moderate acceptance first (the answer), then code-like (the copy).
        let change = 60;
        let trace = run_script(
            300,
            26,
            |step| if step < change { &MID } else { &CODE },
            |_, budget, first_use| {
                if first_use && budget >= 1 {
                    WINDOW_US[budget] * 6
                } else {
                    WINDOW_US[budget]
                }
            },
        );
        let ordinary = trace.budgets[..150]
            .iter()
            .filter(|&&budget| budget == 0)
            .count();
        let ratio = trace.cost_per_token(change, 300) / best_fixed_cost(&CODE);
        eprintln!(
            "{} ordinary_in_first_150 {ordinary} cost_ratio_60_300 {ratio:.3}",
            trace.report("S5")
        );
        assert!(
            ordinary * 4 <= 150,
            "S5: {ordinary} ordinary windows of the first 150"
        );
        assert!(ratio <= 1.15, "S5: {ratio:.3} x the best fixed budget");
    }

    /// Exploration spent while budget 0 is chosen, split by what started each
    /// recovery probe.
    struct ExplorationAccount {
        /// Time of ordinary windows once the policy has settled on budget 0.
        ordinary_us: u64,
        /// Drafting time beyond what ordinary windows would have taken for the
        /// same tokens, summed over every probe window after settling.
        probe_overhead_us: f64,
        /// Probes that started after `MAX_PROBE_INTERVAL` ordinary windows in a
        /// row, and all others.
        forced_probes: usize,
        other_probes: usize,
        /// Largest overhead of one probe (its consecutive drafting windows).
        largest_probe_us: f64,
        longest_ordinary_run: usize,
    }

    fn exploration_account(trace: &Trace, settled: usize, ordinary_us: f64) -> ExplorationAccount {
        let mut account = ExplorationAccount {
            ordinary_us: 0,
            probe_overhead_us: 0.0,
            forced_probes: 0,
            other_probes: 0,
            largest_probe_us: 0.0,
            longest_ordinary_run: 0,
        };
        let (mut run, mut probe_us) = (0, 0.0_f64);
        for index in settled..trace.budgets.len() {
            if trace.budgets[index] == 0 {
                account.ordinary_us += trace.window_us[index];
                if probe_us != 0.0 {
                    account.largest_probe_us = account.largest_probe_us.max(probe_us);
                    probe_us = 0.0;
                }
                run += 1;
                account.longest_ordinary_run = account.longest_ordinary_run.max(run);
                continue;
            }
            if run > 0 || index == settled {
                if run >= DFlash2WindowCostPolicy::MAX_PROBE_INTERVAL {
                    account.forced_probes += 1;
                } else {
                    account.other_probes += 1;
                }
            }
            run = 0;
            let overhead =
                trace.window_us[index] as f64 - trace.committed[index] as f64 * ordinary_us;
            account.probe_overhead_us += overhead;
            probe_us += overhead;
        }
        account.largest_probe_us = account.largest_probe_us.max(probe_us);
        account
    }

    /// Exploration overhead at budget 0 when drafting cannot pay off, with
    /// realistic and with expensive drafting windows (a draft forward that
    /// dominates the window), against the stated 2% share (run with
    /// `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn exploration_overhead_counterexamples() {
        const NONE: [f64; 7] = [0.0; 7];
        // Draft forward ~28 ms: every drafting window costs 30-43 ms.
        const EXPENSIVE_US: [u64; 8] = [
            7_700, 30_000, 32_000, 34_000, 36_000, 38_000, 40_000, 43_000,
        ];
        for (name, acceptance, costs) in [
            ("none/realistic", &NONE, &WINDOW_US),
            ("low/realistic", &LOW, &WINDOW_US),
            ("none/expensive-draft", &NONE, &EXPENSIVE_US),
            ("low/expensive-draft", &LOW, &EXPENSIVE_US),
        ] {
            let trace = run_script(2_000, 31, |_| acceptance, |_, budget, _| costs[budget]);
            let settled = trace
                .budgets
                .iter()
                .enumerate()
                .skip(8)
                .find(|(_, &budget)| budget == 0)
                .map(|(index, _)| index)
                .expect("settles on 0");
            let account = exploration_account(&trace, settled, costs[0] as f64);
            println!(
                "{name}: ordinary_ms {:.0} probe_overhead_ms {:.0} share {:.2}% forced_probes {} other_probes {} largest_probe_ms {:.1} longest_ordinary_run {}",
                account.ordinary_us as f64 / 1e3,
                account.probe_overhead_us / 1e3,
                100.0 * account.probe_overhead_us / account.ordinary_us as f64,
                account.forced_probes,
                account.other_probes,
                account.largest_probe_us / 1e3,
                account.longest_ordinary_run,
            );
        }
    }

    /// S3 (MID acceptance, windows 60..160 slowed: ordinary 1.5x, drafting
    /// 2.6x) exactly as `recovery_s3_transient_cost_interference_is_forgotten`
    /// runs it, with the policy state observable after every window and an
    /// optional diagnostic intervention on that state after window 159.
    const S3_FROM: usize = 60;
    const S3_TO: usize = 160;
    const S3_WINDOWS: usize = S3_TO + 300;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum S3Intervention {
        None,
        /// Cost estimates back to their values before the interference.
        RestoreCosts,
        /// Depth acceptance statistics back to their values before it.
        RestoreAcceptance,
        /// Exploration credit large enough for a recovery probe at once.
        FullCredit,
    }

    fn s3_cost(step: usize, budget: usize) -> u64 {
        let base = WINDOW_US[budget] as f64;
        let factor = match ((S3_FROM..S3_TO).contains(&step), budget) {
            (false, _) => 1.0,
            (true, 0) => 1.5,
            (true, _) => 2.6,
        };
        (base * factor) as u64
    }

    fn window_cost_state(policy: &DFlash2DraftBudgetPolicy) -> &DFlash2WindowCostPolicy {
        match policy {
            DFlash2DraftBudgetPolicy::WindowCost(policy) => policy,
            DFlash2DraftBudgetPolicy::Legacy(..) => unreachable!(),
        }
    }

    fn window_cost_state_mut(
        policy: &mut DFlash2DraftBudgetPolicy,
    ) -> &mut DFlash2WindowCostPolicy {
        match policy {
            DFlash2DraftBudgetPolicy::WindowCost(policy) => policy,
            DFlash2DraftBudgetPolicy::Legacy(..) => unreachable!(),
        }
    }

    /// Runs S3 for `seed`; calls `inspect(step, budget, role, accepted,
    /// window_us, pending_after, policy)` after each window.
    fn s3_run(
        seed: u64,
        intervention: S3Intervention,
        mut inspect: impl FnMut(
            usize,
            usize,
            DFlash2WindowRole,
            usize,
            u64,
            u64,
            &DFlash2DraftBudgetPolicy,
        ),
    ) -> Trace {
        let mut policy = window_cost(7);
        let mut rng = Scenario::new(&[0.0; 7], &WINDOW_US, seed);
        let mut used = [false; 8];
        let mut pending = PROMPT_POSITIONS;
        let mut trace = Trace {
            budgets: Vec::new(),
            roles: Vec::new(),
            window_us: Vec::new(),
            committed: Vec::new(),
        };
        let mut before: Option<(Vec<CostStat>, Vec<DepthStat>)> = None;
        for step in 0..S3_WINDOWS {
            let budget = policy.current_budget();
            let role = policy.window_role();
            trace.roles.push(role);
            let mut accepted = 0;
            while accepted < budget && rng.uniform() < MID[accepted] {
                accepted += 1;
            }
            let mut window_us = s3_cost(step, budget);
            used[budget] = true;
            if budget > 0 {
                window_us += CONTEXT_US_PER_POSITION * pending;
                pending = accepted as u64 + 1;
            } else {
                pending += 1;
            }
            trace.budgets.push(budget);
            trace.window_us.push(window_us);
            trace.committed.push(accepted + 1);
            policy.observe(fixed_window(budget, accepted, window_us));
            if step + 1 == S3_FROM {
                let state = window_cost_state(&policy);
                before = Some((state.cost.clone(), state.depth.clone()));
            }
            if step + 1 == S3_TO && intervention != S3Intervention::None {
                let (cost, depth) = before.clone().expect("state before the interference");
                let state = window_cost_state_mut(&mut policy);
                match intervention {
                    S3Intervention::RestoreCosts => state.cost = cost,
                    S3Intervention::RestoreAcceptance => state.depth = depth,
                    S3Intervention::FullCredit => state.recovery_credit_us = f64::MAX / 4.0,
                    S3Intervention::None => {}
                }
                state.plan_next(false);
            }
            inspect(step, budget, role, accepted, window_us, pending, &policy);
        }
        trace
    }

    /// Complete 50-window spans only (the registered text).
    fn sustained_complete_after(trace: &Trace, change: usize) -> Option<(usize, usize)> {
        (change..trace.budgets.len().saturating_sub(49)).find_map(|start| {
            let drafting = trace.budgets[start..start + 50]
                .iter()
                .filter(|&&b| b > 0)
                .count();
            (drafting * 10 >= 50 * 9).then(|| (start, trace.committed[change..start].iter().sum()))
        })
    }

    fn s3_zero_runs(trace: &Trace, from: usize, to: usize) -> (usize, usize, usize, usize) {
        // (ordinary windows, longest ordinary run, drafting windows, returns to 0 after drafting)
        let window = &trace.budgets[from..to];
        let (mut run, mut longest, mut reentries) = (0, 0, 0);
        for (i, &b) in window.iter().enumerate() {
            run = if b == 0 { run + 1 } else { 0 };
            longest = longest.max(run);
            if b == 0 && i > 0 && window[i - 1] > 0 {
                reentries += 1;
            }
        }
        let zeros = window.iter().filter(|&&b| b == 0).count();
        (zeros, longest, window.len() - zeros, reentries)
    }

    /// Per-seed classification of S3 over seeds 0..32 for the frozen policy
    /// (run with `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn s3_seed_classification() {
        for seed in 0..32_u64 {
            let trace = s3_run(seed, S3Intervention::None, |_, _, _, _, _, _, _| {});
            let reference = run_script(
                S3_WINDOWS,
                seed,
                |_| &MID,
                |step, budget, _| s3_cost(step, budget),
            );
            assert_eq!(
                trace.budgets, reference.budgets,
                "seed {seed}: replicated loop differs"
            );
            let original = trace.sustained_drafting_after(S3_TO);
            let registered = sustained_complete_after(&trace, S3_TO);
            let ratio = trace.cost_per_token(S3_TO, S3_WINDOWS) / best_fixed_cost(&MID);
            let (_, during_longest, _, _) = s3_zero_runs(&trace, S3_FROM, S3_TO);
            let (zeros, longest, drafting, reentries) = s3_zero_runs(&trace, S3_TO, S3_WINDOWS);
            let at_end = trace.budgets[S3_TO];
            println!(
                "S3SEED {{\"seed\":{seed},\"original_recovered\":{},\"original_start\":{},\"original_tokens\":{},\"registered_recovered\":{},\"registered_start\":{},\"registered_tokens\":{},\"cost_ratio\":{ratio:.4},\"longest_zero_during\":{during_longest},\"budget_after_interference\":{at_end},\"zeros_after\":{zeros},\"longest_zero_after\":{longest},\"drafting_after\":{drafting},\"returns_to_zero_after\":{reentries}}}",
                original.is_some(),
                original.map_or(-1, |o| o.0 as i64),
                original.map_or(-1, |o| o.1 as i64),
                registered.is_some(),
                registered.map_or(-1, |r| r.0 as i64),
                registered.map_or(-1, |r| r.1 as i64),
            );
        }
    }

    /// Full decision trace of S3 for the seeds in `S3_TRACE_SEEDS` (comma
    /// separated; run with `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn s3_window_trace() {
        let seeds: Vec<u64> = std::env::var("S3_TRACE_SEEDS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|seed| seed.trim().parse().ok())
            .collect();
        for seed in seeds {
            let mut committed_total = 0;
            s3_run(
                seed,
                S3Intervention::None,
                |step, budget, role, accepted, window_us, pending, policy| {
                    committed_total += accepted + 1;
                    let state = window_cost_state(policy);
                    let next_role = policy.window_role();
                    let trigger = match next_role {
                        DFlash2WindowRole::Probe if state.current == 0 => {
                            if state.recovery_windows_left + 1
                                == DFlash2WindowCostPolicy::RECOVERY_PROBE_WINDOWS
                            {
                                if state.ordinary_run >= DFlash2WindowCostPolicy::MAX_PROBE_INTERVAL
                                {
                                    "forced-bound"
                                } else {
                                    "credit"
                                }
                            } else {
                                "probe-continuation"
                            }
                        }
                        DFlash2WindowRole::Probe => "neighbour-interval",
                        DFlash2WindowRole::Calibrate => "calibration",
                        DFlash2WindowRole::Exploit => "-",
                    };
                    let costs: Vec<String> = state
                        .cost
                        .iter()
                        .map(|c| format!("[{:.0},{}]", c.window_us, c.samples))
                        .collect();
                    let depth: Vec<String> = state
                        .depth_acceptance()
                        .iter()
                        .map(|p| format!("{p:.3}"))
                        .collect();
                    let scores: Vec<String> = state
                        .scores()
                        .iter()
                        .map(|s| s.map_or("null".to_string(), |s| format!("{s:.0}")))
                        .collect();
                    println!(
                    "S3TRACE {{\"seed\":{seed},\"step\":{step},\"budget\":{budget},\"role\":\"{role:?}\",\"accepted\":{accepted},\"committed\":{},\"cum_committed\":{committed_total},\"window_us\":{window_us},\"pending_after\":{pending},\"cost\":[{}],\"depth_acceptance\":[{}],\"scores\":[{}],\"current\":{},\"next\":{},\"next_role\":\"{next_role:?}\",\"next_trigger\":\"{trigger}\",\"credit_us\":{:.0},\"ordinary_run\":{},\"recovery_left\":{},\"probe_interval\":{},\"windows_since_probe\":{}}}",
                    accepted + 1,
                    costs.join(","),
                    depth.join(","),
                    scores.join(","),
                    state.current,
                    policy.current_budget(),
                    state.recovery_credit_us,
                    state.ordinary_run,
                    state.recovery_windows_left,
                    state.probe_interval,
                    state.windows_since_probe,
                );
                },
            );
        }
    }

    /// Single interventions on the policy state after the interference, for
    /// the seeds in `S3_TRACE_SEEDS` (diagnostic; run with `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn s3_state_interventions() {
        let seeds: Vec<u64> = std::env::var("S3_TRACE_SEEDS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|seed| seed.trim().parse().ok())
            .collect();
        for seed in seeds {
            for intervention in [
                S3Intervention::None,
                S3Intervention::RestoreCosts,
                S3Intervention::RestoreAcceptance,
                S3Intervention::FullCredit,
            ] {
                let trace = s3_run(seed, intervention, |_, _, _, _, _, _, _| {});
                let original = trace.sustained_drafting_after(S3_TO);
                let registered = sustained_complete_after(&trace, S3_TO);
                let ratio = trace.cost_per_token(S3_TO, S3_WINDOWS) / best_fixed_cost(&MID);
                let (zeros, longest, drafting, reentries) = s3_zero_runs(&trace, S3_TO, S3_WINDOWS);
                println!(
                    "S3INTERVENTION seed {seed} {intervention:?}: original {:?} registered {:?} cost_ratio {ratio:.3} zeros_after {zeros} longest_zero_after {longest} drafting_after {drafting} returns_to_zero {reentries} budgets_after {}",
                    original.map(|o| (o.0, o.1)),
                    registered,
                    trace.budgets[S3_TO..]
                        .iter()
                        .map(|&b| char::from(b'0' + b as u8))
                        .collect::<String>()
                );
            }
        }
    }

    /// Replaying the observed windows of S3 seed 3 into a fresh policy gives
    /// the same decisions: the policy is a deterministic function of its
    /// observations (diagnostic; run with `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn s3_seed3_replay_is_deterministic() {
        let mut observed = Vec::new();
        let mut decided = Vec::new();
        s3_run(
            3,
            S3Intervention::None,
            |_, budget, _, accepted, window_us, _, policy| {
                observed.push((budget, accepted, window_us));
                decided.push(policy.current_budget());
            },
        );
        let mut replay = window_cost(7);
        for (index, &(budget, accepted, window_us)) in observed.iter().enumerate() {
            assert_eq!(
                replay.current_budget(),
                budget,
                "window {index}: replay chose another budget"
            );
            replay.observe(fixed_window(budget, accepted, window_us));
            assert_eq!(
                replay.current_budget(),
                decided[index],
                "window {index}: next budget differs"
            );
        }
        println!(
            "S3REPLAY seed 3: {} windows replayed with identical decisions",
            observed.len()
        );
    }

    /// Deterministic acceptance with MID-like means: the first rejected depth of
    /// window `k` cycles through a fixed 40-entry pattern (P(accept depth 1)
    /// 0.600, depth 2 0.325, depth 3 0.175, depth 4 0.075, depth 5 0.025).
    fn patterned_accepted(k: usize, budget: usize) -> usize {
        const FIRST_REJECTED: [usize; 40] = [
            0, 1, 0, 2, 0, 1, 3, 0, 1, 2, 0, 1, 4, 0, 2, 1, 0, 3, 1, 0, 0, 1, 0, 2, 0, 1, 3, 0, 1,
            2, 0, 1, 4, 0, 2, 1, 0, 3, 1, 5,
        ];
        FIRST_REJECTED[k % FIRST_REJECTED.len()].min(budget)
    }

    /// Minimal reproduction attempt of the S3 seed-3 failure (diagnostic input,
    /// not a natural run): after a normal calibration, a slowdown is fed so
    /// that the narrow budgets that pay off under MID-like acceptance (1, 2)
    /// collect many slowed samples while budgets 4 and 7 collect one each;
    /// then normal costs and the patterned acceptance run closed loop.
    /// `inflate_narrow` and `inflate_wide` switch those parts off.
    fn minimal_s3_repro(
        inflate_narrow: bool,
        inflate_wide: bool,
    ) -> (Vec<usize>, usize, Vec<usize>, Trace) {
        let mut policy = window_cost(7);
        let mut k = 0;
        let mut feed = |policy: &mut DFlash2DraftBudgetPolicy, budget: usize, factor: f64| {
            let accepted = patterned_accepted(k, budget);
            k += 1;
            policy.observe(fixed_window(
                budget,
                accepted,
                (WINDOW_US[budget] as f64 * factor) as u64,
            ));
        };
        for budget in [7, 7, 7, 1, 1, 4, 4, 0, 0] {
            feed(&mut policy, budget, 1.0);
        }
        for _ in 0..12 {
            feed(&mut policy, 1, if inflate_narrow { 2.6 } else { 1.0 });
            feed(&mut policy, 2, if inflate_narrow { 2.6 } else { 1.0 });
        }
        feed(&mut policy, 4, if inflate_wide { 2.6 } else { 1.0 });
        feed(&mut policy, 7, if inflate_wide { 2.6 } else { 1.0 });
        for _ in 0..30 {
            feed(&mut policy, 0, 1.5);
        }
        let state = window_cost_state(&policy);
        let costs: Vec<usize> = state.cost.iter().map(|c| c.window_us as usize).collect();
        let current_after_slowdown = state.current;
        let mut trace = Trace {
            budgets: Vec::new(),
            roles: Vec::new(),
            window_us: Vec::new(),
            committed: Vec::new(),
        };
        let mut probes = Vec::new();
        for _ in 0..300 {
            let budget = policy.current_budget();
            let role = policy.window_role();
            let accepted = patterned_accepted(k, budget);
            k += 1;
            if role == DFlash2WindowRole::Probe {
                probes.push(budget);
            }
            trace.budgets.push(budget);
            trace.roles.push(role);
            trace.window_us.push(WINDOW_US[budget]);
            trace.committed.push(accepted + 1);
            policy.observe(fixed_window(budget, accepted, WINDOW_US[budget]));
        }
        (costs, current_after_slowdown, probes, trace)
    }

    /// The minimal reproduction attempt and its reductions (diagnostic; run
    /// with `--ignored --nocapture`). Under the patterned acceptance budget 4
    /// commits 2.175 tokens per window (7.71 ms/token, ordinary 7.7 ms) and
    /// budgets 1 and 2 cost ~6.69 and ~6.52 ms/token.
    #[test]
    #[ignore = "diagnostic report"]
    fn s3_minimal_reproduction() {
        let cases = [
            (
                "uneven slowdown: budgets 1, 2 many samples; 4, 7 one each",
                true,
                true,
            ),
            ("without slowing budgets 1 and 2", false, true),
            ("without slowing budgets 4 and 7", true, false),
        ];
        for (name, narrow, wide) in cases {
            let (costs, current, probes, trace) = minimal_s3_repro(narrow, wide);
            let sustained = sustained_complete_after(&trace, 0);
            let ratio = trace.cost_per_token(0, trace.budgets.len())
                / (WINDOW_US[2] as f64 / (1.0 + 0.600 + 0.325));
            let zeros = trace.budgets.iter().filter(|&&b| b == 0).count();
            let mut distinct = probes.clone();
            distinct.sort_unstable();
            distinct.dedup();
            println!(
                "S3MIN {name}: costs after slowdown {costs:?}; exploit budget after slowdown {current}; probe budgets {distinct:?} ({} probe windows); sustained drafting (complete 50) {sustained:?}; ordinary windows {zeros}/300; cost vs patterned b2 {ratio:.3}; budgets {}",
                probes.len(),
                trace
                    .budgets
                    .iter()
                    .map(|&b| char::from(b'0' + b as u8))
                    .collect::<String>()
            );
        }
    }

    #[test]
    fn dspark_width_follows_calibrated_confidence_and_pauses_after_idle_proposals() {
        let mut policy = DSparkWindowPolicy::default();
        let (sure, unsure) = (0.999_f32.ln(), 0.3_f32.ln());
        assert_eq!(policy.draft_width(&[unsure, sure, sure]), 0);
        assert!(policy.draft_width(&[sure, sure, unsure]) >= 2);
        // Confident proposals that keep failing stop being verified.
        for _ in 0..40 {
            policy.observe(Some(&[sure]), 1, 0, 23_000, true);
        }
        assert_eq!(policy.draft_width(&[sure, sure]), 0);
        // Unverified proposals pause the drafter for a bounded stretch.
        let mut policy = DSparkWindowPolicy::default();
        assert!(!policy.paused());
        for _ in 0..DSparkWindowPolicy::PAUSE_AFTER {
            policy.observe(Some(&[unsure]), 0, 0, 19_000, true);
        }
        for _ in 0..DSparkWindowPolicy::PAUSE_WINDOWS {
            assert!(policy.paused());
            policy.observe_paused(13_000);
        }
        assert!(!policy.paused());
        // Proposals that are verified but yield fewer tokens per second than
        // ordinary steps pause proposing for longer.
        let mut policy = DSparkWindowPolicy::default();
        for _ in 0..DSparkWindowPolicy::REVIEW_WINDOWS {
            policy.observe(Some(&[sure]), 1, 0, 19_000, true);
        }
        assert_eq!(policy.pause, DSparkWindowPolicy::LOSING_PAUSE_WINDOWS);
        let mut policy = DSparkWindowPolicy::default();
        for _ in 0..DSparkWindowPolicy::REVIEW_WINDOWS {
            policy.observe(Some(&[sure]), 1, 1, 19_000, true);
        }
        assert!(!policy.paused());
        // Copied tokens widen while they are accepted and stop after failures.
        let mut policy = DSparkWindowPolicy::default();
        assert!(policy.copy_width(7) >= 2);
        for _ in 0..30 {
            policy.observe(None, 3, 0, 28_000, true);
        }
        assert_eq!(policy.copy_width(7), 0);
    }

    /// Decode `tokens` tokens of one response the way the engine drives the
    /// policy, on a machine where a proposal costs `proposal` decode steps
    /// and each verified row `row`, with every proposal accepted with
    /// probability `accept`. Returns the speed relative to ordinary decoding.
    fn dspark_response_speed(
        policy: &mut DSparkWindowPolicy,
        seed: &mut u64,
        (proposal, row, accept): (f64, f64, f64),
        tokens: usize,
    ) -> f64 {
        const STEP_US: f64 = 40_000.0;
        let confidence = [0.9_f32.ln(); DSparkWindowPolicy::MAX_WIDTH];
        let (mut done, mut elapsed) = (0, 0.0);
        while done < tokens {
            if policy.paused() {
                policy.observe_paused(STEP_US as u64);
                done += 1;
                elapsed += STEP_US;
                continue;
            }
            let width = policy.draft_width(&confidence);
            let mut accepted = 0;
            while accepted < width {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                if (*seed >> 11) as f64 / (1_u64 << 53) as f64 >= accept {
                    break;
                }
                accepted += 1;
            }
            let window_us = STEP_US * (1.0 + proposal + row * width as f64);
            policy.observe(Some(&confidence), width, accepted, window_us as u64, true);
            done += accepted + 1;
            elapsed += window_us;
        }
        done as f64 * STEP_US / elapsed
    }

    #[test]
    fn dspark_stops_proposing_where_it_cannot_pay_and_keeps_it_where_it_does() {
        let _guard = DSPARK_SHARED_TEST.lock().unwrap();
        // An M1 Pro: the proposal costs 0.6 of a step and each row 0.5.
        *DSparkWindowPolicy::learned() = [None; 4];
        let mut seed = 7;
        let speeds: Vec<f64> = (0..10)
            .map(|_| {
                let mut policy = DSparkWindowPolicy::resume();
                dspark_response_speed(&mut policy, &mut seed, (0.6, 0.5, 0.7), 128)
            })
            .collect();
        // The first responses pay for finding out; later ones for an
        // occasional check that it still holds.
        assert!(speeds.iter().all(|speed| *speed > 0.9), "{speeds:?}");
        let settled = speeds[2..].iter().sum::<f64>() / (speeds.len() - 2) as f64;
        assert!(settled > 0.975, "{speeds:?}");
        // An M5 Max: 0.15 and 0.27. Proposing pays and stays on.
        *DSparkWindowPolicy::learned() = [None; 4];
        let speeds: Vec<f64> = (0..6)
            .map(|_| {
                let mut policy = DSparkWindowPolicy::resume();
                dspark_response_speed(&mut policy, &mut seed, (0.15, 0.27, 0.7), 128)
            })
            .collect();
        assert!(speeds.iter().all(|speed| *speed > 1.1), "{speeds:?}");
        assert!(
            speeds.iter().sum::<f64>() / speeds.len() as f64 > 1.25,
            "{speeds:?}"
        );
        // The M1 Pro's lesson does not outlive a change of fortune: once a
        // long response finds proposing pays again, it stays on.
        *DSparkWindowPolicy::learned() = [None; 4];
        for _ in 0..3 {
            let mut policy = DSparkWindowPolicy::resume();
            dspark_response_speed(&mut policy, &mut seed, (0.6, 0.5, 0.7), 128);
        }
        let mut policy = DSparkWindowPolicy::resume();
        dspark_response_speed(&mut policy, &mut seed, (0.15, 0.27, 0.7), 2000);
        let mut policy = DSparkWindowPolicy::resume();
        assert!(!policy.paused());
        let speed = dspark_response_speed(&mut policy, &mut seed, (0.15, 0.27, 0.7), 128);
        assert!(speed > 1.1, "{speed}");
        *DSparkWindowPolicy::learned() = [None; 4];
    }

    #[test]
    fn dspark_sampled_responses_keep_their_own_memory() {
        let _guard = DSPARK_SHARED_TEST.lock().unwrap();
        // Sampled responses on an M1 Pro learn that proposing loses; the
        // greedy responses that follow start from nothing they learned.
        *DSparkWindowPolicy::learned() = [None; 4];
        let mut seed = 11;
        for _ in 0..4 {
            let mut policy = DSparkWindowPolicy::resume_for(true, false);
            dspark_response_speed(&mut policy, &mut seed, (0.6, 0.5, 0.5), 128);
        }
        assert!(DSparkWindowPolicy::learned()[1].is_some());
        assert!(DSparkWindowPolicy::learned()[0].is_none());
        assert!(DSparkWindowPolicy::learned()[3].is_none());
        let greedy = DSparkWindowPolicy::resume_for(false, false);
        assert_eq!(greedy.losing, 0);
        assert_eq!(greedy.pause, DSparkWindowPolicy::ORDINARY_SAMPLES);
        *DSparkWindowPolicy::learned() = [None; 4];
    }

    #[test]
    fn dspark_probes_rarely_where_proposals_are_dear_and_keep_losing() {
        let _guard = DSPARK_SHARED_TEST.lock().unwrap();
        // Sampled responses on an M1 Pro: a window that verifies proposals
        // costs about three decode steps and yields two to three tokens, so
        // every check that proposing still loses costs time.
        *DSparkWindowPolicy::learned() = [None; 4];
        let mut seed = 13;
        let speeds: Vec<f64> = (0..24)
            .map(|_| {
                let mut policy = DSparkWindowPolicy::resume_for(true, false);
                dspark_response_speed(&mut policy, &mut seed, (0.6, 0.5, 0.6), 512)
            })
            .collect();
        let settled = speeds[8..].iter().sum::<f64>() / (speeds.len() - 8) as f64;
        assert!(settled > 0.993, "{settled} {speeds:?}");
        assert!(DSparkWindowPolicy::resume_for(true, false).pause > 384);
        // Tool calls between those responses win, and keep their own memory.
        let mut longest = 0;
        let speeds: Vec<f64> = (0..8)
            .map(|_| {
                let mut chat = DSparkWindowPolicy::resume_for(true, false);
                dspark_response_speed(&mut chat, &mut seed, (0.6, 0.5, 0.6), 512);
                longest = longest.max(chat.pause);
                let mut tools = DSparkWindowPolicy::resume_for(true, true);
                dspark_response_speed(&mut tools, &mut seed, (0.6, 0.5, 0.95), 512)
            })
            .collect();
        assert!(speeds.iter().all(|speed| *speed > 1.05), "{speeds:?}");
        assert!(longest > 384, "{longest}");
        *DSparkWindowPolicy::learned() = [None; 4];
    }

    #[test]
    fn dspark_keeps_proposing_after_one_window_stalls() {
        let _guard = DSPARK_SHARED_TEST.lock().unwrap();
        // An M5 Max: an ordinary step takes 11.7 ms, a proposal 2.7 ms and
        // each verified row 4.5 ms. Everything proposed is accepted.
        let sure = [0.999_f32.ln(); DSparkWindowPolicy::MAX_WIDTH];
        let widths = [1, 2, 3, 5, 2, 6, 5, 7, 3, 5, 2, 6, 5, 1, 7, 5, 6];
        // Compiling a kernel holds one of the windows up by 150 ms.
        let next_width = |stalled: Option<usize>| {
            *DSparkWindowPolicy::learned() = [None; 4];
            let mut policy = DSparkWindowPolicy::resume();
            while policy.paused() {
                policy.observe_paused(11_700);
            }
            for (at, width) in widths.into_iter().enumerate() {
                let stall = if stalled == Some(at) { 150_000 } else { 0 };
                let window_us = 14_400 + 4_500 * width as u64 + stall;
                policy.observe(Some(&sure), width, width, window_us, true);
            }
            assert!(DSparkWindowPolicy::learned()[0].is_some());
            DSparkWindowPolicy::resume().draft_width(&sure)
        };
        let expected = next_width(None);
        assert!(expected > 0);
        let after: Vec<usize> = (0..widths.len()).map(|at| next_width(Some(at))).collect();
        *DSparkWindowPolicy::learned() = [None; 4];
        assert_eq!(after, vec![expected; widths.len()]);
    }

    static DSPARK_SHARED_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn sequential_verifier_measures_baseline_before_wide_windows_and_recovers() {
        let mut policy = DFlash2DraftBudgetPolicy::new(DFlash2BudgetPolicyKind::WindowCost, 7)
            .with_sequential_calibration(true);
        assert_eq!(policy.current_budget(), 0);
        for _ in 0..2 {
            policy.observe(fixed_window(0, 0, 100));
        }
        assert_eq!(policy.current_budget(), 1);
        for _ in 0..3 {
            policy.observe(fixed_window(1, 0, 500));
        }
        assert_eq!(
            policy.current_budget(),
            0,
            "dear rejected Q1 windows must not force Q8 calibration"
        );
        let state = window_cost_state_mut(&mut policy);
        state.depth[0] = DepthStat {
            reached: 10.0,
            accepted: 10.0,
        };
        state.cost[1] = CostStat {
            window_us: 110.0,
            samples: 2,
        };
        state.plan_next(false);
        assert_eq!(
            policy.current_budget(),
            4,
            "improved acceptance reopens wider calibration"
        );
    }

    #[test]
    fn tiled_verify_calibrates_the_cost_step_without_smoothing_it_away() {
        let mut policy = DFlash2DraftBudgetPolicy::new(DFlash2BudgetPolicyKind::WindowCost, 7)
            .with_verify_tile_width(Some(4));
        assert_eq!(policy.current_budget(), 3);
        let costs = [10000, 14000, 15000, 16000, 30000, 31000, 32000, 33000];
        for _ in 0..96 {
            let b = policy.current_budget();
            policy.observe(MtpDraftPolicyWindow::from_measured_components(
                b,
                b.min(3),
                b.min(3) + 1,
                costs[b],
                131072,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            ));
        }
        let state = window_cost_state(&policy);
        assert_eq!(state.current, 3);
        for (b, cost) in costs.iter().enumerate() {
            assert!(
                (state.predicted_window_us(b).unwrap() - *cost as f64).abs() < 0.01,
                "budget {b}"
            );
        }
        assert_eq!(
            DFlash2DraftBudgetPolicy::new(DFlash2BudgetPolicyKind::WindowCost, 7)
                .with_verify_tile_width(None)
                .current_budget(),
            7
        );
        assert_eq!(
            DFlash2DraftBudgetPolicy::new(DFlash2BudgetPolicyKind::WindowCost, 2)
                .with_verify_tile_width(Some(4))
                .current_budget(),
            2
        );
    }

    fn fixed_window(budget: usize, accepted: usize, window_us: u64) -> MtpDraftPolicyWindow {
        MtpDraftPolicyWindow::from_measured_components(
            budget,
            accepted.min(budget),
            accepted.min(budget) + 1,
            window_us,
            256,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    }

    /// Step-by-step decisions of the legacy (shared Qwen MTP) policy on
    /// crafted window sequences, one per reported failure mode (run with
    /// `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn legacy_policy_decision_trace() {
        let trace = |name: &str,
                     windows: &mut dyn FnMut(usize, usize) -> MtpDraftPolicyWindow,
                     steps: usize| {
            let mut policy = DFlash2DraftBudgetPolicy::new(DFlash2BudgetPolicyKind::Legacy, 7);
            let mut budgets = Vec::new();
            for step in 0..steps {
                let budget = policy.current_budget();
                let role = policy.window_role();
                budgets.push(format!(
                    "{budget}{}",
                    if role == DFlash2WindowRole::Probe {
                        "p"
                    } else {
                        ""
                    }
                ));
                policy.observe(windows(step, budget));
            }
            println!("{name}: {}", budgets.join(" "));
        };
        // 1. Two early partial accepts (7/2, then 0 accepted), then every
        //    draft accepted: the budget falls to 1 within two windows.
        trace(
            "1 early-partial-collapse",
            &mut |step, budget| {
                let accepted = match step {
                    0 => 2,
                    1 => 0,
                    _ => budget,
                };
                fixed_window(budget, accepted, WINDOW_US[budget])
            },
            60,
        );
        // 2. At budget 1 every draft is accepted and wider budgets are cheaper
        //    per token (code costs), yet probes go to 0 and 2 is not tried.
        trace(
            "2 budget-1-full-accept",
            &mut |step, budget| {
                let accepted = match step {
                    0 => 2,
                    1 => 0,
                    _ => budget,
                };
                fixed_window(budget, accepted, WINDOW_US[budget])
            },
            200,
        );
        // 3. Budget 0 wins the probe (low acceptance), then acceptance
        //    recovers: the budget never leaves 0.
        trace(
            "3 settled-zero",
            &mut |step, budget| {
                let accepted = if step < 40 { 0 } else { budget };
                fixed_window(budget, accepted, WINDOW_US[budget])
            },
            200,
        );
        // 4. Moderate acceptance (deterministic pattern): budget 2 is cheaper
        //    per token than 1, but the 0.85 acceptance gate excludes it.
        let pattern = [1_usize, 0, 2, 1, 0, 2, 1, 1, 0, 2];
        trace(
            "4 moderate-acceptance",
            &mut |step, budget| {
                let accepted = pattern[step % pattern.len()];
                fixed_window(budget, accepted, WINDOW_US[budget])
            },
            120,
        );
    }

    /// Alternatives count apart from a row's first proposal, and a node is
    /// worth its whole path.
    #[test]
    fn shared_widths_give_rows_to_the_likeliest_proposals() {
        let policy = SharedWidthPolicy::default();
        let sure = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65];
        let poor = [1.0, 0.2, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01];
        let widths = policy.widths(&[&sure, &poor], 16);
        assert!(widths[0] > widths[1] && widths[1] >= 1, "{widths:?}");
        // The order of the requests does not matter.
        let swapped = policy.widths(&[&poor, &sure], 16);
        assert_eq!([swapped[1], swapped[0]], widths[..]);
        // Anchors and proposals of all requests stay within the rows.
        let four = policy.widths(&[&sure[..]; 4], 16);
        assert!(four.iter().sum::<usize>() + 4 <= 16, "{four:?}");
        // A request without proposals verifies its anchor only.
        assert_eq!(policy.widths(&[&[1.0], &sure], 16)[0], 0);
    }

    #[test]
    fn tree_width_follows_paths() {
        let log = |values: &[f32]| values.iter().map(|p| p.ln()).collect::<Vec<_>>();
        // 0 -> {1, 2}, 1 -> 3, 2 -> 4
        let parents = [0, 0, 1, 2];
        assert_eq!(PathWidthPolicy::kinds(&parents), [0, 3, 1, 1]);
        assert_eq!(PathWidthPolicy::kinds(&[0, 1, 2, 3]), [0, 1, 2, 2]);
        let policy = PathWidthPolicy::default();
        let sure = log(&[0.5, 0.45, 0.99, 0.99]);
        assert_eq!(policy.tree_width(&sure, &parents).0, 4);
        assert_eq!(
            policy
                .tree_width(&log(&[0.99, 0.01, 0.01, 0.01]), &parents)
                .0,
            1
        );
        // Only proposals after a kept row were tried.
        let mut policy = PathWidthPolicy::default();
        let before = policy.accept;
        policy.observe_tree(&sure, &parents, 4, 4, &[0, 2, 4], 10_000, true);
        let tried = |kind: usize, p: f32| {
            let bin = PathWidthPolicy::bin(p.ln());
            let (a, b) = (policy.accept[kind][bin], before[kind][bin]);
            (a.0 - b.0, a.1 - b.1)
        };
        assert_eq!(tried(0, 0.5), (0.0, 1.0));
        assert_eq!(tried(3, 0.45), (1.0, 1.0));
        assert_eq!(tried(1, 0.99), (1.0, 1.0));
    }

    #[test]
    fn path_width_verifies_confident_prefixes_and_drops_unlikely_tails() {
        let policy = PathWidthPolicy::default();
        let log = |p: &[f32]| p.iter().map(|p| p.ln()).collect::<Vec<_>>();
        assert_eq!(policy.width(&log(&[0.99; 7])), 7);
        assert_eq!(policy.width(&log(&[0.1; 7])), 1);
        assert_eq!(
            policy.width(&log(&[0.99, 0.99, 0.99, 0.1, 0.1, 0.1, 0.1])),
            3
        );
        // One proposal is always verified, and nothing beyond the block.
        assert_eq!(policy.width(&log(&[0.01])), 1);
        assert_eq!(policy.width(&[]), 1);
    }

    #[test]
    fn path_width_follows_the_measured_cost_per_proposal() {
        let drafts: Vec<f32> = [0.75_f32; 7].iter().map(|p| p.ln()).collect();
        let width = |per_proposal: u64| {
            let mut policy = PathWidthPolicy::default();
            for step in 0..200_usize {
                let w = 1 + step % 7;
                let us = 8_000 + per_proposal * w as u64;
                policy.observe(&drafts, w, w.min(step % 4), us, true);
            }
            let (base, slope) = policy.cost_line();
            assert!((base / 8_000.0 - 1.0).abs() < 0.05, "{base}");
            assert!((slope - per_proposal as f64).abs() < 100.0, "{slope}");
            policy.width(&drafts)
        };
        assert!(width(300) > width(4_000));
    }

    #[test]
    fn path_width_bounds_one_slow_window() {
        let drafts = [0.0_f32; 7];
        let mut policy = PathWidthPolicy::default();
        for _ in 0..50 {
            policy.observe(&drafts, 4, 4, 10_000, true);
        }
        let before = policy.cost_line().0;
        policy.observe(&drafts, 4, 4, 10_000_000, true);
        assert!(policy.cost_line().0 < before * 1.05);
        // A window that also paid for the prompt's context teaches no cost.
        let line = policy.line;
        policy.observe(&drafts, 4, 4, 10_000_000, false);
        assert_eq!(policy.line, line);
    }

    /// Diagnostic comparison of the legacy and window-cost policies on the
    /// same deterministic scenarios (run with `--ignored --nocapture`).
    #[test]
    #[ignore = "diagnostic report"]
    fn budget_policy_simulation_report() {
        for (name, acceptance) in [("code", &CODE), ("mid", &MID), ("low", &LOW)] {
            let probe = Scenario::new(acceptance, &WINDOW_US, 0);
            let (best, best_cost) = oracle(&probe);
            println!("scenario {name}: oracle fixed b{best} {best_cost:.0} us/token");
            for budget in 0..=7 {
                println!(
                    "  fixed b{budget}: {:.0} us/token",
                    probe.fixed_cost_per_token(budget)
                );
            }
            for kind in [
                DFlash2BudgetPolicyKind::Legacy,
                DFlash2BudgetPolicyKind::WindowCost,
            ] {
                for seed in [1_u64, 2, 3] {
                    let mut scenario = Scenario::new(acceptance, &WINDOW_US, seed);
                    let mut policy = DFlash2DraftBudgetPolicy::new(kind, 7);
                    let run = simulate(&mut policy, &mut scenario, 130);
                    let probes = run
                        .roles
                        .iter()
                        .zip(&run.budgets)
                        .filter(|(role, _)| **role == DFlash2WindowRole::Probe)
                        .map(|(_, budget)| budget.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    println!(
                        "  {:<11} seed {seed}: {:.0} us/token ({:.2}x oracle) histogram {:?} first32 {:?} probes [{probes}]",
                        kind.name(),
                        run.cost_per_token(),
                        run.cost_per_token() / best_cost,
                        run.histogram(7),
                        &run.budgets[..32],
                    );
                }
            }
        }
    }
}
