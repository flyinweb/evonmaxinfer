//! Reasoning-budget state machine with in-`<think>` 8-gram repetition loop early-exit.
//!
//! Mirrors the verified Wave 7d implementation in `common/reasoning-budget.cpp`.

/// Internal state of [`ReasoningBudgetSampler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetState {
    /// Outside any `<think>` block.
    Idle,
    /// Actively counting tokens inside `<think>` and checking for 8-gram loops.
    Counting,
    /// Trigger fired mid-UTF-8 codepoint; waiting for a valid codepoint boundary.
    WaitingUtf8,
    /// Force-emitting `forced_tokens` (`reasoning_budget_message` + `</think>`).
    Forcing,
    /// Current `<think>` block has closed; re-arms automatically on a new start tag.
    Done,
}

/// Reason forcing was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Exhausted configured token budget.
    BudgetExhausted,
    /// Detected 3rd occurrence of an identical 8-token n-gram inside `<think>`.
    RepetitionLoop8Gram,
}

/// State machine preventing Qwen4-35B-A3B runaway `<think>` spirals.
#[derive(Debug, Clone)]
pub struct ReasoningBudgetSampler {
    start_seq: Vec<i32>,
    end_seq: Vec<i32>,
    forced_tokens: Vec<i32>,
    budget: usize,
    remaining: usize,
    loop_stop_enabled: bool,
    min_hist_for_loop: usize,
    loop_window: usize,
    state: BudgetState,
    force_pos: usize,
    last_stop_reason: Option<StopReason>,
    recent_tag: Vec<i32>,
    think_hist: Vec<i32>,
}

impl ReasoningBudgetSampler {
    /// Creates a new sampler with default 8-gram loop detection enabled.
    #[must_use]
    pub fn new(
        start_seq: Vec<i32>,
        end_seq: Vec<i32>,
        forced_tokens: Vec<i32>,
        budget: usize,
    ) -> Self {
        Self {
            start_seq,
            end_seq,
            forced_tokens,
            budget,
            remaining: budget,
            loop_stop_enabled: true,
            min_hist_for_loop: 128,
            loop_window: 2048,
            state: BudgetState::Idle,
            force_pos: 0,
            last_stop_reason: None,
            recent_tag: Vec::new(),
            think_hist: Vec::new(),
        }
    }

    /// Overrides whether 8-gram repetition loop early-exit is active.
    #[must_use]
    pub fn with_loop_stop(mut self, enabled: bool) -> Self {
        self.loop_stop_enabled = enabled;
        self
    }

    /// Returns the current [`BudgetState`].
    #[must_use]
    pub fn state(&self) -> BudgetState {
        self.state
    }

    /// Returns the reason forcing triggered (if any).
    #[must_use]
    pub fn last_stop_reason(&self) -> Option<StopReason> {
        self.last_stop_reason
    }

    /// Returns the next forced token ID when in [`BudgetState::Forcing`].
    #[must_use]
    pub fn next_forced_token(&self) -> Option<i32> {
        if self.state == BudgetState::Forcing {
            self.forced_tokens.get(self.force_pos).copied()
        } else {
            None
        }
    }

    /// Resets the sampler to [`BudgetState::Idle`].
    pub fn reset(&mut self) {
        self.state = BudgetState::Idle;
        self.remaining = self.budget;
        self.force_pos = 0;
        self.last_stop_reason = None;
        self.recent_tag.clear();
        self.think_hist.clear();
    }

    fn push_and_match_suffix(&mut self, token: i32, seq: &[i32]) -> bool {
        if seq.is_empty() {
            return false;
        }
        self.recent_tag.push(token);
        let max_keep = self.start_seq.len().max(self.end_seq.len());
        if self.recent_tag.len() > max_keep {
            let drain = self.recent_tag.len() - max_keep;
            self.recent_tag.drain(0..drain);
        }
        self.recent_tag.ends_with(seq)
    }

    fn has_8gram_loop(&self) -> bool {
        const N: usize = 8;
        if self.think_hist.len() < self.min_hist_for_loop || self.think_hist.len() < N {
            return false;
        }
        let tail = self.think_hist.len() - N;
        let start = self.think_hist.len().saturating_sub(self.loop_window);
        let needle = &self.think_hist[tail..tail + N];
        let mut hits = 0usize;
        let mut i = start;
        while i + N <= tail {
            if &self.think_hist[i..i + N] == needle {
                hits += 1;
                if hits >= 2 {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// Feeds one accepted token into the state machine (`utf8_complete` guards multi-byte splits).
    pub fn accept(&mut self, token: i32, utf8_complete: bool) {
        match self.state {
            BudgetState::Idle | BudgetState::Done => {
                if self.push_and_match_suffix(token, &self.start_seq.clone()) {
                    self.remaining = self.budget;
                    self.think_hist.clear();
                    self.last_stop_reason = None;
                    if self.remaining == 0 {
                        self.state = BudgetState::Forcing;
                        self.force_pos = 0;
                        self.last_stop_reason = Some(StopReason::BudgetExhausted);
                    } else {
                        self.state = BudgetState::Counting;
                    }
                }
            }
            BudgetState::Counting => {
                if self.push_and_match_suffix(token, &self.end_seq.clone()) {
                    self.state = BudgetState::Done;
                    self.think_hist.clear();
                    return;
                }
                self.remaining = self.remaining.saturating_sub(1);
                self.think_hist.push(token);
                let loop_hit = self.loop_stop_enabled && self.has_8gram_loop();
                if self.remaining == 0 || loop_hit {
                    self.last_stop_reason = Some(if loop_hit {
                        StopReason::RepetitionLoop8Gram
                    } else {
                        StopReason::BudgetExhausted
                    });
                    self.think_hist.clear();
                    self.state = if utf8_complete {
                        self.force_pos = 0;
                        BudgetState::Forcing
                    } else {
                        BudgetState::WaitingUtf8
                    };
                }
            }
            BudgetState::WaitingUtf8 => {
                if self.push_and_match_suffix(token, &self.end_seq.clone()) {
                    self.state = BudgetState::Done;
                    return;
                }
                if utf8_complete {
                    self.state = BudgetState::Forcing;
                    self.force_pos = 0;
                }
            }
            BudgetState::Forcing => {
                let ended = self.push_and_match_suffix(token, &self.end_seq.clone());
                self.force_pos += 1;
                if ended || self.force_pos >= self.forced_tokens.len() {
                    self.state = BudgetState::Done;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triggers_8gram_loop_before_budget_exhaustion() {
        let mut s = ReasoningBudgetSampler::new(vec![10], vec![11], vec![99, 11], 1024);
        s.accept(10, true);
        assert_eq!(s.state(), BudgetState::Counting);
        // Emit 120 distinct filler tokens
        for t in 100..220 {
            s.accept(t, true);
        }
        // Repeat the same 8-gram 3 times
        let phrase = [500, 501, 502, 503, 504, 505, 506, 507];
        for _ in 0..3 {
            for &t in &phrase {
                s.accept(t, true);
            }
        }
        assert_eq!(s.state(), BudgetState::Forcing);
        assert_eq!(s.last_stop_reason(), Some(StopReason::RepetitionLoop8Gram));
        assert_eq!(s.next_forced_token(), Some(99));
        s.accept(99, true);
        assert_eq!(s.next_forced_token(), Some(11));
        s.accept(11, true);
        assert_eq!(s.state(), BudgetState::Done);
    }

    #[test]
    fn defers_forcing_until_utf8_complete() {
        let mut s = ReasoningBudgetSampler::new(vec![10], vec![11], vec![11], 2);
        s.accept(10, true);
        s.accept(1, true);
        s.accept(2, false);
        assert_eq!(s.state(), BudgetState::WaitingUtf8);
        s.accept(3, true);
        assert_eq!(s.state(), BudgetState::Forcing);
    }
}
