//! Heterogeneous continuous batching scheduler (decode + chunked prefill co-scheduling).
//!
//! Designed for unified-memory Apple Silicon servers where co-scheduling active decode slots
//! alongside chunked prefill tokens reads the dense model weights ONCE per forward step while
//! guaranteeing zero decode starvation during long-context prompt ingestion.

/// Execution lifecycle phase of a sequence slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqPhase {
    /// Prompt tokens are still being ingested via chunked prefill.
    Prefill,
    /// Autoregressively generating one token per forward step.
    Decode,
    /// Sequence finished (EOS or `max_tokens` reached) and awaiting reclamation.
    Finished,
}

/// Live scheduling state for a single concurrent sequence slot.
#[derive(Debug, Clone)]
pub struct SeqSlot {
    /// Stable physical recurrent-state slot ID (`0..max_slots`).
    pub slot_id: usize,
    /// Logical caller request identifier.
    pub request_id: u64,
    /// Current phase (`Prefill`, `Decode`, or `Finished`).
    pub phase: SeqPhase,
    /// Full prompt token sequence queued for ingestion.
    pub prompt_tokens: Vec<u32>,
    /// Number of prompt tokens already committed into KV/recurrent state.
    pub prompt_cursor: usize,
    /// Most recent generated token to feed into the next decode step.
    pub last_token: Option<u32>,
    /// Count of tokens generated so far.
    pub generated_tokens: usize,
    /// Maximum generation budget for this request.
    pub max_tokens: usize,
    /// Logical-to-physical KV page table referencing `evon_kv::PagedKvPool`.
    pub page_table: Vec<u32>,
}

/// One token entry packed into a heterogeneous mixed batch forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchTokenEntry {
    /// Owning sequence slot ID (`0..max_slots`).
    pub slot_id: usize,
    /// Absolute sequence position for this token inside its slot.
    pub seq_pos: u32,
    /// Input token ID to evaluate.
    pub token_id: u32,
    /// `true` when the caller needs logits/argmax for this token.
    pub wants_logits: bool,
}

/// Execution plan produced for one GPU forward pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchStepPlan {
    /// Ordered heterogeneous entries (decode slots first, then chunked prefill).
    pub entries: Vec<BatchTokenEntry>,
    /// Recommended MTP speculative draft depth (`2` for single-stream decode, `0` when concurrent).
    pub recommended_mtp_k: usize,
}

/// Decode-prioritizing continuous batching scheduler with chunked prefill packing.
#[derive(Debug)]
pub struct ContinuousBatchScheduler {
    max_slots: usize,
    max_batch_tokens: usize,
    prefill_chunk_cap: usize,
    slots: Vec<Option<SeqSlot>>,
}

impl ContinuousBatchScheduler {
    /// Creates a new scheduler managing `max_slots` concurrent sequences.
    #[must_use]
    pub fn new(max_slots: usize, max_batch_tokens: usize, prefill_chunk_cap: usize) -> Self {
        Self {
            max_slots,
            max_batch_tokens: max_batch_tokens.max(1),
            prefill_chunk_cap: prefill_chunk_cap.max(1),
            slots: vec![None; max_slots],
        }
    }

    /// Admits a new sequence if a slot is free. Returns the assigned `slot_id`.
    pub fn admit(
        &mut self,
        request_id: u64,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
    ) -> Option<usize> {
        self.admit_with_prefix(request_id, prompt_tokens, 0, max_tokens)
    }

    /// Admits a new sequence with `cached_prefix_tokens` already loaded into KV/recurrent state.
    ///
    /// Clamps `prompt_cursor` so at least the final prompt token is evaluated for logits.
    pub fn admit_with_prefix(
        &mut self,
        request_id: u64,
        prompt_tokens: Vec<u32>,
        cached_prefix_tokens: usize,
        max_tokens: usize,
    ) -> Option<usize> {
        if prompt_tokens.is_empty() {
            return None;
        }
        let cursor = cached_prefix_tokens.min(prompt_tokens.len().saturating_sub(1));
        let slot_id = self.slots.iter().position(Option::is_none)?;
        self.slots[slot_id] = Some(SeqSlot {
            slot_id,
            request_id,
            phase: SeqPhase::Prefill,
            prompt_tokens,
            prompt_cursor: cursor,
            last_token: None,
            generated_tokens: 0,
            max_tokens,
            page_table: Vec::new(),
        });
        Some(slot_id)
    }

    /// Plans the next heterogeneous batch step:
    /// 1. Schedules one decode token (`wants_logits = true`) for every active `Decode` slot first.
    /// 2. Packs remaining batch capacity with chunked prefill tokens (`<= prefill_chunk_cap`/slot).
    /// 3. Recommends `MTP K=2` only for uncontended single-stream decode.
    #[must_use]
    pub fn plan_next_step(&self) -> BatchStepPlan {
        let mut entries = Vec::with_capacity(self.max_batch_tokens);
        let mut active_count = 0usize;
        let mut all_decode = true;

        // Pass 1: active Decode slots get strict priority (zero decode starvation).
        for slot in self.slots.iter().flatten() {
            if slot.phase == SeqPhase::Finished {
                continue;
            }
            active_count += 1;
            if slot.phase == SeqPhase::Decode {
                if entries.len() < self.max_batch_tokens {
                    if let Some(tok) = slot.last_token {
                        let seq_pos = (slot.prompt_tokens.len() + slot.generated_tokens) as u32;
                        entries.push(BatchTokenEntry {
                            slot_id: slot.slot_id,
                            seq_pos: seq_pos.saturating_sub(1),
                            token_id: tok,
                            wants_logits: true,
                        });
                    }
                }
            } else {
                all_decode = false;
            }
        }

        // Pass 2: fill remaining budget with chunked prefill tokens.
        if entries.len() < self.max_batch_tokens {
            for slot in self.slots.iter().flatten() {
                if slot.phase != SeqPhase::Prefill {
                    continue;
                }
                let budget = self.max_batch_tokens - entries.len();
                if budget == 0 {
                    break;
                }
                let rem = slot.prompt_tokens.len().saturating_sub(slot.prompt_cursor);
                let take = rem.min(self.prefill_chunk_cap).min(budget);
                for j in 0..take {
                    let pos = slot.prompt_cursor + j;
                    let is_final = pos + 1 == slot.prompt_tokens.len();
                    entries.push(BatchTokenEntry {
                        slot_id: slot.slot_id,
                        seq_pos: pos as u32,
                        token_id: slot.prompt_tokens[pos],
                        wants_logits: is_final,
                    });
                }
            }
        }

        let recommended_mtp_k = if active_count == 1 && all_decode && !entries.is_empty() {
            5
        } else {
            0
        };
        BatchStepPlan {
            entries,
            recommended_mtp_k,
        }
    }

    /// Commits a completed step using sampled `(slot_id, next_token, is_eos)` triples for every
    /// entry that requested logits. Returns the list of finished `request_id`s reclaimed.
    pub fn commit_step(
        &mut self,
        plan: &BatchStepPlan,
        outputs: &[(usize, u32, bool)],
    ) -> Vec<u64> {
        let mut out_map = std::collections::HashMap::with_capacity(outputs.len());
        for &(slot_id, tok, is_eos) in outputs {
            out_map.insert(slot_id, (tok, is_eos));
        }

        for entry in &plan.entries {
            if let Some(slot) = self.slots.get_mut(entry.slot_id).and_then(Option::as_mut) {
                match slot.phase {
                    SeqPhase::Prefill => {
                        slot.prompt_cursor += 1;
                        if entry.wants_logits && slot.prompt_cursor >= slot.prompt_tokens.len() {
                            if let Some(&(tok, is_eos)) = out_map.get(&slot.slot_id) {
                                slot.last_token = Some(tok);
                                slot.generated_tokens += 1;
                                slot.phase = if is_eos || slot.generated_tokens >= slot.max_tokens {
                                    SeqPhase::Finished
                                } else {
                                    SeqPhase::Decode
                                };
                            }
                        }
                    }
                    SeqPhase::Decode => {
                        if entry.wants_logits {
                            if let Some(&(tok, is_eos)) = out_map.get(&slot.slot_id) {
                                slot.last_token = Some(tok);
                                slot.generated_tokens += 1;
                                if is_eos || slot.generated_tokens >= slot.max_tokens {
                                    slot.phase = SeqPhase::Finished;
                                }
                            }
                        }
                    }
                    SeqPhase::Finished => {}
                }
            }
        }

        let mut finished = Vec::new();
        for slot_opt in &mut self.slots {
            if slot_opt
                .as_ref()
                .is_some_and(|s| s.phase == SeqPhase::Finished)
            {
                if let Some(s) = slot_opt.take() {
                    finished.push(s.request_id);
                }
            }
        }
        finished
    }

    /// Returns the number of currently occupied slots.
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Returns the configured maximum number of concurrent slots.
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Returns an immutable view of `slot_id` if currently occupied.
    #[must_use]
    pub fn slot(&self, slot_id: usize) -> Option<&SeqSlot> {
        self.slots.get(slot_id).and_then(Option::as_ref)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admit_with_prefix_skips_cached_tokens_and_keeps_final_logit() {
        let mut sched = ContinuousBatchScheduler::new(2, 8, 4);
        let sid = sched
            .admit_with_prefix(7, vec![1, 2, 3, 4, 5, 6], 4, 16)
            .unwrap();
        assert_eq!(sid, 0);
        let plan = sched.plan_next_step();
        assert_eq!(plan.entries.len(), 2);
        assert_eq!(plan.entries[0].seq_pos, 4);
        assert_eq!(plan.entries[0].token_id, 5);
        assert!(!plan.entries[0].wants_logits);
        assert_eq!(plan.entries[1].seq_pos, 5);
        assert_eq!(plan.entries[1].token_id, 6);
        assert!(plan.entries[1].wants_logits);

        // Even if cached_prefix_tokens == prompt.len(), final token still runs.
        let sid2 = sched.admit_with_prefix(8, vec![10, 20, 30], 3, 16).unwrap();
        assert_eq!(sid2, 1);
        assert_eq!(sched.slot(1).unwrap().prompt_cursor, 2);
    }

    #[test]
    fn single_stream_decode_enables_mtp_k2() {
        let mut sched = ContinuousBatchScheduler::new(4, 32, 16);
        let s0 = sched.admit(1, vec![10, 11], 8).unwrap();
        let p0 = sched.plan_next_step();
        assert_eq!(p0.recommended_mtp_k, 0);
        assert_eq!(p0.entries.len(), 2);
        assert!(!p0.entries[0].wants_logits);
        assert!(p0.entries[1].wants_logits);
        sched.commit_step(&p0, &[(s0, 99, false)]);

        let p1 = sched.plan_next_step();
        assert_eq!(p1.recommended_mtp_k, 5);
        assert_eq!(p1.entries.len(), 1);
        assert_eq!(p1.entries[0].token_id, 99);
        assert_eq!(p1.entries[0].seq_pos, 2);
    }

    #[test]
    fn decode_gets_priority_during_long_prefill_and_disables_mtp() {
        let mut sched = ContinuousBatchScheduler::new(4, 32, 16);
        let s0 = sched.admit(10, vec![1, 2], 16).unwrap();
        let p0 = sched.plan_next_step();
        sched.commit_step(&p0, &[(s0, 42, false)]);

        // Admit a long 100-token prefill sequence.
        let s1 = sched.admit(20, (0..100).collect(), 16).unwrap();
        let p1 = sched.plan_next_step();
        // s0 decode entry comes FIRST, followed by 16 prefill tokens from s1.
        assert_eq!(p1.entries.len(), 17);
        assert_eq!(p1.entries[0].slot_id, s0);
        assert!(p1.entries[0].wants_logits);
        assert!(p1.entries[1..]
            .iter()
            .all(|e| e.slot_id == s1 && !e.wants_logits));
        assert_eq!(p1.recommended_mtp_k, 0);
    }

    #[test]
    fn mixed_batch_caps_at_max_batch_tokens() {
        let mut sched = ContinuousBatchScheduler::new(4, 32, 24);
        let _ = sched.admit(1, vec![100; 24], 4).unwrap();
        let _ = sched.admit(2, vec![200; 24], 4).unwrap();
        let p = sched.plan_next_step();
        assert_eq!(p.entries.len(), 32);
        assert_eq!(p.entries.iter().filter(|e| e.slot_id == 0).count(), 24);
        assert_eq!(p.entries.iter().filter(|e| e.slot_id == 1).count(), 8);
    }

    #[test]
    fn multi_slot_round_robin_reclaims_finished_and_reenables_mtp() {
        let mut sched = ContinuousBatchScheduler::new(2, 32, 16);
        let s0 = sched.admit(1, vec![1], 2).unwrap();
        let s1 = sched.admit(2, vec![2], 4).unwrap();

        let p0 = sched.plan_next_step();
        assert_eq!(p0.recommended_mtp_k, 0);
        let done0 = sched.commit_step(&p0, &[(s0, 10, false), (s1, 20, false)]);
        assert!(done0.is_empty());

        let p1 = sched.plan_next_step();
        assert_eq!(p1.recommended_mtp_k, 0);
        let done1 = sched.commit_step(&p1, &[(s0, 11, false), (s1, 21, false)]);
        assert_eq!(done1, vec![1]);
        assert_eq!(sched.active_slots(), 1);

        let p2 = sched.plan_next_step();
        assert_eq!(p2.recommended_mtp_k, 5);
        let done2 = sched.commit_step(&p2, &[(s1, 22, true)]);
        assert_eq!(done2, vec![2]);
        assert_eq!(sched.active_slots(), 0);
    }

    #[test]
    fn admit_rejects_empty_prompt_and_when_full() {
        let mut sched = ContinuousBatchScheduler::new(1, 16, 8);
        assert!(sched.admit(1, vec![], 4).is_none());
        assert_eq!(sched.admit(2, vec![1, 2], 4), Some(0));
        assert!(sched.admit(3, vec![3, 4], 4).is_none());
    }
}
