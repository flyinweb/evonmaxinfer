//! Byte-identical consecutive tool-call loop circuit breaker.
//!
//! Mitigates Qwen4-35B-A3B's short-horizon semantic fixation where the model emits identical
//! `read`/`edit`/`bash` calls 3–5+ times sequentially.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Decision returned by [`ToolCallCircuitBreaker::observe`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircuitDecision {
    /// Proceed normally.
    Allow,
    /// Block repeated identical tool call and inject a corrective reminder message.
    Trip {
        /// Consecutive identical count observed.
        repeats: usize,
        /// Corrective system notice to inject into the agent turn.
        reminder: String,
    },
}

/// Tracks consecutive canonicalized `(tool_name, args)` calls.
#[derive(Debug, Clone)]
pub struct ToolCallCircuitBreaker {
    max_identical_repeats: usize,
    last_key: Option<String>,
    streak: usize,
}

impl Default for ToolCallCircuitBreaker {
    fn default() -> Self {
        Self::new(2)
    }
}

impl ToolCallCircuitBreaker {
    /// Creates a breaker that trips once `max_identical_repeats` identical calls occur in a row.
    #[must_use]
    pub fn new(max_identical_repeats: usize) -> Self {
        Self {
            max_identical_repeats: max_identical_repeats.max(1),
            last_key: None,
            streak: 0,
        }
    }

    /// Observes a tool call and returns [`CircuitDecision::Trip`] when looping.
    pub fn observe(&mut self, tool: &str, args: &Value) -> CircuitDecision {
        let canonical_args = canonicalize_json(args);
        let key = format!(
            "{tool}::{}",
            serde_json::to_string(&canonical_args).unwrap_or_default()
        );
        if self.last_key.as_deref() == Some(&key) {
            self.streak += 1;
        } else {
            self.last_key = Some(key);
            self.streak = 1;
        }
        if self.streak > self.max_identical_repeats {
            CircuitDecision::Trip {
                repeats: self.streak,
                reminder: format!(
                    "CIRCUIT BREAKER: tool `{tool}` was called {} consecutive times with identical arguments. \
                     Do NOT repeat this call. Choose a different offset, switch to `grep`, or summarize findings.",
                    self.streak
                ),
            }
        } else {
            CircuitDecision::Allow
        }
    }

    /// Resets repeat state (e.g., when starting a new user turn).
    pub fn reset(&mut self) {
        self.last_key = None;
        self.streak = 0;
    }
}

fn canonicalize_json(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = serde_json::Map::new();
            for k in keys {
                sorted.insert(k.clone(), canonicalize_json(&map[k]));
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trips_on_third_identical_call_regardless_of_key_order() {
        let mut cb = ToolCallCircuitBreaker::new(2);
        assert_eq!(
            cb.observe("read", &json!({"offset": 1, "path": "a.rs"})),
            CircuitDecision::Allow
        );
        assert_eq!(
            cb.observe("read", &json!({"path": "a.rs", "offset": 1})),
            CircuitDecision::Allow
        );
        assert!(matches!(
            cb.observe("read", &json!({"offset": 1, "path": "a.rs"})),
            CircuitDecision::Trip { repeats: 3, .. }
        ));
        assert_eq!(
            cb.observe("grep", &json!({"pattern": "foo"})),
            CircuitDecision::Allow
        );
    }
}
