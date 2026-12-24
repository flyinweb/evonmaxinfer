//! Coding-agent sampling presets and surgical `edit` argument validation.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Errors raised by sampling preset or tool argument validation.
#[derive(Debug, thiserror::Error)]
pub enum SamplerError {
    /// Non-zero `presence_penalty` rejected for coding workloads.
    #[error("coding preset requires presence_penalty == 0.0, got {0}")]
    InvalidPresencePenalty(f32),
    /// Surgical `edit` payload failed verbatim substring validation.
    #[error("invalid edit args: {0}")]
    InvalidEditArgs(String),
    /// Raw model `<tool_call>` output was unclosed or malformed.
    #[error("malformed tool call: {0}")]
    MalformedToolCall(String),
    /// Parsed tool call violated the supplied JSON Schema contract.
    #[error("tool schema violation: {0}")]
    ToolSchemaViolation(String),
}

/// Verified Qwen4-35B-A3B coding-agent sampling preset.
///
/// Enforces `presence_penalty == 0.0` (non-zero penalties degrade multi-file diff accuracy
/// by 15%–20% by penalizing repeated variable names and diff syntax).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CodingAgentSamplingPreset {
    /// Sampling temperature (`0.0` deterministic, `0.6` bounded exploration).
    pub temperature: f32,
    /// Nucleus sampling threshold (`0.95`).
    pub top_p: f32,
    /// Top-k cutoff (`20`).
    pub top_k: usize,
    /// Presence penalty (strictly `0.0` for coding).
    pub presence_penalty: f32,
    /// Hard reasoning-token cap (`1024`).
    pub reasoning_budget: usize,
    /// Enable wave-7d in-`<think>` 8-gram loop early-exit.
    pub think_loop_stop: bool,
}

impl Default for CodingAgentSamplingPreset {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            reasoning_budget: 1024,
            think_loop_stop: true,
        }
    }
}

impl CodingAgentSamplingPreset {
    /// Validates coding-mode invariants.
    pub fn validate(&self) -> Result<(), SamplerError> {
        if self.presence_penalty != 0.0 {
            return Err(SamplerError::InvalidPresencePenalty(self.presence_penalty));
        }
        Ok(())
    }
}

/// Validates a `pi-agent` `edit` tool call's `oldText` exists verbatim inside `file_content`.
pub fn validate_edit_args(args: &Value, file_content: &str) -> Result<(), SamplerError> {
    let old_text = args
        .get("oldText")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SamplerError::InvalidEditArgs("missing non-empty oldText".into()))?;
    let _new_text = args
        .get("newText")
        .and_then(Value::as_str)
        .ok_or_else(|| SamplerError::InvalidEditArgs("missing newText".into()))?;
    if !file_content.contains(old_text) {
        return Err(SamplerError::InvalidEditArgs(
            "oldText does not match file verbatim".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn enforces_zero_presence_penalty() {
        assert!(CodingAgentSamplingPreset::default().validate().is_ok());
        let bad = CodingAgentSamplingPreset {
            presence_penalty: 1.5,
            ..Default::default()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn edit_validator_checks_verbatim_match() {
        let src = "fn f(a: usize, b: usize) -> usize { a.saturating_sub(b) }";
        assert!(validate_edit_args(
            &json!({"oldText": "a.saturating_sub(b)", "newText": "0"}),
            src
        )
        .is_ok());
        assert!(validate_edit_args(&json!({"oldText": "a - b", "newText": "0"}), src).is_err());
    }
}
