//! Anti-overthinking reasoning budget sampler, tool-call circuit breaker, and coding presets.

pub mod circuit_breaker;
pub mod preset;
pub mod reasoning_budget;
pub mod tool_parser;

pub use circuit_breaker::{CircuitDecision, ToolCallCircuitBreaker};
pub use preset::{validate_edit_args, CodingAgentSamplingPreset, SamplerError};
pub use reasoning_budget::{BudgetState, ReasoningBudgetSampler, StopReason};
pub use tool_parser::{
    parse_qwen_tool_calls, validate_tool_call_against_schema, ParsedAssistantOutput,
    ParsedToolCall, ToolSchemaRef,
};
