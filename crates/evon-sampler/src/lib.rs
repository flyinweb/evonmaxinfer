//! Anti-overthinking reasoning budget sampler, tool-call circuit breaker, and coding presets.

pub mod circuit_breaker;
pub mod json_schema;
pub mod preset;
pub mod reasoning_budget;
pub mod tool_mask;
pub mod tool_parser;

pub use circuit_breaker::{CircuitDecision, ToolCallCircuitBreaker};
pub use json_schema::{
    verify_structured_json, JsonConstraintAutomaton, SchemaNode, StructuredOutputError,
    StructuredOutputSpec, MAX_ENUM_VALUES, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES,
    MAX_SCHEMA_SPEC_BYTES,
};
pub use preset::{validate_edit_args, CodingAgentSamplingPreset, SamplerError};
pub use reasoning_budget::{BudgetState, ReasoningBudgetSampler, StopReason};
pub use tool_mask::AllowedToolsAutomaton;
pub use tool_parser::{
    parse_json_object_ordered, parse_qwen_tool_calls, parse_qwen_tool_calls_for_schemas,
    validate_tool_call_against_schema, ParsedAssistantOutput, ParsedToolCall, ToolSchemaRef,
};
