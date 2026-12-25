//! Qwen4 XML & Hermes JSON `<tool_call>` parser and lightweight JSON-Schema validator.
//!
//! Strips `<think>...</think>` blocks before scanning for `<tool_call>` so tool-call examples
//! discussed inside reasoning traces are never promoted to executable calls.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::SamplerError;

/// Structured tool call extracted from model output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Function/tool name.
    pub name: String,
    /// Parsed JSON arguments object.
    pub arguments: Value,
}

/// Result of splitting a raw assistant completion into reasoning, visible text, and tool calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedAssistantOutput {
    /// Extracted `<think>...</think>` reasoning content, if present.
    pub reasoning: Option<String>,
    /// Remaining visible assistant text with `<think>` and `<tool_call>` spans removed.
    pub content: String,
    /// Parsed tool calls in emission order.
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Lightweight reference to an OpenAI tool's JSON Schema parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSchemaRef {
    /// Tool function name.
    pub name: String,
    /// JSON Schema `parameters` object (`type`, `properties`, `required`).
    pub parameters: Value,
}

/// Extracts `<think>` reasoning and parses Qwen4 XML or Hermes JSON `<tool_call>` blocks.
pub fn parse_qwen_tool_calls(raw: &str) -> Result<ParsedAssistantOutput, SamplerError> {
    let (reasoning, without_think) = strip_think_blocks(raw);
    let mut visible = String::with_capacity(without_think.len());
    let mut tool_calls = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = without_think[cursor..].find("<tool_call>") {
        let start = cursor + rel_start;
        visible.push_str(&without_think[cursor..start]);

        let body_start = start + "<tool_call>".len();
        let rel_end = without_think[body_start..]
            .find("</tool_call>")
            .ok_or_else(|| SamplerError::MalformedToolCall("unclosed <tool_call> tag".into()))?;
        let end = body_start + rel_end;
        let body = without_think[body_start..end].trim();

        let call = parse_single_tool_call_body(body)?;
        tool_calls.push(call);
        cursor = end + "</tool_call>".len();
    }

    visible.push_str(&without_think[cursor..]);
    Ok(ParsedAssistantOutput {
        reasoning,
        content: visible.trim().to_string(),
        tool_calls,
    })
}

/// Validates a [`ParsedToolCall`] against declared OpenAI JSON Schema definitions.
pub fn validate_tool_call_against_schema(
    call: &ParsedToolCall,
    schemas: &[ToolSchemaRef],
) -> Result<(), SamplerError> {
    let schema = schemas
        .iter()
        .find(|s| s.name == call.name)
        .ok_or_else(|| {
            SamplerError::ToolSchemaViolation(format!("unknown tool `{}`", call.name))
        })?;
    let obj = call.arguments.as_object().ok_or_else(|| {
        SamplerError::ToolSchemaViolation(format!(
            "tool `{}` arguments must be a JSON object",
            call.name
        ))
    })?;

    if let Some(required) = schema.parameters.get("required").and_then(Value::as_array) {
        for req in required {
            if let Some(key) = req.as_str() {
                if !obj.contains_key(key) {
                    return Err(SamplerError::ToolSchemaViolation(format!(
                        "tool `{}` missing required parameter `{key}`",
                        call.name
                    )));
                }
            }
        }
    }

    if let Some(props) = schema
        .parameters
        .get("properties")
        .and_then(Value::as_object)
    {
        for (key, val) in obj {
            if let Some(prop_schema) = props.get(key) {
                if let Some(expected_type) = prop_schema.get("type").and_then(Value::as_str) {
                    if !matches_json_type(val, expected_type) {
                        return Err(SamplerError::ToolSchemaViolation(format!(
                            "tool `{}` parameter `{key}` expected `{expected_type}`, got {val}",
                            call.name
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn strip_think_blocks(raw: &str) -> (Option<String>, String) {
    let mut reasoning_parts = Vec::new();
    let mut visible = String::with_capacity(raw.len());
    let mut cursor = 0usize;

    // Handle implicit-open <think>: Qwen4's chat template ends the prompt with `<think>`
    // whenever `effort != "off"`, so generated output begins with `<reasoning></think><answer>`.
    if let Some(close_pos) = raw.find("</think>") {
        if raw
            .find("<think>")
            .is_none_or(|open_pos| close_pos < open_pos)
        {
            let chunk = raw[..close_pos].trim();
            if !chunk.is_empty() {
                reasoning_parts.push(chunk.to_string());
            }
            cursor = close_pos + "</think>".len();
        }
    }

    while let Some(rel_start) = raw[cursor..].find("<think>") {
        let start = cursor + rel_start;
        visible.push_str(&raw[cursor..start]);
        let body_start = start + "<think>".len();
        if let Some(rel_end) = raw[body_start..].find("</think>") {
            let end = body_start + rel_end;
            let chunk = raw[body_start..end].trim();
            if !chunk.is_empty() {
                reasoning_parts.push(chunk.to_string());
            }
            cursor = end + "</think>".len();
        } else {
            // Unclosed <think>: keep rest as reasoning so no half-thought leaks as a tool call.
            let chunk = raw[body_start..].trim();
            if !chunk.is_empty() {
                reasoning_parts.push(chunk.to_string());
            }
            cursor = raw.len();
            break;
        }
    }

    visible.push_str(&raw[cursor..]);
    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n\n"))
    };
    (reasoning, visible)
}

fn parse_single_tool_call_body(body: &str) -> Result<ParsedToolCall, SamplerError> {
    if body.is_empty() {
        return Err(SamplerError::MalformedToolCall(
            "empty <tool_call> body".into(),
        ));
    }
    if body.starts_with("<function=") {
        parse_qwen_xml_call(body)
    } else {
        parse_hermes_json_call(body)
    }
}

fn parse_qwen_xml_call(body: &str) -> Result<ParsedToolCall, SamplerError> {
    let after_prefix = body
        .strip_prefix("<function=")
        .ok_or_else(|| SamplerError::MalformedToolCall("expected <function=...>".into()))?;
    let name_end = after_prefix
        .find('>')
        .ok_or_else(|| SamplerError::MalformedToolCall("unclosed <function=...> header".into()))?;
    let name = after_prefix[..name_end].trim();
    if name.is_empty() {
        return Err(SamplerError::MalformedToolCall(
            "empty function name".into(),
        ));
    }
    let inner_start = name_end + 1;
    let close_rel = after_prefix[inner_start..]
        .find("</function>")
        .ok_or_else(|| SamplerError::MalformedToolCall("missing </function> tag".into()))?;
    let params_raw = &after_prefix[inner_start..inner_start + close_rel];

    let mut args = Map::new();
    let mut cursor = 0usize;
    while let Some(rel_p) = params_raw[cursor..].find("<parameter=") {
        let p_start = cursor + rel_p + "<parameter=".len();
        let key_end = params_raw[p_start..]
            .find('>')
            .ok_or_else(|| SamplerError::MalformedToolCall("unclosed <parameter=...>".into()))?;
        let key = params_raw[p_start..p_start + key_end].trim();
        let val_start = p_start + key_end + 1;
        let val_end_rel = params_raw[val_start..]
            .find("</parameter>")
            .ok_or_else(|| SamplerError::MalformedToolCall("missing </parameter>".into()))?;
        let raw_val = &params_raw[val_start..val_start + val_end_rel];
        let trimmed_nl = strip_single_outer_newlines(raw_val);
        let value = parse_xml_param_value(trimmed_nl);
        args.insert(key.to_string(), value);
        cursor = val_start + val_end_rel + "</parameter>".len();
    }

    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments: Value::Object(args),
    })
}

fn strip_single_outer_newlines(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    let s = s.strip_suffix('\n').unwrap_or(s);
    s
}

fn parse_xml_param_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    if !trimmed.is_empty()
        && (trimmed.starts_with('{')
            || trimmed.starts_with('[')
            || trimmed
                .chars()
                .all(|c| c.is_ascii_digit() || c == '-' || c == '.'))
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if !parsed.is_string() {
                return parsed;
            }
        }
    }
    // Preserve exact indentation for multiline code patches (`oldText` / `newText`).
    Value::String(raw.to_string())
}

fn parse_hermes_json_call(body: &str) -> Result<ParsedToolCall, SamplerError> {
    let obj: Value = serde_json::from_str(body)
        .map_err(|e| SamplerError::MalformedToolCall(format!("invalid JSON tool call: {e}")))?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SamplerError::MalformedToolCall("JSON tool call missing `name`".into()))?;
    let arguments = match obj.get("arguments") {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).map_err(|e| {
            SamplerError::MalformedToolCall(format!("invalid stringified arguments JSON: {e}"))
        })?,
        None => Value::Object(Map::new()),
        Some(other) => {
            return Err(SamplerError::MalformedToolCall(format!(
                "tool call `arguments` must be object or JSON string, got {other}"
            )));
        }
    };
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments,
    })
}

fn matches_json_type(val: &Value, expected: &str) -> bool {
    match expected {
        "string" => val.is_string(),
        "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
        "number" => val.is_number(),
        "boolean" => val.is_boolean(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        "null" => val.is_null(),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_qwen4_xml_preserving_indentation() {
        let raw = concat!(
            "<think>\nNeed to patch underflow, e.g. <tool_call>{\"name\":\"fake\"}</tool_call>\n</think>\n",
            "<tool_call>\n",
            "<function=edit>\n",
            "<parameter=path>\nsrc/metal.rs\n</parameter>\n",
            "<parameter=oldText>\n    cap - used\n</parameter>\n",
            "<parameter=newText>\n    cap.saturating_sub(used)\n</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );
        let parsed = parse_qwen_tool_calls(raw).unwrap();
        assert!(parsed.reasoning.unwrap().contains("Need to patch"));
        assert!(parsed.content.is_empty());
        assert_eq!(parsed.tool_calls.len(), 1);
        let tc = &parsed.tool_calls[0];
        assert_eq!(tc.name, "edit");
        assert_eq!(tc.arguments["path"], "src/metal.rs");
        assert_eq!(tc.arguments["oldText"], "    cap - used");
        assert_eq!(tc.arguments["newText"], "    cap.saturating_sub(used)");
    }

    #[test]
    fn parses_parallel_hermes_json_calls() {
        let raw = concat!(
            "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\",\"offset\":1,\"limit\":50}}</tool_call>\n",
            "<tool_call>{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"b.rs\\\",\\\"offset\\\":10,\\\"limit\\\":20}\"}</tool_call>"
        );
        let parsed = parse_qwen_tool_calls(raw).unwrap();
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].arguments["path"], "a.rs");
        assert_eq!(parsed.tool_calls[1].arguments["offset"], 10);
    }

    #[test]
    fn parses_implicit_open_think_before_tool_call() {
        let raw = "Need to inspect Cargo.toml.</think>\n<tool_call>\n<function=read>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_qwen_tool_calls(raw).unwrap();
        assert_eq!(
            parsed.reasoning.as_deref(),
            Some("Need to inspect Cargo.toml.")
        );
        assert_eq!(parsed.content, "");
        assert_eq!(
            parsed.tool_calls,
            vec![ParsedToolCall {
                name: "read".into(),
                arguments: json!({"path": "Cargo.toml"}),
            }]
        );
    }

    #[test]
    fn rejects_malformed_tool_call() {
        assert!(parse_qwen_tool_calls("<tool_call>{\"name\":\"read\"").is_err());
        assert!(parse_qwen_tool_calls("<tool_call><function=read></tool_call>").is_err());
    }

    #[test]
    fn validates_against_json_schema() {
        let schemas = vec![ToolSchemaRef {
            name: "read".into(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"}
                }
            }),
        }];

        let ok = ParsedToolCall {
            name: "read".into(),
            arguments: json!({"path": "src/lib.rs", "offset": 1}),
        };
        assert!(validate_tool_call_against_schema(&ok, &schemas).is_ok());

        let unknown = ParsedToolCall {
            name: "exec".into(),
            arguments: json!({}),
        };
        assert!(validate_tool_call_against_schema(&unknown, &schemas).is_err());

        let missing = ParsedToolCall {
            name: "read".into(),
            arguments: json!({"offset": 1}),
        };
        assert!(validate_tool_call_against_schema(&missing, &schemas).is_err());

        let bad_type = ParsedToolCall {
            name: "read".into(),
            arguments: json!({"path": "src/lib.rs", "offset": "abc"}),
        };
        assert!(validate_tool_call_against_schema(&bad_type, &schemas).is_err());
    }
}
