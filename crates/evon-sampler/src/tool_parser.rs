//! Qwen4 XML & Hermes JSON `<tool_call>` parser and lightweight JSON-Schema validator.
//!
//! Strips `<think>...</think>` blocks before scanning for `<tool_call>` so tool-call examples
//! discussed inside reasoning traces are never promoted to executable calls.

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use std::fmt;

use crate::SamplerError;

/// Parses a JSON object string into key/value pairs preserving exact key declaration order
/// without enabling `serde_json/preserve_order` (zero extra crate dependencies).
pub fn parse_json_object_ordered(raw: &str) -> Result<Vec<(String, Value)>, serde_json::Error> {
    struct OrderedObject(Vec<(String, Value)>);
    impl<'de> Deserialize<'de> for OrderedObject {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct ObjVisitor;
            impl<'de> Visitor<'de> for ObjVisitor {
                type Value = OrderedObject;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a JSON object")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = Vec::new();
                    while let Some((k, v)) = map.next_entry::<String, Value>()? {
                        out.push((k, v));
                    }
                    Ok(OrderedObject(out))
                }
            }
            deserializer.deserialize_map(ObjVisitor)
        }
    }
    let parsed: OrderedObject = serde_json::from_str(raw)?;
    Ok(parsed.0)
}

/// Structured tool call extracted from model output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Function/tool name.
    pub name: String,
    /// Parsed JSON arguments object.
    pub arguments: Value,
    /// Parsed arguments in exact source emission/declaration order (Issue `#38`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments_ordered: Vec<(String, Value)>,
}

impl ParsedToolCall {
    /// Serializes `arguments` preserving exact emission key order so multi-turn prompt
    /// reserialization matches the live KV prefix verbatim (`diff_bits == 0`, Issue `#38`).
    #[must_use]
    pub fn arguments_json_ordered(&self) -> String {
        if self.arguments_ordered.is_empty() {
            return self.arguments.to_string();
        }
        let mut out = String::from("{");
        for (i, (k, v)) in self.arguments_ordered.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
            out.push(':');
            out.push_str(&serde_json::to_string(v).unwrap_or_else(|_| "null".into()));
        }
        out.push('}');
        out
    }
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
    parse_qwen_tool_calls_for_schemas(raw, &[])
}

/// Schema-aware variant of [`parse_qwen_tool_calls`] preserving exact argument order
/// (Issue `#38`) and Python-style XML booleans `"True"`/`"False"` while keeping `"string"`
/// schema fields strictly typed as strings (Issue `#39`).
pub fn parse_qwen_tool_calls_for_schemas(
    raw: &str,
    schemas: &[ToolSchemaRef],
) -> Result<ParsedAssistantOutput, SamplerError> {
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

        let call = parse_single_tool_call_body(body, schemas)?;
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
                if let Some(type_val) = prop_schema.get("type") {
                    match type_val {
                        Value::String(expected_type) => {
                            if !matches_json_type(val, expected_type) {
                                return Err(SamplerError::ToolSchemaViolation(format!(
                                    "tool `{}` parameter `{key}` expected `{expected_type}`, got {val}",
                                    call.name
                                )));
                            }
                        }
                        Value::Array(arr) => {
                            let ok = arr
                                .iter()
                                .filter_map(Value::as_str)
                                .any(|t| matches_json_type(val, t));
                            if !ok {
                                return Err(SamplerError::ToolSchemaViolation(format!(
                                    "tool `{}` parameter `{key}` expected one of {type_val}, got {val}",
                                    call.name
                                )));
                            }
                        }
                        _ => {}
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

fn parse_single_tool_call_body(
    body: &str,
    schemas: &[ToolSchemaRef],
) -> Result<ParsedToolCall, SamplerError> {
    if body.is_empty() {
        return Err(SamplerError::MalformedToolCall(
            "empty <tool_call> body".into(),
        ));
    }
    if body.starts_with("<function=") {
        parse_qwen_xml_call(body, schemas)
    } else {
        parse_hermes_json_call(body)
    }
}

fn parse_qwen_xml_call(
    body: &str,
    schemas: &[ToolSchemaRef],
) -> Result<ParsedToolCall, SamplerError> {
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
    let props = schemas
        .iter()
        .find(|s| s.name == name)
        .and_then(|s| s.parameters.get("properties"))
        .and_then(Value::as_object);
    let inner_start = name_end + 1;
    let close_rel = after_prefix[inner_start..]
        .find("</function>")
        .ok_or_else(|| SamplerError::MalformedToolCall("missing </function> tag".into()))?;
    let params_raw = &after_prefix[inner_start..inner_start + close_rel];

    let mut args = Map::new();
    let mut args_ordered = Vec::new();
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
        let expected_type = props
            .and_then(|p| p.get(key))
            .and_then(schema_prop_expected_type);
        let value = parse_xml_param_value(trimmed_nl, expected_type);
        if let Some(slot) = args_ordered.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value.clone();
        } else {
            args_ordered.push((key.to_string(), value.clone()));
        }
        args.insert(key.to_string(), value);
        cursor = val_start + val_end_rel + "</parameter>".len();
    }

    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments: Value::Object(args),
        arguments_ordered: args_ordered,
    })
}

/// Determines the preferred XML coercion type for a JSON Schema property, supporting both
/// scalar `"type": "string"` and union arrays such as `"type": ["string", "null"]`.
fn schema_prop_expected_type(prop: &Value) -> Option<&str> {
    match prop.get("type")? {
        Value::String(s) => Some(s.as_str()),
        Value::Array(items) => {
            let mut has_string = false;
            let mut has_typed_non_string = false;
            let mut single_non_null: Option<&str> = None;
            let mut non_null_count = 0usize;
            for item in items {
                if let Some(t) = item.as_str() {
                    if t == "null" {
                        continue;
                    }
                    non_null_count += 1;
                    single_non_null = Some(t);
                    if t == "string" {
                        has_string = true;
                    } else if matches!(t, "boolean" | "integer" | "number" | "object" | "array") {
                        has_typed_non_string = true;
                    }
                }
            }
            if has_string && !has_typed_non_string {
                Some("string")
            } else if non_null_count == 1 {
                single_non_null
            } else {
                None
            }
        }
        _ => None,
    }
}

fn strip_single_outer_newlines(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    let s = s.strip_suffix('\n').unwrap_or(s);
    s
}

fn parse_xml_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    if expected_type == Some("string") {
        // Preserve exact string literal even for "True", "false", "null", or digits.
        return Value::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if matches!(trimmed, "true" | "True") {
        return Value::Bool(true);
    }
    if matches!(trimmed, "false" | "False") {
        return Value::Bool(false);
    }
    if matches!(trimmed, "null" | "None") {
        return Value::Null;
    }
    if !trimmed.is_empty()
        && (trimmed.starts_with('{')
            || trimmed.starts_with('[')
            || trimmed
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if !parsed.is_string() {
                return parsed;
            }
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            if let Some(norm) = normalize_python_json_container(trimmed) {
                if let Ok(parsed) = serde_json::from_str::<Value>(&norm) {
                    if parsed.is_array() || parsed.is_object() {
                        return parsed;
                    }
                }
            }
        }
    }
    // Preserve exact indentation for multiline code patches (`oldText` / `newText`).
    Value::String(raw.to_string())
}

/// Pure quote-aware converter for Python-style container literals inside XML tool parameters
/// (e.g., `['a', 'b']`, `[True, False, None]`, `{'k': 'v'}` -> valid JSON).
/// Returns `None` if no valid container structure is detected.
fn normalize_python_json_container(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0usize;
    let mut changed = false;
    while i < bytes.len() {
        let ch = s[i..].chars().next()?;
        match ch {
            '"' => {
                out.push('"');
                i += 1;
                while i < bytes.len() {
                    let c = s[i..].chars().next()?;
                    out.push(c);
                    i += c.len_utf8();
                    if c == '\\' && i < bytes.len() {
                        let esc = s[i..].chars().next()?;
                        out.push(esc);
                        i += esc.len_utf8();
                    } else if c == '"' {
                        break;
                    }
                }
            }
            '\'' => {
                changed = true;
                out.push('"');
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    let c = s[i..].chars().next()?;
                    i += c.len_utf8();
                    if c == '\\' && i < bytes.len() {
                        let esc = s[i..].chars().next()?;
                        i += esc.len_utf8();
                        match esc {
                            '\'' => out.push('\''),
                            '"' => out.push_str("\\\""),
                            other => {
                                out.push('\\');
                                out.push(other);
                            }
                        }
                    } else if c == '"' {
                        out.push_str("\\\"");
                    } else if c == '\'' {
                        out.push('"');
                        closed = true;
                        break;
                    } else {
                        out.push(c);
                    }
                }
                if !closed {
                    return None;
                }
            }
            'a'..='z' | 'A'..='Z' | '_' => {
                let start = i;
                while i < bytes.len() {
                    let c = s[i..].chars().next()?;
                    if c.is_ascii_alphanumeric() || c == '_' {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                let word = &s[start..i];
                match word {
                    "True" => {
                        changed = true;
                        out.push_str("true");
                    }
                    "False" => {
                        changed = true;
                        out.push_str("false");
                    }
                    "None" => {
                        changed = true;
                        out.push_str("null");
                    }
                    other => out.push_str(other),
                }
            }
            other => {
                out.push(other);
                i += other.len_utf8();
            }
        }
    }
    changed.then_some(out)
}

fn parse_hermes_json_call(body: &str) -> Result<ParsedToolCall, SamplerError> {
    let top_ordered = parse_json_object_ordered(body)
        .map_err(|e| SamplerError::MalformedToolCall(format!("invalid JSON tool call: {e}")))?;
    let name = top_ordered
        .iter()
        .find(|(k, _)| k == "name")
        .and_then(|(_, v)| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SamplerError::MalformedToolCall("JSON tool call missing `name`".into()))?;
    let raw_args = top_ordered
        .iter()
        .find(|(k, _)| k == "arguments")
        .map(|(_, v)| v);
    let (arguments, arguments_ordered) = match raw_args {
        Some(Value::Object(_)) => {
            // Re-extract ordered keys directly from the original JSON text's "arguments" object
            // (fallback to `Value::Object` order if needed).
            let ord = extract_raw_arguments_order(body).unwrap_or_else(|| {
                raw_args
                    .and_then(Value::as_object)
                    .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default()
            });
            let map: Map<String, Value> = ord.iter().cloned().collect();
            (Value::Object(map), ord)
        }
        Some(Value::String(s)) => {
            let ord = parse_json_object_ordered(s).map_err(|e| {
                SamplerError::MalformedToolCall(format!("invalid stringified arguments JSON: {e}"))
            })?;
            let map: Map<String, Value> = ord.iter().cloned().collect();
            (Value::Object(map), ord)
        }
        None => (Value::Object(Map::new()), Vec::new()),
        Some(other) => {
            return Err(SamplerError::MalformedToolCall(format!(
                "tool call `arguments` must be object or JSON string, got {other}"
            )));
        }
    };
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments,
        arguments_ordered,
    })
}

fn extract_raw_arguments_order(body: &str) -> Option<Vec<(String, Value)>> {
    struct TopVisitor;
    impl<'de> Visitor<'de> for TopVisitor {
        type Value = Option<Vec<(String, Value)>>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON object with optional arguments")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut found = None;
            while let Some(key) = map.next_key::<String>()? {
                if key == "arguments" {
                    struct OrdVal(Option<Vec<(String, Value)>>);
                    impl<'de> Deserialize<'de> for OrdVal {
                        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                            struct V;
                            impl<'de> Visitor<'de> for V {
                                type Value = OrdVal;
                                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                                    f.write_str("object or value")
                                }
                                fn visit_map<M: MapAccess<'de>>(
                                    self,
                                    mut m: M,
                                ) -> Result<Self::Value, M::Error> {
                                    let mut out = Vec::new();
                                    while let Some((k, v)) = m.next_entry::<String, Value>()? {
                                        out.push((k, v));
                                    }
                                    Ok(OrdVal(Some(out)))
                                }
                                fn visit_str<E: de::Error>(
                                    self,
                                    _: &str,
                                ) -> Result<Self::Value, E> {
                                    Ok(OrdVal(None))
                                }
                            }
                            d.deserialize_any(V)
                        }
                    }
                    found = map.next_value::<OrdVal>()?.0;
                } else {
                    let _: de::IgnoredAny = map.next_value()?;
                }
            }
            Ok(found)
        }
    }
    let mut des = serde_json::Deserializer::from_str(body);
    des.deserialize_map(TopVisitor).ok().flatten()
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
                arguments_ordered: vec![("path".into(), json!("Cargo.toml"))],
            }]
        );
    }

    #[test]
    fn rejects_malformed_tool_call() {
        assert!(parse_qwen_tool_calls("<tool_call>{\"name\":\"read\"").is_err());
        assert!(parse_qwen_tool_calls("<tool_call><function=read></tool_call>").is_err());
    }

    #[test]
    fn issue38_preserves_parameter_order_roundtrip() {
        let raw = concat!(
            "<tool_call>\n",
            "<function=replace_line>\n",
            "<parameter=path>\nservices/billing/enforce.py\n</parameter>\n",
            "<parameter=old>\nreturn amount > 8371\n</parameter>\n",
            "<parameter=new>\nreturn amount >= 8371\n</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );
        let parsed = parse_qwen_tool_calls(raw).unwrap();
        let emitted = parsed.tool_calls[0].arguments_json_ordered();
        assert_eq!(
            emitted,
            r#"{"path":"services/billing/enforce.py","old":"return amount > 8371","new":"return amount >= 8371"}"#
        );
        let reparsed = parse_json_object_ordered(&emitted).unwrap();
        let keys: Vec<&str> = reparsed.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, vec!["path", "old", "new"]);
    }

    #[test]
    fn issue39_parses_python_bools_and_respects_string_schema() {
        let schemas = vec![
            ToolSchemaRef {
                name: "forest_growth_forecast".into(),
                parameters: json!({
                    "type": "object",
                    "required": ["include_human_impact", "location", "years"],
                    "properties": {
                        "include_human_impact": {"type": "boolean"},
                        "location": {"type": "string"},
                        "years": {"type": "integer"}
                    }
                }),
            },
            ToolSchemaRef {
                name: "get_sculpture_info".into(),
                parameters: json!({
                    "type": "object",
                    "required": ["detail"],
                    "properties": {
                        "detail": {"type": "boolean"},
                        "label": {"type": "string"}
                    }
                }),
            },
        ];
        let raw112 = "<tool_call>\n<function=forest_growth_forecast>\n<parameter=include_human_impact>\nTrue\n</parameter>\n<parameter=location>\nYellowstone National Park\n</parameter>\n<parameter=years>\n5\n</parameter>\n</function>\n</tool_call>";
        let p112 = parse_qwen_tool_calls_for_schemas(raw112, &schemas).unwrap();
        let c112 = &p112.tool_calls[0];
        assert!(validate_tool_call_against_schema(c112, &schemas).is_ok());
        assert_eq!(c112.arguments["include_human_impact"], json!(true));
        assert_eq!(c112.arguments["years"], json!(5));

        let raw160 = "<tool_call>\n<function=get_sculpture_info>\n<parameter=detail>\nFalse\n</parameter>\n<parameter=label>\nTrue\n</parameter>\n</function>\n</tool_call>";
        let p160 = parse_qwen_tool_calls_for_schemas(raw160, &schemas).unwrap();
        let c160 = &p160.tool_calls[0];
        assert!(validate_tool_call_against_schema(c160, &schemas).is_ok());
        assert_eq!(c160.arguments["detail"], json!(false));
        assert_eq!(c160.arguments["label"], json!("True"));
    }

    #[test]
    fn xml_preserves_string_for_union_type_arrays() {
        let schemas = vec![ToolSchemaRef {
            name: "search_notes".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": ["string", "null"]},
                    "flag": {"type": ["boolean", "null"]},
                    "code": {"type": ["string", "null"]},
                    "limit": {"type": ["integer", "null"]},
                    "tol": {"type": "number"},
                    "tags": {"type": "array"},
                    "opts": {"type": "object"}
                }
            }),
        }];
        let raw = concat!(
            "<tool_call>\n<function=search_notes>\n",
            "<parameter=query>\nTrue\n</parameter>\n",
            "<parameter=flag>\nfalse\n</parameter>\n",
            "<parameter=code>\n123\n</parameter>\n",
            "<parameter=limit>\nNone\n</parameter>\n",
            "<parameter=tol>\n1e-5\n</parameter>\n",
            "<parameter=tags>\n['a', 'it\\'s \"ok\"', True, None]\n</parameter>\n",
            "<parameter=opts>\n{'enabled': False, 'empty': None}\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let parsed = parse_qwen_tool_calls_for_schemas(raw, &schemas).unwrap();
        let c = &parsed.tool_calls[0];
        assert!(validate_tool_call_against_schema(c, &schemas).is_ok());
        assert_eq!(c.arguments["query"], json!("True"));
        assert_eq!(c.arguments["flag"], json!(false));
        assert_eq!(c.arguments["code"], json!("123"));
        assert_eq!(c.arguments["limit"], json!(null));
        assert_eq!(c.arguments["tol"], json!(1e-5));
        assert_eq!(c.arguments["tags"], json!(["a", "it's \"ok\"", true, null]));
        assert_eq!(
            c.arguments["opts"],
            json!({"enabled": false, "empty": null})
        );

        let bad_union = ParsedToolCall {
            name: "search_notes".into(),
            arguments: json!({"limit": "abc"}),
            arguments_ordered: Vec::new(),
        };
        assert!(validate_tool_call_against_schema(&bad_union, &schemas).is_err());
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
            arguments_ordered: Vec::new(),
        };
        assert!(validate_tool_call_against_schema(&ok, &schemas).is_ok());

        let unknown = ParsedToolCall {
            name: "exec".into(),
            arguments: json!({}),
            arguments_ordered: Vec::new(),
        };
        assert!(validate_tool_call_against_schema(&unknown, &schemas).is_err());

        let missing = ParsedToolCall {
            name: "read".into(),
            arguments: json!({"offset": 1}),
            arguments_ordered: Vec::new(),
        };
        assert!(validate_tool_call_against_schema(&missing, &schemas).is_err());

        let bad_type = ParsedToolCall {
            name: "read".into(),
            arguments: json!({"path": "src/lib.rs", "offset": "abc"}),
            arguments_ordered: Vec::new(),
        };
        assert!(validate_tool_call_against_schema(&bad_type, &schemas).is_err());
    }
}
