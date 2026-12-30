//! Strict JSON Schema validation, byte-level constrained decoding automaton, and independent
//! post-generation verifier matching `evonwork-v1` structured output semantics.
//!
//! Supported strict schema subset:
//! - Types: `object`, `array`, `string`, `integer`, `number`, `boolean`, `null`.
//! - `object`: requires `properties`, `required` == exact keys of `properties`, and
//!   `additionalProperties: false`.
//! - `array`: requires `items`.
//! - `string`: optional non-empty distinct `enum` (`1..=128` entries).
//! - Bounds: `max_depth <= 8`, `max_nodes <= 128`, serialized spec `<= 32768` bytes, no `"<|"`,
//!   name matches `^[A-Za-z0-9_-]{1,64}$`, and `strict: true` for `json_schema`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum allowed nesting depth for strict JSON schemas.
pub const MAX_SCHEMA_DEPTH: usize = 8;
/// Maximum allowed schema node count.
pub const MAX_SCHEMA_NODES: usize = 128;
/// Maximum serialized byte length of a `response_format` JSON schema specification.
pub const MAX_SCHEMA_SPEC_BYTES: usize = 32_768;
/// Maximum entries in a string `enum`.
pub const MAX_ENUM_VALUES: usize = 128;

/// Error returned when a `response_format` specification or generated payload fails strict checks.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum StructuredOutputError {
    /// Unsupported or malformed `response_format` / schema (`HTTP 400`, `invalid_json_schema`).
    #[error("invalid_json_schema: {0}")]
    InvalidSchema(String),
    /// Output violates JSON syntax, strict schema, or duplicate-key rules (`HTTP 502`, `structured_output_invalid`).
    #[error("structured_output_invalid: {0}")]
    InvalidOutput(String),
}

/// Canonical validated strict JSON Schema node.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum SchemaNode {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` / `false`).
    Boolean,
    /// JSON integer (no fractional/exponent part in strict mode).
    Integer,
    /// JSON finite number.
    Number,
    /// JSON string with optional distinct `enum` restriction.
    String {
        /// Optional non-empty list of allowed literal string values.
        enum_values: Option<Vec<String>>,
    },
    /// Homogeneous JSON array.
    Array {
        /// Element schema.
        items: Box<SchemaNode>,
    },
    /// Closed JSON object with exact required keys (`additionalProperties: false`).
    Object {
        /// Declared property schemas sorted deterministically.
        properties: BTreeMap<String, SchemaNode>,
        /// Exact required property names (equal to `properties.keys()`).
        required: Vec<String>,
    },
}

/// Requested structured output mode derived from OpenAI `response_format`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructuredOutputSpec {
    /// Unconstrained text (`response_format` omitted or `{"type":"text"}`).
    Text,
    /// Any syntactically valid single JSON object (`{"type":"json_object"}`).
    JsonObject,
    /// Single JSON value conforming to a validated strict schema (`{"type":"json_schema",...}`).
    JsonSchema {
        /// Validated schema name matching `^[A-Za-z0-9_-]{1,64}$`.
        name: String,
        /// Root schema node.
        schema: SchemaNode,
    },
}

impl StructuredOutputSpec {
    /// Returns `true` when JSON constrained decoding and verification are active.
    #[must_use]
    pub fn is_json(&self) -> bool {
        !matches!(self, Self::Text)
    }

    /// Parses and validates an OpenAI `response_format` JSON value.
    pub fn from_response_format(value: Option<&Value>) -> Result<Self, StructuredOutputError> {
        let Some(v) = value else {
            return Ok(Self::Text);
        };
        if v.is_null() {
            return Ok(Self::Text);
        }
        let obj = v.as_object().ok_or_else(|| {
            StructuredOutputError::InvalidSchema("response_format must be an object".into())
        })?;
        let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            StructuredOutputError::InvalidSchema("response_format.type must be a string".into())
        })?;
        match kind {
            "text" => Ok(Self::Text),
            "json_object" => {
                if obj.len() > 1 {
                    return Err(StructuredOutputError::InvalidSchema(
                        "json_object does not accept extra keys".into(),
                    ));
                }
                Ok(Self::JsonObject)
            }
            "json_schema" => {
                if obj.len() != 2 {
                    return Err(StructuredOutputError::InvalidSchema(
                        "response_format with type=json_schema must contain only 'type' and 'json_schema'".into(),
                    ));
                }
                let spec_val = obj.get("json_schema").ok_or_else(|| {
                    StructuredOutputError::InvalidSchema(
                        "response_format.json_schema is required for type=json_schema".into(),
                    )
                })?;
                let spec = spec_val.as_object().ok_or_else(|| {
                    StructuredOutputError::InvalidSchema(
                        "response_format.json_schema must be an object".into(),
                    )
                })?;
                const ALLOWED_SPEC_KEYS: &[&str] = &["name", "description", "strict", "schema"];
                for k in spec.keys() {
                    if !ALLOWED_SPEC_KEYS.contains(&k.as_str()) {
                        return Err(StructuredOutputError::InvalidSchema(format!(
                            "unsupported json_schema field '{k}'"
                        )));
                    }
                }
                if let Some(desc) = spec.get("description") {
                    if !desc.is_string() {
                        return Err(StructuredOutputError::InvalidSchema(
                            "json_schema.description must be a string".into(),
                        ));
                    }
                }
                let raw = serde_json::to_string(spec_val).map_err(|e| {
                    StructuredOutputError::InvalidSchema(format!("serialization error: {e}"))
                })?;
                if raw.len() > MAX_SCHEMA_SPEC_BYTES {
                    return Err(StructuredOutputError::InvalidSchema(format!(
                        "schema spec exceeds {MAX_SCHEMA_SPEC_BYTES} bytes (got {})",
                        raw.len()
                    )));
                }
                if raw.contains("<|") {
                    return Err(StructuredOutputError::InvalidSchema(
                        "schema spec must not contain special token prefix '<|'".into(),
                    ));
                }
                let name = spec.get("name").and_then(Value::as_str).ok_or_else(|| {
                    StructuredOutputError::InvalidSchema("json_schema.name must be a string".into())
                })?;
                if !valid_schema_name(name) {
                    return Err(StructuredOutputError::InvalidSchema(format!(
                        "json_schema.name '{name}' must match ^[A-Za-z0-9_-]{{1,64}}$"
                    )));
                }
                match spec.get("strict").and_then(Value::as_bool) {
                    Some(true) => {}
                    _ => {
                        return Err(StructuredOutputError::InvalidSchema(
                            "json_schema.strict must be explicitly true".into(),
                        ));
                    }
                }
                let schema_val = spec.get("schema").ok_or_else(|| {
                    StructuredOutputError::InvalidSchema("json_schema.schema is required".into())
                })?;
                let mut nodes = 0usize;
                let schema = parse_schema_node(schema_val, 1, &mut nodes)?;
                if !matches!(schema, SchemaNode::Object { .. }) {
                    return Err(StructuredOutputError::InvalidSchema(
                        "root json_schema.schema must be type 'object'".into(),
                    ));
                }
                Ok(Self::JsonSchema {
                    name: name.to_string(),
                    schema,
                })
            }
            other => Err(StructuredOutputError::InvalidSchema(format!(
                "unsupported response_format.type '{other}'"
            ))),
        }
    }
}

fn valid_schema_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn parse_schema_node(
    val: &Value,
    depth: usize,
    nodes: &mut usize,
) -> Result<SchemaNode, StructuredOutputError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(StructuredOutputError::InvalidSchema(format!(
            "schema nesting depth exceeds {MAX_SCHEMA_DEPTH}"
        )));
    }
    *nodes += 1;
    if *nodes > MAX_SCHEMA_NODES {
        return Err(StructuredOutputError::InvalidSchema(format!(
            "schema node count exceeds {MAX_SCHEMA_NODES}"
        )));
    }
    let obj = val.as_object().ok_or_else(|| {
        StructuredOutputError::InvalidSchema("schema node must be a JSON object".into())
    })?;
    let t = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        StructuredOutputError::InvalidSchema("schema node missing string 'type'".into())
    })?;

    // Reject unsupported combinators/keywords explicitly so clients fail closed with HTTP 400.
    const ALLOWED_KEYS: &[&str] = &[
        "type",
        "description",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
    ];
    for k in obj.keys() {
        if !ALLOWED_KEYS.contains(&k.as_str()) {
            return Err(StructuredOutputError::InvalidSchema(format!(
                "unsupported schema keyword '{k}'"
            )));
        }
    }
    if let Some(desc) = obj.get("description") {
        if !desc.is_string() {
            return Err(StructuredOutputError::InvalidSchema(
                "schema 'description' must be a string".into(),
            ));
        }
    }

    match t {
        "null" => Ok(SchemaNode::Null),
        "boolean" => Ok(SchemaNode::Boolean),
        "integer" => Ok(SchemaNode::Integer),
        "number" => Ok(SchemaNode::Number),
        "string" => {
            let enum_values = if let Some(ev) = obj.get("enum") {
                let arr = ev.as_array().ok_or_else(|| {
                    StructuredOutputError::InvalidSchema("string 'enum' must be an array".into())
                })?;
                if arr.is_empty() || arr.len() > MAX_ENUM_VALUES {
                    return Err(StructuredOutputError::InvalidSchema(format!(
                        "string 'enum' length must be in 1..={MAX_ENUM_VALUES}"
                    )));
                }
                let mut seen = BTreeSet::new();
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        StructuredOutputError::InvalidSchema(
                            "string 'enum' entries must be strings".into(),
                        )
                    })?;
                    if !seen.insert(s.to_string()) {
                        return Err(StructuredOutputError::InvalidSchema(format!(
                            "duplicate enum value '{s}'"
                        )));
                    }
                    out.push(s.to_string());
                }
                Some(out)
            } else {
                None
            };
            Ok(SchemaNode::String { enum_values })
        }
        "array" => {
            if obj.contains_key("enum") {
                return Err(StructuredOutputError::InvalidSchema(
                    "'enum' is only supported on string nodes".into(),
                ));
            }
            let items = obj.get("items").ok_or_else(|| {
                StructuredOutputError::InvalidSchema("array schema requires 'items'".into())
            })?;
            Ok(SchemaNode::Array {
                items: Box::new(parse_schema_node(items, depth + 1, nodes)?),
            })
        }
        "object" => {
            if obj.contains_key("enum") {
                return Err(StructuredOutputError::InvalidSchema(
                    "'enum' is only supported on string nodes".into(),
                ));
            }
            match obj.get("additionalProperties").and_then(Value::as_bool) {
                Some(false) => {}
                _ => {
                    return Err(StructuredOutputError::InvalidSchema(
                        "object schema must set additionalProperties: false".into(),
                    ));
                }
            }
            let props_obj = obj
                .get("properties")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    StructuredOutputError::InvalidSchema(
                        "object schema requires 'properties' object".into(),
                    )
                })?;
            let req_arr = obj
                .get("required")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    StructuredOutputError::InvalidSchema(
                        "object schema requires 'required' array".into(),
                    )
                })?;
            let mut required_set = BTreeSet::new();
            let mut required = Vec::with_capacity(req_arr.len());
            for item in req_arr {
                let k = item.as_str().ok_or_else(|| {
                    StructuredOutputError::InvalidSchema(
                        "'required' entries must be strings".into(),
                    )
                })?;
                if !required_set.insert(k.to_string()) {
                    return Err(StructuredOutputError::InvalidSchema(format!(
                        "duplicate key '{k}' in 'required'"
                    )));
                }
                required.push(k.to_string());
            }
            let prop_keys: BTreeSet<String> = props_obj.keys().cloned().collect();
            if required_set != prop_keys {
                return Err(StructuredOutputError::InvalidSchema(
                    "object 'required' must match the exact set of 'properties' keys".into(),
                ));
            }
            let mut properties = BTreeMap::new();
            for (k, v) in props_obj {
                properties.insert(k.clone(), parse_schema_node(v, depth + 1, nodes)?);
            }
            Ok(SchemaNode::Object {
                properties,
                required,
            })
        }
        other => Err(StructuredOutputError::InvalidSchema(format!(
            "unsupported schema type '{other}'"
        ))),
    }
}

/// Verifies a raw generated string against `spec` using a strict duplicate-key-rejecting JSON
/// parser plus full recursive schema checking (rejects Markdown fences, trailing tokens,
/// truncated JSON, duplicate keys, wrong types, and extra fields).
pub fn verify_structured_json(
    raw: &str,
    spec: &StructuredOutputSpec,
) -> Result<Value, StructuredOutputError> {
    if !spec.is_json() {
        return Ok(Value::Null);
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(StructuredOutputError::InvalidOutput(
            "empty JSON output".into(),
        ));
    }
    if trimmed.starts_with("```") {
        return Err(StructuredOutputError::InvalidOutput(
            "Markdown code fences are forbidden in structured JSON output".into(),
        ));
    }
    let val = parse_strict_json_no_dup_keys(trimmed)?;
    match spec {
        StructuredOutputSpec::Text => Ok(Value::Null),
        StructuredOutputSpec::JsonObject => {
            if !val.is_object() {
                return Err(StructuredOutputError::InvalidOutput(
                    "expected top-level JSON object for json_object format".into(),
                ));
            }
            Ok(val)
        }
        StructuredOutputSpec::JsonSchema { schema, .. } => {
            validate_value_against_node(&val, schema, "$")?;
            Ok(val)
        }
    }
}

fn validate_value_against_node(
    val: &Value,
    node: &SchemaNode,
    path: &str,
) -> Result<(), StructuredOutputError> {
    match node {
        SchemaNode::Null => {
            if val.is_null() {
                Ok(())
            } else {
                Err(StructuredOutputError::InvalidOutput(format!(
                    "{path}: expected null"
                )))
            }
        }
        SchemaNode::Boolean => {
            if val.is_boolean() {
                Ok(())
            } else {
                Err(StructuredOutputError::InvalidOutput(format!(
                    "{path}: expected boolean"
                )))
            }
        }
        SchemaNode::Integer => match val.as_i64().or_else(|| val.as_u64().map(|_| 0)) {
            Some(_) => Ok(()),
            None => Err(StructuredOutputError::InvalidOutput(format!(
                "{path}: expected integer"
            ))),
        },
        SchemaNode::Number => {
            if val.is_number() {
                Ok(())
            } else {
                Err(StructuredOutputError::InvalidOutput(format!(
                    "{path}: expected number"
                )))
            }
        }
        SchemaNode::String { enum_values } => {
            let s = val.as_str().ok_or_else(|| {
                StructuredOutputError::InvalidOutput(format!("{path}: expected string"))
            })?;
            if let Some(allowed) = enum_values {
                if !allowed.iter().any(|a| a == s) {
                    return Err(StructuredOutputError::InvalidOutput(format!(
                        "{path}: string '{s}' not in enum {allowed:?}"
                    )));
                }
            }
            Ok(())
        }
        SchemaNode::Array { items } => {
            let arr = val.as_array().ok_or_else(|| {
                StructuredOutputError::InvalidOutput(format!("{path}: expected array"))
            })?;
            for (idx, elem) in arr.iter().enumerate() {
                validate_value_against_node(elem, items, &format!("{path}[{idx}]"))?;
            }
            Ok(())
        }
        SchemaNode::Object { properties, .. } => {
            let obj = val.as_object().ok_or_else(|| {
                StructuredOutputError::InvalidOutput(format!("{path}: expected object"))
            })?;
            for key in obj.keys() {
                if !properties.contains_key(key) {
                    return Err(StructuredOutputError::InvalidOutput(format!(
                        "{path}: unexpected additional property '{key}'"
                    )));
                }
            }
            for (key, sub_schema) in properties {
                let child = obj.get(key).ok_or_else(|| {
                    StructuredOutputError::InvalidOutput(format!(
                        "{path}: missing required property '{key}'"
                    ))
                })?;
                validate_value_against_node(child, sub_schema, &format!("{path}.{key}"))?;
            }
            Ok(())
        }
    }
}

/// Strict RFC 8259 JSON parser rejecting duplicate object keys at every nesting level.
fn parse_strict_json_no_dup_keys(input: &str) -> Result<Value, StructuredOutputError> {
    let mut p = StrictParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    let v = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(StructuredOutputError::InvalidOutput(format!(
            "trailing characters after JSON value at byte {}",
            p.pos
        )));
    }
    Ok(v)
}

struct StrictParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> StrictParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, StructuredOutputError> {
        if depth > 64 {
            return Err(StructuredOutputError::InvalidOutput(
                "JSON nesting too deep".into(),
            ));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(Value::Bool(false))
            }
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(Value::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(StructuredOutputError::InvalidOutput(format!(
                "unexpected byte 0x{c:02x} at {}",
                self.pos
            ))),
            None => Err(StructuredOutputError::InvalidOutput(
                "truncated JSON".into(),
            )),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), StructuredOutputError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(StructuredOutputError::InvalidOutput(format!(
                "expected '{}' at byte {}",
                String::from_utf8_lossy(lit),
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, StructuredOutputError> {
        let start = self.pos;
        if self.peek() != Some(b'"') {
            return Err(StructuredOutputError::InvalidOutput(
                "expected string".into(),
            ));
        }
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(StructuredOutputError::InvalidOutput(
                        "truncated escape".into(),
                    ));
                }
                if self.bytes[self.pos] == b'u' {
                    self.pos += 5;
                } else {
                    self.pos += 1;
                }
            } else if b == b'"' {
                self.pos += 1;
                let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
                    StructuredOutputError::InvalidOutput("invalid UTF-8 in string".into())
                })?;
                return serde_json::from_str::<String>(slice).map_err(|e| {
                    StructuredOutputError::InvalidOutput(format!("invalid JSON string: {e}"))
                });
            } else if b < 0x20 {
                return Err(StructuredOutputError::InvalidOutput(
                    "unescaped control character in string".into(),
                ));
            } else {
                self.pos += 1;
            }
        }
        Err(StructuredOutputError::InvalidOutput(
            "unterminated JSON string".into(),
        ))
    }

    fn parse_number(&mut self) -> Result<Value, StructuredOutputError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(StructuredOutputError::InvalidOutput(
                    "invalid JSON number".into(),
                ))
            }
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let ds = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == ds {
                return Err(StructuredOutputError::InvalidOutput(
                    "invalid fraction in number".into(),
                ));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let es = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == es {
                return Err(StructuredOutputError::InvalidOutput(
                    "invalid exponent in number".into(),
                ));
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| StructuredOutputError::InvalidOutput("invalid number UTF-8".into()))?;
        let val: Value = serde_json::from_str(slice).map_err(|e| {
            StructuredOutputError::InvalidOutput(format!("invalid number '{slice}': {e}"))
        })?;
        if !is_float && !val.is_i64() && !val.is_u64() {
            return Err(StructuredOutputError::InvalidOutput(format!(
                "integer out of range: '{slice}'"
            )));
        }
        Ok(val)
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, StructuredOutputError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => {
                    return Err(StructuredOutputError::InvalidOutput(
                        "expected ',' or ']' in array".into(),
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, StructuredOutputError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = serde_json::Map::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(StructuredOutputError::InvalidOutput(format!(
                    "duplicate object key '{key}'"
                )));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(StructuredOutputError::InvalidOutput(
                    "expected ':' after object key".into(),
                ));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                _ => {
                    return Err(StructuredOutputError::InvalidOutput(
                        "expected ',' or '}' in object".into(),
                    ));
                }
            }
        }
    }
}

/// Incremental byte-level JSON prefix recognizer enforcing RFC 8259 syntax, strict schema
/// constraints, duplicate-key rejection, and partial UTF-8 BPE token compatibility.
#[derive(Debug, Clone)]
pub struct JsonConstraintAutomaton {
    spec: StructuredOutputSpec,
    accumulated: Vec<u8>,
}

impl JsonConstraintAutomaton {
    /// Creates a new automaton bound to `spec`.
    #[must_use]
    pub fn new(spec: StructuredOutputSpec) -> Self {
        Self {
            spec,
            accumulated: Vec::with_capacity(256),
        }
    }

    /// Returns `true` when the currently accumulated bytes form a complete valid JSON payload
    /// matching the strict schema (so EOS may be accepted).
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        let Ok(s) = std::str::from_utf8(&self.accumulated) else {
            return false;
        };
        verify_structured_json(s, &self.spec).is_ok()
    }

    /// Returns `true` if appending raw token `bytes` keeps the output a valid prefix of a
    /// strict-schema-conforming JSON payload.
    #[must_use]
    pub fn allows_bytes(&self, bytes: &[u8]) -> bool {
        if !self.spec.is_json() {
            return true;
        }
        if bytes.is_empty() {
            return false;
        }
        let mut buf = Vec::with_capacity(self.accumulated.len() + bytes.len());
        buf.extend_from_slice(&self.accumulated);
        buf.extend_from_slice(bytes);
        check_json_prefix(&buf, &self.spec)
    }

    /// Commits one accepted token's raw bytes into the automaton state.
    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.accumulated.extend_from_slice(bytes);
    }

    /// Returns a reference to the bound spec.
    #[must_use]
    pub fn spec(&self) -> &StructuredOutputSpec {
        &self.spec
    }

    /// Proposes up to `max_bytes` of compact canonical JSON syntax bytes for speculative
    /// `B=k+1` verification in greedy mode (`FRN-046`, `PAP-038`).
    ///
    /// Never bypasses verification: callers MUST validate every tokenized draft against exact
    /// `pick_constrained` argmax (`LAW-010`) so optional whitespace (`skip_ws`) and arbitrary
    /// `BTreeMap` key order remain 100% greedy-equivalent.
    #[must_use]
    pub fn propose_canonical_literal_bytes(&self, max_bytes: usize) -> Vec<u8> {
        if !self.spec.is_json() || max_bytes == 0 || self.is_accepting() {
            return Vec::new();
        }
        let schema = match &self.spec {
            StructuredOutputSpec::Text => return Vec::new(),
            StructuredOutputSpec::JsonObject => None,
            StructuredOutputSpec::JsonSchema { schema, .. } => Some(schema),
        };
        let mut out = Vec::new();
        if let Some(root) = schema {
            // Learn delimiter spacing from accumulated prefix; default to Qwen4's observed
            // spaced JSON (`": "` / `", "`) as seen on EvonWork #31 strict json_schema.
            let has_compact_colon = self.accumulated.windows(2).any(|w| {
                matches!(w, b":\"" | b":{" | b":[" | b":t" | b":f" | b":n")
                    || (w[0] == b':' && (w[1].is_ascii_digit() || w[1] == b'-'))
            });
            let has_spaced_colon = self.accumulated.windows(2).any(|w| w == b": ");
            let colon_str = if has_compact_colon && !has_spaced_colon {
                ":"
            } else {
                ": "
            };
            let has_compact_comma = self.accumulated.windows(2).any(|w| w == b",\"");
            let has_spaced_comma = self.accumulated.windows(2).any(|w| w == b", ");
            let comma_str = if has_compact_comma && !has_spaced_comma {
                ","
            } else {
                ", "
            };
            let mut pw = CanonicalProposalWalker {
                bytes: &self.accumulated,
                pos: 0,
                out: &mut out,
                max_bytes,
                colon_str,
                comma_str,
            };
            pw.skip_ws();
            let _ = pw.walk_value(root);
        } else if self
            .accumulated
            .iter()
            .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            out.push(b'{');
        }
        out.truncate(max_bytes);
        out
    }
}

struct CanonicalProposalWalker<'a> {
    bytes: &'a [u8],
    pos: usize,
    out: &'a mut Vec<u8>,
    max_bytes: usize,
    colon_str: &'a str,
    comma_str: &'a str,
}

impl<'a> CanonicalProposalWalker<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn push_str(&mut self, s: &str) {
        let rem = self.max_bytes.saturating_sub(self.out.len());
        let take = rem.min(s.len());
        self.out.extend_from_slice(&s.as_bytes()[..take]);
    }

    fn push_byte(&mut self, b: u8) {
        if self.out.len() < self.max_bytes {
            self.out.push(b);
        }
    }

    fn expect_or_propose_lit(&mut self, lit: &[u8]) -> bool {
        let mut i = 0;
        while i < lit.len() {
            if self.pos < self.bytes.len() {
                if self.bytes[self.pos] != lit[i] {
                    return false;
                }
                self.pos += 1;
                i += 1;
            } else {
                let rem = self.max_bytes.saturating_sub(self.out.len());
                let take = rem.min(lit.len() - i);
                self.out.extend_from_slice(&lit[i..i + take]);
                return false;
            }
        }
        true
    }

    fn walk_string(&mut self) -> (bool, Vec<u8>) {
        let mut raw = Vec::new();
        if self.peek() != Some(b'"') {
            return (false, raw);
        }
        raw.push(b'"');
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            raw.push(b);
            self.pos += 1;
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return (false, raw);
                }
                let esc = self.bytes[self.pos];
                raw.push(esc);
                self.pos += 1;
                if esc == b'u' {
                    for _ in 0..4 {
                        if self.pos >= self.bytes.len() {
                            return (false, raw);
                        }
                        raw.push(self.bytes[self.pos]);
                        self.pos += 1;
                    }
                }
            } else if b == b'"' {
                return (true, raw);
            }
        }
        (false, raw)
    }

    fn walk_value(&mut self, schema: &SchemaNode) -> bool {
        if self.out.len() >= self.max_bytes {
            return false;
        }
        if self.pos >= self.bytes.len() {
            self.propose_value_open(schema);
            return false;
        }

        match schema {
            SchemaNode::Null => self.expect_or_propose_lit(b"null"),
            SchemaNode::Boolean => {
                if self.peek() == Some(b't') {
                    self.expect_or_propose_lit(b"true")
                } else if self.peek() == Some(b'f') {
                    self.expect_or_propose_lit(b"false")
                } else {
                    false
                }
            }
            SchemaNode::Integer | SchemaNode::Number => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && matches!(
                        self.bytes[self.pos],
                        b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
                    )
                {
                    self.pos += 1;
                }
                self.pos > start && self.pos < self.bytes.len()
            }
            SchemaNode::String { enum_values } => {
                let (done, raw) = self.walk_string();
                if done {
                    return true;
                }
                if let Some(vs) = enum_values {
                    let matching: Vec<&String> = vs
                        .iter()
                        .filter(|v| {
                            serde_json::to_string(v)
                                .unwrap_or_default()
                                .as_bytes()
                                .starts_with(&raw)
                        })
                        .collect();
                    if matching.len() == 1 {
                        let enc = serde_json::to_string(matching[0]).unwrap_or_default();
                        if raw.len() < enc.len() {
                            self.push_str(&enc[raw.len()..]);
                        }
                    }
                }
                false
            }
            SchemaNode::Array { items } => {
                if self.peek() != Some(b'[') {
                    return false;
                }
                self.pos += 1;
                self.skip_ws();
                if self.pos >= self.bytes.len() {
                    return false;
                }
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return true;
                }
                loop {
                    if !self.walk_value(items) {
                        return false;
                    }
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            self.skip_ws();
                            if self.pos >= self.bytes.len() {
                                return false;
                            }
                        }
                        Some(b']') => {
                            self.pos += 1;
                            return true;
                        }
                        _ => return false,
                    }
                }
            }
            SchemaNode::Object {
                properties,
                required,
            } => {
                if self.peek() != Some(b'{') {
                    return false;
                }
                self.pos += 1;
                self.skip_ws();
                if properties.is_empty() {
                    return self.expect_or_propose_lit(b"}");
                }
                let mut seen = BTreeSet::new();
                if self.pos >= self.bytes.len() {
                    if let Some(k) = required.first() {
                        let enc = serde_json::to_string(k).unwrap_or_default();
                        self.push_str(&enc);
                        self.push_str(self.colon_str);
                        if let Some(child) = properties.get(k) {
                            self.propose_value_open(child);
                        }
                    }
                    return false;
                }
                if self.peek() == Some(b'}') {
                    return false;
                }
                loop {
                    let (kdone, raw_key) = self.walk_string();
                    if !kdone {
                        let matching: Vec<&String> = required
                            .iter()
                            .filter(|cand| {
                                !seen.contains(cand.as_str())
                                    && serde_json::to_string(cand)
                                        .unwrap_or_default()
                                        .as_bytes()
                                        .starts_with(&raw_key)
                            })
                            .collect();
                        if matching.len() == 1 {
                            let k = matching[0];
                            let enc = serde_json::to_string(k).unwrap_or_default();
                            if raw_key.len() < enc.len() {
                                self.push_str(&enc[raw_key.len()..]);
                                self.push_str(self.colon_str);
                                if let Some(child) = properties.get(k) {
                                    self.propose_value_open(child);
                                }
                            }
                        }
                        return false;
                    }
                    let Ok(key_str) = std::str::from_utf8(&raw_key)
                        .ok()
                        .and_then(|s| serde_json::from_str::<String>(s).ok())
                        .ok_or(())
                    else {
                        return false;
                    };
                    if seen.contains(key_str.as_str()) {
                        return false;
                    }
                    let Some(child) = properties.get(&key_str) else {
                        return false;
                    };
                    seen.insert(key_str);
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        self.push_str(self.colon_str);
                        self.propose_value_open(child);
                        return false;
                    }
                    if self.peek() != Some(b':') {
                        return false;
                    }
                    self.pos += 1;
                    self.skip_ws();
                    if !self.walk_value(child) {
                        return false;
                    }
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        if let Some(nk) = required.iter().find(|k| !seen.contains(k.as_str())) {
                            let enc = serde_json::to_string(nk).unwrap_or_default();
                            self.push_str(self.comma_str);
                            self.push_str(&enc);
                            self.push_str(self.colon_str);
                            if let Some(nc) = properties.get(nk) {
                                self.propose_value_open(nc);
                            }
                        } else {
                            self.push_byte(b'}');
                        }
                        return false;
                    }
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            self.skip_ws();
                            if self.pos >= self.bytes.len() {
                                if let Some(nk) =
                                    required.iter().find(|k| !seen.contains(k.as_str()))
                                {
                                    let enc = serde_json::to_string(nk).unwrap_or_default();
                                    self.push_str(&enc);
                                    self.push_str(self.colon_str);
                                    if let Some(nc) = properties.get(nk) {
                                        self.propose_value_open(nc);
                                    }
                                }
                                return false;
                            }
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            return seen.len() == properties.len();
                        }
                        _ => return false,
                    }
                }
            }
        }
    }

    fn propose_value_open(&mut self, schema: &SchemaNode) {
        match schema {
            SchemaNode::Null => self.push_str("null"),
            SchemaNode::String {
                enum_values: Some(vs),
            } if vs.len() == 1 => {
                let enc = serde_json::to_string(&vs[0]).unwrap_or_default();
                self.push_str(&enc);
            }
            SchemaNode::String { .. } => self.push_byte(b'"'),
            SchemaNode::Object {
                properties,
                required,
            } => {
                if properties.is_empty() {
                    self.push_str("{}");
                } else if let Some(k) = required.first() {
                    let enc = serde_json::to_string(k).unwrap_or_default();
                    self.push_byte(b'{');
                    self.push_str(&enc);
                    self.push_str(self.colon_str);
                    if let Some(child) = properties.get(k) {
                        self.propose_value_open(child);
                    }
                }
            }
            _ => {}
        }
    }
}

fn check_json_prefix(bytes: &[u8], spec: &StructuredOutputSpec) -> bool {
    let mut pc = PrefixChecker { bytes, pos: 0 };
    pc.skip_ws();
    if pc.pos == pc.bytes.len() {
        return true;
    }
    let ok = match spec {
        StructuredOutputSpec::Text => true,
        StructuredOutputSpec::JsonObject => pc.check_value(None, 0),
        StructuredOutputSpec::JsonSchema { schema, .. } => pc.check_value(Some(schema), 0),
    };
    if !ok {
        return false;
    }
    pc.skip_ws();
    // No trailing non-whitespace bytes allowed after root value finishes.
    pc.pos == pc.bytes.len()
}

struct PrefixChecker<'a> {
    bytes: &'a [u8],
    pos: usize,
}

enum StepState {
    Complete,
    Incomplete,
    Invalid,
}

impl<'a> PrefixChecker<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn check_value(&mut self, schema: Option<&SchemaNode>, depth: usize) -> bool {
        !matches!(self.step_value(schema, depth), StepState::Invalid)
    }

    fn step_value(&mut self, schema: Option<&SchemaNode>, depth: usize) -> StepState {
        if depth > 64 {
            return StepState::Invalid;
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return StepState::Incomplete;
        };
        match schema {
            Some(SchemaNode::Null) => self.step_literal(b"null"),
            Some(SchemaNode::Boolean) => match b {
                b't' => self.step_literal(b"true"),
                b'f' => self.step_literal(b"false"),
                _ => StepState::Invalid,
            },
            Some(SchemaNode::Integer) => self.step_number(false),
            Some(SchemaNode::Number) => self.step_number(true),
            Some(SchemaNode::String { enum_values }) => {
                self.step_string_enum(enum_values.as_deref())
            }
            Some(SchemaNode::Array { items }) => self.step_array(Some(items), depth + 1),
            Some(SchemaNode::Object { properties, .. }) => {
                self.step_object(Some(properties), depth + 1)
            }
            None => match b {
                b'{' => self.step_object(None, depth + 1),
                b'[' => self.step_array(None, depth + 1),
                b'"' => self.step_string_enum(None),
                b't' => self.step_literal(b"true"),
                b'f' => self.step_literal(b"false"),
                b'n' => self.step_literal(b"null"),
                b'-' | b'0'..=b'9' => self.step_number(true),
                _ => StepState::Invalid,
            },
        }
    }

    fn step_literal(&mut self, lit: &[u8]) -> StepState {
        let rem = &self.bytes[self.pos..];
        let cmp = rem.len().min(lit.len());
        if rem[..cmp] != lit[..cmp] {
            return StepState::Invalid;
        }
        self.pos += cmp;
        if cmp == lit.len() {
            StepState::Complete
        } else {
            StepState::Incomplete
        }
    }

    fn step_number(&mut self, allow_float: bool) -> StepState {
        if self.peek() == Some(b'-') {
            self.pos += 1;
            if self.pos == self.bytes.len() {
                return StepState::Incomplete;
            }
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            Some(_) => return StepState::Invalid,
            None => return StepState::Incomplete,
        }
        if allow_float && self.peek() == Some(b'.') {
            self.pos += 1;
            let ds = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == ds {
                return if self.pos == self.bytes.len() {
                    StepState::Incomplete
                } else {
                    StepState::Invalid
                };
            }
        }
        if allow_float && matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let es = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == es {
                return if self.pos == self.bytes.len() {
                    StepState::Incomplete
                } else {
                    StepState::Invalid
                };
            }
        }
        if !allow_float && matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return StepState::Invalid;
        }
        if self.pos == self.bytes.len() {
            StepState::Incomplete
        } else {
            StepState::Complete
        }
    }

    fn step_string_collect(&mut self) -> (StepState, Vec<u8>) {
        let mut raw = Vec::new();
        if self.peek() != Some(b'"') {
            return (StepState::Invalid, raw);
        }
        raw.push(b'"');
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            raw.push(b);
            self.pos += 1;
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return (StepState::Incomplete, raw);
                }
                let esc = self.bytes[self.pos];
                if !matches!(
                    esc,
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
                ) {
                    return (StepState::Invalid, raw);
                }
                raw.push(esc);
                self.pos += 1;
                if esc == b'u' {
                    for _ in 0..4 {
                        if self.pos >= self.bytes.len() {
                            return (StepState::Incomplete, raw);
                        }
                        let h = self.bytes[self.pos];
                        if !h.is_ascii_hexdigit() {
                            return (StepState::Invalid, raw);
                        }
                        raw.push(h);
                        self.pos += 1;
                    }
                }
            } else if b == b'"' {
                return (StepState::Complete, raw);
            } else if b < 0x20 {
                return (StepState::Invalid, raw);
            }
        }
        (StepState::Incomplete, raw)
    }

    fn step_string_enum(&mut self, enum_values: Option<&[String]>) -> StepState {
        let (st, raw) = self.step_string_collect();
        if matches!(st, StepState::Invalid) {
            return StepState::Invalid;
        }
        let Some(allowed) = enum_values else {
            return st;
        };
        // Compare against valid JSON-encoded representations of allowed enum strings.
        let ok = allowed.iter().any(|cand| {
            let enc = serde_json::to_string(cand).unwrap_or_default();
            let eb = enc.as_bytes();
            match st {
                StepState::Complete => eb == raw.as_slice(),
                StepState::Incomplete => raw.len() <= eb.len() && eb.starts_with(&raw),
                StepState::Invalid => false,
            }
        });
        if ok {
            st
        } else {
            StepState::Invalid
        }
    }

    fn step_array(&mut self, item_schema: Option<&SchemaNode>, depth: usize) -> StepState {
        if self.peek() != Some(b'[') {
            return StepState::Invalid;
        }
        self.pos += 1;
        self.skip_ws();
        if self.pos == self.bytes.len() {
            return StepState::Incomplete;
        }
        if self.peek() == Some(b']') {
            self.pos += 1;
            return StepState::Complete;
        }
        loop {
            match self.step_value(item_schema, depth) {
                StepState::Invalid => return StepState::Invalid,
                StepState::Incomplete => return StepState::Incomplete,
                StepState::Complete => {}
            }
            self.skip_ws();
            match self.peek() {
                None => return StepState::Incomplete,
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.pos == self.bytes.len() {
                        return StepState::Incomplete;
                    }
                    if self.peek() == Some(b']') {
                        return StepState::Invalid;
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    return StepState::Complete;
                }
                Some(_) => return StepState::Invalid,
            }
        }
    }

    fn step_object(
        &mut self,
        props: Option<&BTreeMap<String, SchemaNode>>,
        depth: usize,
    ) -> StepState {
        if self.peek() != Some(b'{') {
            return StepState::Invalid;
        }
        self.pos += 1;
        self.skip_ws();
        if self.pos == self.bytes.len() {
            return StepState::Incomplete;
        }
        let mut seen = BTreeSet::new();
        if self.peek() == Some(b'}') {
            if props.is_some_and(|p| !p.is_empty()) {
                return StepState::Invalid;
            }
            self.pos += 1;
            return StepState::Complete;
        }
        loop {
            let (kst, raw_key) = self.step_string_collect();
            match kst {
                StepState::Invalid => return StepState::Invalid,
                StepState::Incomplete => {
                    if let Some(p) = props {
                        let ok = p.keys().any(|k| {
                            if seen.contains(k) {
                                return false;
                            }
                            let enc = serde_json::to_string(k).unwrap_or_default();
                            raw_key.len() <= enc.len() && enc.as_bytes().starts_with(&raw_key)
                        });
                        if !ok {
                            return StepState::Invalid;
                        }
                    }
                    return StepState::Incomplete;
                }
                StepState::Complete => {}
            }
            let Ok(key_str) = std::str::from_utf8(&raw_key)
                .ok()
                .and_then(|s| serde_json::from_str::<String>(s).ok())
                .ok_or(())
            else {
                return StepState::Invalid;
            };
            if seen.contains(&key_str) {
                return StepState::Invalid;
            }
            let child_schema = if let Some(p) = props {
                let Some(cs) = p.get(&key_str) else {
                    return StepState::Invalid;
                };
                Some(cs)
            } else {
                None
            };
            seen.insert(key_str);
            self.skip_ws();
            match self.peek() {
                None => return StepState::Incomplete,
                Some(b':') => {
                    self.pos += 1;
                }
                Some(_) => return StepState::Invalid,
            }
            match self.step_value(child_schema, depth) {
                StepState::Invalid => return StepState::Invalid,
                StepState::Incomplete => return StepState::Incomplete,
                StepState::Complete => {}
            }
            self.skip_ws();
            match self.peek() {
                None => return StepState::Incomplete,
                Some(b',') => {
                    if props.is_some_and(|p| seen.len() == p.len()) {
                        return StepState::Invalid;
                    }
                    self.pos += 1;
                    self.skip_ws();
                    if self.pos == self.bytes.len() {
                        return StepState::Incomplete;
                    }
                    if self.peek() == Some(b'}') {
                        return StepState::Invalid;
                    }
                }
                Some(b'}') => {
                    if props.is_some_and(|p| seen.len() != p.len()) {
                        return StepState::Invalid;
                    }
                    self.pos += 1;
                    return StepState::Complete;
                }
                Some(_) => return StepState::Invalid,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_strict_schema_and_rejects_unsupported_features() {
        let ok_rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "receipt_check",
                "strict": true,
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["ok", "status", "count"],
                    "properties": {
                        "ok": {"type": "boolean"},
                        "status": {"type": "string", "enum": ["pass", "fail"]},
                        "count": {"type": "integer"}
                    }
                }
            }
        });
        let spec = StructuredOutputSpec::from_response_format(Some(&ok_rf)).unwrap();
        assert!(verify_structured_json(r#"{"ok":true,"status":"pass","count":3}"#, &spec).is_ok());
        assert!(verify_structured_json(
            "```json\n{\"ok\":true,\"status\":\"pass\",\"count\":3}\n```",
            &spec
        )
        .is_err());
        assert!(verify_structured_json(
            r#"{"ok":true,"ok":false,"status":"pass","count":3}"#,
            &spec
        )
        .is_err());
        assert!(
            verify_structured_json(r#"{"ok":true,"status":"pass","count":3.5}"#, &spec).is_err()
        );
        assert!(verify_structured_json(
            r#"{"ok":true,"status":"pass","count":3,"extra":1}"#,
            &spec
        )
        .is_err());
        assert!(verify_structured_json(r#"{"ok":true,"status":"pass""#, &spec).is_err());

        // Unsupported features fail closed.
        let bad_cases = [
            json!({"type": "grammar"}),
            json!({"type": "json_schema", "json_schema": {"name": "bad name", "strict": true, "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "non_strict", "strict": false, "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "open_obj", "strict": true, "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": true}}}),
            json!({"type": "json_schema", "json_schema": {"name": "missing_req", "strict": true, "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "has_anyof", "strict": true, "schema": {"type": "object", "anyOf": [], "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "ctrl_tok", "strict": true, "schema": {"type": "object", "properties": {"a<|im_end|>": {"type": "string"}}, "required": ["a<|im_end|>"], "additionalProperties": false}}}),
            json!({"type": "json_schema", "extra_top": true, "json_schema": {"name": "extra_rf", "strict": true, "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "extra_spec", "strict": true, "unknown": 1, "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "bad_desc", "strict": true, "description": 123, "schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "has_title", "strict": true, "schema": {"type": "object", "title": "no", "properties": {}, "required": [], "additionalProperties": false}}}),
            json!({"type": "json_schema", "json_schema": {"name": "node_desc", "strict": true, "schema": {"type": "object", "properties": {"x": {"type": "string", "description": 42}}, "required": ["x"], "additionalProperties": false}}}),
        ];
        // Depth 9 must be rejected (max depth is 8 starting from root depth=1).
        let mut deep = json!({"type": "string"});
        for _ in 0..8 {
            deep = json!({"type": "object", "additionalProperties": false, "required": ["n"], "properties": {"n": deep}});
        }
        let too_deep = json!({"type": "json_schema", "json_schema": {"name": "too_deep", "strict": true, "schema": deep}});
        assert!(StructuredOutputSpec::from_response_format(Some(&too_deep)).is_err());
        // Depth 8 must be accepted.
        let mut ok_d = json!({"type": "string"});
        for _ in 0..7 {
            ok_d = json!({"type": "object", "additionalProperties": false, "required": ["n"], "properties": {"n": ok_d}});
        }
        let ok_depth8 = json!({"type": "json_schema", "json_schema": {"name": "depth_8", "strict": true, "schema": ok_d}});
        assert!(StructuredOutputSpec::from_response_format(Some(&ok_depth8)).is_ok());
        for bad in bad_cases {
            assert!(
                StructuredOutputSpec::from_response_format(Some(&bad)).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn automaton_handles_partial_utf8_and_blocks_fences_and_dups() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "utf8_check",
                "strict": true,
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["label", "mode"],
                    "properties": {
                        "label": {"type": "string"},
                        "mode": {"type": "string", "enum": ["alpha", "beta"]}
                    }
                }
            }
        });
        let spec = StructuredOutputSpec::from_response_format(Some(&rf)).unwrap();
        let mut a = JsonConstraintAutomaton::new(spec);
        assert!(!a.allows_bytes(b"```"));
        assert!(!a.allows_bytes(b"<tool_call>"));
        assert!(a.allows_bytes(b"{\"label\":\""));
        a.push_bytes(b"{\"label\":\"");
        // Split 3-byte UTF-8 char '中' across two BPE tokens.
        let ch = "中".as_bytes();
        assert!(a.allows_bytes(&ch[..2]));
        a.push_bytes(&ch[..2]);
        assert!(a.allows_bytes(&ch[2..]));
        a.push_bytes(&ch[2..]);
        assert!(a.allows_bytes(b"\","));
        a.push_bytes(b"\",");
        assert!(!a.allows_bytes(b"\"label\":"));
        assert!(a.allows_bytes(b"\"mode\":\"al"));
        a.push_bytes(b"\"mode\":\"al");
        assert!(!a.allows_bytes(b"x"));
        assert!(a.allows_bytes(b"pha\"}"));
        a.push_bytes(b"pha\"}");
        assert!(a.is_accepting());
        assert!(!a.allows_bytes(b" trailing"));
    }

    #[test]
    fn canonical_literal_proposal_covers_nested_object_enum_utf8_and_dup() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "receipt_v1",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "status": {"type": "string", "enum": ["ok", "fail"]},
                        "meta": {
                            "type": "object",
                            "properties": {
                                "flag": {"type": "boolean"},
                                "note": {"type": "string"}
                            },
                            "required": ["flag", "note"],
                            "additionalProperties": false
                        }
                    },
                    "required": ["status", "meta"],
                    "additionalProperties": false
                }
            }
        });
        let spec = StructuredOutputSpec::from_response_format(Some(&rf)).expect("valid spec");
        // Default spaced style matches Qwen4 output (`": "` / `", "`).
        let mut spaced = JsonConstraintAutomaton::new(spec.clone());
        assert_eq!(
            String::from_utf8(spaced.propose_canonical_literal_bytes(64)).unwrap(),
            "{\"status\": \""
        );
        spaced.push_bytes(b"{\"status\": \"ok\"");
        assert_eq!(
            String::from_utf8(spaced.propose_canonical_literal_bytes(64)).unwrap(),
            ", \"meta\": {\"flag\": "
        );

        let mut auto = JsonConstraintAutomaton::new(spec);
        auto.push_bytes(b"{\"sta");
        assert_eq!(
            String::from_utf8(auto.propose_canonical_literal_bytes(64)).unwrap(),
            "tus\": \""
        );
        auto.push_bytes(b"tus\":\"o");
        assert_eq!(
            String::from_utf8(auto.propose_canonical_literal_bytes(64)).unwrap(),
            "k\""
        );
        auto.push_bytes(b"k\"");
        assert_eq!(
            String::from_utf8(auto.propose_canonical_literal_bytes(64)).unwrap(),
            ", \"meta\":{\"flag\":"
        );
        // Duplicate key stops proposing instead of emitting invalid JSON.
        let mut dup_auto = auto.clone();
        dup_auto.push_bytes(b",\"status\"");
        assert!(dup_auto.propose_canonical_literal_bytes(64).is_empty());
        // Partial boolean + UTF-8 note + closing braces (compact colon/comma adapted).
        auto.push_bytes(b",\"meta\":{\"flag\":t");
        assert_eq!(
            String::from_utf8(auto.propose_canonical_literal_bytes(64)).unwrap(),
            "rue"
        );
        auto.push_bytes("rue,\"note\":\"中文\"".as_bytes());
        assert_eq!(
            String::from_utf8(auto.propose_canonical_literal_bytes(64)).unwrap(),
            "}"
        );
        auto.push_bytes(b"}}");
        assert!(auto.is_accepting());
        assert!(auto.propose_canonical_literal_bytes(64).is_empty());
    }
}
