//! Streaming byte-level automaton enforcing Manus "Mask, Don't Remove" tool subsets
//! (`allowed_tools`) during decode without mutating the cached `<tools>` prefix.

/// Lightweight streaming state machine restricting emitted `<tool_call>` function names
/// to an explicit subset outside `<think>...</think>` reasoning blocks.
#[derive(Debug, Clone)]
pub struct AllowedToolsAutomaton {
    allowed: Vec<Vec<u8>>,
    state: MaskState,
}

#[derive(Debug, Clone)]
enum MaskState {
    /// Normal visible body text outside `<think>` and `<tool_call>`.
    Outside { tail: Vec<u8> },
    /// Inside `<think>...</think>` — tags discussed in reasoning are ignored.
    InThink { tail: Vec<u8> },
    /// Immediately after `<tool_call>`, skipping optional ASCII whitespace.
    AfterOpen,
    /// Matching native Qwen4 `<function=` prefix byte-by-byte.
    MatchXmlPrefix { pos: usize },
    /// Accumulating function name bytes inside `<function=NAME>`.
    InXmlName { name: Vec<u8> },
    /// Matching Hermes JSON `{"name"` prefix + whitespace + `:` + whitespace + `"`.
    MatchJsonKey { stage: JsonHeaderStage },
    /// Accumulating function name bytes inside `"name": "NAME"`.
    InJsonName { name: Vec<u8> },
    /// Inside an approved tool call's body/arguments until `</tool_call>`.
    InToolBody { tail: Vec<u8> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonHeaderStage {
    AfterBrace,
    InKey(usize),
    AfterKey,
    AfterColon,
}

const THINK_OPEN: &[u8] = b"<think>";
const THINK_CLOSE: &[u8] = b"</think>";
const TC_OPEN: &[u8] = b"<tool_call>";
const TC_CLOSE: &[u8] = b"</tool_call>";
const XML_FN_PREFIX: &[u8] = b"<function=";
const JSON_NAME_KEY: &[u8] = b"\"name\"";

fn push_tail(tail: &mut Vec<u8>, b: u8, max_len: usize) {
    tail.push(b);
    if tail.len() > max_len {
        let drop_n = tail.len() - max_len;
        tail.drain(..drop_n);
    }
}

impl AllowedToolsAutomaton {
    /// Creates an automaton permitting only exact function names in `allowed_names`.
    /// Passing an empty list forbids all `<tool_call>` blocks.
    #[must_use]
    pub fn new(allowed_names: Vec<String>) -> Self {
        Self {
            allowed: allowed_names.into_iter().map(String::into_bytes).collect(),
            state: MaskState::Outside { tail: Vec::new() },
        }
    }

    /// Returns `true` when zero tool names are permitted (all `<tool_call>` banned).
    #[must_use]
    pub fn bans_all_tools(&self) -> bool {
        self.allowed.is_empty()
    }

    /// Returns `true` when the decoder is safely outside an open `<tool_call>` header/body
    /// so EOS termination is permitted.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        matches!(
            self.state,
            MaskState::Outside { .. } | MaskState::InThink { .. }
        )
    }

    /// Returns `true` if committing `candidate` bytes preserves a valid path where every
    /// `<tool_call>` targets an allowed function name.
    #[must_use]
    pub fn allows_bytes(&self, candidate: &[u8]) -> bool {
        let mut probe = self.clone();
        for &b in candidate {
            if !probe.step_byte(b) {
                return false;
            }
        }
        true
    }

    /// Advances the automaton state with committed output bytes.
    pub fn push_bytes(&mut self, committed: &[u8]) {
        for &b in committed {
            if !self.step_byte(b) {
                // Keep caller resilient if forced token bypassed checking.
                break;
            }
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        let allowed = &self.allowed;
        let has_prefix = |p: &[u8]| allowed.iter().any(|n| n.starts_with(p));
        let has_exact = |name: &[u8]| allowed.iter().any(|n| n.as_slice() == name);
        let next_state = match &mut self.state {
            MaskState::Outside { tail } => {
                push_tail(tail, b, TC_OPEN.len());
                if tail.ends_with(THINK_OPEN) {
                    Some(MaskState::InThink { tail: Vec::new() })
                } else if tail.ends_with(TC_OPEN) {
                    if allowed.is_empty() {
                        return false;
                    }
                    Some(MaskState::AfterOpen)
                } else {
                    None
                }
            }
            MaskState::InThink { tail } => {
                push_tail(tail, b, THINK_CLOSE.len());
                if tail.ends_with(THINK_CLOSE) {
                    Some(MaskState::Outside { tail: Vec::new() })
                } else {
                    None
                }
            }
            MaskState::AfterOpen => {
                if b.is_ascii_whitespace() {
                    None
                } else if b == b'<' {
                    Some(MaskState::MatchXmlPrefix { pos: 1 })
                } else if b == b'{' {
                    Some(MaskState::MatchJsonKey {
                        stage: JsonHeaderStage::AfterBrace,
                    })
                } else {
                    return false;
                }
            }
            MaskState::MatchXmlPrefix { pos } => {
                if XML_FN_PREFIX.get(*pos) != Some(&b) {
                    return false;
                }
                *pos += 1;
                if *pos == XML_FN_PREFIX.len() {
                    Some(MaskState::InXmlName { name: Vec::new() })
                } else {
                    None
                }
            }
            MaskState::InXmlName { name } => {
                if b == b'>' {
                    if !has_exact(name) {
                        return false;
                    }
                    Some(MaskState::InToolBody { tail: Vec::new() })
                } else {
                    name.push(b);
                    if !has_prefix(name) {
                        return false;
                    }
                    None
                }
            }
            MaskState::MatchJsonKey { stage } => match stage {
                JsonHeaderStage::AfterBrace => {
                    if b.is_ascii_whitespace() {
                        None
                    } else if b == JSON_NAME_KEY[0] {
                        *stage = JsonHeaderStage::InKey(1);
                        None
                    } else {
                        return false;
                    }
                }
                JsonHeaderStage::InKey(pos) => {
                    if JSON_NAME_KEY.get(*pos) != Some(&b) {
                        return false;
                    }
                    *pos += 1;
                    if *pos == JSON_NAME_KEY.len() {
                        *stage = JsonHeaderStage::AfterKey;
                    }
                    None
                }
                JsonHeaderStage::AfterKey => {
                    if b.is_ascii_whitespace() {
                        None
                    } else if b == b':' {
                        *stage = JsonHeaderStage::AfterColon;
                        None
                    } else {
                        return false;
                    }
                }
                JsonHeaderStage::AfterColon => {
                    if b.is_ascii_whitespace() {
                        None
                    } else if b == b'"' {
                        Some(MaskState::InJsonName { name: Vec::new() })
                    } else {
                        return false;
                    }
                }
            },
            MaskState::InJsonName { name } => {
                if b == b'"' {
                    if !has_exact(name) {
                        return false;
                    }
                    Some(MaskState::InToolBody { tail: Vec::new() })
                } else {
                    name.push(b);
                    if !has_prefix(name) {
                        return false;
                    }
                    None
                }
            }
            MaskState::InToolBody { tail } => {
                push_tail(tail, b, TC_CLOSE.len());
                if tail.ends_with(TC_CLOSE) {
                    Some(MaskState::Outside { tail: Vec::new() })
                } else {
                    None
                }
            }
        };
        if let Some(ns) = next_state {
            self.state = ns;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_disallowed_xml_and_json_tool_names_and_ignores_think() {
        let mut a = AllowedToolsAutomaton::new(vec!["bash".into(), "read".into()]);
        assert!(a.allows_bytes(b"<think><tool_call>\n<function=rm_rf></tool_call></think>\n"));
        a.push_bytes(b"<think><tool_call>\n<function=rm_rf></tool_call></think>\n");

        // Disallowed tool rejected immediately at first diverging byte.
        assert!(!a.allows_bytes(b"<tool_call>\n<function=write>"));
        assert!(!a.allows_bytes(b"<tool_call>\n<function=bas>"));
        assert!(!a.allows_bytes(b"<tool_call>\n<function=bash_extra>"));
        assert!(!a.allows_bytes(b"<tool_call>\n{\"name\": \"edit\"}"));
        assert!(!a.allows_bytes(b"<tool_call>\nrandom_bypass"));

        // Allowed XML tool passes cleanly and resets after </tool_call>.
        let call = b"<tool_call>\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call>\n";
        assert!(a.allows_bytes(call));
        a.push_bytes(call);
        assert!(a.is_accepting());

        // Second tool call in same turn is still enforced!
        assert!(!a.allows_bytes(b"<tool_call>\n<function=grep>"));
        assert!(a.allows_bytes(b"<tool_call>\n{\"name\": \"read\", \"arguments\": {}}"));

        // Empty allowed list forbids all <tool_call>.
        let empty = AllowedToolsAutomaton::new(vec![]);
        assert!(empty.bans_all_tools());
        assert!(!empty.allows_bytes(b"<tool_call>"));
        assert!(empty.allows_bytes(b"Plain answer only."));
    }
}
