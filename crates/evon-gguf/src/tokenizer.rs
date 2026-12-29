//! Exact GGUF GPT-2 byte-level BPE tokenizer (`qwen4` pre-tokenizer) and Qwen4 chat template renderer.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::{GgufError, GgufFile};

/// GGUF `token_type` tag for control/special tokens (`LLAMA_TOKEN_TYPE_CONTROL`).
const TOKEN_TYPE_CONTROL: i32 = 3;

/// Role-keyed message input for [`render_qwen4_chat_prompt`].
#[derive(Debug, Clone)]
pub struct ChatTemplateMessage {
    /// One of `"system"`, `"developer"`, `"user"`, `"assistant"`, or `"tool"`.
    pub role: String,
    /// Rendered plain-text message content (multimodal placeholders already expanded).
    pub content: String,
    /// Optional `<think>` reasoning trace for historical assistant turns.
    pub reasoning_content: Option<String>,
    /// Optional tool calls emitted by a historical assistant turn.
    pub tool_calls: Vec<ChatTemplateToolCall>,
    /// Optional `tool_call_id` for `role == "tool"` messages.
    pub tool_call_id: Option<String>,
}

/// Historical assistant tool call entry for [`render_qwen4_chat_prompt`].
#[derive(Debug, Clone)]
pub struct ChatTemplateToolCall {
    /// Tool call ID (used for Qwen4 tool-result ordering).
    pub id: Option<String>,
    /// Tool function name.
    pub name: String,
    /// Pre-serialized key/value arguments in declaration order.
    pub arguments: Vec<(String, String)>,
}

/// Function tool schema entry for [`render_qwen4_chat_prompt`].
#[derive(Debug, Clone)]
pub struct ChatTemplateTool {
    /// Pre-serialized JSON string for `{"type":"function","function":{...}}`.
    pub json: String,
}

/// Special token IDs extracted from Qwen4 GGUF vocabulary metadata.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SpecialTokens {
    /// `<|endoftext|>` / padding token (`248044`).
    pub endoftext: u32,
    /// `<|im_start|>` (`248045`).
    pub im_start: u32,
    /// `<|im_end|>` (`248046`).
    pub im_end: u32,
    /// `<think>` (`248068`).
    pub think_start: u32,
    /// `</think>` (`248069`).
    pub think_end: u32,
    /// `<tool_call>` (`248058`).
    pub tool_call_start: u32,
    /// `</tool_call>` (`248059`).
    pub tool_call_end: u32,
    /// `<tool_response>` (`248066`).
    pub tool_resp_start: u32,
    /// `</tool_response>` (`248067`).
    pub tool_resp_end: u32,
}

/// Byte-level GPT-2 BPE tokenizer matching `llama.cpp`'s `qwen4` (`QWEN35` + `ignore_merges`) rules.
#[derive(Debug, Clone)]
pub struct Qwen4Tokenizer {
    id_to_token: Vec<String>,
    id_to_bytes: Vec<Vec<u8>>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    /// Control tokens sorted longest-first for greedy special-token splitting.
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    ignore_merges: bool,
    eos_token_id: u32,
    pad_token_id: u32,
    special: Qwen4SpecialTokens,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut next_extra = 256u32;
    for b in 0u32..256 {
        let is_direct = matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let ch = if is_direct {
            char::from_u32(b).expect("direct GPT-2 byte is valid char")
        } else {
            let c = char::from_u32(next_extra).expect("mapped GPT-2 byte is valid char");
            next_extra += 1;
            c
        };
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036f
            | 0x0483..=0x0489
            | 0x0591..=0x05bd
            | 0x05bf
            | 0x05c1..=0x05c2
            | 0x05c4..=0x05c5
            | 0x05c7
            | 0x0610..=0x061a
            | 0x064b..=0x065f
            | 0x0670
            | 0x06d6..=0x06dc
            | 0x06df..=0x06e4
            | 0x06e7..=0x06e8
            | 0x06ea..=0x06ed
            | 0x0711
            | 0x0730..=0x074a
            | 0x0900..=0x0903
            | 0x093a..=0x094f
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09bc
            | 0x09be..=0x09c4
            | 0x09c7..=0x09c8
            | 0x09cb..=0x09cd
            | 0x09d7
            | 0x09e2..=0x09e3
            | 0x0e31
            | 0x0e34..=0x0e3a
            | 0x0e47..=0x0e4e
            | 0x1ab0..=0x1aff
            | 0x1dc0..=0x1dff
            | 0x20d0..=0x20ff
            | 0x302a..=0x302f
            | 0x3099..=0x309a
            | 0xfe00..=0xfe0f
            | 0xfe20..=0xfe2f
            | 0xe0100..=0xe01ef
    )
}

#[inline]
fn is_ws(c: char) -> bool {
    c.is_whitespace()
}

#[inline]
fn is_cr_lf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Splits plain text using the exact `QWEN35` / `qwen4` pre-tokenization pattern:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenize_qwen4(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    let slice_from = |start_idx: usize, end_idx: usize| -> &str {
        let b0 = chars[start_idx].0;
        let b1 = if end_idx < n {
            chars[end_idx].0
        } else {
            text.len()
        };
        &text[b0..b1]
    };

    while i < n {
        let c0 = chars[i].1;

        // 1. English contractions: '(s|t|re|ve|m|ll|d) (case-insensitive)
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1;
            let len2 = if matches!(c1, 's' | 'S' | 't' | 'T' | 'm' | 'M' | 'd' | 'D') {
                Some(2)
            } else if i + 2 < n {
                let c2 = chars[i + 2].1;
                if (matches!(c1, 'r' | 'R') && matches!(c2, 'e' | 'E'))
                    || (matches!(c1, 'v' | 'V') && matches!(c2, 'e' | 'E'))
                    || (matches!(c1, 'l' | 'L') && matches!(c2, 'l' | 'L'))
                {
                    Some(3)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(clen) = len2 {
                pieces.push(slice_from(i, i + clen));
                i += clen;
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter(c0) || is_mark(c0) {
            let mut j = i + 1;
            while j < n && (is_letter(chars[j].1) || is_mark(chars[j].1)) {
                j += 1;
            }
            pieces.push(slice_from(i, j));
            i = j;
            continue;
        }
        if !is_cr_lf(c0)
            && !is_number(c0)
            && i + 1 < n
            && (is_letter(chars[i + 1].1) || is_mark(chars[i + 1].1))
        {
            let mut j = i + 2;
            while j < n && (is_letter(chars[j].1) || is_mark(chars[j].1)) {
                j += 1;
            }
            pieces.push(slice_from(i, j));
            i = j;
            continue;
        }

        // 3. \p{N} (single digit/numeric char)
        if is_number(c0) {
            pieces.push(slice_from(i, i + 1));
            i += 1;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let is_sym = |c: char| !is_ws(c) && !is_letter(c) && !is_mark(c) && !is_number(c);
        if is_sym(c0) || (c0 == ' ' && i + 1 < n && is_sym(chars[i + 1].1)) {
            let mut j = if c0 == ' ' { i + 2 } else { i + 1 };
            while j < n && is_sym(chars[j].1) {
                j += 1;
            }
            while j < n && is_cr_lf(chars[j].1) {
                j += 1;
            }
            pieces.push(slice_from(i, j));
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
        if is_ws(c0) {
            let mut j = i;
            let mut last_nl: Option<usize> = None;
            while j < n && is_ws(chars[j].1) {
                if is_cr_lf(chars[j].1) {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl) = last_nl {
                // Rule 5: greedy whitespace ending at the last CR/LF in this run.
                pieces.push(slice_from(i, nl + 1));
                i = nl + 1;
            } else if j == n {
                // Rule 6: whitespace run reaching EOF.
                pieces.push(slice_from(i, j));
                i = j;
            } else if j - i >= 2 {
                // Rule 6: leave final whitespace char for the next token.
                pieces.push(slice_from(i, j - 1));
                i = j - 1;
            } else {
                // Rule 7: single whitespace before non-whitespace.
                pieces.push(slice_from(i, j));
                i = j;
            }
            continue;
        }

        // Unreachable for valid Unicode since rules 4 and 5-7 cover all chars,
        // kept as a guaranteed-progress safeguard.
        pieces.push(slice_from(i, i + 1));
        i += 1;
    }

    pieces
}

impl Qwen4Tokenizer {
    /// Loads the complete vocabulary, merges, token types, and special IDs from shard 1 GGUF.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, GgufError> {
        let id_to_token = file.read_string_array("tokenizer.ggml.tokens")?;
        let token_types = file.read_i32_array("tokenizer.ggml.token_type")?;
        let merge_lines = file.read_string_array("tokenizer.ggml.merges")?;
        if id_to_token.len() != token_types.len() {
            return Err(GgufError::Format(format!(
                "tokens len {} != token_type len {}",
                id_to_token.len(),
                token_types.len()
            )));
        }
        let pre = file.meta_str("tokenizer.ggml.pre").unwrap_or("qwen4");
        let ignore_merges = pre == "qwen4";
        let eos_token_id = file
            .meta_u64("tokenizer.ggml.eos_token_id")
            .unwrap_or(248046) as u32;
        let pad_token_id = file
            .meta_u64("tokenizer.ggml.padding_token_id")
            .unwrap_or(248044) as u32;

        Self::from_parts(
            id_to_token,
            token_types,
            &merge_lines,
            ignore_merges,
            eos_token_id,
            pad_token_id,
        )
    }

    /// Constructs a tokenizer from explicit vocabulary arrays (used by tests and GGUF loader).
    pub fn from_parts(
        id_to_token: Vec<String>,
        token_types: Vec<i32>,
        merge_lines: &[String],
        ignore_merges: bool,
        eos_token_id: u32,
        pad_token_id: u32,
    ) -> Result<Self, GgufError> {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        let mut id_to_bytes = Vec::with_capacity(id_to_token.len());
        let mut special_tokens = Vec::new();

        for (idx, tok) in id_to_token.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let ttype = token_types[idx];
            if ttype == TOKEN_TYPE_CONTROL {
                id_to_bytes.push(tok.as_bytes().to_vec());
                if !tok.is_empty() && !tok.starts_with("[PAD") {
                    special_tokens.push((tok.clone(), id));
                }
            } else {
                let mut raw = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = char_to_byte.get(&ch) {
                        raw.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                id_to_bytes.push(raw);
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merges = HashMap::with_capacity(merge_lines.len());
        for (rank, line) in merge_lines.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges
                    .entry((a.to_string(), b.to_string()))
                    .or_insert(rank as u32);
            }
        }

        let lookup = |s: &str, fallback: u32| *token_to_id.get(s).unwrap_or(&fallback);
        let special = Qwen4SpecialTokens {
            endoftext: lookup("<|endoftext|>", pad_token_id),
            im_start: lookup("<|im_start|>", 248045),
            im_end: lookup("<|im_end|>", eos_token_id),
            think_start: lookup("<think>", 248068),
            think_end: lookup("</think>", 248069),
            tool_call_start: lookup("<tool_call>", 248058),
            tool_call_end: lookup("</tool_call>", 248059),
            tool_resp_start: lookup("<tool_response>", 248066),
            tool_resp_end: lookup("</tool_response>", 248067),
        };

        Ok(Self {
            id_to_token,
            id_to_bytes,
            token_types,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            ignore_merges,
            eos_token_id,
            pad_token_id,
            special,
        })
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Returns the configured EOS token ID.
    #[must_use]
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Returns the configured pad token ID.
    #[must_use]
    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Returns key Qwen4 special token IDs.
    #[must_use]
    pub fn special(&self) -> Qwen4SpecialTokens {
        self.special
    }

    /// Returns `true` if `id` is a control/special token (`token_type == 3`).
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.token_types
            .get(id as usize)
            .is_some_and(|&t| t == TOKEN_TYPE_CONTROL)
    }

    /// Returns all control/special token IDs (`token_type == 3`) in ascending order.
    #[must_use]
    pub fn control_token_ids(&self) -> Vec<u32> {
        self.token_types
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == TOKEN_TYPE_CONTROL).then_some(i as u32))
            .collect()
    }

    /// Returns `true` if `id` terminates generation (`eos`, `<|im_end|>`, or `<|endoftext|>`).
    #[must_use]
    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos_token_id || id == self.special.im_end || id == self.special.endoftext
    }

    /// Returns the raw byte sequence represented by token `id`.
    #[must_use]
    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Decodes token IDs into UTF-8 text (lossy on incomplete multi-byte sequences).
    #[must_use]
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            if skip_special && self.is_special(id) {
                continue;
            }
            bytes.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encodes `text` into token IDs (`allow_special == false` blocks prompt-injection control tags).
    #[must_use]
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            if rest.starts_with('<') {
                for (tok, id) in &self.special_tokens {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(id);
                pos += len;
                plain_start = pos;
            } else {
                let ch_len = rest.chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        for piece in pretokenize_qwen4(text) {
            self.encode_bpe_piece(piece.as_bytes(), out);
        }
    }

    fn bytes_to_gpt2(&self, raw: &[u8]) -> String {
        let mut s = String::with_capacity(raw.len() * 2);
        for &b in raw {
            s.push(self.byte_to_char[b as usize]);
        }
        s
    }

    fn encode_bpe_piece(&self, raw: &[u8], out: &mut Vec<u32>) {
        let word = self.bytes_to_gpt2(raw);
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(&word) {
                out.push(id);
                return;
            }
        }

        // Build doubly-linked symbol list over UTF-8 characters of `word`.
        let mut texts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        let n = texts.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            if let Some(&id) = self.token_to_id.get(&texts[0]) {
                out.push(id);
            }
            return;
        }

        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as isize } else { -1 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new();

        for i in 0..n - 1 {
            if let Some(&rank) = self.merges.get(&(texts[i].clone(), texts[i + 1].clone())) {
                heap.push(Reverse((rank, i, texts[i].len(), texts[i + 1].len())));
            }
        }

        while let Some(Reverse((_rank, left, left_len, right_len))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let r_i = next[left];
            if r_i < 0 {
                continue;
            }
            let right = r_i as usize;
            if !alive[right] {
                continue;
            }
            if texts[left].len() != left_len || texts[right].len() != right_len {
                continue;
            }
            // Perform merge: left <- left + right
            let right_text = std::mem::take(&mut texts[right]);
            texts[left].push_str(&right_text);
            alive[right] = false;
            let after = next[right];
            next[left] = after;
            if after >= 0 {
                prev[after as usize] = left as isize;
                if let Some(&rank) = self
                    .merges
                    .get(&(texts[left].clone(), texts[after as usize].clone()))
                {
                    heap.push(Reverse((
                        rank,
                        left,
                        texts[left].len(),
                        texts[after as usize].len(),
                    )));
                }
            }
            let before = prev[left];
            if before >= 0 {
                let bi = before as usize;
                if let Some(&rank) = self.merges.get(&(texts[bi].clone(), texts[left].clone())) {
                    heap.push(Reverse((rank, bi, texts[bi].len(), texts[left].len())));
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let idx = cur as usize;
            if alive[idx] {
                if let Some(&id) = self.token_to_id.get(&texts[idx]) {
                    out.push(id);
                } else {
                    // Fallback byte-by-byte using GPT-2 single-byte tokens.
                    for ch in texts[idx].chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            let one = self.byte_to_char[b as usize].to_string();
                            if let Some(&id) = self.token_to_id.get(&one) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
            cur = next[idx];
        }
    }
}

/// Renders messages and tools using the Qwen4 chat template observed in shard 1 metadata.
///
/// Aligns contiguous text-only `role == "tool"` runs by matching explicit `tool_call_id` values
/// against the preceding `assistant.tool_calls` declaration order (leaving unresolved or media
/// runs in input order, matching the GGUF `tokenizer.chat_template`).
#[must_use]
pub fn render_qwen4_chat_prompt(
    messages: &[ChatTemplateMessage],
    tools: &[ChatTemplateTool],
    effort: &str,
    preserve_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if !tools.is_empty() {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            out.push_str(&t.json);
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    out.push_str("<|im_end|>\n");

    // Reorder contiguous text-only tool-result runs only when every explicit tool_call_id resolves.
    let mut ordered: Vec<&ChatTemplateMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut pending: Vec<(Option<usize>, &ChatTemplateMessage)> = Vec::new();
    let mut unresolved = false;
    for msg in messages {
        if msg.role != "tool" {
            if !pending.is_empty() {
                if !unresolved {
                    pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
                }
                for (_, item) in pending.drain(..) {
                    ordered.push(item);
                }
                unresolved = false;
            }
            if msg.role == "assistant" {
                call_ids.clear();
                for tc in &msg.tool_calls {
                    if let Some(ref id) = tc.id {
                        call_ids.push(id.as_str());
                    }
                }
            }
            ordered.push(msg);
        } else {
            if msg.content.contains("<|vision_start|>") || msg.content.contains("<|audio_start|>") {
                unresolved = true;
            }
            let pos = msg
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|id| *id == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg));
        }
    }
    if !pending.is_empty() {
        if !unresolved {
            pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
        }
        for (_, item) in pending.drain(..) {
            ordered.push(item);
        }
    }

    let last_user = ordered
        .iter()
        .rposition(|m| m.role == "user")
        .map_or(-1isize, |i| i as isize);

    for (idx, msg) in ordered.iter().enumerate() {
        let role = if msg.role == "developer" {
            "system"
        } else {
            msg.role.as_str()
        };
        match role {
            "system" | "user" => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !preserve_thinking && (idx as isize) < last_user {
                    ""
                } else {
                    msg.reasoning_content.as_deref().unwrap_or("").trim()
                };
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(msg.content.trim());
                for tc in &msg.tool_calls {
                    out.push_str("<tool_call>\n<function=");
                    out.push_str(&tc.name);
                    out.push_str(">\n");
                    for (k, v) in &tc.arguments {
                        out.push_str("<parameter=");
                        out.push_str(k);
                        out.push_str(">\n");
                        out.push_str(v);
                        out.push_str("\n</parameter>\n");
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&msg.content);
                out.push_str("\n<|im_end|>\n");
            }
            _ => {}
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_byte_bijection_is_invertible() {
        let (b2c, c2b) = build_gpt2_byte_tables();
        for b in 0u8..=255 {
            assert_eq!(c2b.get(&b2c[b as usize]), Some(&b));
        }
    }

    #[test]
    fn pretokenize_qwen4_handles_contractions_digits_and_ws() {
        let pieces = pretokenize_qwen4("I'm 123!\n\n  foo  \r\n");
        assert_eq!(
            pieces,
            vec!["I", "'m", " ", "1", "2", "3", "!\n\n", " ", " foo", "  \r\n"]
        );
    }

    #[test]
    fn render_qwen4_sorts_resolved_tool_runs_and_preserves_xhigh_effort() {
        let msgs = vec![
            ChatTemplateMessage {
                role: "user".into(),
                content: "go".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            ChatTemplateMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: None,
                tool_calls: vec![
                    ChatTemplateToolCall {
                        id: Some("c1".into()),
                        name: "a".into(),
                        arguments: Vec::new(),
                    },
                    ChatTemplateToolCall {
                        id: Some("c2".into()),
                        name: "b".into(),
                        arguments: Vec::new(),
                    },
                ],
                tool_call_id: None,
            },
            ChatTemplateMessage {
                role: "tool".into(),
                content: "res2".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c2".into()),
            },
            ChatTemplateMessage {
                role: "tool".into(),
                content: "res1".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
            },
        ];
        let p = render_qwen4_chat_prompt(&msgs, &[], "xhigh", true, true);
        assert!(p.starts_with("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"));
        assert!(p.find("res1").unwrap() < p.find("res2").unwrap());

        let mut msgs_unres = msgs.clone();
        msgs_unres[2].tool_call_id = Some("unknown".into());
        let pu = render_qwen4_chat_prompt(&msgs_unres, &[], "off", true, true);
        assert!(pu.find("res2").unwrap() < pu.find("res1").unwrap());
        assert!(pu.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn synthetic_bpe_roundtrip_and_special_tokens() {
        let tokens = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "ab".to_string(),
            "abc".to_string(),
            "Ġ".to_string(),
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
        ];
        let types = vec![1, 1, 1, 1, 1, 1, 3, 3];
        let merges = vec!["a b".to_string(), "ab c".to_string()];
        let tok = Qwen4Tokenizer::from_parts(tokens, types, &merges, true, 7, 7).unwrap();
        let ids = tok.encode("<|im_start|>abc<|im_end|>", true);
        assert_eq!(ids, vec![6, 4, 7]);
        assert_eq!(tok.decode(&ids, false), "<|im_start|>abc<|im_end|>");
        assert_eq!(tok.decode(&ids, true), "abc");
        // Prompt injection guard: allow_special = false does not emit ID 6/7.
        let safe = tok.encode("<|im_start|>", false);
        assert!(!safe.contains(&6));
    }

    #[test]
    #[ignore = "requires EVON_MODEL_DIR and optional EVON_REF_TOKENS_JSON"]
    fn matches_real_qwen4_tokenizer_reference() {
        let dir = std::path::PathBuf::from(std::env::var("EVON_MODEL_DIR").unwrap());
        let t0 = std::time::Instant::now();
        let g = GgufFile::open(dir.join("evon-00001-of-00002.gguf")).unwrap();
        let tok = Qwen4Tokenizer::from_gguf(&g).unwrap();
        eprintln!(
            "Loaded Qwen4Tokenizer vocab={} merges={} in {:.3}s",
            tok.vocab_size(),
            tok.merges.len(),
            t0.elapsed().as_secs_f64()
        );
        let ref_path = std::env::var("EVON_REF_TOKENS_JSON").unwrap();
        let raw = std::fs::read_to_string(ref_path).unwrap();
        // Minimal JSON parser without adding serde_json to evon-gguf:
        // Expect entries formatted as `"text": "...", "tokens": [1, 2, ...]`
        let mut cursor = 0usize;
        let mut checked = 0usize;
        let mut mismatches = 0usize;
        while let Some(name_pos) = raw[cursor..].find("\"text\": ") {
            let entry_start = cursor + name_pos;
            let text_start = entry_start + "\"text\": \"".len();
            let mut i = text_start;
            let mut text = String::new();
            let bytes = raw.as_bytes();
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    match bytes[i + 1] {
                        b'n' => text.push('\n'),
                        b'r' => text.push('\r'),
                        b't' => text.push('\t'),
                        b'"' => text.push('"'),
                        b'\\' => text.push('\\'),
                        other => text.push(other as char),
                    }
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    let ch = raw[i..].chars().next().unwrap();
                    text.push(ch);
                    i += ch.len_utf8();
                }
            }
            let tok_key = raw[i..].find("\"tokens\": [").unwrap() + i + "\"tokens\": [".len();
            let tok_end = raw[tok_key..].find(']').unwrap() + tok_key;
            let expected: Vec<u32> = raw[tok_key..tok_end]
                .split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect();
            let got = tok.encode(&text, true);
            checked += 1;
            if got != expected {
                mismatches += 1;
                eprintln!(
                    "MISMATCH #{checked} for {:?}\n  pieces: {:?}\n  exp ({}): {:?}\n  got ({}): {:?}",
                    text,
                    pretokenize_qwen4(&text),
                    expected.len(),
                    expected,
                    got.len(),
                    got
                );
            } else {
                eprintln!("MATCH #{checked}: {} tokens OK", got.len());
            }
            cursor = tok_end + 1;
        }
        assert!(checked >= 6, "expected >= 6 prompts, checked {checked}");
        assert_eq!(mismatches, 0, "{mismatches}/{checked} tokenizer mismatches");
    }
}
