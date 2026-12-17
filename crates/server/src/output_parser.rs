//! Incremental streaming output parser for reasoning (`<think>`) and tool calls.
//!
//! Clean-room state machine supporting both Hy4-flash (`<think:opensource>`,
//! `</think:opensource>`, `<tool_calls:opensource><tool_call:opensource>...`)
//! and standard/Qwen4 (`<think>`, `</think>`, `<tool_call>` XML or JSON).

use std::collections::HashMap;

use llm_tokenizer::ChatDialect;

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub enum OutputEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Debug)]
struct Hy4Tags {
    think_open: String,
    think_close: String,
    calls_open: String,
    calls_close: String,
    call_open: String,
    call_close: String,
    key_open: String,
    key_close: String,
    val_open: String,
    val_close: String,
}

impl Hy4Tags {
    fn new(suffix: &str) -> Self {
        Self {
            think_open: format!("<think{suffix}>"),
            think_close: format!("</think{suffix}>"),
            calls_open: format!("<tool_calls{suffix}>"),
            calls_close: format!("</tool_calls{suffix}>"),
            call_open: format!("<tool_call{suffix}>"),
            call_close: format!("</tool_call{suffix}>"),
            key_open: format!("<arg_key{suffix}>"),
            key_close: format!("</arg_key{suffix}>"),
            val_open: format!("<arg_value{suffix}>"),
            val_close: format!("</arg_value{suffix}>"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Hy4ToolBlock,
    StdToolCall,
}

/// Per-tool property schemas: `tool_name -> (param_name -> json_schema)`.
pub type ToolSchemas = HashMap<String, HashMap<String, serde_json::Value>>;

/// Extract `tool_name -> param_name -> schema` from OpenAI-shaped tool definitions.
pub fn extract_tool_schemas(tools: &[serde_json::Value]) -> ToolSchemas {
    let mut out = ToolSchemas::new();
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut props = HashMap::new();
        if let Some(map) = f
            .get("parameters")
            .or_else(|| f.get("input_schema"))
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in map {
                props.insert(k.clone(), v.clone());
            }
        }
        out.insert(name.to_string(), props);
    }
    out
}

const STD_THINK_OPEN_TAGS: &[&str] = &[
    "<think>",
    "<thought>",
    "<|thought|>",
    "<|begin_of_thought|>",
    "<|content_thinking|>",
];

const STD_THINK_CLOSE_TAGS: &[&str] = &[
    "</think>",
    "</thought>",
    "<|/thought|>",
    "</|thought|>",
    "<thought|>",
    "<|end_of_thought|>",
    "</content_thinking>",
    "<|content_end|>",
];

fn find_earliest<'a>(buf: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &tag in tags {
        if let Some(pos) = buf.find(tag) {
            let take = match best {
                None => true,
                Some((bp, bt)) => pos < bp || (pos == bp && tag.len() > bt.len()),
            };
            if take {
                best = Some((pos, tag));
            }
        }
    }
    best
}

pub struct OutputParser {
    dialect: ChatDialect,
    hy4: Option<Hy4Tags>,
    state: State,
    buf: String,
    trim_leading_newlines: bool,
    emitted_any_hy4_call_in_block: bool,
    schemas: ToolSchemas,
    next_call_idx: usize,
    call_id_prefix: String,
}

impl OutputParser {
    pub fn new(
        dialect: ChatDialect,
        starts_in_thinking: bool,
        schemas: ToolSchemas,
        call_id_prefix: String,
    ) -> Self {
        let hy4 = match &dialect {
            ChatDialect::Hy4Flash { suffix } => Some(Hy4Tags::new(suffix)),
            ChatDialect::Standard => None,
        };
        Self {
            dialect,
            hy4,
            state: if starts_in_thinking {
                State::Reasoning
            } else {
                State::Content
            },
            buf: String::new(),
            trim_leading_newlines: false,
            emitted_any_hy4_call_in_block: false,
            schemas,
            next_call_idx: 0,
            call_id_prefix,
        }
    }

    fn tool_block_open(&self) -> &str {
        match &self.hy4 {
            Some(t) => &t.calls_open,
            None => "<tool_call>",
        }
    }

    fn next_call_id(&mut self) -> String {
        let idx = self.next_call_idx;
        self.next_call_idx += 1;
        format!("call_{}_{}", self.call_id_prefix, idx)
    }

    /// Feed a newly decoded text delta and return all resolved output events.
    pub fn feed(&mut self, delta: &str) -> Vec<OutputEvent> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let progressed = match self.state {
                State::Reasoning => self.step_reasoning(&mut out),
                State::Content => self.step_content(&mut out),
                State::Hy4ToolBlock => self.step_hy4_tool_block(&mut out),
                State::StdToolCall => self.step_std_tool_call(&mut out),
            };
            if !progressed {
                break;
            }
        }
        out
    }

    /// Flush any buffered tail at end-of-generation.
    pub fn finish(&mut self) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        match self.state {
            State::Reasoning => {
                let s = std::mem::take(&mut self.buf);
                if !s.is_empty() {
                    out.push(OutputEvent::Reasoning(s));
                }
            }
            State::Content => {
                let mut s = std::mem::take(&mut self.buf);
                if self.trim_leading_newlines {
                    let trimmed = s.trim_start_matches(['\r', '\n']);
                    s = trimmed.to_string();
                    self.trim_leading_newlines = false;
                }
                if !s.is_empty() {
                    out.push(OutputEvent::Content(s));
                }
            }
            State::Hy4ToolBlock => {
                // Parse any complete calls still in the buffer.
                while self.state == State::Hy4ToolBlock && self.step_hy4_tool_block(&mut out) {}
                if self.state == State::Content {
                    let mut s = std::mem::take(&mut self.buf);
                    if self.trim_leading_newlines {
                        let trimmed = s.trim_start_matches(['\r', '\n']);
                        s = trimmed.to_string();
                        self.trim_leading_newlines = false;
                    }
                    if !s.is_empty() {
                        out.push(OutputEvent::Content(s));
                    }
                } else {
                    let tail = std::mem::take(&mut self.buf);
                    let trimmed = tail.trim();
                    let is_partial_close = self
                        .hy4
                        .as_ref()
                        .is_some_and(|t| t.calls_close.starts_with(trimmed));
                    if !trimmed.is_empty() && !is_partial_close {
                        let emitted = if self.emitted_any_hy4_call_in_block {
                            tail
                        } else if let Some(t) = &self.hy4 {
                            format!("{}{tail}", t.calls_open)
                        } else {
                            tail
                        };
                        out.push(OutputEvent::Content(emitted));
                    }
                }
            }
            State::StdToolCall => {
                // Incomplete `<tool_call>` without closing tag: emit as content rather than silently losing it.
                let tail = std::mem::take(&mut self.buf);
                if !tail.is_empty() {
                    out.push(OutputEvent::Content(format!("<tool_call>{tail}")));
                }
            }
        }
        out
    }

    fn step_reasoning(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        let tool_open = self.tool_block_open().to_string();
        let hy4_close = self.hy4.as_ref().map(|t| t.think_close.clone());
        let close_tags: Vec<&str> = match &hy4_close {
            Some(c) => vec![c.as_str()],
            None => STD_THINK_CLOSE_TAGS.to_vec(),
        };
        let close_hit = find_earliest(&self.buf, &close_tags);
        let tool_pos = self.buf.find(&tool_open);

        match (close_hit, tool_pos) {
            (Some((c, tag)), None) => {
                let tag_len = tag.len();
                if c > 0 {
                    out.push(OutputEvent::Reasoning(self.buf[..c].to_string()));
                }
                self.buf.drain(..c + tag_len);
                self.state = State::Content;
                self.trim_leading_newlines = true;
                true
            }
            (Some((c, tag)), Some(tp)) if c <= tp => {
                let tag_len = tag.len();
                if c > 0 {
                    out.push(OutputEvent::Reasoning(self.buf[..c].to_string()));
                }
                self.buf.drain(..c + tag_len);
                self.state = State::Content;
                self.trim_leading_newlines = true;
                true
            }
            (_, Some(tp)) => {
                if tp > 0 {
                    out.push(OutputEvent::Reasoning(self.buf[..tp].to_string()));
                }
                self.buf.drain(..tp + tool_open.len());
                self.state = if matches!(self.dialect, ChatDialect::Hy4Flash { .. }) {
                    self.emitted_any_hy4_call_in_block = false;
                    State::Hy4ToolBlock
                } else {
                    State::StdToolCall
                };
                true
            }
            (None, None) => {
                let mut candidates = close_tags;
                candidates.push(tool_open.as_str());
                let keep = hold_back(&self.buf, &candidates);
                let safe = self.buf.len() - keep;
                if safe > 0 {
                    out.push(OutputEvent::Reasoning(self.buf[..safe].to_string()));
                    self.buf.drain(..safe);
                }
                false
            }
        }
    }

    fn step_content(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        if self.trim_leading_newlines {
            let trimmed_len = self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
            if trimmed_len > 0 {
                self.buf.drain(..trimmed_len);
            }
            if !self.buf.is_empty() {
                self.trim_leading_newlines = false;
            } else {
                return false;
            }
        }

        let tool_open = self.tool_block_open().to_string();
        let hy4_open = self.hy4.as_ref().map(|t| t.think_open.clone());
        let open_tags: Vec<&str> = match &hy4_open {
            Some(o) => vec![o.as_str()],
            None => STD_THINK_OPEN_TAGS.to_vec(),
        };
        let think_hit = find_earliest(&self.buf, &open_tags);
        let tool_pos = self.buf.find(&tool_open);

        match (think_hit, tool_pos) {
            (Some((th, tag)), None) => {
                let tag_len = tag.len();
                if th > 0 {
                    out.push(OutputEvent::Content(self.buf[..th].to_string()));
                }
                self.buf.drain(..th + tag_len);
                self.state = State::Reasoning;
                true
            }
            (Some((th, tag)), Some(tp)) if th <= tp => {
                let tag_len = tag.len();
                if th > 0 {
                    out.push(OutputEvent::Content(self.buf[..th].to_string()));
                }
                self.buf.drain(..th + tag_len);
                self.state = State::Reasoning;
                true
            }
            (_, Some(tp)) => {
                if tp > 0 {
                    out.push(OutputEvent::Content(self.buf[..tp].to_string()));
                }
                self.buf.drain(..tp + tool_open.len());
                self.state = if matches!(self.dialect, ChatDialect::Hy4Flash { .. }) {
                    self.emitted_any_hy4_call_in_block = false;
                    State::Hy4ToolBlock
                } else {
                    State::StdToolCall
                };
                true
            }
            (None, None) => {
                let mut candidates = open_tags;
                candidates.push(tool_open.as_str());
                let keep = hold_back(&self.buf, &candidates);
                let safe = self.buf.len() - keep;
                if safe > 0 {
                    out.push(OutputEvent::Content(self.buf[..safe].to_string()));
                    self.buf.drain(..safe);
                }
                false
            }
        }
    }

    fn step_hy4_tool_block(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        let Some(t) = self.hy4.clone() else {
            self.state = State::Content;
            return true;
        };
        let trimmed_start = self.buf.len() - self.buf.trim_start().len();
        if trimmed_start > 0 {
            self.buf.drain(..trimmed_start);
        }
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(&t.calls_close) {
            self.buf.drain(..t.calls_close.len());
            self.state = State::Content;
            self.trim_leading_newlines = true;
            return true;
        }
        if self.buf.starts_with(&t.call_open) {
            // Wait until the matching `</tool_call...>` (or block close) arrives.
            let body_start = t.call_open.len();
            if let Some(rel_end) = self.buf[body_start..].find(&t.call_close) {
                let body = self.buf[body_start..body_start + rel_end].to_string();
                self.buf.drain(..body_start + rel_end + t.call_close.len());
                if let Some((name, arguments)) = self.parse_hy4_single_call(&body, &t) {
                    let id = self.next_call_id();
                    self.emitted_any_hy4_call_in_block = true;
                    out.push(OutputEvent::ToolCall(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    }));
                } else {
                    out.push(OutputEvent::Content(format!(
                        "{}{body}{}",
                        t.call_open, t.call_close
                    )));
                }
                return true;
            }
            if let Some(rel_end) = self.buf[body_start..].find(&t.calls_close) {
                let body = self.buf[body_start..body_start + rel_end].to_string();
                self.buf.drain(..body_start + rel_end + t.calls_close.len());
                if let Some((name, arguments)) = self.parse_hy4_single_call(&body, &t) {
                    let id = self.next_call_id();
                    self.emitted_any_hy4_call_in_block = true;
                    out.push(OutputEvent::ToolCall(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    }));
                } else {
                    out.push(OutputEvent::Content(format!("{}{body}", t.call_open)));
                }
                self.state = State::Content;
                self.trim_leading_newlines = true;
                return true;
            }
            return false;
        }
        // Still accumulating prefix of `<tool_call...>` or `</tool_calls...>`?
        if t.call_open.starts_with(self.buf.as_str())
            || t.calls_close.starts_with(self.buf.as_str())
        {
            return false;
        }
        // Unexpected text inside tool block: skip to next tag if already complete,
        // otherwise keep accumulating so chunk-split tags stay chunk-invariant.
        let next_call = self.buf.find(&t.call_open);
        let next_end = self.buf.find(&t.calls_close);
        match (next_call, next_end) {
            (Some(c), None) => {
                self.buf.drain(..c);
                true
            }
            (Some(c), Some(ep)) if c <= ep => {
                self.buf.drain(..c);
                true
            }
            (_, Some(e)) => {
                self.buf.drain(..e + t.calls_close.len());
                self.state = State::Content;
                self.trim_leading_newlines = true;
                true
            }
            (None, None) => false,
        }
    }

    fn parse_hy4_single_call(
        &self,
        body: &str,
        t: &Hy4Tags,
    ) -> Option<(String, serde_json::Value)> {
        let (name_part, mut rest) = match body.find(&t.key_open) {
            Some(pos) => (&body[..pos], &body[pos..]),
            None => (body, ""),
        };
        let name = name_part.trim().to_string();
        if name.is_empty() {
            return None;
        }
        let mut args = serde_json::Map::new();
        while let Some(ks) = rest.find(&t.key_open) {
            let after_ks = &rest[ks + t.key_open.len()..];
            let Some(ke) = after_ks.find(&t.key_close) else {
                break;
            };
            let key = after_ks[..ke].trim().to_string();
            let after_ke = &after_ks[ke + t.key_close.len()..];
            let Some(vs) = after_ke.find(&t.val_open) else {
                rest = after_ke;
                continue;
            };
            let after_vs = &after_ke[vs + t.val_open.len()..];
            let Some(ve) = after_vs.find(&t.val_close) else {
                break;
            };
            let raw_val = &after_vs[..ve];
            let val = self.decode_param(&name, &key, raw_val);
            args.insert(key, val);
            rest = &after_vs[ve + t.val_close.len()..];
        }
        Some((name, serde_json::Value::Object(args)))
    }

    fn step_std_tool_call(&mut self, out: &mut Vec<OutputEvent>) -> bool {
        const CLOSE: &str = "</tool_call>";
        let Some(end) = self.buf.find(CLOSE) else {
            return false;
        };
        let body = self.buf[..end].to_string();
        self.buf.drain(..end + CLOSE.len());
        self.state = State::Content;
        self.trim_leading_newlines = true;
        if let Some((name, arguments)) = self.parse_std_single_call(&body) {
            let id = self.next_call_id();
            out.push(OutputEvent::ToolCall(ParsedToolCall {
                id,
                name,
                arguments,
            }));
        } else {
            out.push(OutputEvent::Content(format!(
                "<tool_call>{body}</tool_call>"
            )));
        }
        true
    }

    fn parse_std_single_call(&self, body: &str) -> Option<(String, serde_json::Value)> {
        let trimmed = body.trim();
        // 1) Qwen4 XML syntax: `<function=NAME><parameter=K>V</parameter>...</function>`
        if let Some(fpos) = trimmed.find("<function=") {
            let after_eq = &trimmed[fpos + "<function=".len()..];
            let gt = after_eq.find('>')?;
            let name = after_eq[..gt].trim().to_string();
            if name.is_empty() {
                return None;
            }
            let inner = &after_eq[gt + 1..];
            let inner = match inner.rfind("</function>") {
                Some(e) => &inner[..e],
                None => inner,
            };
            let mut args = serde_json::Map::new();
            let mut rest = inner;
            while let Some(ppos) = rest.find("<parameter=") {
                let after_peq = &rest[ppos + "<parameter=".len()..];
                let Some(pgt) = after_peq.find('>') else {
                    break;
                };
                let key = after_peq[..pgt].trim().to_string();
                let after_pgt = &after_peq[pgt + 1..];
                let Some(pend) = after_pgt.find("</parameter>") else {
                    break;
                };
                let raw = after_pgt[..pend]
                    .strip_prefix('\n')
                    .unwrap_or(&after_pgt[..pend]);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                let val = self.decode_param(&name, &key, raw);
                args.insert(key, val);
                rest = &after_pgt[pend + "</parameter>".len()..];
            }
            return Some((name, serde_json::Value::Object(args)));
        }
        // 2) JSON syntax: `{"name": "...", "arguments": {...}}`
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let name = v.get("name").and_then(|n| n.as_str())?.trim().to_string();
            if name.is_empty() {
                return None;
            }
            let arguments = match v.get("arguments") {
                Some(serde_json::Value::String(s)) => serde_json::from_str(s)
                    .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::new())),
                Some(other) => other.clone(),
                None => serde_json::Value::Object(serde_json::Map::new()),
            };
            return Some((name, arguments));
        }
        None
    }

    fn decode_param(&self, tool_name: &str, key: &str, raw: &str) -> serde_json::Value {
        let schema = self.schemas.get(tool_name).and_then(|m| m.get(key));
        let force_string = schema
            .and_then(|s| s.get("type"))
            .and_then(|t| t.as_str())
            .is_some_and(|t| t == "string");
        if force_string {
            return serde_json::Value::String(raw.to_string());
        }
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                return v;
            }
        }
        serde_json::Value::String(raw.to_string())
    }
}

/// Length in bytes of the longest trailing suffix of `buf` that is a proper
/// prefix of any tag in `tags`. Always returns a UTF-8 char boundary offset
/// relative to the end of `buf` (`buf.len() - ret` is a valid char boundary).
fn hold_back(buf: &str, tags: &[&str]) -> usize {
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    if max_tag <= 1 || buf.is_empty() {
        return 0;
    }
    let start_limit = buf.len().saturating_sub(max_tag - 1);
    // Find first char boundary >= start_limit
    let mut i = start_limit;
    while i < buf.len() && !buf.is_char_boundary(i) {
        i += 1;
    }
    while i < buf.len() {
        let suffix = &buf[i..];
        if tags.iter().any(|t| t.starts_with(suffix)) {
            return suffix.len();
        }
        // Advance by one UTF-8 char
        let ch_len = suffix.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        i += ch_len;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hy4_splits_reasoning_and_content_across_arbitrary_chunks() {
        let full = "The user asks for 2+2.\n2+2 = 4.</think:opensource>\n\nThe answer is 4.";
        for chunk_sz in [1usize, 2, 3, 5, 7, 13, 64] {
            let mut parser = OutputParser::new(
                ChatDialect::Hy4Flash {
                    suffix: ":opensource".into(),
                },
                true,
                ToolSchemas::new(),
                "1".into(),
            );
            let mut reasoning = String::new();
            let mut content = String::new();
            let chars: Vec<char> = full.chars().collect();
            for c in chars.chunks(chunk_sz) {
                let s: String = c.iter().collect();
                for ev in parser.feed(&s) {
                    match ev {
                        OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                        OutputEvent::Content(t) => content.push_str(&t),
                        OutputEvent::ToolCall(_) => panic!("unexpected tool call"),
                    }
                }
            }
            for ev in parser.finish() {
                match ev {
                    OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                    OutputEvent::Content(t) => content.push_str(&t),
                    OutputEvent::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
            assert_eq!(
                reasoning, "The user asks for 2+2.\n2+2 = 4.",
                "chunk={chunk_sz}"
            );
            assert_eq!(content, "The answer is 4.", "chunk={chunk_sz}");
        }
    }

    #[test]
    fn hy4_parses_multiple_tool_calls_with_schema() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        })];
        let schemas = extract_tool_schemas(&tools);
        let full = "Let me check.</think:opensource>Checking now.<tool_calls:opensource>\
<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource>\
<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource>\
<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>12345</arg_value:opensource></tool_call:opensource>\
</tool_calls:opensource>";
        let mut parser = OutputParser::new(
            ChatDialect::Hy4Flash {
                suffix: ":opensource".into(),
            },
            true,
            schemas,
            "9".into(),
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in full.chars() {
            let mut s = [0u8; 4];
            let slice = ch.encode_utf8(&mut s);
            for ev in parser.feed(slice) {
                match ev {
                    OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                    OutputEvent::Content(t) => content.push_str(&t),
                    OutputEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                OutputEvent::Content(t) => content.push_str(&t),
                OutputEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(reasoning, "Let me check.");
        assert_eq!(content, "Checking now.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments,
            serde_json::json!({"city": "Tokyo", "days": 3})
        );
        // `city` has schema type "string", so "12345" stays a string!
        assert_eq!(calls[1].arguments, serde_json::json!({"city": "12345"}));
    }

    #[test]
    fn qwen4_standard_reasoning_and_xml_tool_call() {
        let full = "thinking in 日本語</think>\n<tool_call>\n<function=search>\n<parameter=query>\nRust async\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>";
        let mut parser =
            OutputParser::new(ChatDialect::Standard, true, ToolSchemas::new(), "2".into());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in full.chars() {
            let mut s = [0u8; 4];
            for ev in parser.feed(ch.encode_utf8(&mut s)) {
                match ev {
                    OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                    OutputEvent::Content(t) => content.push_str(&t),
                    OutputEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                OutputEvent::Content(t) => content.push_str(&t),
                OutputEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(reasoning, "thinking in 日本語");
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments,
            serde_json::json!({"query": "Rust async", "limit": 5})
        );
    }

    #[test]
    fn no_think_mode_streams_directly_to_content() {
        let mut parser = OutputParser::new(
            ChatDialect::Hy4Flash {
                suffix: ":opensource".into(),
            },
            false,
            ToolSchemas::new(),
            "3".into(),
        );
        let evs = parser.feed("Paris is the capital of France.");
        assert_eq!(
            evs,
            vec![OutputEvent::Content(
                "Paris is the capital of France.".into()
            )]
        );
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn standard_thought_tags_and_hy4_chunk_split_invariance() {
        for (open, close) in [("<thought>", "</thought>"), ("<|thought|>", "<|/thought|>")] {
            let full = format!("{open}step 1{close}final answer");
            let mut p =
                OutputParser::new(ChatDialect::Standard, false, ToolSchemas::new(), "t".into());
            let mut r = String::new();
            let mut c = String::new();
            for ch in full.chars() {
                let mut buf = [0u8; 4];
                for ev in p.feed(ch.encode_utf8(&mut buf)) {
                    match ev {
                        OutputEvent::Reasoning(s) => r.push_str(&s),
                        OutputEvent::Content(s) => c.push_str(&s),
                        OutputEvent::ToolCall(_) => panic!("unexpected tool call"),
                    }
                }
            }
            for ev in p.finish() {
                match ev {
                    OutputEvent::Reasoning(s) => r.push_str(&s),
                    OutputEvent::Content(s) => c.push_str(&s),
                    OutputEvent::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
            assert_eq!(r, "step 1", "tags {open}/{close}");
            assert_eq!(c, "final answer", "tags {open}/{close}");
        }

        // Hy4 tool block with separator text between calls: 1-byte chunks must equal single chunk.
        let hy4_text = "<tool_calls:opensource>, <tool_call:opensource>ping<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource></tool_calls:opensource>tail";
        let run = |chunk_bytes: usize| {
            let mut p = OutputParser::new(
                ChatDialect::Hy4Flash {
                    suffix: ":opensource".into(),
                },
                false,
                ToolSchemas::new(),
                "h".into(),
            );
            let mut evs = Vec::new();
            let mut i = 0;
            while i < hy4_text.len() {
                let end = (i + chunk_bytes).min(hy4_text.len());
                evs.extend(p.feed(&hy4_text[i..end]));
                i = end;
            }
            evs.extend(p.finish());
            let mut content = String::new();
            let mut calls = Vec::new();
            for ev in evs {
                match ev {
                    OutputEvent::Content(s) => content.push_str(&s),
                    OutputEvent::ToolCall(tc) => calls.push((tc.name, tc.arguments)),
                    OutputEvent::Reasoning(_) => {}
                }
            }
            (content, calls)
        };
        let whole = run(hy4_text.len());
        let byte_by_byte = run(1);
        assert_eq!(byte_by_byte, whole);
        assert_eq!(whole.0, "tail");
        assert_eq!(whole.1.len(), 1);
        assert_eq!(whole.1[0].0, "ping");
    }
}
