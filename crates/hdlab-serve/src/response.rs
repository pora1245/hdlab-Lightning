use super::*;

fn parse_glimmer_recipient(hdr: &str) -> Option<&str> {
    let idx = hdr.rfind("to=")?;
    let rest = &hdr[idx + 3..];
    let recip = rest.split_whitespace().next().unwrap_or("");
    (!recip.is_empty()).then_some(recip)
}

// @card model_muse_glimmer15
fn is_incomplete_glimmer_header(text: &str) -> bool {
    let s = text.trim_start();
    !s.is_empty()
        && (s.starts_with("<|start|>")
            || "<|start|>".starts_with(s)
            || s.starts_with("to=")
            || "to=".starts_with(s))
}

fn trailing_incomplete_glimmer_end(text: &str) -> Option<usize> {
    let start = text.rfind("<|")?;
    let tail = &text[start..];
    (("<|eom|>".starts_with(tail) && tail.len() < "<|eom|>".len())
        || ("<|eot|>".starts_with(tail) && tail.len() < "<|eot|>".len()))
    .then_some(start)
}

const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
const ATEM_CALLS_CLOSE: &str = "</atem:function_calls>";
const GLIMMER_USER_ATEM_MAX_LEADING_WS: usize = 64;
const GLIMMER_USER_ATEM_BUFFER_LIMIT: usize = 65_536;

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum GlimmerUserAtem {
    #[default]
    TurnStart,
    Buffering,
    PlainText,
}

enum StandaloneAtem<'a> {
    ToolCalls(Vec<(String, String)>),
    TruncatedProtocol,
    PlainText,
    #[allow(dead_code)]
    _Marker(std::marker::PhantomData<&'a ()>),
}

fn inspect_standalone_user_atem<'a>(r: &Prepared, chunk: &'a str) -> StandaloneAtem<'a> {
    let leading_ws = chunk.len() - chunk.trim_start().len();
    if chunk.len() > GLIMMER_USER_ATEM_BUFFER_LIMIT
        || leading_ws > GLIMMER_USER_ATEM_MAX_LEADING_WS
    {
        return StandaloneAtem::PlainText;
    }
    let trimmed = chunk.trim();
    if trimmed.is_empty() {
        return StandaloneAtem::PlainText;
    }
    if !trimmed.starts_with(ATEM_CALLS_OPEN) {
        // Truncated opening tag (e.g. `<atem:function_cal`) at turn flush.
        if trimmed.starts_with("<atem:") && ATEM_CALLS_OPEN.starts_with(trimmed) {
            return StandaloneAtem::TruncatedProtocol;
        }
        return StandaloneAtem::PlainText;
    }
    let mut cursor = 0usize;
    let mut all_calls = Vec::new();
    while cursor < trimmed.len() {
        let rest = trimmed[cursor..].trim_start();
        if rest.is_empty() {
            break;
        }
        let consumed = trimmed.len() - cursor - rest.len();
        cursor += consumed;
        if !rest.starts_with(ATEM_CALLS_OPEN) {
            // If we already parsed valid declared tool call(s) and hit a truncated
            // opening of a subsequent ATEM block at max_tokens flush, preserve the
            // parsed call(s) and suppress the trailing partial tag instead of leaking XML.
            if !all_calls.is_empty()
                && rest.starts_with("<atem:")
                && ATEM_CALLS_OPEN.starts_with(rest)
            {
                return StandaloneAtem::ToolCalls(all_calls);
            }
            // Trailing prose after an ATEM block means this is not a standalone tool call.
            return StandaloneAtem::PlainText;
        }
        let body_start = ATEM_CALLS_OPEN.len();
        let Some(rel_close) = rest[body_start..].find(ATEM_CALLS_CLOSE) else {
            // Unclosed `<atem:function_calls>` at max_tokens flush.
            // Only suppress if it is not an explicit undeclared example.
            if let Some(inv) = rest.find("<atem:invoke name=\"") {
                let after = &rest[inv + "<atem:invoke name=\"".len()..];
                if let Some(q) = after.find('"')
                    && !r.tool_properties.contains_key(&after[..q])
                {
                    return StandaloneAtem::PlainText;
                }
            }
            return if all_calls.is_empty() {
                StandaloneAtem::TruncatedProtocol
            } else {
                StandaloneAtem::ToolCalls(all_calls)
            };
        };
        let block_end = body_start + rel_close + ATEM_CALLS_CLOSE.len();
        let block = &rest[..block_end];
        let (parsed, malformed) = parse_atem_blocks(r, block);
        if parsed.is_empty()
            || !malformed.is_empty()
            || !parsed
                .iter()
                .all(|(name, _)| r.tool_properties.contains_key(name))
        {
            return StandaloneAtem::PlainText;
        }
        all_calls.extend(parsed);
        cursor += block_end;
    }
    if all_calls.is_empty() {
        StandaloneAtem::PlainText
    } else {
        StandaloneAtem::ToolCalls(all_calls)
    }
}

fn parse_atem_blocks(r: &Prepared, src: &str) -> (Vec<(String, String)>, Vec<(usize, usize)>) {
    let mut calls = Vec::new();
    let mut malformed = Vec::new();
    let mut scan = src;
    while let Some(inv) = scan.find("<atem:invoke name=\"") {
        let base = src.len() - scan.len();
        let inv_abs = base + inv;
        let rest = &scan[inv + "<atem:invoke name=\"".len()..];
        let Some(q) = rest.find('"') else {
            malformed.push((inv_abs, src.len()));
            scan = "";
            break;
        };
        let name = rest[..q].to_owned();
        let after_name = &rest[q..];
        let Some(inv_gt) = after_name.find('>') else {
            malformed.push((inv_abs, src.len()));
            scan = "";
            break;
        };
        let body_start = &after_name[inv_gt + 1..];
        // Require closing </atem:invoke> so truncated tool calls are not emitted with partial args.
        let Some(inv_end) = body_start.find("</atem:invoke>") else {
            malformed.push((inv_abs, src.len()));
            scan = "";
            break;
        };
        let body = &body_start[..inv_end];
        let props = r.tool_properties.get(&name);
        let mut map = serde_json::Map::new();
        let mut cur = body;
        let mut valid = true;
        while let Some(ps) = cur.find("<atem:parameter name=\"") {
            let after = &cur[ps + "<atem:parameter name=\"".len()..];
            let Some(pq) = after.find('"') else {
                valid = false;
                break;
            };
            let key = after[..pq].to_owned();
            let Some(rel_gt) = after[pq..].find('>') else {
                valid = false;
                break;
            };
            let val_start = &after[pq + rel_gt + 1..];
            let Some(pe) = val_start.find("</atem:parameter>") else {
                valid = false;
                break;
            };
            let raw_val = &val_start[..pe];
            let prefers_string = props
                .and_then(|p| p.get(&key))
                .is_some_and(|schema| schema_prefers_string(schema, raw_val));
            let val = if prefers_string {
                Value::String(raw_val.to_owned())
            } else {
                match serde_json::from_str::<Value>(raw_val.trim()) {
                    Ok(
                        v @ (Value::Object(_)
                        | Value::Array(_)
                        | Value::Number(_)
                        | Value::Bool(_)
                        | Value::Null),
                    ) => v,
                    _ => Value::String(raw_val.to_owned()),
                }
            };
            map.insert(key, val);
            cur = &val_start[pe + "</atem:parameter>".len()..];
        }
        let next_scan = &body_start[inv_end + "</atem:invoke>".len()..];
        let inv_close_abs = src.len() - next_scan.len();
        if valid && !name.is_empty() {
            calls.push((name, Value::Object(map).to_string()));
        } else {
            malformed.push((inv_abs, inv_close_abs));
        }
        scan = next_scan;
    }
    let mut rem = scan.trim_start();
    if let Some(after_close) = rem.strip_prefix("</atem:function_calls>") {
        rem = after_close.trim_start();
    }
    if !rem.trim().is_empty() {
        let abs = src.len() - rem.len();
        malformed.push((abs, src.len()));
    }
    (calls, malformed)
}
// @end

use axum::response::sse::{Event, Sse};
use futures::Stream;
use hdlab_core::grammar::{IncrementalDecoder, Vocabulary};
use hdlab_core::sampling::{Draw, allowed, sample_counted};
use hdlab_core::scheduler::TokenRecyclingState;
use request::Prepared;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{collections::VecDeque, convert::Infallible};

struct HostDraft {
    state: TokenRecyclingState,
    confidence: f32,
}
#[derive(Default)]
struct DecodeLease {
    cancelled: AtomicBool,
    finished: Mutex<bool>,
}

pub(super) fn pipe_restore(setting: Option<&str>) -> bool {
    setting != Some("0")
}

#[derive(Default)]
struct PipeLease {
    remaining: u32,
}

impl PipeLease {
    fn new(remaining: u32, has_drafter: bool) -> Self {
        Self {
            remaining: if has_drafter {
                remaining.min(64)
            } else {
                remaining
            },
        }
    }

    fn active(&self) -> bool {
        self.remaining > 0
    }

    fn claimed(&mut self) {
        self.remaining = self.remaining.saturating_sub(1);
    }
}

fn allow_pipe(draft: Option<(bool, hdlab_worker::DraftGate)>, active: u32) -> bool {
    draft.is_none_or(|(restore, gate)| restore && gate.enabled() && gate.bypass_draft(active))
}

fn token_bytes(vocab: &Vocabulary, id: u32) -> &[u8] {
    let raw = vocab.bytes.get(id as usize).map_or(&[][..], Vec::as_slice);
    raw.strip_prefix(&[0xff]).unwrap_or(raw)
}

fn completion_label(b: &[u8]) -> String {
    use std::fmt::Write;
    if let Ok(s) = std::str::from_utf8(b) {
        return s.to_owned();
    }
    let mut label = String::from("bytes:");
    for byte in b {
        write!(label, "\\x{byte:02x}").unwrap();
    }
    label
}

struct QueuedDraw {
    draw: Option<Draw>,
    span: usize,
}

#[derive(Default)]
struct OutputState {
    raw_len: usize,
    draws: VecDeque<QueuedDraw>,
    pending_draws: Vec<Draw>,
    in_reasoning: bool,
    think_buf: String,
    reasoning: String,
    in_tool_call: bool,
    // @card model_deepseek_v41_flash
    dsml: crate::deepseek::CallScanner,
    // @end
    strip_leading_newlines: bool,
    tool_buf: String,
    parsed_tools: Vec<(String, String)>,
    visible_content: String,
    visible: usize,
    // @card model_muse_glimmer15
    glimmer_buf: String,
    glimmer_channel: u8, // 0=header, 1=self(reasoning), 2=user/commentary(content), 3=tool
    glimmer_turn_start: usize,
    glimmer_is_user_channel: bool,
    glimmer_user_atem: GlimmerUserAtem,
    // @end
    suppressed_ranges: VecDeque<(usize, usize)>,
}
impl OutputState {
    // @card model_muse_glimmer15
    fn suppress_range(&mut self, start: usize, end: usize) {
        if start < end {
            self.suppressed_ranges.push_back((start, end));
        }
    }
    // @end

    fn record_decoded(&mut self, vocab: &Vocabulary, draw: Option<Draw>, decoded: &str) {
        let mut special_span = 0usize;
        if let Some(draw) = draw {
            if vocab.is_suppressed_special(draw.token) {
                if !decoded.is_empty() {
                    special_span = if self.pending_draws.is_empty() {
                        decoded.len()
                    } else {
                        let tb = token_bytes(vocab, draw.token);
                        // @card model_muse_glimmer15
                        let tag_bytes = vocab
                            .glimmer_control_tag(draw.token)
                            .map(str::as_bytes)
                            .unwrap_or(tb);
                        // @end let tag_bytes = tb;
                        if !tag_bytes.is_empty() && decoded.as_bytes().ends_with(tag_bytes) {
                            tag_bytes.len()
                        } else if !tb.is_empty() && decoded.as_bytes().ends_with(tb) {
                            tb.len()
                        } else {
                            0
                        }
                    };
                }
            } else {
                self.pending_draws.push(draw);
            }
        }
        let prefix_len = decoded.len() - special_span;
        if (prefix_len > 0 || special_span > 0) && !self.pending_draws.is_empty() {
            // Preserve raw spans from the right. The first draw absorbs any
            // difference caused by decoder replacement or normalization.
            let start = self.draws.len();
            self.draws.extend(self.pending_draws.drain(..).map(|draw| QueuedDraw {
                draw: Some(draw),
                span: 0,
            }));
            let mut remaining = prefix_len;
            for queued in self.draws.iter_mut().skip(start + 1).rev() {
                let len = token_bytes(vocab, queued.draw.as_ref().unwrap().token).len();
                if len <= remaining {
                    queued.span = len;
                    remaining -= len;
                }
            }
            self.draws[start].span = remaining;
        }
        if special_span > 0 {
            self.draws.push_back(QueuedDraw {
                draw: None,
                span: special_span,
            });
        }
    }

    fn logs(&mut self, r: &Prepared, vocab: &Vocabulary, length: usize) -> Value {
        if r.sampler.logprobs_requested == 0 {
            return Value::Null;
        }
        let bytes = |id| token_bytes(vocab, id);
        let label = |id: u32| String::from_utf8_lossy(bytes(id)).into_owned();
        let end = self.visible + length;
        let mut scores = Vec::new();
        let mut offsets = Vec::new();
        while self.visible < end {
            let Some(queued) = self.draws.front() else {
                break;
            };
            // A pending stop prefix can still suppress the rest of this token.
            if queued.span > end - self.visible {
                break;
            }
            let offset = self.visible;
            let next = offset + queued.span;
            self.visible = next;
            let draw = self.draws.pop_front().unwrap().draw;
            while self
                .suppressed_ranges
                .front()
                .is_some_and(|&(_, sup_end)| sup_end <= offset)
            {
                self.suppressed_ranges.pop_front();
            }
            let suppressed = self.suppressed_ranges.front().is_some_and(
                |&(sup_start, sup_end)| {
                    (offset < sup_end && next > sup_start)
                        || (offset == next && offset >= sup_start && offset < sup_end)
                },
            );
            if !suppressed && let Some(draw) = draw {
                offsets.push(offset);
                scores.push(draw);
            }
        }
        if r.chat {
            let content:Vec<_>=scores.iter().map(|d|{
                let top:Vec<_>=d.top.iter().map(|&(id,p)|json!({"token":label(id),"bytes":bytes(id),"logprob":p})).collect();
                json!({"token":label(d.token),"bytes":bytes(d.token),"logprob":d.logprob,"top_logprobs":top})
            }).collect();
            json!({"content":content})
        } else {
            let top: Vec<_> = scores
                .iter()
                .map(|d| {
                    let mut map = serde_json::Map::new();
                    for &(id, p) in &d.top {
                        let mut key = completion_label(bytes(id));
                        while map.contains_key(&key) {
                            key = format!("token_id:{id}:{key}");
                        }
                        map.insert(key, json!(p));
                    }
                    map
                })
                .collect();
            json!({"tokens":scores.iter().map(|d|completion_label(bytes(d.token))).collect::<Vec<_>>(),
                "token_logprobs":scores.iter().map(|d|d.logprob).collect::<Vec<_>>(),"top_logprobs":top,
                "text_offset":offsets})
        }
    }
    fn plain_logs(&mut self, r: &Prepared, vocab: &Vocabulary, piece: &str) -> Value {
        self.raw_len += piece.len();
        self.logs(r, vocab, self.raw_len.saturating_sub(self.visible))
    }

    // @card model_gemma4
    fn process_gemma4_text(&mut self, raw: &str, flush: bool) -> Vec<(Value, usize)> {
        self.think_buf.push_str(raw);
        let mut out = Vec::new();
        while !self.think_buf.is_empty() {
            const OPEN: &str = "<|channel>thought\n";
            const CLOSE: &str = "<channel|>";
            let markers: &[&str] = if self.in_reasoning {
                &[CLOSE]
            } else {
                &[OPEN, CLOSE]
            };
            let found = markers
                .iter()
                .filter_map(|&m| self.think_buf.find(m).map(|i| (i, m)))
                .min();
            let cut = found.map(|(i, _)| i).unwrap_or_else(|| {
                let keep = if flush {
                    0
                } else {
                    (1..OPEN.len())
                        .rev()
                        .find(|&n| {
                            markers
                                .iter()
                                .any(|m| n < m.len() && self.think_buf.ends_with(&m[..n]))
                        })
                        .unwrap_or(0)
                };
                self.think_buf.len() - keep
            });
            if cut > 0 {
                let chunk: String = self.think_buf.drain(..cut).collect();
                let delta = if self.in_reasoning {
                    self.reasoning.push_str(&chunk);
                    json!({"reasoning_content":chunk})
                } else {
                    self.visible_content.push_str(&chunk);
                    json!({"content":chunk})
                };
                out.push((delta, self.raw_len - self.think_buf.len()));
            }
            let Some((_, marker)) = found else { break };
            self.think_buf.drain(..marker.len());
            self.in_reasoning = marker == OPEN;
        }
        out
    }
    // @end
    // @card model_muse_glimmer15
    fn process_glimmer_text(
        &mut self,
        r: &Prepared,
        id: u64,
        raw: &str,
        flush_end: bool,
    ) -> Vec<(Value, usize)> {
        let mut deltas = Vec::new();
        self.glimmer_buf.push_str(raw);
        loop {
            if self.glimmer_channel == 0 {
                if let Some(mpos) = self.glimmer_buf.find("<|message|>") {
                    let hdr = self.glimmer_buf[..mpos].to_owned();
                    let rest = self.glimmer_buf[mpos + "<|message|>".len()..].to_owned();
                    self.glimmer_buf = rest;
                    let recip = parse_glimmer_recipient(&hdr);
                    self.glimmer_channel = match recip {
                        Some("self") => 1,
                        Some("user") | Some("commentary") | None => 2,
                        Some(_) => 3,
                    };
                    self.glimmer_is_user_channel = recip == Some("user");
                    self.glimmer_user_atem = GlimmerUserAtem::TurnStart;
                    continue;
                }
                if flush_end && !self.glimmer_buf.is_empty() {
                    let text = std::mem::take(&mut self.glimmer_buf);
                    // Do not leak truncated protocol headers (e.g. " to", "<|sta",
                    // "<|start|>assistant to=se") into visible content when generation
                    // hits max_tokens mid-header.
                    if !is_incomplete_glimmer_header(&text) {
                        self.visible_content.push_str(&text);
                        deltas.push((json!({"content": text}), self.raw_len));
                    } else {
                        self.suppress_range(self.glimmer_turn_start, self.raw_len);
                    }
                }
                break;
            }
            let eom_pos = self.glimmer_buf.find("<|eom|>");
            let eot_pos = self.glimmer_buf.find("<|eot|>");
            let end = match (eom_pos, eot_pos) {
                (Some(a), Some(b)) => Some((a.min(b), 7usize)),
                (Some(a), None) => Some((a, 7usize)),
                (None, Some(b)) => Some((b, 7usize)),
                (None, None) => None,
            };
            let chunk_start = self.raw_len.saturating_sub(self.glimmer_buf.len());
            let mut trailing_end_suppress: Option<(usize, usize)> = None;
            let (chunk, closed) = if let Some((pos, elen)) = end {
                let c = self.glimmer_buf[..pos].to_owned();
                let rest = self.glimmer_buf[pos + elen..].to_owned();
                self.glimmer_buf = rest;
                (c, true)
            } else if flush_end {
                let mut c = std::mem::take(&mut self.glimmer_buf);
                // Strip any trailing incomplete closing delimiter (`<|`, `<|e`, `<|eo`,
                // `<|eom`, `<|eom|`, `<|eot`, `<|eot|`) when max_tokens truncates mid-tag,
                // while leaving ordinary `<` (e.g. `x < y`) untouched. Defer queuing its
                // suppression range until after chunk body ranges so `suppressed_ranges`
                // stays monotonically ordered.
                if let Some(pos) = trailing_incomplete_glimmer_end(&c) {
                    trailing_end_suppress = Some((chunk_start + pos, self.raw_len));
                    c.truncate(pos);
                }
                (c, true)
            } else if self.glimmer_channel == 3 {
                break; // wait for closing tag on tool call
            } else {
                if self.glimmer_channel == 2
                    && r.auto_tools
                    && self.glimmer_is_user_channel
                    && self.glimmer_user_atem != GlimmerUserAtem::PlainText
                {
                    match self.glimmer_user_atem {
                        GlimmerUserAtem::TurnStart => {
                            let trimmed = self.glimmer_buf.trim_start();
                            if trimmed.is_empty() {
                                if self.glimmer_buf.len() <= GLIMMER_USER_ATEM_MAX_LEADING_WS {
                                    break;
                                }
                                self.glimmer_user_atem = GlimmerUserAtem::PlainText;
                            } else if trimmed.starts_with(ATEM_CALLS_OPEN) {
                                self.glimmer_user_atem = GlimmerUserAtem::Buffering;
                                break;
                            } else if ATEM_CALLS_OPEN.starts_with(trimmed) {
                                break;
                            } else {
                                self.glimmer_user_atem = GlimmerUserAtem::PlainText;
                            }
                        }
                        GlimmerUserAtem::Buffering => {
                            let pending_delim = trailing_incomplete_glimmer_end(&self.glimmer_buf)
                                .map(|p| self.glimmer_buf.len() - p)
                                .unwrap_or_else(|| usize::from(self.glimmer_buf.ends_with('<')));
                            if self.glimmer_buf.len().saturating_sub(pending_delim)
                                <= GLIMMER_USER_ATEM_BUFFER_LIMIT
                            {
                                break;
                            }
                            self.glimmer_user_atem = GlimmerUserAtem::PlainText;
                        }
                        GlimmerUserAtem::PlainText => {}
                    }
                }
                // Hold back up to 8 bytes so <|eom|>/<|eot|> never splits across chunks
                let hold = 8usize;
                if self.glimmer_buf.len() <= hold {
                    break;
                }
                let mut cut = self.glimmer_buf.len() - hold;
                while !self.glimmer_buf.is_char_boundary(cut) {
                    cut -= 1;
                }
                let c = self.glimmer_buf[..cut].to_owned();
                let rest = self.glimmer_buf[cut..].to_owned();
                self.glimmer_buf = rest;
                (c, false)
            };
            let emit_end = self.raw_len.saturating_sub(self.glimmer_buf.len());
            let body_end = trailing_end_suppress.map_or(emit_end, |(s, _)| s);
            if !chunk.is_empty() {
                if self.glimmer_channel == 1 {
                    self.reasoning.push_str(&chunk);
                    deltas.push((json!({"reasoning_content": chunk}), body_end));
                } else if self.glimmer_channel == 2 {
                    if r.auto_tools
                        && self.glimmer_is_user_channel
                        && self.glimmer_user_atem != GlimmerUserAtem::PlainText
                    {
                        match inspect_standalone_user_atem(r, &chunk) {
                            StandaloneAtem::ToolCalls(parsed) => {
                                self.suppress_range(self.glimmer_turn_start, body_end);
                                for (name, args) in parsed {
                                    let idx = self.parsed_tools.len();
                                    self.parsed_tools.push((name.clone(), args.clone()));
                                    deltas.push((
                                        json!({"tool_calls": [{
                                            "index": idx,
                                            "id": format!("call_{id:x}_{idx}"),
                                            "type": "function",
                                            "function": {"name": name, "arguments": args}
                                        }]}),
                                        body_end,
                                    ));
                                }
                            }
                            StandaloneAtem::TruncatedProtocol => {
                                self.suppress_range(self.glimmer_turn_start, body_end);
                            }
                            StandaloneAtem::PlainText | StandaloneAtem::_Marker(_) => {
                                self.visible_content.push_str(&chunk);
                                deltas.push((json!({"content": chunk}), body_end));
                            }
                        }
                    } else {
                        self.visible_content.push_str(&chunk);
                        deltas.push((json!({"content": chunk}), body_end));
                    }
                } else if self.glimmer_channel == 3 {
                    let (parsed, malformed) = parse_atem_blocks(r, &chunk);
                    if !parsed.is_empty() {
                        for (s, e) in malformed {
                            let end_pos = if e >= chunk.len() {
                                body_end
                            } else {
                                chunk_start + e
                            };
                            self.suppress_range(chunk_start + s, end_pos);
                        }
                        for (name, args) in parsed {
                            let idx = self.parsed_tools.len();
                            self.parsed_tools.push((name.clone(), args.clone()));
                            deltas.push((
                                json!({"tool_calls": [{
                                    "index": idx,
                                    "id": format!("call_{id:x}_{idx}"),
                                    "type": "function",
                                    "function": {"name": name, "arguments": args}
                                }]}),
                                body_end,
                            ));
                        }
                    } else if {
                        let t = chunk.trim_start();
                        !(t.contains("<atem:")
                            || (!t.is_empty() && ATEM_CALLS_OPEN.starts_with(t)))
                    } {
                        self.visible_content.push_str(&chunk);
                        deltas.push((json!({"content": chunk}), body_end));
                    } else {
                        // Suppress incomplete or malformed ATEM tool-call markup from both
                        // visible content and logprobs.
                        self.suppress_range(self.glimmer_turn_start, body_end);
                    }
                }
            }
            if let Some((s, e)) = trailing_end_suppress {
                self.suppress_range(s, e);
            }
            if closed {
                self.glimmer_channel = 0;
                self.glimmer_is_user_channel = false;
                self.glimmer_user_atem = GlimmerUserAtem::TurnStart;
                self.glimmer_turn_start = emit_end;
            } else {
                break;
            }
        }
        deltas
    }
    // @end

    // @card model_deepseek_v41_flash
    fn process_deepseek(
        &mut self,
        auto_tools: bool,
        id: u64,
        raw: &str,
        flush: bool,
    ) -> Vec<(Value, usize)> {
        use crate::deepseek::{CALLS, END_CALLS, EOS, parse_calls};
        const SEPARATOR: &str = "\n\n<｜DSML｜ calls>";
        let mut out = Vec::new();
        let buf = &mut self.think_buf;
        buf.push_str(raw);
        while !buf.is_empty() {
            if self.in_tool_call {
                let Some(end) = self.dsml.end(buf) else {
                    if flush {
                        self.in_tool_call = false;
                        self.dsml = Default::default();
                        self.visible_content.push_str(buf);
                        out.push((json!({"content":std::mem::take(buf)}), self.raw_len));
                    }
                    break;
                };
                let block: String = buf.drain(..end + END_CALLS.len()).collect();
                let offset = self.raw_len - buf.len();
                let calls = block[..end]
                    .trim_start()
                    .strip_prefix(CALLS)
                    .and_then(parse_calls);
                if let Some(calls) = calls {
                    for (name, args) in calls {
                        let idx = self.parsed_tools.len();
                        let mut call = crate::deepseek::openai_call(id, idx, &name, &args);
                        call["index"] = json!(idx);
                        out.push((json!({"tool_calls":[call]}), offset));
                        self.parsed_tools.push((name, args));
                    }
                } else {
                    self.visible_content.push_str(&block);
                    out.push((json!({"content":block}), offset));
                }
                self.in_tool_call = false;
                continue;
            }
            let mut markers = &["<think>", "</think>", EOS, SEPARATOR, CALLS][..];
            if self.in_reasoning || !auto_tools {
                markers = &markers[..3];
            }
            let hit = markers
                .iter()
                .filter_map(|&m| buf.find(m).map(|i| (i, m)))
                .min_by_key(|p| p.0);
            let cut = hit.map_or_else(
                || {
                    let keep = if flush {
                        0
                    } else {
                        markers
                            .iter()
                            .map(|m| {
                                (1..m.len())
                                    .rev()
                                    .find(|&n| buf.as_bytes().ends_with(&m.as_bytes()[..n]))
                                    .unwrap_or(0)
                            })
                            .max()
                            .unwrap_or(0)
                    };
                    buf.len() - keep
                },
                |p| p.0,
            );
            if cut > 0 {
                let part: String = buf.drain(..cut).collect();
                let delta = if self.in_reasoning {
                    self.reasoning.push_str(&part);
                    json!({"reasoning_content":part})
                } else {
                    self.visible_content.push_str(&part);
                    json!({"content":part})
                };
                out.push((delta, self.raw_len - buf.len()));
            }
            let Some((_, tag)) = hit else {
                break;
            };
            if tag == CALLS || tag == SEPARATOR {
                self.in_tool_call = true;
            } else {
                buf.drain(..tag.len());
                self.in_reasoning = tag == "<think>";
            }
        }
        out
    }
    // @end

    fn process_structured_text(
        &mut self,
        r: &Prepared,
        id: u64,
        raw: &str,
        flush_end: bool,
    ) -> Vec<(Value, usize)> {
        self.raw_len += raw.len();
        // @card model_deepseek_v41_flash
        if r.deepseek_v41 {
            return self.process_deepseek(r.auto_tools, id, raw, flush_end);
        }
        // @end
        // @card model_gemma4
        if r.gemma4 {
            return self.process_gemma4_text(raw, flush_end);
        }
        // @end
        // @card model_muse_glimmer15
        if r.muse_glimmer {
            return self.process_glimmer_text(r, id, raw, flush_end);
        }
        // @end
        let mut deltas = Vec::new();
        let mut content_part = String::new();
        if r.thinking_enabled {
            if self.in_reasoning {
                self.think_buf.push_str(raw);
                if let Some(pos) = self.think_buf.find("</think>") {
                    let r_part = self.think_buf[..pos].to_owned();
                    let after = self.think_buf[pos + "</think>".len()..]
                        .trim_start_matches('\n')
                        .to_owned();
                    self.think_buf.clear();
                    self.in_reasoning = false;
                    self.strip_leading_newlines = after.is_empty();
                    if !r_part.is_empty() {
                        self.reasoning.push_str(&r_part);
                        deltas.push((
                            json!({"reasoning_content": r_part}),
                            self.raw_len - after.len(),
                        ));
                    }
                    content_part = after;
                } else if flush_end {
                    let r_part = std::mem::take(&mut self.think_buf);
                    if !r_part.is_empty() {
                        self.reasoning.push_str(&r_part);
                        deltas.push((json!({"reasoning_content": r_part}), self.raw_len));
                    }
                    return deltas;
                } else {
                    let keep = "</think>".len() - 1;
                    if self.think_buf.len() > keep {
                        let mut cut = self.think_buf.len() - keep;
                        while cut > 0 && !self.think_buf.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        if cut > 0 {
                            let r_part = self.think_buf[..cut].to_owned();
                            self.think_buf.drain(..cut);
                            self.reasoning.push_str(&r_part);
                            deltas.push((
                                json!({"reasoning_content": r_part}),
                                self.raw_len - self.think_buf.len(),
                            ));
                        }
                    }
                    return deltas;
                }
            } else {
                content_part.push_str(raw);
            }
        } else {
            content_part.push_str(raw);
        }

        if self.strip_leading_newlines {
            let count = content_part.len() - content_part.trim_start_matches('\n').len();
            content_part.drain(..count);
            self.strip_leading_newlines = content_part.is_empty();
        }

        if r.auto_tools {
            self.tool_buf.push_str(&content_part);
            loop {
                if !self.in_tool_call {
                    if let Some(pos) = self.tool_buf.find("<tool_call>") {
                        let before = self.tool_buf[..pos].to_owned();
                        self.tool_buf.drain(..pos + "<tool_call>".len());
                        self.in_tool_call = true;
                        if !before.is_empty() {
                            self.visible_content.push_str(&before);
                            deltas.push((
                                json!({"content": before}),
                                self.raw_len - self.tool_buf.len() - "<tool_call>".len(),
                            ));
                        }
                    } else if flush_end {
                        let rem = std::mem::take(&mut self.tool_buf);
                        if !rem.is_empty() {
                            self.visible_content.push_str(&rem);
                            deltas.push((json!({"content": rem}), self.raw_len));
                        }
                        break;
                    } else {
                        let keep = "<tool_call>".len() - 1;
                        if self.tool_buf.len() > keep {
                            let mut cut = self.tool_buf.len() - keep;
                            while cut > 0 && !self.tool_buf.is_char_boundary(cut) {
                                cut -= 1;
                            }
                            if cut > 0 {
                                let before = self.tool_buf[..cut].to_owned();
                                self.tool_buf.drain(..cut);
                                self.visible_content.push_str(&before);
                                deltas.push((
                                    json!({"content": before}),
                                    self.raw_len - self.tool_buf.len(),
                                ));
                            }
                        }
                        break;
                    }
                } else if let Some(end_pos) = find_tool_call_end(&self.tool_buf) {
                    let inner = self.tool_buf[..end_pos].to_owned();
                    self.tool_buf.drain(..end_pos + "</tool_call>".len());
                    self.in_tool_call = false;
                    if let Some((fname, fargs)) = parse_tool_call_block(r, &inner) {
                        let trimmed_len =
                            self.tool_buf.len() - self.tool_buf.trim_start_matches('\n').len();
                        if trimmed_len > 0 {
                            self.tool_buf.drain(..trimmed_len);
                        }
                        self.strip_leading_newlines = self.tool_buf.is_empty();
                        let idx = self.parsed_tools.len();
                        self.parsed_tools.push((fname.clone(), fargs.clone()));
                        deltas.push((
                            json!({"tool_calls": [{
                                "index": idx,
                                "id": format!("call_{:x}_{idx}", id),
                                "type": "function",
                                "function": {"name": fname, "arguments": fargs}
                            }]}),
                            self.raw_len - self.tool_buf.len(),
                        ));
                    } else {
                        let raw_fallback = format!("<tool_call>{inner}</tool_call>");
                        self.visible_content.push_str(&raw_fallback);
                        deltas.push((
                            json!({"content": raw_fallback}),
                            self.raw_len - self.tool_buf.len(),
                        ));
                    }
                } else if flush_end {
                    let inner = std::mem::take(&mut self.tool_buf);
                    self.in_tool_call = false;
                    let raw = format!("<tool_call>{inner}");
                    self.visible_content.push_str(&raw);
                    deltas.push((json!({"content":raw}), self.raw_len));
                    break;
                } else {
                    break;
                }
            }
        } else if !content_part.is_empty() {
            self.visible_content.push_str(&content_part);
            deltas.push((json!({"content": content_part}), self.raw_len));
        }
        deltas
    }

    fn format(
        &mut self,
        r: &Prepared,
        vocab: &Vocabulary,
        id: u64,
        piece: &str,
        flush_end: bool,
    ) -> Vec<(Value, Value)> {
        // Boundaries include consumed delimiters but exclude lookbehind.
        // Report a token only once its last byte has been released.
        let mut chunks = Vec::new();
        for (delta, end) in self.process_structured_text(r, id, piece, flush_end) {
            let logs = self.logs(r, vocab, end.saturating_sub(self.visible));
            chunks.push((delta, logs));
        }
        if flush_end {
            // raw_len counts only bytes released by the stop matcher.
            if self.visible < self.raw_len && self.draws.iter().any(|q| q.draw.is_some()) {
                let logs = self.logs(r, vocab, self.raw_len - self.visible);
                let has_scores = logs
                    .get("content")
                    .or_else(|| logs.get("tokens"))
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty());
                if has_scores {
                    chunks.push((json!({}), logs));
                }
            }
            self.draws.clear();
            self.pending_draws.clear();
            self.suppressed_ranges.clear();
        }
        chunks
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GlimmerPhase {
    #[default]
    Header,
    SelfReasoning,
    User,
    Commentary,
    Tool,
}

// Formatting may lag a verified chain. Track the delimiter as each token
// decodes, independently of SSE batching and stop-string lookbehind.
#[derive(Default)]
struct ReasoningUsage {
    // @card internal
    gemma4: bool,
    // @end
    muse_glimmer: bool,
    // @card model_muse_glimmer15
    glimmer_has_special_tags: bool,
    // @end
    active: bool,
    matched: usize,
    tokens: usize,
    glimmer_phase: GlimmerPhase,
    glimmer_header: String,
    glimmer_tail: String,
    glimmer_pending_tokens: usize,
    glimmer_deferred: Vec<(bool, usize)>,
}
impl ReasoningUsage {
    fn new(
        vocab: &Vocabulary,
        thinking_enabled: bool,
        // @card internal
        gemma4: bool,
        // @end
        muse_glimmer: bool,
        glimmer_prefilled_user: bool,
    ) -> Self {
        // @card model_muse_glimmer15
        let glimmer_has_special_tags = muse_glimmer
            && vocab
                .tokenizer
                .token_to_id("<|message|>")
                .is_some_and(|id| vocab.glimmer_control_tag(id) == Some("<|message|>"))
            && vocab
                .tokenizer
                .token_to_id("<|eom|>")
                .is_some_and(|id| vocab.glimmer_control_tag(id) == Some("<|eom|>"));
        // @end let _ = vocab;
        Self {
            // @card internal
            gemma4,
            // @end
            muse_glimmer,
            // @card model_muse_glimmer15
            glimmer_has_special_tags,
            // @end
            active: !muse_glimmer && thinking_enabled,
            matched: 0,
            tokens: 0,
            glimmer_phase: if muse_glimmer && glimmer_prefilled_user {
                GlimmerPhase::User
            } else {
                GlimmerPhase::Header
            },
            glimmer_header: String::new(),
            glimmer_tail: String::new(),
            glimmer_pending_tokens: 0,
            glimmer_deferred: Vec::new(),
        }
    }

    fn total_tokens(&self) -> usize {
        self.tokens
            + self.glimmer_pending_tokens
            + self
                .glimmer_deferred
                .iter()
                .filter(|&&(is_self, _)| is_self)
                .count()
    }

    fn allow_lang_guard(&self) -> bool {
        if self.muse_glimmer {
            matches!(
                self.glimmer_phase,
                GlimmerPhase::User | GlimmerPhase::Commentary
            )
        } else {
            !self.active
        }
    }

    fn transition_glimmer_header(&mut self) {
        self.glimmer_phase = match parse_glimmer_recipient(&self.glimmer_header) {
            Some("self") => GlimmerPhase::SelfReasoning,
            Some("user") => GlimmerPhase::User,
            Some("commentary") => GlimmerPhase::Commentary,
            Some(_) => GlimmerPhase::Tool,
            None => GlimmerPhase::User,
        };
        self.glimmer_header.clear();
    }

    fn consume_token(&mut self, vocab: &Vocabulary, token: u32, text: &str) {
        if !self.muse_glimmer {
            self.consume(text);
            return;
        }
        // @card model_muse_glimmer15
        if self.glimmer_has_special_tags {
            match vocab.glimmer_control_tag(token) {
                Some("<|start|>") => {
                    if self.glimmer_phase == GlimmerPhase::Header {
                        self.glimmer_header.clear();
                    }
                }
                Some("<|message|>") => {
                    if self.glimmer_phase == GlimmerPhase::Header {
                        self.transition_glimmer_header();
                    }
                }
                Some("<|eom|>") | Some("<|eot|>") => {
                    self.glimmer_phase = GlimmerPhase::Header;
                    self.glimmer_header.clear();
                }
                _ => match self.glimmer_phase {
                    GlimmerPhase::Header => {
                        if self.glimmer_header.len() < 512 {
                            self.glimmer_header.push_str(text);
                        }
                    }
                    GlimmerPhase::SelfReasoning => {
                        self.tokens += 1;
                    }
                    GlimmerPhase::User | GlimmerPhase::Commentary | GlimmerPhase::Tool => {}
                },
            }
            return;
        }
        // @end
        if text.is_empty() {
            if !vocab.is_suppressed_special(token) {
                self.glimmer_deferred.push((
                    self.glimmer_phase == GlimmerPhase::SelfReasoning,
                    token_bytes(vocab, token).len(),
                ));
            }
            return;
        }
        let prev_len = self.glimmer_tail.len();
        self.glimmer_tail.push_str(text);
        let total_len = self.glimmer_tail.len();
        let batch_len = self.glimmer_deferred.len() + 1;
        let mut spans = vec![(prev_len, total_len); batch_len];
        if batch_len > 1 {
            let mut end = total_len;
            let cur_len = token_bytes(vocab, token).len();
            let cur_start = end.saturating_sub(cur_len).max(prev_len);
            spans[batch_len - 1] = (cur_start, end);
            end = cur_start;
            for i in (1..batch_len - 1).rev() {
                let len = self.glimmer_deferred[i].1;
                let start = end.saturating_sub(len).max(prev_len);
                spans[i] = (start, end);
                end = start;
            }
            spans[0] = (prev_len, end);
            self.glimmer_deferred.clear();
        }
        let mut counted = vec![false; batch_len];
        let mut consumed = 0usize;
        let mut prior_pending = std::mem::take(&mut self.glimmer_pending_tokens);
        loop {
            if self.glimmer_phase == GlimmerPhase::Header {
                if let Some(pos) = self.glimmer_tail.find("<|message|>") {
                    let hdr = &self.glimmer_tail[..pos];
                    if self.glimmer_header.len() < 512 {
                        self.glimmer_header.push_str(hdr);
                    }
                    let drained = pos + "<|message|>".len();
                    self.glimmer_tail.drain(..drained);
                    consumed += drained;
                    self.transition_glimmer_header();
                    continue;
                }
                let hold = "<|message|>".len() - 1;
                if self.glimmer_tail.len() > hold {
                    let mut cut = self.glimmer_tail.len() - hold;
                    while cut > 0 && !self.glimmer_tail.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    if cut > 0 {
                        if self.glimmer_header.len() < 512 {
                            self.glimmer_header.push_str(&self.glimmer_tail[..cut]);
                        }
                        self.glimmer_tail.drain(..cut);
                    }
                }
                break;
            }
            let end_pos = match (
                self.glimmer_tail.find("<|eom|>"),
                self.glimmer_tail.find("<|eot|>"),
            ) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(pos) = end_pos {
                if self.glimmer_phase == GlimmerPhase::SelfReasoning {
                    let span_start = consumed;
                    let span_end = consumed + pos;
                    if pos > 0 {
                        if span_start < prev_len {
                            self.tokens += prior_pending;
                        }
                        for (idx, &(s, e)) in spans.iter().enumerate() {
                            if s < span_end && e > span_start {
                                counted[idx] = true;
                            }
                        }
                    }
                    prior_pending = 0;
                }
                let drained = pos + 7;
                self.glimmer_tail.drain(..drained);
                consumed += drained;
                self.glimmer_phase = GlimmerPhase::Header;
                self.glimmer_header.clear();
                continue;
            }
            if self.glimmer_phase == GlimmerPhase::SelfReasoning {
                let pending_delim = (1..7)
                    .rev()
                    .find(|&n| {
                        self.glimmer_tail.ends_with(&"<|eom|>"[..n])
                            || self.glimmer_tail.ends_with(&"<|eot|>"[..n])
                    })
                    .unwrap_or(0);
                let payload_end = self.glimmer_tail.len() - pending_delim;
                let payload_abs_start = consumed;
                let payload_abs_end = consumed + payload_end;
                if payload_end > 0 {
                    if payload_abs_start < prev_len {
                        self.tokens += prior_pending;
                        prior_pending = 0;
                    }
                    for (idx, &(s, e)) in spans.iter().enumerate() {
                        if s < payload_abs_end && e > payload_abs_start {
                            counted[idx] = true;
                        }
                    }
                    self.glimmer_tail.drain(..payload_end);
                }
                let delim_abs_start = payload_abs_end;
                let delim_abs_end = consumed + payload_end + pending_delim;
                if pending_delim > 0 {
                    let mut new_pending = if delim_abs_start < prev_len {
                        prior_pending
                    } else {
                        0
                    };
                    for (idx, &(s, e)) in spans.iter().enumerate() {
                        if !counted[idx] && s < delim_abs_end && e > delim_abs_start {
                            new_pending += 1;
                        }
                    }
                    self.glimmer_pending_tokens = new_pending;
                }
                break;
            }
            let hold = 6usize;
            if self.glimmer_tail.len() > hold {
                let mut cut = self.glimmer_tail.len() - hold;
                while cut > 0 && !self.glimmer_tail.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut > 0 {
                    self.glimmer_tail.drain(..cut);
                }
            }
            break;
        }
        self.tokens += counted.into_iter().filter(|&c| c).count();
    }

    fn consume(&mut self, text: &str) {
        if !self.active {
            return;
        }
        self.tokens += 1;
        // @card internal
        let end: &[u8] = if self.gemma4 {
            b"<channel|>"
        } else {
            b"</think>"
        };
        // @end let end: &[u8] = b"</think>";
        for byte in text.bytes() {
            if byte == end[self.matched] {
                self.matched += 1;
                if self.matched == end.len() {
                    self.active = false;
                    break;
                }
            } else {
                self.matched = usize::from(byte == end[0]);
            }
        }
    }
}
pub(super) struct Generation {
    decode_lease: Option<Arc<DecodeLease>>,
    gateway: Gateway,
    owner: Owner,
    replica: usize,
    worker: Arc<Worker>,
    id: u64,
    name: String,
    created: u64,
    fast_chunk_prefix: Option<String>,
    r: Prepared,
    checkpoint: Option<Arc<Checkpoint>>,
    vram_id: Option<u64>,
    accepted: Vec<u32>,
    draft: Option<Box<HostDraft>>,
    counts: Vec<u32>,
    decoder: IncrementalDecoder,
    pending: Option<u32>,
    deferred_text: Option<(u32, Option<Draw>)>,
    pipe: PipeLease,
    generated: usize,
    cached_tokens: usize,
    reasoning_usage: ReasoningUsage,
    draft_accepted: usize,
    draft_proposed: usize,
    pending_chunks: VecDeque<String>,
    released: bool,
    timing: RequestTiming,
    output: OutputState,
    content: String,
    reason: Option<&'static str>,
    published: bool,
    failed: bool,
    token_start: u64,
    prefill_start: u64,
    emitted: usize,
    emit_start: u64,
}
impl Drop for Generation {
    fn drop(&mut self) {
        let m = &self.gateway.0.metrics;
        // Serialize cancellation with the start of cleanup, never with IPC.
        if let Some(lease) = &self.decode_lease {
            let mut finished = lease.finished.lock().unwrap();
            if !*finished {
                m.active.fetch_sub(1, Relaxed);
                *finished = true;
            }
        } else {
            m.active.fetch_sub(1, Relaxed);
        }
        if !self.published {
            m.finish[if self.failed { 4 } else { 3 }].fetch_add(1, Relaxed);
        }
        if !self.released {
            let worker = self.worker.clone();
            let replica = Arc::clone(&self.gateway.0.workers[self.replica]);
            let notify = Arc::clone(&self.gateway.0.admit_notify);
            let id = self.id;
            let finish = move || {
                let _ = worker.finish(id);
                replica.refresh(&worker);
                notify.notify_waiters();
            };
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(finish);
            } else {
                finish();
            }
        }
    }
}
pub(super) struct RequestTiming {
    last: Instant,
    ttft_us: Option<u64>,
    req_start: Instant,
    prefill: Duration,
}

impl RequestTiming {
    pub(super) fn new(req_start: Instant, prefill: Duration) -> Self {
        Self {
            req_start,
            prefill,
            last: req_start,
            ttft_us: None,
        }
    }

    fn record_token(&mut self, now: Instant) -> u64 {
        let elapsed = now.duration_since(self.last).as_micros() as u64;
        self.ttft_us.get_or_insert(elapsed);
        self.last = now;
        elapsed
    }

    fn prefill_rate(&self, tokens: usize, ttft_us: u64) -> f64 {
        let duration = if self.prefill.is_zero() {
            Duration::from_micros(ttft_us)
        } else {
            self.prefill
        };
        if duration.is_zero() {
            0.0
        } else {
            tokens as f64 / duration.as_secs_f64()
        }
    }
}

impl Tenant {
    fn record_retained_prefix(&mut self, owner: &Owner, name: &str, worker: &Worker, id: u64) {
        let generation = worker.generation();
        if !self.current(owner) {
            worker.vram_drop(generation, id, *owner.ns);
        } else if let Some(entry) = self.entries.get_mut(name) {
            if entry.vram_ref != Some((generation, id)) {
                entry.cut_ref = entry.vram_ref.replace((generation, id));
                if let Some(until) = entry.pin {
                    worker.vram_pin(generation, id, *entry.ns, until);
                }
            }
        }
        // Capacity eviction leaves shared, possibly pinned IDs to the worker LRU.
    }
}

impl Generation {
    pub(super) fn new(
        gateway: Gateway,
        owner: Owner,
        replica: usize,
        worker: Arc<Worker>,
        id: u64,
        r: Prepared,
        admission: Admission,
        timing: RequestTiming,
    ) -> Self {
        let name = format!("{}-{id:x}", if r.chat { "chatcmpl" } else { "cmpl" });
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let fast_chunk_prefix = (r.stream
            && r.chat
            && r.tool.is_none()
            && !r.thinking_enabled
            && !r.auto_tools
            // @card internal
            && !r.muse_glimmer && !r.gemma4 && !r.deepseek_v41
            // @end && !r.muse_glimmer
            && r.sampler.logprobs_requested == 0)
        .then(
                || {
                    let id_json = serde_json::to_string(&name).unwrap();
                    let model_json = serde_json::to_string(&gateway.0.model.name).unwrap();
                    format!(
                        r#"{{"id":{id_json},"model":{model_json},"created":{created},"object":"chat.completion.chunk","choices":[{{"index":0,"finish_reason":null,"logprobs":null,"delta":{{"content":"#
                    )
                },
            );
        let mut counts = Vec::new();
        if !gateway.0.model.live {
            counts.resize(gateway.0.model.width, 0);
            for &id in &r.prompt {
                counts[id as usize] += 1;
            }
        }
        if admission.restored > 0 {
            gateway.0.metrics.hits.fetch_add(1, Relaxed);
        }
        gateway.0.metrics.active.fetch_add(1, Relaxed);
        gateway.0.metrics.rows.fetch_add(
            (r.prompt.len() - admission.restored - usize::from(gateway.0.model.live)) as u64,
            Relaxed,
        );
        let in_thinking = r.thinking_enabled;
        // @card internal
        let is_g4 = r.gemma4;
        // @end let is_g4 = false;
        let muse_glimmer = r.muse_glimmer;
        let glimmer_prefilled_user = r.glimmer_prefilled_user;
        let reasoning_usage = ReasoningUsage::new(
            &gateway.0.model.vocab,
            in_thinking,
            // @card internal
            is_g4,
            // @end
            muse_glimmer,
            glimmer_prefilled_user,
        );
        Self {
            decode_lease: None,
            gateway,
            owner,
            replica,
            worker,
            id,
            name,
            created,
            fast_chunk_prefix,
            r,
            token_start: admission.leased,
            prefill_start: admission.prefill_start,
            emitted: 0,
            emit_start: 0,
            checkpoint: admission.checkpoint,
            vram_id: admission.vram_id,
            accepted: Vec::new(),
            draft: None,
            counts,
            decoder: IncrementalDecoder::default(),
            pending: None,
            deferred_text: None,
            pipe: PipeLease::default(),
            generated: 0,
            cached_tokens: admission.restored,
            reasoning_usage,
            draft_accepted: 0,
            draft_proposed: 0,
            pending_chunks: VecDeque::new(),
            released: false,
            timing,
            output: OutputState {
                in_reasoning: in_thinking && !is_g4 && !muse_glimmer,
                // @card model_muse_glimmer15
                glimmer_channel: if muse_glimmer && glimmer_prefilled_user {
                    2
                } else {
                    0
                },
                // @end
                ..Default::default()
            },
            content: String::new(),
            reason: None,
            published: false,
            failed: false,
        }
    }
    // A chain may publish several tokens in one chunk. They share the
    // same emission timestamp, so only the first has a nonzero inter-emit gap.
    fn emitted(&mut self) {
        if self.token_start == 0 {
            return;
        }
        let end = timetable::now();
        if self.emit_start != 0 {
            timetable::record("gw_sse_emit", self.emit_start, end, 0, self.id, 1, "");
            self.emit_start = 0;
        }
        while self.emitted < self.generated {
            self.emitted += 1;
            timetable::record(
                "gw_token_e2e",
                self.token_start,
                end,
                self.emitted as u64,
                self.id,
                1,
                if self.token_start == end {
                    "kind=coalesced"
                } else if self.r.stream {
                    "kind=stream"
                } else {
                    "kind=buffered"
                },
            );
            self.token_start = end;
        }
    }
    fn mark_failed(&mut self) {
        self.failed = true;
        self.gateway.0.workers[self.replica].refresh(&self.worker);
    }
    fn usage(&self) -> Value {
        json!({
            "prompt_tokens": self.r.prompt.len(),
            "completion_tokens": self.generated,
            "total_tokens": self.r.prompt.len() + self.generated,
            "prompt_tokens_details": {
                "cached_tokens": self.cached_tokens
            },
            "completion_tokens_details": {
                "reasoning_tokens": self.reasoning_usage.total_tokens()
            }
        })
    }
    fn timings(&self) -> Value {
        let total_us = self.timing.req_start.elapsed().as_micros() as u64;
        let ttft_us = self.timing.ttft_us.unwrap_or(total_us);
        let decode_us = total_us.saturating_sub(ttft_us);
        let uncached_prompt = self.r.prompt.len().saturating_sub(self.cached_tokens);
        let prefill_tps = self.timing.prefill_rate(uncached_prompt, ttft_us);
        let decode_tokens = self.generated.saturating_sub(1);
        let decode_tps = if decode_us > 0 && decode_tokens > 0 {
            (decode_tokens as f64) * 1_000_000.0 / (decode_us as f64)
        } else if total_us > 0 && self.generated > 0 {
            (self.generated as f64) * 1_000_000.0 / (total_us as f64)
        } else {
            0.0
        };
        json!({
            "ttft_ms": (ttft_us as f64) / 1000.0,
            "prefill_tokens": uncached_prompt,
            "cached_tokens": self.cached_tokens,
            "prefill_tok_per_s": (prefill_tps * 10.0).round() / 10.0,
            "decode_tokens": self.generated,
            "decode_tok_per_s": (decode_tps * 10.0).round() / 10.0,
            "draft_proposed_tokens": self.draft_proposed,
            "draft_accepted_tokens": self.draft_accepted
        })
    }
    fn check_cancelled(&self) -> Result<()> {
        if let Some(lease) = &self.decode_lease {
            ensure!(
                !lease.cancelled.load(Ordering::Acquire),
                "request cancelled"
            );
        }
        Ok(())
    }
    fn current(&self) -> Result<u32> {
        self.check_cancelled()?;
        ensure!(self.gateway.current(&self.owner), "namespace revoked");
        ensure!(self.worker.is_live(), "worker fenced");
        Ok(self.worker.active())
    }
    fn prepare_publish(&mut self) -> Result<&'static str> {
        self.current()?;
        ensure!(!self.published);
        let reason = self.reason.context("unfinished output")?;
        if reason != "length"
            && let Some(grammar) = &mut self.r.grammar
        {
            ensure!(
                grammar.accepting()? && serde_json::from_str::<Value>(&self.content)?.is_object(),
                "incomplete structured output"
            );
        }
        // Serialize the start of teardown with disconnect, then release
        // the cancellation lock before asking the worker for its cursor.
        self.end_decode();
        self.check_cancelled()?;
        Ok(reason)
    }
    fn finish_slot(&mut self, reason: &str) {
        let mut committed = self.r.prompt.clone();
        committed.extend_from_slice(&self.accepted);
        #[cfg(test)]
        if let Some(gate) = { self.gateway.0.teardowns.gate.lock().unwrap().take() } {
            let _ = gate.blocking_recv();
        }
        let retained = self.worker.finish_with_prefix(
            self.id,
            &committed,
            matches!(reason, "stop" | "length" | "tool_calls"),
        );
        self.released = true;
        self.gateway.0.workers[self.replica].refresh(&self.worker);
        self.gateway.0.admit_notify.notify_waiters();
        let retained = retained.unwrap_or(None);
        // Only the worker knows which final prefix actually landed in VRAM.
        // Never recreate an entry revoked or evicted during the RPC.
        if let Some(id) = retained {
            let mut tenants = self.gateway.0.tenants.lock().unwrap();
            let tenant = tenants.get_mut(&self.owner.key).unwrap();
            tenant.record_retained_prefix(&self.owner, &self.name, &self.worker, id);
        }
    }
    fn publish(&mut self, reason: &str) -> Result<()> {
        let vram_ref = self.vram_id.map(|id| (self.worker.generation(), id));
        let mut should_reclaim = false;
        {
            let mut lock = self.gateway.0.tenants.lock().unwrap();
            let tenant = lock.get_mut(&self.owner.key).unwrap();
            ensure!(tenant.current(&self.owner));
            let now = Instant::now();
            // Another request may have discovered an eviction while we decoded.
            let fresh = self.checkpoint.take().filter(|p| !p.is_stale());
            if tenant.entries.len() >= self.gateway.0.capacity * 2
                && let Some(key) = tenant
                    .entries
                    .iter()
                    .filter(|(_, e)| e.pin.is_none_or(|t| t <= now))
                    .min_by_key(|(_, e)| {
                        let duplicate = e
                            .checkpoint
                            .as_ref()
                            .zip(fresh.as_ref())
                            .is_some_and(|(old, new)| Arc::ptr_eq(old, new));
                        (e.checkpoint.is_some() && !duplicate, e.used)
                    })
                    .map(|(id, _)| id.clone())
                && let Some(old) = tenant.entries.remove(&key)
                && old.checkpoint.is_some()
            {
                should_reclaim = true;
            }
            tenant.entries.insert(
                self.name.clone(),
                Entry {
                    vram_ref,
                    cut_ref: None,
                    ns: self.owner.ns.clone(),
                    checkpoint: fresh,
                    pin: None,
                    used: now,
                },
            );
            self.published = true;
        }
        if should_reclaim {
            let worker = Arc::clone(&self.worker);
            let run = move || {
                if worker.is_ready() {
                    let _ = worker.reclaim_dead_checkpoints();
                }
            };
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(run);
            } else {
                run();
            }
        }
        self.gateway.0.metrics.finish[match reason {
            "length" => 1,
            "tool_calls" => 2,
            _ => 0,
        }]
        .fetch_add(1, Relaxed);
        Ok(())
    }
    fn mock_proposal(&mut self) -> Result<(Draw, [u32; 8])> {
        let candidate = self.r.target[self.generated % self.r.target.len()];
        let mut logits = [0f32; 256];
        logits[candidate as usize] = 32.;
        // The mock has a deterministic structured path. For free text its
        // alternatives are printable ASCII, preserving UTF-8 byte boundaries.
        let mut mask = [0u32; 8];
        if candidate < 128 && self.r.grammar.is_none() {
            for i in 32..127 {
                mask[i / 32] |= 1 << (i % 32)
            }
        }
        mask[candidate as usize / 32] |= 1 << (candidate % 32);
        if let Some(grammar) = &mut self.r.grammar {
            let words = grammar.mask()?;
            ensure!(allowed(&words, candidate));
            for (a, b) in mask.iter_mut().zip(words) {
                *a &= b
            }
        }
        if let Some(guard) = &self.r.guard
            && self.reasoning_usage.allow_lang_guard()
            && self.r.grammar.is_none()
        {
            let model = &self.gateway.0.model;
            model
                .vocab
                .guard_mask(guard, &mut mask, &model.eos, self.r.ignore_eos)?;
        }
        Ok((
            sample_counted(&self.r.sampler, &logits, &self.counts, Some(&mask))?,
            mask,
        ))
    }
    fn live_step(&mut self, active: u32, submitted: impl FnOnce(&mut Self)) -> Result<String> {
        let mask_start = timetable::now();
        // Once PIPE starts, the worker may own an unpublished draw. Always
        // claim it with CREDIT even if competing leases finish in the meantime.
        if self.pipe.active() {
            return Ok(self.target_step_checked(submitted)?.0);
        }
        if self.r.guard.is_none()
            && self.r.grammar.is_none()
            && self.force_think_end().is_none()
            && let Some(control) = &self.gateway.0.drafter
            && !control.gate.bypass_draft(active)
        {
            // CHAIN requests queue at the single worker. Only the worker
            // holds a shadow, exclusively for one propose/verify pair.
            let budget_cap = self
                .thinking_budget_left()
                .map(|left| left.saturating_sub(1))
                .unwrap_or(u32::MAX);
            let depth = control
                .throttle
                .limits
                .depth(1, 0, self.r.priority)
                .min(self.r.sampler.remaining_tokens.saturating_sub(1))
                .min(budget_cap);
            if depth > 0 {
                let root = self
                    .pending
                    .or_else(|| self.r.prompt.last().copied())
                    .context("missing root")?;
                let gateway = self.gateway.clone();
                let model = &gateway.0.model;
                let eos = if self.r.ignore_eos {
                    &[][..]
                } else {
                    model.eos.as_slice()
                };
                // The CHAIN stop list is also the worker's relaxation boundary.
                // Custom stops still apply when model EOS is ignored.
                let mut stops = std::borrow::Cow::Borrowed(eos);
                if !self.r.stop_ids.is_empty() {
                    stops.to_mut().extend_from_slice(&self.r.stop_ids);
                }
                let (draws, proposed) = {
                    let worker = Arc::clone(&self.worker);
                    let sampler = self.r.sampler;
                    timetable::record(
                        "gw_grammar_mask",
                        mask_start,
                        timetable::now(),
                        0,
                        self.id,
                        1,
                        "op=CHAIN",
                    );
                    worker.sample_chain_counted(
                        self.id,
                        root,
                        &sampler,
                        &model.valid_ids,
                        &stops,
                        depth,
                        || submitted(self),
                    )?
                };
                self.current()?;
                self.draft_proposed += proposed;
                let mut consumed = 0usize;
                let mut piece = String::new();
                for draw in draws {
                    let mask = &self.gateway.0.model.valid_ids;
                    ensure!(
                        mask.is_empty() || allowed(mask, draw.token),
                        "backend violated vocabulary mask"
                    );
                    self.pending = Some(draw.token);
                    piece.push_str(&self.consume_draw(draw, active, false)?.0);
                    consumed += 1;
                    if self.reason.is_some() {
                        break;
                    }
                }
                let acc = consumed.saturating_sub(1);
                self.draft_accepted += acc;
                self.gateway
                    .0
                    .metrics
                    .draft_accepted
                    .fetch_add(acc as u64, Relaxed);
                return Ok(piece);
            }
        }
        Ok(self.target_step_checked(submitted)?.0)
    }
    fn step(
        &mut self,
        prechecked_active: Option<u32>,
        submitted: impl FnOnce(&mut Self),
    ) -> Result<String> {
        if self.gateway.0.model.live {
            let active = match prechecked_active {
                Some(active) => active,
                None => self.current()?,
            };
            return self.live_step(active, submitted);
        }
        self.current()?;
        let (mut piece, token, active) = self.target_step_checked(submitted)?;
        let Some(drafter) = &self.gateway.0.drafter else {
            return Ok(piece);
        };
        if self.reason.is_some() {
            return Ok(piece);
        }
        // The fixture has no neural confidence head. Estimate its next
        // score from verified acceptance, and probe afresh after a skip.
        let throttle = drafter.throttle;
        let shadows = &drafter.shadows[self.replica];
        let verifying = throttle.limits.shadows - shadows.available_permits() as u32;
        let k = throttle
            .depth(active, verifying, self.r.priority, || {
                self.draft.as_ref().map_or(1., |d| d.confidence)
            })
            .min(self.r.sampler.remaining_tokens);
        // A concurrent stream can claim the last shadow after the sample.
        // Never queue speculative work behind a busy verifier.
        let permit = if k == 0 {
            None
        } else {
            shadows.clone().try_acquire_owned().ok()
        };
        let Some(_permit) = permit else {
            self.draft = None;
            return Ok(piece);
        };
        let mut draft = self.draft.take().unwrap_or_else(|| {
            let mut state = TokenRecyclingState::default();
            // After saturation restart from the new committed suffix only.
            if self.generated == 1 {
                for &id in &self.r.prompt {
                    state.update(id);
                }
            }
            Box::new(HostDraft {
                state,
                confidence: 1.,
            })
        });
        draft.state.update(token);
        let mut candidates = [0; QWEN_DRAFT_K as usize];
        let n = draft.state.propose(&mut candidates[..k as usize]);
        self.draft_proposed += n;
        let mut accepted = 0;
        // Sequential 1+K verification keeps the target sampler, penalties,
        // grammar, stops and RNG authoritative even on the first mismatch.
        for &candidate in &candidates[..n] {
            let (next, verified, batch) = self.target_step()?;
            piece.push_str(&next);
            draft.state.update(verified);
            if verified != candidate {
                break;
            }
            accepted += 1;
            if self.reason.is_some() || batch >= throttle.limits.saturation {
                break;
            }
        }
        if n > 0 {
            draft.confidence = 0.5 * (draft.confidence + accepted as f32 / n as f32);
            self.draft_accepted += accepted as usize;
            self.gateway
                .0
                .metrics
                .draft_accepted
                .fetch_add(accepted, Relaxed);
        }
        self.draft = Some(draft);
        Ok(piece)
    }
    fn thinking_budget_left(&self) -> Option<u32> {
        let budget = self.r.thinking_budget?;
        if !self.reasoning_usage.active {
            return None;
        }
        Some(budget.saturating_sub(self.reasoning_usage.tokens.min(u32::MAX as usize) as u32))
    }
    fn force_think_end(&self) -> Option<u32> {
        if self.thinking_budget_left()? == 0 {
            self.gateway.0.model.think_end
        } else {
            None
        }
    }
    fn next_draw(&mut self, submitted: impl FnOnce(&mut Self)) -> Result<Draw> {
        let prep = timetable::Span::new("gw_grammar_mask", 0, self.id, 1, "op=TOKEN");
        let gateway = self.gateway.clone();
        let model = &gateway.0.model;
        if !model.live {
            let (draw, mask) = self.mock_proposal()?;
            let worker = Arc::clone(&self.worker);
            let mask: &[u32] = if self.r.guard.is_some() || self.r.grammar.is_some() {
                &mask
            } else {
                &[]
            };
            drop(prep);
            let token = worker.masked_token_with(self.id, draw.token, mask, || submitted(self))?;
            ensure!(token == draw.token);
            return Ok(draw);
        }
        let input = self
            .pending
            .or_else(|| self.r.prompt.last().copied())
            .context("missing decode input")?;
        if !self.pipe.active()
            && let Some(end_id) = self.force_think_end()
        {
            let mut force = vec![0u32; model.width.div_ceil(32)];
            force[end_id as usize / 32] |= 1 << (end_id % 32);
            let mut force_sampler = self.r.sampler;
            force_sampler.temperature = 0.;
            force_sampler.top_p = 1.;
            force_sampler.min_p = 0.;
            force_sampler.repetition_penalty = 1.;
            force_sampler.presence_penalty = 0.;
            force_sampler.frequency_penalty = 0.;
            force_sampler.top_k = 0;
            force_sampler.stop_flags = 0;
            force_sampler.lang_guard_flags = 0;
            let worker = Arc::clone(&self.worker);
            drop(prep);
            let draw =
                worker.sample_with(self.id, input, &force_sampler, &force, || submitted(self))?;
            ensure!(
                draw.token == end_id,
                "backend violated forced think-end mask"
            );
            self.pending = Some(draw.token);
            return Ok(draw);
        }
        let mut mask = if let Some(grammar) = &mut self.r.grammar {
            grammar.mask()?
        } else if self.r.guard.is_some() && self.reasoning_usage.allow_lang_guard() {
            vec![u32::MAX; model.vocab.bytes.len().div_ceil(32)]
        } else {
            Vec::new()
        };
        if !mask.is_empty() {
            if let Some(guard) = &self.r.guard
                && self.reasoning_usage.allow_lang_guard()
                && self.r.grammar.is_none()
            {
                model
                    .vocab
                    .guard_mask(guard, &mut mask, &model.eos, self.r.ignore_eos)?;
            }
            mask.resize(model.width.div_ceil(32), 0);
            for (word, valid) in mask.iter_mut().zip(model.valid_ids.iter()) {
                *word &= valid;
            }
            ensure!(mask.iter().any(|&w| w != 0), "empty live mask");
        }
        let mask = if mask.is_empty() {
            model.valid_ids.as_ref()
        } else {
            &mask
        };
        let worker = Arc::clone(&self.worker);
        let sampler = self.r.sampler;
        drop(prep);
        // Only immutable, ordinary decode can spend a one-token credit.
        // Grammar, string stops, priority and draft selection stay synchronous.
        let draw = if self.pipe.active() {
            let draw = worker.credit_decode(self.id, || submitted(self))?;
            self.pipe.claimed();
            draw
        } else if worker.supports_lookahead(mask)
            && allow_pipe(
                gateway.0.drafter.as_ref().map(|d| (d.pipe_restore, d.gate)),
                worker.active(),
            )
            && !self.r.priority
            && self.r.grammar.is_none()
            && self.r.guard.is_none()
            && sampler.stop_flags <= 1
        {
            let eos = if self.r.ignore_eos {
                &[][..]
            } else {
                model.eos.as_slice()
            };
            let pipe_rem = match self.thinking_budget_left() {
                Some(left) => left.max(1).min(sampler.remaining_tokens),
                None => sampler.remaining_tokens,
            };
            let lease = PipeLease::new(pipe_rem, gateway.0.drafter.is_some());
            let pipe_sampler = hdlab_core::sampling::SamplerC {
                remaining_tokens: lease.remaining,
                ..sampler
            };
            let draw = worker
                .start_decode(self.id, input, &pipe_sampler, mask, eos, || submitted(self))?;
            self.pipe = lease;
            self.pipe.claimed();
            draw
        } else {
            worker.sample_with(self.id, input, &sampler, mask, || submitted(self))?
        };
        ensure!(
            mask.is_empty() || allowed(mask, draw.token),
            "backend violated token mask"
        );
        self.pending = Some(draw.token);
        Ok(draw)
    }
    fn target_step_checked(
        &mut self,
        submitted: impl FnOnce(&mut Self),
    ) -> Result<(String, u32, u32)> {
        let draw = self.next_draw(submitted)?;
        let active = self.current()?;
        self.consume_draw(
            draw,
            active,
            self.gateway.0.model.live || self.gateway.0.drafter.is_none(),
        )
    }
    fn target_step(&mut self) -> Result<(String, u32, u32)> {
        self.current()?;
        self.target_step_checked(|_| {})
    }
    fn consume_draw(
        &mut self,
        draw: Draw,
        active: u32,
        single: bool,
    ) -> Result<(String, u32, u32)> {
        if self.generated == 0 && self.prefill_start != 0 {
            timetable::record(
                "gw_prefill_wait",
                self.prefill_start,
                timetable::now(),
                0,
                self.id,
                1,
                "",
            );
        }
        let _detok =
            timetable::Span::new("gw_detok_stop", self.generated as u64 + 1, self.id, 1, "");
        let token = draw.token;
        let m = &self.gateway.0.metrics;
        let elapsed_us = self.timing.record_token(Instant::now());
        let time = if self.generated == 0 {
            &m.ttft_us
        } else {
            &m.itl_us
        };
        time.fetch_add(elapsed_us, Relaxed);
        m.tokens.fetch_add(1, Relaxed);
        m.rows.fetch_add(1, Relaxed);
        self.generated += 1;
        self.accepted.push(token);
        self.r.sampler.remaining_tokens -= 1;
        self.r.sampler.rng_offset = draw.next_offset;
        let model = &self.gateway.0.model;
        if self.r.stop_ids.contains(&token) || (!self.r.ignore_eos && model.eos.contains(&token)) {
            self.reason = Some(if self.r.tool.is_some() {
                "tool_calls"
            } else {
                "stop"
            });
            let rest = self.r.stop.finish_valid();
            self.content.push_str(&rest);
            return Ok((rest, token, active));
        }
        if let Some(g) = &mut self.r.grammar {
            g.commit(token)?
        }
        let bytes = model
            .vocab
            .bytes
            .get(token as usize)
            .context("token missing from tokenizer")?;
        if let Some(g) = &mut self.r.guard
            && !model.eos.contains(&token)
        {
            g.advance_generation(
                bytes,
                self.r.grammar.is_some(),
                !self.reasoning_usage.allow_lang_guard(),
            )?
        }
        if !model.live {
            self.counts[token as usize] += 1;
        }
        let draw = (self.r.sampler.logprobs_requested != 0).then_some(draw);
        // Only a single ordinary draw can defer text. The mock has an
        // implicit end at target length. String stops, grammar and guard
        // must always see the text before authorizing another command.
        if single
            && !self.reasoning_usage.active
            && self.r.sampler.stop_flags & 4 == 0
            && self.r.guard.is_none()
            && self.r.grammar.is_none()
            && self.r.sampler.remaining_tokens != 0
            && (model.live || self.r.ignore_eos || self.generated != self.r.target.len())
        {
            debug_assert!(self.deferred_text.is_none());
            self.deferred_text = Some((token, draw));
            return Ok((String::new(), token, active));
        }
        let text = self
            .decoder
            .push_with_specials(
                &model.vocab,
                token,
                // @card internal
                self.r.muse_glimmer || self.r.gemma4 || self.r.deepseek_v41,
                // @end self.r.muse_glimmer,
            )?
            .unwrap_or_default();
        self.output.record_decoded(&model.vocab, draw, &text);
        self.reasoning_usage
            .consume_token(&model.vocab, token, &text);
        let mut piece = self.r.stop.push(text.as_bytes())?;
        let complete = if model.live {
            self.r
                .grammar
                .as_mut()
                .map(|g| g.accepting())
                .transpose()?
                .unwrap_or(false)
        } else {
            !self.r.ignore_eos && self.generated == self.r.target.len()
        };
        if self.r.stop.stopped() {
            self.reason = Some("stop")
        } else if complete {
            self.reason = Some(if self.r.tool.is_some() {
                "tool_calls"
            } else {
                "stop"
            });
        } else if self.r.sampler.remaining_tokens == 0 {
            self.reason = Some("length")
        }
        if self.reason.is_some() && !self.r.stop.stopped() {
            piece.push_str(&self.r.stop.finish_valid());
        }
        self.content.push_str(&piece);
        Ok((piece, token, active))
    }
    fn finish_text(&mut self, piece: String) -> Result<String> {
        let Some((token, draw)) = self.deferred_text.take() else {
            return Ok(piece);
        };
        let _detok = timetable::Span::new(
            "gw_detok_stop",
            self.generated as u64,
            self.id,
            1,
            "kind=deferred",
        );
        // IncrementalDecoder returns valid UTF-8 or retains an incomplete
        // scalar. With no string stops there is no matcher suffix to hold.
        let text = self
            .decoder
            .push_with_specials(
                &self.gateway.0.model.vocab,
                token,
                // @card internal
                self.r.muse_glimmer || self.r.gemma4 || self.r.deepseek_v41,
                // @end self.r.muse_glimmer,
            )?
            .unwrap_or_default();
        self.output
            .record_decoded(&self.gateway.0.model.vocab, draw, &text);
        self.reasoning_usage
            .consume_token(&self.gateway.0.model.vocab, token, &text);
        self.content.push_str(&text);
        Ok(text)
    }
    fn logs(&mut self, length: usize) -> Value {
        self.output
            .logs(&self.r, &self.gateway.0.model.vocab, length)
    }
    fn envelope(&self, choices: Value) -> Value {
        let object = match (self.r.chat, self.r.stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id":self.name,"model":self.gateway.0.model.name,"created":self.created,"object":object,"choices":choices})
    }
    fn call(&self, args: &str) -> Result<Value> {
        match self.r.tool.as_ref() {
            Some(crate::request::ForcedTool::Single(name)) => Ok(json!({
                "id": format!("call_{:x}", self.id),
                "type": "function",
                "function": {"name": name, "arguments": args}
            })),
            Some(crate::request::ForcedTool::AnyOf) => {
                let env: Value =
                    serde_json::from_str(args).context("invalid forced tool envelope")?;
                let name = env
                    .get("name")
                    .and_then(Value::as_str)
                    .context("missing forced tool name")?;
                let obj = env
                    .get("arguments")
                    .filter(|v| v.is_object())
                    .context("missing forced tool arguments")?;
                Ok(json!({
                    "id": format!("call_{:x}", self.id),
                    "type": "function",
                    "function": {"name": name, "arguments": obj.to_string()}
                }))
            }
            None => anyhow::bail!("missing forced tool configuration"),
        }
    }
    fn buffered(mut self) -> Result<Value> {
        let result = self.buffered_inner().inspect_err(|_| {
            // A disconnected client cancelled the request, including when
            // cancellation interrupted a worker call.
            if self.check_cancelled().is_ok() {
                self.mark_failed();
            }
        });
        self.release();
        result
    }
    fn end_decode(&self) {
        if let Some(lease) = &self.decode_lease {
            let mut done = lease.finished.lock().unwrap();
            if !*done {
                self.gateway.0.metrics.active.fetch_sub(1, Relaxed);
                *done = true;
            }
        }
    }
    pub(crate) fn release(&mut self) {
        self.end_decode();
        if self.released {
            return;
        }
        self.released = true;
        let _ = self.worker.finish(self.id);
        self.gateway.0.workers[self.replica].refresh(&self.worker);
        self.gateway.0.admit_notify.notify_waiters();
    }
    fn buffered_inner(&mut self) -> Result<Value> {
        while self.reason.is_none() {
            self.check_cancelled()?;
            let mut decoded = Ok(String::new());
            let next = self.step(None, |job| decoded = job.finish_text(String::new()));
            self.check_cancelled()?;
            let d1 = decoded?;
            if (self.r.thinking_enabled
                || self.r.auto_tools
                || self.r.muse_glimmer
                // @card internal
                || self.r.gemma4
                || self.r.deepseek_v41)
                // @end )
                && !d1.is_empty()
            {
                let _ = self
                    .output
                    .process_structured_text(&self.r, self.id, &d1, false);
            }
            let d2 = next?;
            if (self.r.thinking_enabled
                || self.r.auto_tools
                || self.r.muse_glimmer
                // @card internal
                || self.r.gemma4
                || self.r.deepseek_v41)
                // @end )
                && !d2.is_empty()
            {
                let _ = self
                    .output
                    .process_structured_text(&self.r, self.id, &d2, false);
            }
            self.emitted();
        }
        let tail = self.finish_text(String::new())?;
        if self.r.thinking_enabled
            || self.r.auto_tools
            || self.r.muse_glimmer
            // @card internal
            || self.r.gemma4
            || self.r.deepseek_v41
            // @end
        {
            let _ = self
                .output
                .process_structured_text(&self.r, self.id, &tail, true);
            if !self.output.parsed_tools.is_empty() && self.reason == Some("stop") {
                self.reason = Some("tool_calls");
            }
        }
        let mut choice =
            json!({"index":0,"finish_reason":self.reason,"logprobs":self.logs(self.content.len())});
        if self.r.chat {
            choice["message"] = if self.reason == Some("tool_calls") && self.r.tool.is_some() {
                json!({"role":"assistant","content":null,"tool_calls":[self.call(&self.content)?]})
            } else if !self.output.parsed_tools.is_empty() {
                let tcs: Vec<Value> = self
                    .output
                    .parsed_tools
                    .iter()
                    .enumerate()
                    .map(|(idx, (fname, fargs))| {
                        // @card model_deepseek_v41_flash
                        if self.r.deepseek_v41 {
                            return crate::deepseek::openai_call(self.id, idx, fname, fargs);
                        }
                        // @end
                        json!({
                            "id": format!("call_{:x}_{idx}", self.id),
                            "type": "function",
                            "function": {"name": fname, "arguments": fargs}
                        })
                    })
                    .collect();
                let content_val = if self.output.visible_content.is_empty() {
                    Value::Null
                } else {
                    json!(self.output.visible_content)
                };
                let mut msg = json!({"role":"assistant","content":content_val,"tool_calls":tcs});
                if !self.output.reasoning.is_empty() {
                    msg["reasoning_content"] = json!(self.output.reasoning);
                }
                msg
            } else if self.r.thinking_enabled
                || self.r.auto_tools
                || self.r.muse_glimmer
                // @card internal
                || self.r.gemma4
                || self.r.deepseek_v41
                // @end
            {
                let mut msg = json!({"role":"assistant","content":self.output.visible_content});
                if !self.output.reasoning.is_empty() {
                    msg["reasoning_content"] = json!(self.output.reasoning);
                }
                msg
            } else {
                json!({"role":"assistant","content":self.content})
            };
        } else {
            choice["text"] = json!(self.content)
        }
        let mut v = self.envelope(json!([choice]));
        v["usage"] = self.usage();
        v["timings"] = self.timings();
        let reason = self.prepare_publish()?;
        self.publish(reason)?;
        self.finish_slot(reason);
        Ok(v)
    }
    fn chunk(&self, delta: Value, reason: Option<&str>, logs: Value) -> Value {
        let mut choice = json!({"index":0,"finish_reason":reason,"logprobs":logs});
        if self.r.chat {
            choice["delta"] = delta
        } else {
            choice["text"] = delta
        }
        let mut value = self.envelope(json!([choice]));
        if self.r.usage {
            value["usage"] = Value::Null
        } else if reason.is_some() {
            value["timings"] = self.timings();
        }
        value
    }
    fn format_fast_content_chunk(prefix: &str, piece: &str, usage: bool) -> Result<String> {
        let suffix: &[u8] = if usage {
            br#"}}],"usage":null}"#
        } else {
            br#"}}]}"#
        };
        let mut buf = Vec::with_capacity(prefix.len() + piece.len() + 4 + suffix.len());
        buf.extend_from_slice(prefix.as_bytes());
        serde_json::to_writer(&mut buf, piece)?;
        buf.extend_from_slice(suffix);
        Ok(String::from_utf8(buf)?)
    }
    fn format_piece(&mut self, piece: String) -> Result<String> {
        if let Some(prefix) = &self.fast_chunk_prefix {
            return Self::format_fast_content_chunk(prefix, &piece, self.r.usage);
        }
        let logs = self
            .output
            .plain_logs(&self.r, &self.gateway.0.model.vocab, &piece);
        let delta = if self.r.chat {
            json!({"content":piece})
        } else {
            json!(piece)
        };
        Ok(self.chunk(delta, None, logs).to_string())
    }
    fn format_structured_pieces(&mut self, piece: &str, flush_end: bool) {
        for (delta, logs) in self.output.format(
            &self.r,
            &self.gateway.0.model.vocab,
            self.id,
            piece,
            flush_end,
        ) {
            self.pending_chunks
                .push_back(self.chunk(delta, None, logs).to_string());
        }
    }
    fn event(
        &mut self,
        stage: &mut Stage,
        tx: &tokio::sync::mpsc::Sender<String>,
    ) -> Result<String> {
        let mut active = Some(self.current()?);
        if !matches!(stage, Stage::Content) {
            self.emit_start = timetable::now();
        }
        match stage {
            Stage::Role => {
                *stage = if self.r.tool.is_some() {
                    Stage::Tool
                } else {
                    Stage::Content
                };
                Ok(self
                    .chunk(json!({"role":"assistant"}), None, Value::Null)
                    .to_string())
            }
            Stage::Tool => {
                *stage = Stage::Content;
                // An SSE tool delta cannot be retracted if the budget runs out.
                while self.reason.is_none() {
                    ensure!(!tx.is_closed(), "stream closed");
                    let piece = self.step(active.take(), |_| {})?;
                    self.finish_text(piece)?;
                }
                let logs = self.logs(self.content.len());
                if self.reason == Some("length") {
                    return Ok(self
                        .chunk(json!({"content":self.content}), None, logs)
                        .to_string());
                }
                let mut call = self.call(&self.content)?;
                call["index"] = json!(0);
                Ok(self
                    .chunk(json!({"tool_calls":[call]}), None, logs)
                    .to_string())
            }
            Stage::Content => {
                if self.r.thinking_enabled
                    || self.r.auto_tools
                    || self.r.muse_glimmer
                    // @card internal
                    || self.r.gemma4
                    || self.r.deepseek_v41
                    // @end
                {
                    while self.reason.is_none() {
                        ensure!(!tx.is_closed(), "stream closed");
                        let piece = self.step(active.take(), |_| {})?;
                        let piece = self.finish_text(piece)?;
                        self.emit_start = timetable::now();
                        self.format_structured_pieces(&piece, self.reason.is_some());
                        if let Some(first) = self.pending_chunks.pop_front() {
                            return Ok(first);
                        }
                    }
                }
                let mut previous: Option<(tokio::sync::mpsc::Permit<'_, String>, String)> = None;
                while self.reason.is_none() {
                    ensure!(!tx.is_closed(), "stream closed");
                    // step checks the owner, generation and next mask before
                    // publication. Flush N after N+1 is on the ring, before
                    // its reply can change the logprobs or visible offsets.
                    let mut sent = Ok(());
                    let next = self.step(active.take(), |job| {
                        if let Some((permit, piece)) = previous.take() {
                            // This callback runs synchronously on spawn_blocking
                            // after publication. Let runnable peers submit before
                            // spending CPU on deferred decoding and SSE.
                            if job.deferred_text.is_some() {
                                std::thread::yield_now();
                            }
                            sent = job.finish_text(piece).and_then(|piece| {
                                if piece.is_empty() {
                                    return Ok(());
                                }
                                job.emit_start = timetable::now();
                                ensure!(job.gateway.current(&job.owner), "namespace revoked");
                                let data = job.format_piece(piece)?;
                                let _write = timetable::Span::new(
                                    "gw_sse_write",
                                    0,
                                    job.id,
                                    1,
                                    "kind=reserved",
                                );
                                permit.send(data);
                                drop(_write);
                                job.emitted();
                                Ok(())
                            });
                        }
                    });
                    sent?;
                    if let Some((permit, piece)) = previous.take() {
                        self.current()?;
                        let piece = self.finish_text(piece)?;
                        if !piece.is_empty() {
                            self.emit_start = timetable::now();
                            let data = self.format_piece(piece)?;
                            let _write = timetable::Span::new(
                                "gw_sse_write",
                                0,
                                self.id,
                                1,
                                "kind=reserved",
                            );
                            permit.send(data);
                            drop(_write);
                            self.emitted();
                        }
                    }
                    let piece = next?;
                    if piece.is_empty() && self.deferred_text.is_none() {
                        continue;
                    }
                    if self.reason.is_none()
                        && let Ok(permit) = tx.try_reserve()
                    {
                        previous = Some((permit, piece));
                        continue;
                    }
                    let piece = self.finish_text(piece)?;
                    if !piece.is_empty() {
                        self.emit_start = timetable::now();
                        return self.format_piece(piece);
                    }
                }
                if self.r.stop.stopped() {
                    self.output.draws.clear();
                    self.output.pending_draws.clear();
                }
                if !self.output.parsed_tools.is_empty() && self.reason == Some("stop") {
                    self.reason = Some("tool_calls");
                }
                self.emit_start = timetable::now();
                let reason = self.prepare_publish()?;
                *stage = Stage::End(reason);
                Ok(self
                    .chunk(
                        if self.r.chat { json!({}) } else { json!("") },
                        self.reason,
                        Value::Null,
                    )
                    .to_string())
            }
            Stage::End(_) => unreachable!(),
        }
    }
    pub(super) async fn respond(mut self) -> ApiResult<Response> {
        if !self.r.stream {
            struct CancelOnDrop {
                lease: Arc<DecodeLease>,
                gateway: Gateway,
                worker: Arc<Worker>,
                id: u64,
                task: tokio::task::AbortHandle,
            }
            impl Drop for CancelOnDrop {
                fn drop(&mut self) {
                    let mut finished = self.lease.finished.lock().unwrap();
                    if !*finished {
                        self.lease.cancelled.store(true, Ordering::Release);
                        self.gateway.0.metrics.active.fetch_sub(1, Relaxed);
                        self.worker.cancel_decode(self.id);
                        *finished = true;
                        drop(finished);
                        // Also discard work still queued in the blocking pool.
                        self.task.abort();
                    }
                }
            }
            let worker = Arc::clone(&self.worker);
            let lease = Arc::new(DecodeLease::default());
            self.decode_lease = Some(lease.clone());
            let gateway = self.gateway.clone();
            let id = self.id;
            let task = tokio::task::spawn_blocking(move || self.buffered());
            let _guard = CancelOnDrop {
                lease,
                gateway,
                worker,
                id,
                task: task.abort_handle(),
            };
            let value = task
                .await
                .map_err(|_| unavailable())?
                .map_err(|_| unavailable())?;
            return Ok(Json(value).into_response());
        }
        let stage = if self.r.chat {
            Stage::Role
        } else {
            Stage::Content
        };
        let lease = Arc::new(DecodeLease::default());
        self.decode_lease = Some(lease.clone());
        Ok(Sse::new(SseStream {
            lease,
            worker: self.worker.clone(),
            id: self.id,
            pending: Some((self, stage)),
            rx: None,
        })
        .into_response())
    }
}
fn stream_error(job: &mut Generation) -> [String; 3] {
    job.mark_failed();
    let delta = if job.r.chat { json!({}) } else { json!("") };
    let error = json!({"error":{
        "type":"server_error",
        "code":"worker_unavailable",
        "message":"generation interrupted"
    }});
    [
        job.chunk(delta, Some("error"), Value::Null).to_string(),
        error.to_string(),
        "[DONE]".to_owned(),
    ]
}

struct SseStream {
    lease: Arc<DecodeLease>,
    worker: Arc<Worker>,
    id: u64,
    pending: Option<(Generation, Stage)>,
    rx: Option<tokio::sync::mpsc::Receiver<String>>,
}
impl Drop for SseStream {
    fn drop(&mut self) {
        let done = self.lease.finished.lock().unwrap();
        if !*done {
            self.lease.cancelled.store(true, Ordering::Release);
            self.worker.cancel_decode(self.id);
        }
    }
}
impl Stream for SseStream {
    type Item = Result<Event, Infallible>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if let Some((mut job, mut stage)) = self.pending.take() {
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::task::spawn_blocking(move || {
                // A tenant revoked before the first poll never started a stream.
                if !tx.is_closed() && !job.gateway.current(&job.owner) {
                    job.mark_failed();
                    let _ = tx.blocking_send(
                        json!({"error":{"type":"server_error","code":"worker_unavailable","message":"generation interrupted"}})
                            .to_string(),
                    );
                    job.release();
                    return;
                }
                let mut terminal = Vec::new();
                loop {
                    if tx.is_closed() {
                        break;
                    }
                    let data = match job
                        .pending_chunks
                        .pop_front()
                        .map_or_else(|| job.event(&mut stage, &tx), Ok)
                    {
                        Ok(data) if job.gateway.current(&job.owner) => data,
                        _ if tx.is_closed() => break,
                        _ => {
                            terminal.clear();
                            terminal.extend(stream_error(&mut job));
                            break;
                        }
                    };
                    // Once decoding ends, even the last content delta may
                    // encounter a full channel. Preserve the whole tail in order.
                    if job.reason.is_some() {
                        terminal.push(data);
                        job.emitted();
                        if matches!(stage, Stage::End(_)) {
                            break;
                        }
                        continue;
                    }
                    let write = timetable::Span::new("gw_sse_write", 0, job.id, 1, "kind=blocking");
                    if tx.blocking_send(data).is_err() {
                        break;
                    }
                    drop(write);
                    job.emitted();
                }
                // Keep teardown on this already-running blocking task so
                // runtime shutdown drains it even if the client disconnects.
                // The original sender holds EOF until the slot is released.
                let gateway = job.gateway.clone();
                let _teardown = gateway.0.teardowns.start();
                let mut finish = None;
                if let Stage::End(reason) = stage
                    && !job.failed
                {
                    if job.publish(reason).is_ok() {
                        if job.r.usage {
                            let mut value = job.envelope(json!([]));
                            value["usage"] = job.usage();
                            value["timings"] = job.timings();
                            terminal.push(value.to_string());
                        }
                        terminal.push("[DONE]".to_owned());
                        finish = Some(reason);
                    } else {
                        terminal.clear();
                        terminal.extend(stream_error(&mut job));
                    }
                }
                if !terminal.is_empty() {
                    let sender = tx.clone();
                    tokio::spawn(async move {
                        for frame in terminal {
                            if sender.send(frame).await.is_err() {
                                break;
                            }
                        }
                    });
                }
                if let Some(reason) = finish {
                    job.finish_slot(reason);
                }
                job.release();
                drop(job);
                drop(tx);
            });
            self.rx = Some(rx);
        }
        let Some(rx) = self.rx.as_mut() else {
            return std::task::Poll::Ready(None);
        };
        match rx.poll_recv(cx) {
            std::task::Poll::Ready(Some(data)) => {
                std::task::Poll::Ready(Some(Ok(Event::default().data(data))))
            }
            std::task::Poll::Ready(None) => {
                self.rx = None;
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}
enum Stage {
    Role,
    Tool,
    Content,
    End(&'static str),
}

fn schema_prefers_string(schema: &Value, vstr: &str) -> bool {
    let ty = &schema["type"];
    ty == "string"
        || ty
            .as_array()
            .is_some_and(|types| types.iter().any(|v| v == "string"))
        || schema.get("const").is_some_and(Value::is_string)
        || schema["enum"].as_array().is_some_and(|values| {
            !values.is_empty()
                && (values.iter().all(Value::is_string) || values.iter().any(|v| v == vstr))
        })
        || ["anyOf", "oneOf"].iter().any(|key| {
            schema[*key]
                .as_array()
                .is_some_and(|subs| subs.iter().any(|sub| schema_prefers_string(sub, vstr)))
        })
}

fn find_tool_call_end(buf: &str) -> Option<usize> {
    const END: &str = "</tool_call>";
    if !buf.trim_start().starts_with('{') {
        return buf.find(END);
    }
    let mut in_string = false;
    let mut escaped = false;
    for (i, byte) in buf.bytes().enumerate() {
        match byte {
            _ if escaped => escaped = false,
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'<' if !in_string && buf[i..].starts_with(END) => return Some(i),
            _ => {}
        }
    }
    None
}

fn parse_tool_call_block(r: &Prepared, inner: &str) -> Option<(String, String)> {
    let trimmed = inner.trim();
    if trimmed.starts_with('{')
        && let Ok(v) = serde_json::from_str::<Value>(trimmed)
        && let Some(fname) = v.get("name").and_then(Value::as_str)
        && r.tool_properties.contains_key(fname)
    {
        let args_str = match v.get("arguments") {
            Some(obj @ Value::Object(_)) => obj.to_string(),
            Some(Value::String(s)) => match serde_json::from_str::<Value>(s).ok()? {
                obj @ Value::Object(_) => obj.to_string(),
                _ => return None,
            },
            Some(_) => return None,
            None => "{}".to_owned(),
        };
        return Some((fname.to_owned(), args_str));
    }
    if let Some(after_eq) = trimmed.strip_prefix("<function=") {
        let gt = after_eq.find('>')?;
        let fname = after_eq[..gt].trim();
        if fname.is_empty() {
            return None;
        }
        let props = r.tool_properties.get(fname)?;
        let body_full = &after_eq[gt + 1..];
        let body = body_full.strip_suffix("</function>")?;
        let mut args = serde_json::Map::new();
        let mut rest = body;
        while !rest.trim().is_empty() {
            let after_peq = rest.trim_start().strip_prefix("<parameter=")?;
            let pgt = after_peq.find('>')?;
            let pname = after_peq[..pgt].trim();
            let val_rest = &after_peq[pgt + 1..];
            let (raw_val, next_rest) = val_rest.split_once("</parameter>")?;
            if pname.is_empty() || pname.contains('<') || raw_val.contains("<parameter=") {
                return None;
            }
            let vstr = raw_val.strip_prefix('\n').unwrap_or(raw_val);
            let vstr = vstr.strip_suffix('\n').unwrap_or(vstr);
            let val = if schema_prefers_string(&props[pname], vstr) {
                Value::String(vstr.to_owned())
            } else {
                match serde_json::from_str::<Value>(vstr.trim()) {
                    Ok(
                        v @ (Value::Object(_)
                        | Value::Array(_)
                        | Value::Number(_)
                        | Value::Bool(_)
                        | Value::Null),
                    ) => v,
                    _ => Value::String(vstr.to_owned()),
                }
            };
            args.insert(pname.to_owned(), val);
            rest = next_rest;
        }
        let args_str = serde_json::to_string(&Value::Object(args)).ok()?;
        return Some((fname.to_owned(), args_str));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_draw(token: u32) -> Draw {
        Draw {
            token,
            logprob: -1.,
            top: vec![],
            next_offset: 0,
        }
    }

    #[test]
    fn first_token_includes_admission_but_prefill_rate_excludes_queue_and_decode() {
        let start = Instant::now() - Duration::from_millis(100);
        let mut timing = RequestTiming::new(start, Duration::from_millis(20));
        timing.record_token(start + Duration::from_millis(125));
        timing.record_token(start + Duration::from_millis(130));
        let ttft = timing.ttft_us.unwrap();
        assert_eq!(ttft as f64 / 1000.0, 125.0);
        assert_eq!(timing.prefill_rate(10, ttft), 500.0);
        assert_eq!(
            RequestTiming::new(start, Duration::ZERO).prefill_rate(10, ttft),
            80.0
        );
    }

    #[test]
    fn verified_chain_counts_through_closing_token() {
        for (chain, expected) in [
            (vec!["plan", "</think>", "a", "b", "c"], 2),
            (vec!["plan</th", "ink>", "a", "b", "c"], 2),
        ] {
            let mut usage = ReasoningUsage {
                active: true,
                ..Default::default()
            };
            for piece in chain {
                usage.consume(piece);
            }
            assert_eq!(usage.tokens, expected);
        }
    }

    #[test]
    fn structured_flush_discards_stopped_scores() {
        let model = Model::mock().unwrap();
        let req=serde_json::from_value(json!({"messages":[{"role":"user","content":"hi"}],"stream":true,"stop":["STOP"],"logprobs":true})).unwrap();
        let mut r = request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
        r.thinking_enabled = true;
        let mut output = OutputState {
            in_reasoning: true,
            ..Default::default()
        };
        let mut recorded = String::new();
        for &b in b"planSTOP" {
            output.record_decoded(
                &model.vocab,
                Some(test_draw(b.into())),
                std::str::from_utf8(&[b]).unwrap(),
            );
            let piece = r.stop.push(&[b]).unwrap();
            for (_, logs) in output.format(&r, &model.vocab, 1, &piece, r.stop.stopped()) {
                for score in logs["content"].as_array().unwrap() {
                    recorded.push_str(score["token"].as_str().unwrap());
                }
            }
        }
        assert!(r.stop.stopped() && output.draws.is_empty());
        assert_eq!(recorded, "plan");
    }

    fn stream_scores(tokens: &[&str], stops: &[&str], thinking: bool) -> (String, String) {
        let mut model = Model::mock().unwrap();
        let req = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "stream":true,"stop":stops,"logprobs":true
        }))
        .unwrap();
        let mut r = request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
        r.thinking_enabled = thinking;
        let mut output = OutputState {
            in_reasoning: thinking,
            ..Default::default()
        };
        let mut emitted = String::new();
        let mut recorded = String::new();
        for (i, token) in tokens.iter().enumerate() {
            model.vocab.bytes[i] = token.as_bytes().to_vec();
            output.record_decoded(&model.vocab, Some(test_draw(i as u32)), token);
            let piece = r.stop.push(token.as_bytes()).unwrap();
            emitted.push_str(&piece);
            let chunks = if thinking {
                output.format(&r, &model.vocab, 1, &piece, r.stop.stopped())
            } else {
                vec![(Value::Null, output.plain_logs(&r, &model.vocab, &piece))]
            };
            for (_, logs) in chunks {
                for score in logs["content"].as_array().unwrap() {
                    recorded.push_str(score["token"].as_str().unwrap());
                }
            }
            assert!(emitted.starts_with(&recorded));
        }
        assert!(r.stop.stopped());
        (emitted, recorded)
    }

    #[test]
    fn plain_stream_releases_held_prefix_without_stopped_score() {
        let (text, scores) = stream_scores(&["ab", "c"], &["bx", "c"], false);
        assert_eq!(text, "ab");
        assert_eq!(scores, "ab");
    }

    #[test]
    fn thinking_stream_excludes_tokens_overlapping_stop() {
        for prefix in ["plan", "plan</think>"] {
            for (tokens, suffix, scored) in [
                (vec![prefix, " alpha", "STOP"], " alpha", " alpha"),
                (vec![prefix, "alphaSTOP"], "alpha", ""),
                (vec![prefix, " STOP"], " ", ""),
                (vec![prefix, "alphaST", "OP"], "alpha", ""),
            ] {
                let (text, scores) = stream_scores(&tokens, &["STOP"], true);
                assert_eq!(text, format!("{prefix}{suffix}"));
                assert_eq!(scores, format!("{prefix}{scored}"));
            }
        }
    }

    #[test]
    fn auto_guard_selects_answer_script_after_reasoning() {
        let model = Model::mock().unwrap();
        let req = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],"lang_guard":"auto"
        }))
        .unwrap();
        let r = request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
        let mut guard = r.guard.unwrap();
        let mut usage = ReasoningUsage {
            active: true,
            ..Default::default()
        };
        for text in ["<think>English reasoning", "</thi", "nk>", "안녕하세요"] {
            guard
                .advance_generation(text.as_bytes(), false, usage.active)
                .unwrap();
            usage.consume(text);
        }
        assert_eq!(guard.script, Some(hdlab_core::sampling::Script::Hangul));
    }

    fn tool_request(format: Value) -> (Model, Prepared) {
        let mut model = Model::mock().unwrap();
        model.live = true;
        model.chatml = true;
        let req = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "response_format":format,
            "tools":[{"type":"function","function":{"name":"f",
                "parameters":{"type":"object","properties":{"a":{"type":"string"}}}
            }}]
        }))
        .unwrap();
        let r = request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
        (model, r)
    }

    #[test]
    fn decoded_spans_skip_specials_and_hold_stop_scores() {
        let mut model = Model::mock().unwrap();
        model.vocab.bytes[256] = b"\xff<|im_start|>".to_vec();
        model.vocab.bytes[1] = b"hello".to_vec();
        for stream in [false, true] {
            let req = serde_json::from_value(
                json!({"prompt":"hi","logprobs":3,"stream":stream,"stop":["STOP"]}),
            )
            .unwrap();
            let mut r =
                request::prepare(req, false, &model, vision::Bounds::default(), 4096).unwrap();
            let mut output = OutputState::default();
            let mut tokens = Vec::new();
            let mut offsets = Vec::new();
            let mut decoder = IncrementalDecoder::default();
            for id in [
                256,
                1,
                0x80,
                b'S' as u32,
                b'T' as u32,
                b'O' as u32,
                b'P' as u32,
            ] {
                let decoded = match id {
                    256 => String::new(),
                    1 => "hello".to_owned(),
                    _ => decoder.push(&model.vocab, id).unwrap().unwrap_or_default(),
                };
                output.record_decoded(&model.vocab, Some(test_draw(id)), &decoded);
                let piece = r.stop.push(decoded.as_bytes()).unwrap();
                if stream {
                    let logs = output.plain_logs(&r, &model.vocab, &piece);
                    tokens.extend_from_slice(logs["tokens"].as_array().unwrap());
                    offsets.extend_from_slice(logs["text_offset"].as_array().unwrap());
                }
            }
            assert!(r.stop.stopped());
            if !stream {
                let logs = output.logs(&r, &model.vocab, "hello\u{FFFD}".len());
                tokens.extend_from_slice(logs["tokens"].as_array().unwrap());
                offsets.extend_from_slice(logs["text_offset"].as_array().unwrap());
            }
            assert_eq!(json!(tokens), json!(["hello", "bytes:\\x80"]));
            assert_eq!(json!(offsets), json!([0, 5]));
            assert_eq!(output.visible, 8);
            assert_eq!(output.draws.len(), 4);
        }
    }

    #[test]
    fn split_scalar_and_legacy_candidates_keep_distinct_bytes() {
        let mut model = Model::mock().unwrap();
        model.vocab.bytes[1] = b"bytes:\\x80".to_vec();
        let req = serde_json::from_value(json!({"prompt":"hi","logprobs":3})).unwrap();
        let r = request::prepare(req, false, &model, vision::Bounds::default(), 4096).unwrap();
        let mut output = OutputState::default();
        let mut decoder = IncrementalDecoder::default();
        for b in "한".bytes() {
            let mut draw = test_draw(b.into());
            draw.top = vec![(128, -1.), (129, -2.), (1, -3.)];
            let decoded = decoder
                .push(&model.vocab, draw.token)
                .unwrap()
                .unwrap_or_default();
            output.record_decoded(&model.vocab, Some(draw), &decoded);
        }
        let logs = output.logs(&r, &model.vocab, 3);
        assert_eq!(logs["text_offset"], json!([0, 1, 2]));
        assert_eq!(
            logs["top_logprobs"][0],
            json!({"bytes:\\x80":-1.0,"bytes:\\x81":-2.0,"token_id:1:bytes:\\x80":-3.0})
        );
    }

    #[test]
    fn json_tool_end_ignores_quoted_tags_across_chunks() {
        let (_, r) = tool_request(Value::Null);
        for value in [
            "</tool_call>",
            "\"</tool_call>\"",
            "slash\\",
            "\\\"</tool_call>",
        ] {
            let args = json!({"a":value});
            let body = json!({"name":"f","arguments":args});
            let prefix = format!("<tool_call>  {body}");
            let text = format!("{prefix}</tool_call>\n\nHello");
            for size in [1, text.len()] {
                let mut output = OutputState::default();
                for chunk in text.as_bytes().chunks(size) {
                    output.process_structured_text(
                        &r,
                        1,
                        std::str::from_utf8(chunk).unwrap(),
                        false,
                    );
                }
                output.process_structured_text(&r, 1, "", true);
                assert_eq!(output.parsed_tools, [("f".to_owned(), args.to_string())]);
                assert_eq!(output.visible_content, "Hello");
            }
            let mut partial = OutputState::default();
            partial.process_structured_text(&r, 1, &prefix, false);
            assert!(partial.in_tool_call);
            partial.process_structured_text(&r, 1, "", true);
            assert_eq!(partial.visible_content, prefix);
            assert!(partial.parsed_tools.is_empty());
        }
    }

    #[test]
    fn thinking_newlines_are_independent_of_chunk_boundaries() {
        let (_, mut r) = tool_request(Value::Null);
        r.thinking_enabled = true;
        let text = "plan</think>\n\nHello";
        for auto_tools in [false, true] {
            r.auto_tools = auto_tools;
            for chunks in [
                vec![text],
                vec!["plan", "</think>", "\n", "\n", "Hello"],
                (0..text.len()).map(|i| &text[i..i + 1]).collect(),
            ] {
                let mut output = OutputState {
                    in_reasoning: true,
                    ..Default::default()
                };
                for piece in chunks {
                    output.process_structured_text(&r, 1, piece, false);
                }
                output.process_structured_text(&r, 1, "", true);
                assert_eq!(output.reasoning, "plan");
                assert_eq!(output.visible_content, "Hello");
            }
        }
    }

    #[test]
    fn worker_write_lock_preserves_readiness_and_metrics() {
        let (g, _) = test_gateway();
        let before = health_payload(&g).1;
        let _guard = g.0.workers[0].worker.write().unwrap();
        assert!(g.available());
        futures::executor::block_on(async {
            let Json(body) = health(State(g.clone())).await;
            assert_eq!(body["ready"], true);
            assert_eq!(body["replicas"][0]["ready"], true);
            assert_eq!(body["replicas"][0]["failure_reason"], Value::Null);
            assert_eq!(body["replicas"], before["replicas"]);
            assert_eq!(body["active_route"], "off");
            assert_eq!(body["green_ctx_active"], false);
            let runtime = &body["runtime"];
            assert_eq!(runtime["active_route"], "off");
            assert_eq!(runtime["drafter_roles"], json!([]));
            assert_eq!(runtime["green_ctx_configured"], false);
            assert_eq!(runtime["green_ctx_active"], false);
            assert_eq!(runtime["bucket_b"].as_object().unwrap().len(), 7);
            assert_eq!(body["draft_k"], 0);
            assert_eq!(body["n_verify_cap"], 0);
            assert_eq!(
                health_ready(State(g.clone())).await.status(),
                StatusCode::OK
            );
            let report = metrics(State(g.clone())).await;
            assert!(report.contains("hdlab_kv_free_ratio{replica=\"0\"} "));
            assert!(report.contains("hdlab_decode_steps_total{replica=\"0\"} 0\n"));
            assert!(report.contains("hdlab_slot_verify_steps_total{replica=\"0\"} 0\n"));
            assert!(report.contains("hdlab_hbm_bytes_total 0\n"));
            assert!(report.contains("hdlab_free_slots 1\n"));
        });
    }

    #[test]
    fn green_context_requires_a_ready_worker() {
        let (g, _) = test_gateway();
        let replica = &g.0.workers[0];
        let _guard = replica.worker.write().unwrap();
        for (ready, active) in [(true, true), (false, true), (true, false)] {
            {
                let mut snapshot = replica.snapshot.lock().unwrap();
                snapshot.ready = ready;
                snapshot.green_ctx_active = active;
            }
            let body = health_payload(&g).1;
            assert_eq!(body["runtime"]["green_ctx_active"], ready && active);
            assert_eq!(body["green_ctx_active"], ready && active);
        }
    }

    #[test]
    fn invalid_tool_call_preserves_following_newlines() {
        let (model, r) = tool_request(Value::Null);
        let text = "<tool_call>invalid</tool_call>\n\nAnswer";
        for split in 0..=text.len() {
            let (first, last) = text.split_at(split);
            let mut buffered = OutputState::default();
            buffered.process_structured_text(&r, 1, first, false);
            buffered.process_structured_text(&r, 1, last, true);
            assert_eq!(buffered.visible_content, text, "split {split}");
            assert!(buffered.parsed_tools.is_empty());

            let mut stream = OutputState::default();
            let mut chunks = stream.format(&r, &model.vocab, 1, first, false);
            chunks.extend(stream.format(&r, &model.vocab, 1, last, true));
            let content: String = chunks
                .iter()
                .map(|(d, _)| d["content"].as_str().unwrap())
                .collect();
            assert_eq!(content, text, "split {split}");
            assert!(stream.parsed_tools.is_empty());
        }
    }

    #[test]
    fn automatic_tools_require_declared_names_and_object_arguments() {
        let (model, r) = tool_request(Value::Null);
        for inner in [
            r#"{"name":"other"}"#,
            "<function=other></function>",
            "prefix <function=f></function>",
            r#"{"name":"f","arguments":"invalid"}"#,
            r#"{"name":"f","arguments":[1,2]}"#,
            r#"{"name":"f","arguments":"[1,2]"}"#,
        ] {
            let text = format!("<tool_call>{inner}</tool_call>");
            let mut buffered = OutputState::default();
            buffered.process_structured_text(&r, 1, &text, true);
            assert_eq!(buffered.visible_content, text);
            assert!(buffered.parsed_tools.is_empty());
            let mut stream = OutputState::default();
            let mut chunks = stream.format(&r, &model.vocab, 1, &text[..14], false);
            chunks.extend(stream.format(&r, &model.vocab, 1, &text[14..], true));
            assert_eq!(
                chunks
                    .iter()
                    .map(|(d, _)| d["content"].as_str().unwrap())
                    .collect::<String>(),
                text
            );
            assert!(stream.parsed_tools.is_empty());
        }
        for inner in [
            r#"{"name":"f","arguments":{"a":"x"}}"#,
            r#"{"name":"f","arguments":"{\"a\":\"x\"}"}"#,
            "<function=f>\r\n<parameter=a>\nx\n</parameter>\r\n</function>",
        ] {
            assert_eq!(
                parse_tool_call_block(&r, inner).unwrap(),
                ("f".into(), r#"{"a":"x"}"#.into())
            );
        }
    }

    fn test_gateway() -> (Gateway, HeaderMap) {
        let exe = std::env::current_exe().unwrap();
        let server = exe
            .ancestors()
            .find(|dir| dir.ends_with("deps") || dir.ends_with("build"))
            .and_then(Path::parent)
            .expect("Cargo profile directory")
            .join("hdlab-serve");
        let gateway = Gateway::mock(&server, &["test"], 1, 1, vision::Bounds::default()).unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("authorization", "Bearer test".parse().unwrap());
        (gateway, headers)
    }

    #[test]
    fn late_vram_prefix_survives_capacity_eviction_only() -> Result<()> {
        let (gateway, headers) = test_gateway();
        let worker = gateway.0.workers[0].worker.read().unwrap().clone();
        for (request, revocation) in [
            (1, None),
            (2, Some(json!({"id": "entry"}))),
            (3, Some(json!({"cache_salt": "salt"}))),
            (4, Some(json!({}))),
        ] {
            let owner = gateway
                .auth(&headers)
                .and_then(|o| gateway.scoped(o, Some("salt"), None))
                .map_err(|e| anyhow::anyhow!(e.2))?;
            {
                let mut tenants = gateway.0.tenants.lock().unwrap();
                let tenant = tenants.get_mut(&owner.key).unwrap();
                tenant.entries.insert(
                    "entry".into(),
                    Entry {
                        ns: owner.ns.clone(),
                        vram_ref: None,
                        cut_ref: None,
                        checkpoint: None,
                        pin: None,
                        used: Instant::now(),
                    },
                );
                if revocation.is_none() {
                    tenant.entries.remove("entry");
                }
            }
            if let Some(body) = &revocation {
                let Json(result) = revoke(&gateway, &headers, &serde_json::to_vec(body)?, true)
                    .map_err(|e| anyhow::anyhow!(e.2))?;
                assert_eq!(result["count"], 1);
            }

            // Model a late save under the original namespace after removal.
            // The ID must exist before the guard, even for a namespace reset.
            let prompt = [request as u32; 128];
            worker
                .begin_request(request, *owner.ns, &prompt, None, 1, false)?
                .unwrap();
            let id = worker.finish_with_prefix(request, &prompt, true)?.unwrap();
            let contains = || worker.vram_contains(worker.generation(), id, *owner.ns);
            assert!(contains());
            let mut tenants = gateway.0.tenants.lock().unwrap();
            let tenant = tenants.get_mut(&owner.key).unwrap();
            tenant.record_retained_prefix(&owner, "entry", &worker, id);
            assert_eq!(contains(), revocation.is_none(), "{revocation:?}");
            assert!(!tenant.entries.contains_key("entry"));
        }
        Ok(())
    }

    // @card model_deepseek_v41_flash
    async fn check_inference(app: &Router, path: &str, options: Value, status: u16) {
        use axum::body::{Body, to_bytes};
        use tower::ServiceExt;
        let mut body = json!({"model": MOCK_MODEL,"max_tokens": 3});
        if path == "/v1/chat/completions" {
            body["messages"] = json!([{"role":"user","content":"hi"}]);
        } else {
            body["prompt"] = json!("hi");
        }
        body.as_object_mut()
            .unwrap()
            .extend(options.as_object().unwrap().clone());
        let req = axum::http::Request::post(path)
            .header("authorization", "Bearer test")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(req).await.unwrap();
        let code = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
        let result: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(code, status, "{path} {options}: {result}");
        if status == 400 {
            assert_eq!(result["error"]["type"], "invalid_request_error");
        }
    }
    // @end

    #[tokio::test]
    async fn deepseek_sampler_http_admission() {
        let (mut gateway, _) = test_gateway();
        Arc::get_mut(&mut gateway.0).unwrap().model.deepseek_v41 = true;
        let app = gateway.router();
        for path in ["/v1/chat/completions", "/v1/completions"] {
            for options in [
                json!({"logprobs":true}),
                if path == "/v1/chat/completions" {
                    json!({"logprobs":true,"top_logprobs":2})
                } else {
                    json!({"logprobs":2})
                },
                json!({"min_p":0.01}),
                json!({"presence_penalty":-0.5}),
                json!({"frequency_penalty":0.5}),
                json!({"repetition_penalty":1.1}),
            ] {
                check_inference(&app, path, options, 200).await;
            }
            check_inference(&app, path, json!({"repetition_penalty":0}), 400).await;
            check_inference(&app, path, json!({"top_logprobs":0}), 400).await;
            check_inference(&app, path, json!({}), 200).await;
            check_inference(
                &app,
                path,
                json!({"logprobs":false,"min_p":0,
                "presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1}),
                200,
            )
            .await;
        }
    }

    #[tokio::test]
    async fn deepseek_thinking_http_compatibility() {
        for family in ["deepseek", "qwen", "glimmer", "gemma"] {
            let (mut gateway, _) = test_gateway();
            let model = &mut Arc::get_mut(&mut gateway.0).unwrap().model;
            model.deepseek_v41 = family == "deepseek";
            model.chatml = family == "qwen";
            model.qwen38 = model.chatml;
            model.muse_glimmer = family == "glimmer";
            model.gemma4 = family == "gemma";
            model.thinking_template = true;
            let app = gateway.router();
            let path = "/v1/chat/completions";
            for kind in ["enabled", "disabled"] {
                check_inference(&app, path, json!({"thinking":{"type":kind}}), 200).await;
            }
            for options in [
                json!({"thinking":{"type":"unknown"}}),
                json!({"thinking":{"other":1}}),
                json!({"thinking":"enabled"}),
                json!({"enable_thinking":{},"thinking_mode":"chat"}),
                json!({"thinking_mode":false}),
                json!({"thinking_mode":"other"}),
                json!({"drop_thinking":[]}),
            ] {
                check_inference(
                    &app,
                    path,
                    options,
                    if family == "deepseek" { 400 } else { 200 },
                )
                .await;
            }
        }
    }

    #[test]
    fn automatic_tools_preserve_content_and_json_argument_markup() {
        let (gateway, headers) = test_gateway();
        let call =
            r#"<tool_call>{"name":"echo","arguments":{"text":"<function=example>"}}</tool_call>"#;
        for prefix in ["", "    explanation\n", "   ", "\n"] {
            let text = format!("{prefix}{call}");
            for stream in [false, true] {
                let req = serde_json::from_value(json!({
                    "messages":[{"role":"user","content":text}],
                    "tools":[{"type":"function","function":{"name":"echo"}}],
                    "tool_choice":"auto", "stream":stream, "max_tokens":128, "temperature":0
                }))
                .unwrap();
                let r =
                    request::prepare(req, true, &gateway.0.model, vision::Bounds::default(), 4096)
                        .unwrap();
                let owner = gateway.auth(&headers).map_err(|e| e.2).unwrap();
                let mut job = gateway
                    .admit(
                        owner,
                        r,
                        timetable::now(),
                        Instant::now(),
                        &AtomicBool::new(false),
                    )
                    .map_err(|e| e.2)
                    .unwrap();
                let expected =
                    json!({"name":"echo","arguments":r#"{"text":"<function=example>"}"#});
                if stream {
                    let (tx, _rx) = tokio::sync::mpsc::channel(4);
                    let mut stage = Stage::Content;
                    let mut event = || {
                        serde_json::from_str::<Value>(&job.event(&mut stage, &tx).unwrap()).unwrap()
                    };
                    let mut content = String::new();
                    loop {
                        let chunk = event();
                        let delta = &chunk["choices"][0]["delta"];
                        if let Some(piece) = delta["content"].as_str() {
                            content.push_str(piece);
                        } else {
                            assert_eq!(delta["tool_calls"][0]["function"], expected);
                            break;
                        }
                    }
                    assert_eq!(content, prefix);
                    assert_eq!(event()["choices"][0]["finish_reason"], "tool_calls");
                } else {
                    let choice = &job.buffered().unwrap()["choices"][0];
                    assert_eq!(choice["message"]["tool_calls"][0]["function"], expected);
                    assert_eq!(
                        choice["message"]["content"],
                        json!((!prefix.is_empty()).then_some(prefix))
                    );
                    assert_eq!(choice["finish_reason"], "tool_calls");
                }
            }
        }
    }

    #[tokio::test]
    async fn stream_delivers_finish_usage_and_done_before_slot_teardown() {
        use futures::StreamExt;

        let (gateway, headers) = test_gateway();
        let owner = gateway.auth(&headers).map_err(|e| e.2).unwrap();
        let req = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hello"}],
            "stream":true, "stream_options":{"include_usage":true}, "max_tokens":1
        }))
        .unwrap();
        let r =
            request::prepare(req, true, &gateway.0.model, vision::Bounds::default(), 4096).unwrap();
        let job = gateway
            .admit(
                owner,
                r,
                timetable::now(),
                Instant::now(),
                &AtomicBool::new(false),
            )
            .map_err(|e| e.2)
            .unwrap();
        let worker = job.worker.clone();
        let (release, gate) = tokio::sync::oneshot::channel();
        *gateway.0.teardowns.gate.lock().unwrap() = Some(gate);
        let response = job.respond().await.map_err(|e| e.2).unwrap();
        let mut body = response.into_body().into_data_stream();
        // The gate stays closed until the client sees [DONE]. The timeout
        // only turns a deadlock into a test failure.
        let chunks = tokio::time::timeout(Duration::from_secs(5), async {
            let mut chunks = Vec::<Value>::new();
            loop {
                let frame = body.next().await.unwrap().unwrap();
                let data = std::str::from_utf8(&frame)
                    .unwrap()
                    .trim()
                    .strip_prefix("data: ")
                    .unwrap();
                if data == "[DONE]" {
                    break chunks;
                }
                chunks.push(serde_json::from_str(data).unwrap());
            }
        })
        .await
        .expect("terminal SSE blocked on slot teardown");
        let [.., finish, usage] = chunks.as_slice() else {
            panic!("missing terminal chunks: {chunks:?}");
        };
        assert_eq!(finish["choices"][0]["finish_reason"], "length");
        assert_eq!(usage["usage"]["completion_tokens"], 1);
        assert_eq!(worker.active(), 1);
        let name = finish["id"].as_str().unwrap();
        assert!(
            gateway.0.tenants.lock().unwrap()[&hash(b"test")]
                .entries
                .contains_key(name)
        );
        let metrics = &gateway.0.metrics;
        assert_eq!(metrics.active.load(Relaxed), 0);
        assert_eq!(
            metrics.finish.each_ref().map(|n| n.load(Relaxed)),
            [0, 1, 0, 0, 0]
        );
        release.send(()).unwrap();
        assert!(body.next().await.is_none());
        assert_eq!(worker.active(), 0);
    }

    #[tokio::test]
    async fn full_terminal_channel_does_not_hold_the_slot() {
        use futures::StreamExt;

        let (gateway, headers) = test_gateway();
        let worker = gateway.0.workers[0].worker.read().unwrap().clone();
        // After the role frame, sixteen byte tokens fill the channel.
        // Leave the reader paused until the worker has released its slot.
        let request = json!({
            "model": MOCK_MODEL, "messages":[{"role":"user","content":"abcdefghijklmnop"}],
            "stream":true, "max_tokens":16, "temperature":0
        });
        let response = inference(gateway, headers, request.to_string().into(), true)
            .await
            .map_err(|e| e.2)
            .unwrap();
        let mut body = response.into_body().into_data_stream();
        assert_eq!(worker.active(), 1);
        body.next().await.unwrap().unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while worker.active() != 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("full SSE channel held a finished slot");
        let frames = body.collect::<Vec<_>>().await;
        assert_eq!(frames.len(), 18);
        assert_eq!(
            frames.last().unwrap().as_ref().unwrap().as_ref(),
            b"data: [DONE]\n\n"
        );
    }

    #[tokio::test]
    async fn immediate_reuse_after_done_waits_for_the_only_slot() {
        use axum::body::Body;
        use futures::StreamExt;
        use tower::ServiceExt;

        let (gateway, _) = test_gateway();
        let app = gateway.clone().router();
        let request = || {
            app.clone().oneshot(
                axum::http::Request::post("/v1/completions")
                    .header("authorization", "Bearer test")
                    .body(Body::from(
                        json!({
                            "model": MOCK_MODEL, "prompt":"hello", "stream":true, "max_tokens":1
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
        };
        let teardowns = &gateway.0.teardowns;
        let mut response = request().await.unwrap();
        for attempt in 1..=100 {
            let (release, gate) = tokio::sync::oneshot::channel();
            *teardowns.gate.lock().unwrap() = Some(gate);
            let (waiting, blocked) = tokio::sync::oneshot::channel();
            *teardowns.waiting.lock().unwrap() = Some(waiting);
            let mut body = response.into_body().into_data_stream();
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let frame = body.next().await.unwrap().unwrap();
                    if frame.as_ref() == b"data: [DONE]\n\n" {
                        break;
                    }
                }
            })
            .await
            .expect("DONE blocked behind teardown");
            drop(body);
            // Keep ABORT gated until the next HTTP request actually finds
            // the only slot busy. No sleeps or assumptions about IPC speed.
            let next = request();
            tokio::pin!(next);
            tokio::select! {
                result = blocked => { result.unwrap(); release.send(()).unwrap(); },
                early = &mut next => panic!("request {attempt} returned early: {:?}", early.unwrap().status()),
                _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("admission never waited"),
            }
            response = next.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "request {attempt}");
        }
        axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        assert_eq!(gateway.0.metrics.pressure.load(Relaxed), 0);
    }

    #[test]
    fn stream_error_terminates_in_order() {
        let (gateway, headers) = test_gateway();
        let owner = gateway.auth(&headers).map_err(|e| e.2).unwrap();
        let req = serde_json::from_value(json!({"messages":[{"role":"user","content":"hello"}],"stream":true,"lang_guard":"hangul"})).unwrap();
        let r =
            request::prepare(req, true, &gateway.0.model, vision::Bounds::default(), 4096).unwrap();
        let mut job = gateway
            .admit(
                owner,
                r,
                timetable::now(),
                Instant::now(),
                &AtomicBool::new(false),
            )
            .map_err(|e| e.2)
            .unwrap();
        job.reasoning_usage.active = true;
        assert!(allowed(&job.mock_proposal().unwrap().1, b'h'.into()));
        job.reasoning_usage.active = false;
        assert!(!allowed(&job.mock_proposal().unwrap().1, b'h'.into()));
        let [chunk, event, done] = stream_error(&mut job);
        assert!(job.failed);
        let chunk: Value = serde_json::from_str(&chunk).unwrap();
        assert_eq!(chunk["choices"][0]["finish_reason"], "error");
        let event: Value = serde_json::from_str(&event).unwrap();
        assert_eq!(event["error"]["code"], "worker_unavailable");
        assert_eq!(event["error"]["type"], "server_error");
        assert_eq!(done, "[DONE]");
    }

    #[test]
    fn json_grammar_preserves_literal_tool_markup() {
        let text = r#"{"example":"<tool_call><function=f></function></tool_call>"}"#;
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"schema":{"type":"object"}}}),
        ] {
            let (model, r) = tool_request(format);
            assert!(r.grammar.is_some() && !r.auto_tools && r.tool.is_none());
            let mut output = OutputState::default();
            let chunks = output.format(&r, &model.vocab, 1, text, true);
            assert_eq!(chunks[0].0, json!({"content":text}));
            assert!(output.parsed_tools.is_empty());
        }
    }

    #[test]
    fn xml_declared_strings_round_trip() {
        let (_, r) = tool_request(Value::Null);
        for value in [
            "Seoul",
            "123",
            "false",
            "  padded  ",
            "\nline\n",
            "\r",
            "line\r",
        ] {
            let args = json!({"a":value});
            let xml = request::format_tool_call_xml("f", &args);
            let inner = xml
                .strip_prefix("<tool_call>")
                .unwrap()
                .strip_suffix("</tool_call>")
                .unwrap();
            let (name, parsed) = parse_tool_call_block(&r, inner).unwrap();
            assert_eq!(name, "f");
            assert_eq!(serde_json::from_str::<Value>(&parsed).unwrap(), args);
        }
    }

    #[test]
    fn xml_tool_preserves_declared_strings() {
        let mut model = Model::mock().unwrap();
        model.live = true;
        model.chatml = true;
        let xml = concat!(
            "<tool_call><function=f><parameter=a>123</parameter>",
            "<parameter=b>false</parameter><parameter=c>123</parameter>",
            "<parameter=d>\n  false \n</parameter>",
            "<parameter=e>123</parameter><parameter=f>true</parameter>",
            "<parameter=g>null</parameter><parameter=h>456</parameter></function></tool_call>"
        );
        for stream in [false, true] {
            let req = serde_json::from_value(json!({
                "messages":[{"role":"user","content":"hi"}],
                "stream":stream,
                "tools":[{"type":"function","function":{
                    "name":"f","parameters":{"type":"object","properties":{
                        "a":{"type":"string"}, "b":{"type":"string"},
                        "c":{"type":"integer"}, "d":{"type":["string","boolean"]},
                        "e":{"enum":["123","456"]}, "f":{"const":"true"},
                        "g":{"anyOf":[{"enum":["null"]}]},
                        "h":{"oneOf":[{"enum":[123,"456"]}]}
                    }}
                }}]
            }))
            .unwrap();
            let r = request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
            assert!(r.auto_tools);
            let mut output = OutputState::default();
            let args = if stream {
                let chunks = output.format(&r, &model.vocab, 1, xml, true);
                chunks[0].0["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            } else {
                output.process_structured_text(&r, 1, xml, true);
                output.parsed_tools[0].1.clone()
            };
            assert_eq!(
                serde_json::from_str::<Value>(&args).unwrap(),
                json!({"a":"123","b":"false","c":123,"d":"  false ",
                       "e":"123","f":"true","g":"null","h":"456"})
            );
        }
    }

    #[test]
    fn final_structured_step_is_fifo_and_drains_each_draw_once() {
        let model = Model::mock().unwrap();
        let req = serde_json::from_value(
            json!({"messages":[{"role":"user","content":"hi"}],"stream":true,"logprobs":true,"tool_choice":"auto","tools":[
                {"type":"function","function":{"name":"one"}},{"type":"function","function":{"name":"two"}}]}),
        )
        .unwrap();
        let mut r = request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
        r.thinking_enabled = true;
        r.auto_tools = true;
        let text = r#"plan</think>answer<tool_call>{"name":"one"}</tool_call><tool_call>{"name":"two"}</tool_call>"#;
        for split in [0, 3, 7, 21, 48] {
            let mut output = OutputState {
                in_reasoning: true,
                ..Default::default()
            };
            let mut chunks = VecDeque::new();
            for (piece, last) in [(&text[..split], false), (&text[split..], true)] {
                for ch in piece.chars() {
                    output.record_decoded(
                        &model.vocab,
                        Some(test_draw(ch as u32)),
                        ch.encode_utf8(&mut [0; 4]),
                    );
                }
                chunks.extend(output.format(&r, &model.vocab, 1, piece, last));
            }
            assert_eq!(chunks.len(), 4);
            assert_eq!(chunks[0].0["reasoning_content"], "plan");
            assert_eq!(chunks[1].0["content"], "answer");
            assert_eq!(chunks[2].0["tool_calls"][0]["index"], 0);
            assert_eq!(chunks[3].0["tool_calls"][0]["index"], 1);
            let recorded: String = chunks
                .iter()
                .flat_map(|(_, logs)| logs["content"].as_array().unwrap())
                .map(|score| score["token"].as_str().unwrap())
                .collect();
            assert_eq!(recorded, text);
            assert!(output.draws.is_empty());
        }
    }

    #[test]
    fn draft_pipe_defaults_on_during_bypass() {
        let p = Profile::load(include_str!(
            "../../../configs/qwen38_fitq10_tp1_c1_dspark.toml"
        ))
        .unwrap();
        let gate = hdlab_worker::DraftGate::new(&p);
        for active in [1, 16, 32] {
            assert!(allow_pipe(None, active));
            assert!(!allow_pipe(Some((pipe_restore(Some("0")), gate)), active));
            for setting in [None, Some("1"), Some("true")] {
                assert_eq!(
                    allow_pipe(Some((pipe_restore(setting), gate)), active),
                    gate.enabled() && active > p.draft_auto_max_active
                );
            }
        }
    }

    #[test]
    fn draft_pipe_drains_before_chain_resumes() {
        let p = Profile::load(include_str!(
            "../../../configs/qwen38_fitq10_tp1_c1_dspark.toml"
        ))
        .unwrap();
        let gate = hdlab_worker::DraftGate::new(&p);
        let draft = Some((pipe_restore(None), gate));
        assert!(allow_pipe(draft, 2));
        assert_eq!(PipeLease::new(256, false).remaining, 256);
        assert_eq!(PipeLease::new(17, true).remaining, 17);
        let mut lease = PipeLease::new(256, true);
        lease.claimed();
        // Load drops after the first draw. CREDIT still owns the next 63 draws.
        for _ in 1..64 {
            assert!(lease.active());
            lease.claimed();
        }
        assert!(!lease.active());
        assert!(!allow_pipe(draft, 1));
        assert!(!gate.bypass_draft(1));
    }

    #[test]
    fn fast_content_chunk_matches_serde_value_exactly() {
        for usage in [false, true] {
            let name = "chatcmpl-1a2b";
            let model_name = r#"qwen3.8-"flash"/next"#;
            let created = 1734342698u64;
            let id_json = serde_json::to_string(name).unwrap();
            let model_json = serde_json::to_string(model_name).unwrap();
            let prefix = format!(
                r#"{{"id":{id_json},"model":{model_json},"created":{created},"object":"chat.completion.chunk","choices":[{{"index":0,"finish_reason":null,"logprobs":null,"delta":{{"content":"#
            );
            for piece in [
                "hello",
                "line1\nline2\t\"quoted\"\\slash",
                "한글 😀 emoji",
                "",
            ] {
                let fast = Generation::format_fast_content_chunk(&prefix, piece, usage).unwrap();
                let mut choice = json!({
                    "index": 0,
                    "finish_reason": Value::Null,
                    "logprobs": Value::Null
                });
                choice["delta"] = json!({"content": piece});
                let mut expected = json!({
                    "id": name,
                    "model": model_name,
                    "created": created,
                    "object": "chat.completion.chunk",
                    "choices": [choice]
                });
                if usage {
                    expected["usage"] = Value::Null;
                }
                assert_eq!(fast, expected.to_string());
            }
        }
    }
}

#[cfg(test)]
mod glimmer_response_tests {
    use super::*;
    use crate::request;
    #[test]
    fn muse_glimmer_channel_and_atem() {
        let bytes = Vocabulary::byte_level()
            .unwrap()
            .tokenizer
            .to_string(false)
            .unwrap();
        let cfg = json!({"chat_template": "<|start|>system<|message|>Reasoning strength: {{ reasoning_effort }}.<|eot|><|start|>assistant"});
        let model = Model::from_bytes("muse-glimmer-1.5".into(), bytes.as_bytes(), &cfg).unwrap();
        assert!(model.muse_glimmer && !model.chatml);
        let req = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "check weather"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            "reasoning_effort": "high"
        }))
        .unwrap();
        let prep =
            request::prepare(req, true, &model, crate::vision::Bounds::default(), 2048).unwrap();
        assert!(prep.muse_glimmer && prep.thinking_enabled);
        let prompt_str = model.vocab.tokenizer.decode(&prep.prompt, false).unwrap();
        assert!(prompt_str.contains("Reasoning strength: 256."));
        assert!(prompt_str.contains("<|start|>assistant"));
        assert!(prompt_str.contains("<atem:function_calls>"));

        let mut st = OutputState::default();
        let raw_chunks = [
            " to=self<|mes",
            "sage|>thinking ",
            "hard<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Seoul</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=user<|message|>Done!<|eot|>",
        ];
        let mut all_deltas = Vec::new();
        for ch in raw_chunks {
            all_deltas.extend(st.process_structured_text(&prep, 42, ch, false));
        }
        all_deltas.extend(st.process_structured_text(&prep, 42, "", true));
        assert_eq!(st.reasoning, "thinking hard");
        assert_eq!(st.visible_content, "Done!");
        assert_eq!(st.parsed_tools.len(), 1);
        assert_eq!(st.parsed_tools[0].0, "get_weather");
        let args: Value = serde_json::from_str(&st.parsed_tools[0].1).unwrap();
        assert_eq!(args["city"], "Seoul");
    }

    #[test]
    fn muse_glimmer_incremental_decoder_preserves_channel_tags_for_buffered_and_streaming() {
        let mut spec: Value = serde_json::from_str(
            &Vocabulary::byte_level()
                .unwrap()
                .tokenizer
                .to_string(false)
                .unwrap(),
        )
        .unwrap();
        let base_id = spec["added_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|t| t["id"].as_u64())
                    .max()
                    .unwrap_or(255)
                    + 1
            })
            .unwrap_or(256);
        let added = spec["added_tokens"].as_array_mut().unwrap();
        for (i, tok) in ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
            .iter()
            .enumerate()
        {
            added.push(json!({
                "id": base_id + i as u64,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
        let bytes = serde_json::to_string(&spec).unwrap();
        let cfg = json!({"chat_template": "<|start|>system<|message|>hi<|eot|><|start|>assistant"});
        let model = Model::from_bytes("muse-glimmer-1.5".into(), bytes.as_bytes(), &cfg).unwrap();
        let req = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }))
        .unwrap();
        let prep =
            request::prepare(req, true, &model, crate::vision::Bounds::default(), 2048).unwrap();
        assert!(prep.muse_glimmer);

        let raw = " to=self<|message|>inner thought<|eom|><|start|>assistant to=user<|message|>final answer<|eot|>";
        let ids = model
            .vocab
            .tokenizer
            .encode(raw, false)
            .unwrap()
            .get_ids()
            .to_vec();

        // Non-Glimmer default push must still strip special tokens.
        let mut dec_default = IncrementalDecoder::default();
        let mut stripped = String::new();
        for &id in &ids {
            if let Some(s) = dec_default.push(&model.vocab, id).unwrap() {
                stripped.push_str(&s);
            }
        }
        assert!(!stripped.contains("<|message|>"));
        assert!(!stripped.contains("<|eom|>"));
        assert!(!stripped.contains("<|eot|>"));

        // Glimmer streaming decode preserves channel markers and splits cleanly.
        let mut dec_stream = IncrementalDecoder::default();
        let mut st_stream = OutputState::default();
        let mut stream_reasoning = String::new();
        let mut stream_content = String::new();
        for &id in &ids {
            let piece = dec_stream
                .push_with_specials(&model.vocab, id, true)
                .unwrap()
                .unwrap_or_default();
            if !piece.is_empty() {
                for (delta, _) in st_stream.process_structured_text(&prep, 7, &piece, false) {
                    if let Some(r) = delta["reasoning_content"].as_str() {
                        stream_reasoning.push_str(r);
                    }
                    if let Some(c) = delta["content"].as_str() {
                        stream_content.push_str(c);
                    }
                }
            }
        }
        for (delta, _) in st_stream.process_structured_text(&prep, 7, "", true) {
            if let Some(r) = delta["reasoning_content"].as_str() {
                stream_reasoning.push_str(r);
            }
            if let Some(c) = delta["content"].as_str() {
                stream_content.push_str(c);
            }
        }
        assert_eq!(stream_reasoning, "inner thought");
        assert_eq!(stream_content, "final answer");
        assert_eq!(st_stream.reasoning, "inner thought");
        assert_eq!(st_stream.visible_content, "final answer");

        // Buffered decode path produces the exact same split.
        let mut dec_buf = IncrementalDecoder::default();
        let mut full = String::new();
        for &id in &ids {
            if let Some(s) = dec_buf.push_with_specials(&model.vocab, id, true).unwrap() {
                full.push_str(&s);
            }
        }
        let mut st_buf = OutputState::default();
        let _ = st_buf.process_structured_text(&prep, 7, &full, true);
        assert_eq!(st_buf.reasoning, "inner thought");
        assert_eq!(st_buf.visible_content, "final answer");
    }
}

#[test]
fn gemma_channels() {
    let s = "<channel|><|channel>thought\nβ<channel|>o<channel|>k";
    for (i, _) in s.char_indices() {
        let mut o = OutputState {
            raw_len: i,
            ..Default::default()
        };
        o.process_gemma4_text(&s[..i], false);
        o.raw_len = s.len();
        o.process_gemma4_text(&s[i..], true);
        assert_eq!(o.reasoning, "β");
        assert_eq!(o.visible_content, "ok");
    }
}

// @card model_deepseek_v41_flash
#[cfg(test)]
mod deepseek_tests {
    use super::*;
    const WIRE: &str = "<think>  思考  </think>summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\"> true\nλ </｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"files::read\"><｜DSML｜ parameter name=\"items\" string=\"false\">[false,{\"ok\":true}]</｜DSML｜ parameter></｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
    #[test]
    fn dsml_parameter_delimiters_and_tool_opt_in() {
        let mut model = Model::mock().unwrap();
        model.deepseek_v41 = true;
        let literal = "before </｜DSML｜ calls> and </｜DSML｜ invoke> after";
        let wire = format!(
            r#"<｜DSML｜ calls><｜DSML｜ invoke name="lookup"><｜DSML｜ parameter name="q" string="true">{literal}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"#
        );
        let tools = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
        for (defs, choice, enabled) in [
            (json!([]), Value::Null, false),
            (tools.clone(), json!("none"), false),
            (tools, Value::Null, true),
        ] {
            for stream in [false, true] {
                let req =
                    serde_json::from_value(json!({"messages":[{"role":"user","content":"hi"}],
                    "tools":defs,"tool_choice":choice,"stream":stream}))
                    .unwrap();
                let r =
                    request::prepare(req, true, &model, vision::Bounds::default(), 4096).unwrap();
                let mut o = OutputState::default();
                let mut chunks = Vec::new();
                if stream {
                    let mut decoder = IncrementalDecoder::default();
                    for id in model.vocab.encode(&wire).unwrap() {
                        let piece = decoder
                            .push_with_specials(&model.vocab, id, true)
                            .unwrap()
                            .unwrap_or_default();
                        chunks.extend(o.format(&r, &model.vocab, 17, &piece, false));
                    }
                    chunks.extend(o.format(&r, &model.vocab, 17, "", true));
                } else {
                    o.process_structured_text(&r, 17, &wire, true);
                }
                let expected = if enabled { "" } else { &wire };
                assert_eq!(o.visible_content, expected);
                let args = format!(r#"{{"q": "{literal}"}}"#);
                if enabled {
                    assert_eq!(o.parsed_tools, [("lookup".into(), args.clone())]);
                } else {
                    assert!(o.parsed_tools.is_empty());
                }
                if stream {
                    assert_eq!(
                        chunks
                            .iter()
                            .filter_map(|(v, _)| v["content"].as_str())
                            .collect::<String>(),
                        expected
                    );
                    let calls = chunks
                        .iter()
                        .filter_map(|(v, _)| v.get("tool_calls"))
                        .collect::<Vec<_>>();
                    assert_eq!(calls.len(), usize::from(enabled));
                    if enabled {
                        assert_eq!(
                            calls[0],
                            &json!([{"id":"call_11_0","index":0,"type":"function","function":{"name":"lookup","arguments":args}}])
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_utf8_cut_and_parallel_typed_calls() {
        for cut in WIRE.char_indices().map(|(i, _)| i).chain([WIRE.len()]) {
            let mut o = OutputState::default();
            let mut chunks = Vec::new();
            for (s, flush) in [(&WIRE[..cut], false), (&WIRE[cut..], true)] {
                o.raw_len += s.len();
                chunks.extend(o.process_deepseek(true, 17, s, flush));
            }
            assert_eq!(o.reasoning, "  思考  ");
            assert_eq!(o.visible_content, "summary");
            assert_eq!(o.parsed_tools.len(), 2);
            assert_eq!(o.parsed_tools[1].0, "files::read");
            assert_eq!(
                serde_json::from_str::<Value>(&o.parsed_tools[0].1).unwrap(),
                json!({"query":" true\nλ ","limit":2})
            );
            assert_eq!(
                serde_json::from_str::<Value>(&o.parsed_tools[1].1).unwrap(),
                json!({"items":[false,{"ok":true}]})
            );
            let deltas = chunks
                .iter()
                .filter_map(|(d, _)| d.get("tool_calls"))
                .collect::<Vec<_>>();
            assert_eq!(deltas.len(), 2);
            assert_eq!(deltas[1][0]["index"], 1);
            assert_eq!(deltas[1][0]["namespace"], "files");
            assert_eq!(deltas[1][0]["function"]["name"], "read");
            assert_eq!(
                chunks
                    .iter()
                    .filter_map(|(d, _)| d["content"].as_str())
                    .collect::<String>(),
                "summary"
            );
        }
    }
    #[test]
    fn malformed_and_truncated_calls_stay_text() {
        for s in [
            "a<｜DSML｜ ca",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"x\"><｜DSML｜ parameter name=\"n\" string=\"false\">oops</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜tool_calls>",
        ] {
            let mut o = OutputState::default();
            for ch in s.chars() {
                o.raw_len += ch.len_utf8();
                o.process_deepseek(true, 1, &ch.to_string(), false);
                assert!(o.parsed_tools.is_empty());
            }
            o.process_deepseek(true, 1, "", true);
            assert_eq!(o.visible_content, s);
        }
    }
}
// @end

// @card model_muse_glimmer15
#[cfg(test)]
mod glimmer_reasoning_tests {
    use super::*;

    #[test]
    fn glimmer_reasoning_usage_tracks_channels_across_thinking_modes_and_multi_self() {
        let mut spec: Value = serde_json::from_str(
            &Vocabulary::byte_level()
                .unwrap()
                .tokenizer
                .to_string(false)
                .unwrap(),
        )
        .unwrap();
        let base_id = spec["added_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|t| t["id"].as_u64())
                    .max()
                    .unwrap_or(255)
                    + 1
            })
            .unwrap_or(256);
        let added = spec["added_tokens"].as_array_mut().unwrap();
        for (i, tok) in ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
            .iter()
            .enumerate()
        {
            added.push(json!({
                "id": base_id + i as u64,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
        let bytes = serde_json::to_string(&spec).unwrap();
        let cfg = json!({"chat_template": "<|start|>system<|message|>Reasoning strength: {{ reasoning_effort }}.<|eot|><|start|>assistant"});
        let model = Model::from_bytes("muse-glimmer-1.5".into(), bytes.as_bytes(), &cfg).unwrap();

        // Sequence with TWO self segments + commentary + tool + user + EOT.
        let raw = " to=self<|message|>abc<|eom|><|start|>assistant to=commentary<|message|>wait<|eom|><|start|>assistant to=self_check<|message|><atem:function_calls><atem:invoke name=\"self_check\"><atem:parameter name=\"id\">123</atem:parameter></atem:invoke></atem:function_calls><|eom|><|start|>assistant to=self<|message|>xy<|eom|><|start|>assistant to=user<|message|>42<|eot|>";
        let ids = model
            .vocab
            .tokenizer
            .encode(raw, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let eot = model.vocab.tokenizer.token_to_id("<|eot|>").unwrap();

        // Both thinking_enabled=true and thinking_enabled=false must report exact 5 self tokens ("abc" + "xy").
        for thinking in [true, false] {
            let mut dec = IncrementalDecoder::default();
            let mut usage = ReasoningUsage::new(
                &model.vocab,
                thinking,
                // @card internal
                false,
                // @end
                true,
                false,
            );
            assert!(!usage.allow_lang_guard(), "guard must not run on Glimmer header");
            let mut saw_user_guard = false;
            for &id in &ids {
                if id == eot {
                    break;
                }
                let text = dec
                    .push_with_specials(&model.vocab, id, true)
                    .unwrap()
                    .unwrap_or_default();
                usage.consume_token(&model.vocab, id, &text);
                if usage.glimmer_phase == GlimmerPhase::User {
                    assert!(usage.allow_lang_guard());
                    saw_user_guard = true;
                } else if usage.glimmer_phase == GlimmerPhase::Header
                    || usage.glimmer_phase == GlimmerPhase::SelfReasoning
                    || usage.glimmer_phase == GlimmerPhase::Tool
                {
                    assert!(!usage.allow_lang_guard());
                }
            }
            assert!(saw_user_guard);
            assert_eq!(usage.tokens, 5, "thinking={thinking}");
        }

        // Prefilled user channel starts in User phase and reports 0 reasoning tokens for direct answers.
        let direct_ids = model
            .vocab
            .tokenizer
            .encode("42<|eot|>", false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut dec = IncrementalDecoder::default();
        let mut usage = ReasoningUsage::new(
            &model.vocab,
            false,
            // @card internal
            false,
            // @end
            true,
            true,
        );
        assert!(usage.allow_lang_guard());
        for &id in &direct_ids {
            if id == eot {
                break;
            }
            let text = dec
                .push_with_specials(&model.vocab, id, true)
                .unwrap()
                .unwrap_or_default();
            usage.consume_token(&model.vocab, id, &text);
        }
        assert_eq!(usage.tokens, 0);

        // Recipient matching must distinguish "self_check" and "user_search" from "self"/"user",
        // preserve schema string types ("123" stays string), and ignore truncated invokes.
        let req = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "self_check", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}},
                {"type": "function", "function": {"name": "user_search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}
            ],
            "reasoning_effort": "low"
        }))
        .unwrap();
        let prep =
            request::prepare(req, true, &model, crate::vision::Bounds::default(), 2048).unwrap();
        let mut st = OutputState::default();
        st.process_structured_text(&prep, 1, raw, true);
        assert_eq!(st.reasoning, "abcxy");
        assert_eq!(st.visible_content, "wait42");
        assert_eq!(st.parsed_tools.len(), 1);
        assert_eq!(st.parsed_tools[0].0, "self_check");
        let args: Value = serde_json::from_str(&st.parsed_tools[0].1).unwrap();
        assert_eq!(args["id"], json!("123"));

        // Truncated ATEM block must NOT be emitted as a parsed tool call or leak markup into content,
        // whether cut off at flush_end OR closed early by <|eom|>.
        for trunc in [
            " to=user_search<|message|><atem:function_calls><atem:invoke name=\"user_search\"><atem:parameter name=\"q\">hi",
            " to=user_search<|message|><atem:function_calls><atem:invoke name=\"user_search\"><atem:parameter name=\"q\">hi<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",
        ] {
            let mut st_trunc = OutputState::default();
            st_trunc.process_structured_text(&prep, 2, trunc, true);
            assert!(st_trunc.parsed_tools.is_empty());
            assert!(!st_trunc.visible_content.contains("<atem:"));
        }

        // Truncated headers at max_tokens flush (including 1-token " to" / " t" / "<|sta")
        // must NOT leak protocol syntax into content, while valid headerless JSON or normal
        // words ("today") and completed user-channel "to" are preserved.
        for partial in [
            " t",
            " to",
            " to=",
            " to=se",
            "<",
            "<|sta",
            "<|start|>assistant to=se",
        ] {
            let mut st_hdr = OutputState::default();
            st_hdr.process_structured_text(&prep, 3, partial, true);
            assert!(
                st_hdr.visible_content.is_empty(),
                "leaked partial header {partial:?}: {:?}",
                st_hdr.visible_content
            );
        }
        for literal in ["{\"a\":1}", "today", "to be continued"] {
            let mut st_lit = OutputState::default();
            st_lit.process_structured_text(&prep, 4, literal, true);
            assert_eq!(st_lit.visible_content, literal);
        }
        let mut st_user_to = OutputState::default();
        st_user_to.process_structured_text(&prep, 5, " to=user<|message|>to<|eot|>", true);
        assert_eq!(st_user_to.visible_content, "to");

        // Fallback text-mode ReasoningUsage (byte-level tokenizer without special control tags):
        // handles literal delimiter prefixes ("<"+"x", "<"+"<"+"|eom|>"), multi-token "<|eom|>",
        // and split multi-byte UTF-8 ("가") without undercounting or overcounting.
        let fallback_bytes = Vocabulary::byte_level()
            .unwrap()
            .tokenizer
            .to_string(false)
            .unwrap();
        let fallback_model =
            Model::from_bytes("muse-glimmer-1.5".into(), fallback_bytes.as_bytes(), &cfg).unwrap();
        let fb_raw = " to=self<|message|><x<<|eom|><|start|>assistant to=self<|message|><가<|eom|><|start|>assistant to=user<|message|>ok";
        // Expected self tokens in byte-level tokenizer:
        //   "<x<" (3 bytes = 3 tokens) + "<가" (1 + 3 = 4 bytes = 4 tokens) = 7 tokens.
        let fb_ids = fallback_model
            .vocab
            .tokenizer
            .encode(fb_raw, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut fb_dec = IncrementalDecoder::default();
        let mut fb_usage = ReasoningUsage::new(
            &fallback_model.vocab,
            true,
            // @card internal
            false,
            // @end
            true,
            false,
        );
        assert!(!fb_usage.glimmer_has_special_tags);
        for &id in &fb_ids {
            let text = fb_dec
                .push_with_specials(&fallback_model.vocab, id, true)
                .unwrap()
                .unwrap_or_default();
            fb_usage.consume_token(&fallback_model.vocab, id, &text);
        }
        assert_eq!(fb_usage.total_tokens(), 7);

        // Streaming logprobs alignment on Glimmer: suppressed special delimiter byte spans
        // must advance `visible` so held-back bytes in `glimmer_buf` are never scored early.
        let lp_req = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "stream": true,
            "reasoning_effort": "low"
        }))
        .unwrap();
        let lp_prep =
            request::prepare(lp_req, true, &model, crate::vision::Bounds::default(), 2048).unwrap();
        let lp_raw = " to=self<|message|>abc<|eom|><|start|>assistant to=user<|message|>0123456789ABCDEF";
        let lp_ids = model
            .vocab
            .tokenizer
            .encode(lp_raw, false)
            .unwrap()
            .get_ids()
            .to_vec();
        let mut lp_dec = IncrementalDecoder::default();
        let mut lp_st = OutputState::default();
        let mut emitted_tokens = Vec::new();
        for &id in &lp_ids {
            let text = lp_dec
                .push_with_specials(&model.vocab, id, true)
                .unwrap()
                .unwrap_or_default();
            lp_st.record_decoded(
                &model.vocab,
                Some(Draw {
                    token: id,
                    logprob: -0.5,
                    top: Vec::new(),
                    next_offset: 0,
                }),
                &text,
            );
            for (delta, logs) in lp_st.format(&lp_prep, &model.vocab, 9, &text, false) {
                if let Some(arr) = logs["content"].as_array() {
                    for entry in arr {
                        emitted_tokens.push(entry["token"].as_str().unwrap().to_owned());
                    }
                }
                // While streaming user text, trailing lookbehind bytes held in glimmer_buf
                // must NOT have been scored yet.
                if let Some(c) = delta["content"].as_str()
                    && !c.is_empty()
                {
                    assert!(!emitted_tokens.iter().any(|t| t == "F"));
                }
            }
        }
        for (_, logs) in lp_st.format(&lp_prep, &model.vocab, 9, "", true) {
            if let Some(arr) = logs["content"].as_array() {
                for entry in arr {
                    emitted_tokens.push(entry["token"].as_str().unwrap().to_owned());
                }
            }
        }
        assert_eq!(lp_st.visible, lp_st.raw_len);
        assert_eq!(emitted_tokens.last().map(String::as_str), Some("F"));
        assert!(!emitted_tokens.iter().any(|t| t == "<|message|>" || t == "<|eom|>" || t == "<|start|>"));

        // Mixed deferred delimiter + incomplete UTF-8 token in fallback mode must NOT commit
        // pending delimiter prefix tokens as reasoning payload, AND a deferred Header token
        // ending "<|message|>" + incomplete UTF-8 reasoning scalar MUST be counted when decoded.
        let mut mixed_vocab = Vocabulary::byte_level().unwrap();
        mixed_vocab.bytes[200] = b"<|message|>\xEA".to_vec();
        mixed_vocab.bytes[201] = b"\xB0\x80".to_vec();
        let mut mixed_usage = ReasoningUsage::new(
            &mixed_vocab,
            true,
            // @card internal
            false,
            // @end
            true,
            false,
        );
        mixed_usage.consume_token(&mixed_vocab, b' ' as u32, " to=self");
        mixed_usage.consume_token(&mixed_vocab, 200, "");
        mixed_usage.consume_token(&mixed_vocab, 201, "<|message|>가");
        assert_eq!(mixed_usage.total_tokens(), 2);
        mixed_usage.consume_token(&mixed_vocab, b'<' as u32, "<");
        mixed_usage.consume_token(&mixed_vocab, 0xEA, "");
        mixed_usage.consume_token(&mixed_vocab, 201, "|eom|>가");
        assert_eq!(mixed_usage.total_tokens(), 2);
        assert_eq!(mixed_usage.glimmer_phase, GlimmerPhase::Header);

        // Suppressed malformed ATEM markup (including mixed valid + trailing truncated invoke
        // or short tag prefix "<atem:inv") and truncated headers must NOT leak into either
        // streaming OR buffered logprobs.
        for (sup_raw, needle, max_matches) in [
            (
                " to=user_search<|message|><atem:function_calls><atem:invoke name=\"user_search\"><atem:parameter name=\"q\">ok</atem:parameter></atem:invoke><atem:invoke name=\"user_search\"><atem:parameter name=\"q\">BADTRAIL<|eom|><|start|>assistant to=user<|message|>Z<|eom|><|start|>assistant to=se",
                "BADTRAIL",
                0usize,
            ),
            (
                " to=user_search<|message|><atem:function_calls><atem:invoke name=\"user_search\"><atem:parameter name=\"q\">ok</atem:parameter></atem:invoke><atem:inv<|eom|><|start|>assistant to=user<|message|>Z<|eom|><|start|>assistant to=se",
                "<atem:inv",
                1usize,
            ),
        ] {
            let sup_ids = model
                .vocab
                .tokenizer
                .encode(sup_raw, false)
                .unwrap()
                .get_ids()
                .to_vec();
            for stream in [true, false] {
                let sup_req = serde_json::from_value(json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "user_search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}],
                    "logprobs": true,
                    "stream": stream,
                    "reasoning_effort": "low"
                }))
                .unwrap();
                let sup_prep =
                    request::prepare(sup_req, true, &model, crate::vision::Bounds::default(), 2048)
                        .unwrap();
                let mut sup_dec = IncrementalDecoder::default();
                let mut sup_st = OutputState::default();
                let mut sup_tokens = Vec::new();
                let mut full = String::new();
                for &id in &sup_ids {
                    let text = sup_dec
                        .push_with_specials(&model.vocab, id, true)
                        .unwrap()
                        .unwrap_or_default();
                    sup_st.record_decoded(
                        &model.vocab,
                        Some(Draw {
                            token: id,
                            logprob: -0.5,
                            top: Vec::new(),
                            next_offset: 0,
                        }),
                        &text,
                    );
                    if stream {
                        for (_, logs) in sup_st.format(&sup_prep, &model.vocab, 10, &text, false) {
                            if let Some(arr) = logs["content"].as_array() {
                                for entry in arr {
                                    sup_tokens.push(entry["token"].as_str().unwrap().to_owned());
                                }
                            }
                        }
                    } else {
                        full.push_str(&text);
                    }
                }
                if stream {
                    for (_, logs) in sup_st.format(&sup_prep, &model.vocab, 10, "", true) {
                        if let Some(arr) = logs["content"].as_array() {
                            for entry in arr {
                                sup_tokens.push(entry["token"].as_str().unwrap().to_owned());
                            }
                        }
                    }
                } else {
                    let _ = sup_st.process_structured_text(&sup_prep, 10, &full, true);
                    let logs = sup_st.logs(&sup_prep, &model.vocab, full.len());
                    if let Some(arr) = logs["content"].as_array() {
                        for entry in arr {
                            sup_tokens.push(entry["token"].as_str().unwrap().to_owned());
                        }
                    }
                }
                let joined: String = sup_tokens.concat();
                assert_eq!(sup_st.parsed_tools.len(), 1, "stream={stream}");
                assert_eq!(
                    joined.matches(needle).count(),
                    max_matches,
                    "stream={stream} leaked malformed trailing ATEM logprobs ({needle}): {joined}"
                );
                assert!(
                    !joined.contains("to=se"),
                    "stream={stream} leaked truncated header logprobs: {joined}"
                );
                assert!(
                    joined.contains('Z'),
                    "stream={stream} missing valid content logprob: {joined}"
                );
            }
        }

        // Issue #9: auto tool-call prompt includes official Valid recipients, and if the model
        // emits a standalone declared-tool ATEM envelope under `to=user`, both JSON and 1-char
        // SSE streaming extract identical `tool_calls` with zero leaked content, while fenced
        // prose examples (even referencing declared tools!), `to=commentary`, and undeclared
        // examples stay untouched as ordinary content.
        let i9_req = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "Call lookup_box with name Orion."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup_box",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"]
                    }
                }
            }],
            "tool_choice": "auto",
            "reasoning_effort": "medium"
        }))
        .unwrap();
        let i9_prep =
            request::prepare(i9_req, true, &model, crate::vision::Bounds::default(), 2048).unwrap();
        assert!(i9_prep.auto_tools);
        let i9_prompt = model.vocab.tokenizer.decode(&i9_prep.prompt, false).unwrap();
        assert!(
            i9_prompt.contains("# Valid recipients:") && i9_prompt.contains("lookup_box"),
            "missing Valid recipients guidance in Glimmer auto-tool prompt: {i9_prompt}"
        );
        // Standalone to=user ATEM (with leading & trailing newlines) -> identical in JSON and 1-char SSE
        let i9_raw = " to=self<|message|>Need Orion.<|eom|><|start|>assistant to=user<|message|>\n<atem:function_calls>\n<atem:invoke name=\"lookup_box\">\n<atem:parameter name=\"name\">Orion</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n<|eot|>";
        let mut results = Vec::new();
        for stream in [false, true] {
            let mut st = OutputState::default();
            let mut tool_deltas = Vec::new();
            if stream {
                for ch in i9_raw.chars() {
                    let s = ch.to_string();
                    for (d, _) in st.format(&i9_prep, &model.vocab, 77, &s, false) {
                        if let Some(arr) = d.get("tool_calls").and_then(Value::as_array) {
                            tool_deltas.extend(arr.iter().cloned());
                        }
                    }
                }
                for (d, _) in st.format(&i9_prep, &model.vocab, 77, "", true) {
                    if let Some(arr) = d.get("tool_calls").and_then(Value::as_array) {
                        tool_deltas.extend(arr.iter().cloned());
                    }
                }
            } else {
                for (d, _) in st.format(&i9_prep, &model.vocab, 77, i9_raw, true) {
                    if let Some(arr) = d.get("tool_calls").and_then(Value::as_array) {
                        tool_deltas.extend(arr.iter().cloned());
                    }
                }
            }
            assert_eq!(st.reasoning, "Need Orion.", "stream={stream}");
            assert!(
                st.visible_content.is_empty(),
                "stream={stream} leaked content: {:?}",
                st.visible_content
            );
            assert_eq!(st.parsed_tools.len(), 1, "stream={stream}");
            assert_eq!(st.parsed_tools[0].0, "lookup_box", "stream={stream}");
            assert_eq!(
                serde_json::from_str::<Value>(&st.parsed_tools[0].1).unwrap(),
                json!({"name": "Orion"}),
                "stream={stream}"
            );
            assert_eq!(tool_deltas.len(), 1, "stream={stream}");
            results.push((st.reasoning, st.visible_content, st.parsed_tools));
        }
        assert_eq!(results[0], results[1], "JSON and SSE outputs must match identically");

        // Codex P1 #2: Declared tool inside Markdown prose example must NEVER become an executable tool call!
        let fenced_raw = " to=user<|message|>한글 예시입니다:\n```xml\n<atem:function_calls>\n<atem:invoke name=\"lookup_box\">\n<atem:parameter name=\"name\">Orion</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n```\n<|eot|>";
        for stream in [false, true] {
            let mut st = OutputState::default();
            if stream {
                for ch in fenced_raw.chars() {
                    let s = ch.to_string();
                    st.format(&i9_prep, &model.vocab, 78, &s, false);
                }
                st.format(&i9_prep, &model.vocab, 78, "", true);
            } else {
                st.format(&i9_prep, &model.vocab, 78, fenced_raw, true);
            }
            assert!(st.parsed_tools.is_empty(), "stream={stream} hijacked markdown example");
            assert!(st.visible_content.contains("한글 예시입니다:"), "stream={stream}");
            assert!(st.visible_content.contains("<atem:invoke name=\"lookup_box\">"), "stream={stream}");
        }

        // `to=commentary` shares channel 2 but must never trigger `to=user` ATEM recovery.
        let comm_raw = " to=commentary<|message|><atem:function_calls><atem:invoke name=\"lookup_box\"><atem:parameter name=\"name\">Orion</atem:parameter></atem:invoke></atem:function_calls><|eom|>";
        let mut comm_st = OutputState::default();
        comm_st.format(&i9_prep, &model.vocab, 79, comm_raw, true);
        assert!(comm_st.parsed_tools.is_empty());
        assert!(comm_st.visible_content.contains("lookup_box"));

        // Truncated standalone ATEM + truncated closing delimiter `<|eo` keeps suppressed_ranges sorted!
        let trunc_raw = " to=user<|message|><atem:function_calls><atem:invoke name=\"lookup_box\"><atem:parameter name=\"name\">Orion</atem:parameter></atem:invoke></atem:function_calls><|eo";
        let mut trunc_st = OutputState::default();
        trunc_st.format(&i9_prep, &model.vocab, 80, trunc_raw, true);
        assert_eq!(trunc_st.parsed_tools.len(), 1);
        assert!(trunc_st.visible_content.is_empty());
        let ranges: Vec<(usize, usize)> = trunc_st.suppressed_ranges.iter().copied().collect();
        assert!(
            ranges.windows(2).all(|w| w[0].1 <= w[1].0),
            "suppressed_ranges out of order: {ranges:?}"
        );

        // Truncated opening/invoke ATEM at max_tokens flush does not leak partial XML.
        for partial in [
            " to=user<|message|><atem:function_cal",
            " to=user<|message|><atem:function_calls><atem:invoke name=\"lookup_bo",
        ] {
            let mut pst = OutputState::default();
            pst.format(&i9_prep, &model.vocab, 81, partial, true);
            assert!(pst.parsed_tools.is_empty());
            assert!(pst.visible_content.is_empty(), "leaked partial ATEM: {:?}", pst.visible_content);
        }
        // Valid declared envelope followed by truncated second `<atem:function_cal` preserves first call without leaking XML.
        let trail_trunc = " to=user<|message|><atem:function_calls><atem:invoke name=\"lookup_box\"><atem:parameter name=\"name\">Orion</atem:parameter></atem:invoke></atem:function_calls><atem:function_cal";
        let mut tst = OutputState::default();
        tst.format(&i9_prep, &model.vocab, 82, trail_trunc, true);
        assert_eq!(tst.parsed_tools.len(), 1);
        assert!(tst.visible_content.is_empty(), "leaked trailing truncated ATEM: {:?}", tst.visible_content);

        // Exact streaming == single-shot symmetry for 65 leading spaces & >64 KiB envelope.
        let ws65 = format!(
            " to=user<|message|>{}<atem:function_calls><atem:invoke name=\"lookup_box\"><atem:parameter name=\"name\">Orion</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
            " ".repeat(65)
        );
        let big_arg = format!(
            " to=user<|message|><atem:function_calls><atem:invoke name=\"lookup_box\"><atem:parameter name=\"name\">{}</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
            "A".repeat(70_000)
        );
        for payload in [&ws65, &big_arg] {
            let mut oneshot = OutputState::default();
            oneshot.format(&i9_prep, &model.vocab, 83, payload, true);
            let mut streamed = OutputState::default();
            for chunk in payload.as_bytes().chunks(37) {
                let s = std::str::from_utf8(chunk).unwrap();
                streamed.format(&i9_prep, &model.vocab, 83, s, false);
            }
            streamed.format(&i9_prep, &model.vocab, 83, "", true);
            assert_eq!(oneshot.parsed_tools, streamed.parsed_tools);
            assert_eq!(oneshot.visible_content, streamed.visible_content);
            assert!(oneshot.parsed_tools.is_empty());
        }
        // Exact 65,536-byte boundary + split closing delimiter (`<|eo` then `t|>`) matches single-shot!
        let prefix = "<atem:function_calls><atem:invoke name=\"lookup_box\"><atem:parameter name=\"name\">";
        let suffix = "</atem:parameter></atem:invoke></atem:function_calls>";
        let exact_body = format!(
            "{prefix}{}{suffix}",
            "B".repeat(GLIMMER_USER_ATEM_BUFFER_LIMIT - prefix.len() - suffix.len())
        );
        assert_eq!(exact_body.len(), GLIMMER_USER_ATEM_BUFFER_LIMIT);
        let full_exact = format!(" to=user<|message|>{exact_body}<|eot|>");
        let mut exact_one = OutputState::default();
        exact_one.format(&i9_prep, &model.vocab, 84, &full_exact, true);
        assert_eq!(exact_one.parsed_tools.len(), 1);
        for split in ["<", "<|eo", "<|eot|"] {
            let mut exact_st = OutputState::default();
            exact_st.format(&i9_prep, &model.vocab, 84, &format!(" to=user<|message|>{exact_body}{split}"), false);
            exact_st.format(&i9_prep, &model.vocab, 84, &"<|eot|>"[split.len()..], true);
            assert_eq!(exact_one.parsed_tools, exact_st.parsed_tools, "split={split}");
            assert_eq!(exact_one.visible_content, exact_st.visible_content, "split={split}");
        }

        // Truncated closing delimiters (`<|eo`, `<|eot|`, etc.) at max_tokens must not
        // leak into visible content, while ordinary `<` characters remain intact.
        for (raw, expected) in [
            ("to=user<|message|>answer<|eo", "answer"),
            ("to=user<|message|>hello<|eot|", "hello"),
            ("to=user<|message|>done<|", "done"),
            ("to=user<|message|>x < y", "x < y"),
        ] {
            for stream in [false, true] {
                let mut st = OutputState::default();
                let mut streamed = String::new();
                if stream {
                    for ch in raw.chars() {
                        let piece = ch.to_string();
                        for (d, _) in st.process_structured_text(&lp_prep, 11, &piece, false) {
                            if let Some(s) = d["content"].as_str() {
                                streamed.push_str(s);
                            }
                        }
                    }
                    for (d, _) in st.process_structured_text(&lp_prep, 11, "", true) {
                        if let Some(s) = d["content"].as_str() {
                            streamed.push_str(s);
                        }
                    }
                    assert_eq!(streamed, expected, "stream={stream} raw={raw:?}");
                } else {
                    let _ = st.process_structured_text(&lp_prep, 11, raw, true);
                }
                assert_eq!(st.visible_content, expected, "stream={stream} raw={raw:?}");
            }
        }
    }
}
// @end
