//! DeepSeek V4.1 text protocol. Keep control spans separate from literal input
//! so quoting an earlier prompt cannot create new turns.
use super::{model::Model, request::Request};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::ops::Range;

const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const DSML: &str = "｜DSML｜";
const IMAGE: &str = "<｜deepseek_image｜>";
pub const CALLS: &str = "<｜DSML｜ calls>";
pub const END_CALLS: &str = "</｜DSML｜ calls>";
pub const LEVELS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

#[derive(Default)]
pub struct Prompt {
    pub text: String,
    controls: Vec<Range<usize>>,
    pub last: String,
    pub thinking: bool,
    images: bool,
}
impl Prompt {
    fn control(&mut self, token: &str) {
        let start = self.text.len();
        self.text.push_str(token);
        self.controls.push(start..self.text.len());
    }
    fn tagged(&mut self, mut text: &str, tags: &[&str]) {
        while let Some((i, tag)) = tags
            .iter()
            .filter_map(|&t| text.find(t).map(|i| (i, t)))
            .min_by_key(|p| p.0)
        {
            self.text.push_str(&text[..i]);
            self.control(tag);
            text = &text[i + tag.len()..];
        }
        self.text.push_str(text);
    }
    fn assistant(&mut self, text: &str) {
        self.tagged(
            text,
            &[
                "<｜polygon｜>",
                "<｜/polygon｜>",
                "<｜point｜>",
                "<｜/point｜>",
                "<｜box｜>",
                "<｜/box｜>",
                "<｜ref｜>",
                "<｜/ref｜>",
            ],
        );
    }
    pub fn encode(&self, model: &Model) -> Result<Vec<u32>> {
        ensure!(!self.images, "vision unavailable");
        let Some(plain) = &model.literal else {
            ensure!(!model.live);
            return model.vocab.encode(&self.text);
        };
        let mut ids = Vec::new();
        let mut offset = 0;
        for span in &self.controls {
            if offset < span.start {
                ids.extend(plain.encode(&self.text[offset..span.start])?);
            }
            ids.push(
                model
                    .vocab
                    .tokenizer
                    .token_to_id(&self.text[span.clone()])
                    .context("missing DeepSeek control token")?,
            );
            offset = span.end;
        }
        if offset < self.text.len() {
            ids.extend(plain.encode(&self.text[offset..])?);
        }
        Ok(ids)
    }
    fn tools(&mut self, tools: &[Value], total_tools: &mut usize, max_tools: usize) -> Result<()> {
        *total_tools = total_tools.saturating_add(tools.len());
        ensure!(
            *total_tools <= max_tools,
            "too many tools ({} > max {})",
            *total_tools,
            max_tools
        );
        let mut schemas = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for t in tools {
            let mut f = t.get("function").unwrap_or(t).clone();
            let (name, ns) = qualified_name(t, &f)?;
            ensure!(seen.insert(name.clone()), "duplicate tool");
            let desc = ns["description"].as_str().unwrap_or_default();
            if !desc.is_empty() {
                f["description"] = json!(format!(
                    "{desc}\n{}",
                    f["description"].as_str().unwrap_or_default()
                ));
            }
            f.as_object_mut()
                .context("invalid schema")?
                .shift_remove("namespace");
            f["name"] = json!(name);
            schemas.push(to_json(&f));
        }
        self.text.push_str("\n\n");
        self.tagged(TOOLS, &[DSML, "<think>", "</think>"]);
        self.text.push_str(&schemas.join("\n"));
        self.text.push_str("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
        Ok(())
    }
    fn calls(&mut self, calls: &[Value]) -> Result<()> {
        self.tagged("\n\n<｜DSML｜ calls>", &[DSML]);
        for call in calls {
            let f = &call["function"];
            let name = qualified_name(call, f)?.0;
            self.tagged("\n<｜DSML｜ invoke name=\"", &[DSML]);
            self.text.push_str(&name);
            self.text.push_str("\">\n");
            let mut args = f["arguments"].clone();
            for _ in 0..2 {
                if let Some(s) = args.as_str() {
                    args = if s.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(s).context("invalid tool arguments")?
                    };
                }
            }
            for (i, (k, v)) in args
                .as_object()
                .context("expected argument object")?
                .iter()
                .enumerate()
            {
                ensure!(!k.contains('"'));
                if i > 0 {
                    self.text.push('\n');
                }
                self.tagged("<｜DSML｜ parameter name=\"", &[DSML]);
                self.assistant(k);
                self.text
                    .push_str(&format!("\" string=\"{}\">", v.is_string()));
                self.assistant(&v.as_str().map(str::to_owned).unwrap_or_else(|| to_json(v)));
                self.tagged("</｜DSML｜ parameter>", &[DSML]);
            }
            self.tagged("\n</｜DSML｜ invoke>", &[DSML]);
        }
        self.tagged("\n</｜DSML｜ calls>", &[DSML]);
        Ok(())
    }
}

// Python json.dumps(..., ensure_ascii=False) keeps insertion order and spaces.
fn to_json(v: &Value) -> String {
    match v {
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!("{}: {}", json!(k), to_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Array(a) => format!("[{}]", a.iter().map(to_json).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}
fn qualified_name<'a>(tool: &'a Value, f: &'a Value) -> Result<(String, &'a Value)> {
    let name = f["name"].as_str().context("missing tool name")?;
    let ns = tool
        .get("namespace")
        .filter(|n| !n.is_null())
        .unwrap_or(&f["namespace"]);
    let explicit = if ns.is_null() {
        None
    } else {
        Some(
            ns.as_str()
                .or_else(|| ns["name"].as_str())
                .context("invalid namespace")?,
        )
    };
    let (namespace, base) = if let Some((prefix, base)) = name.split_once("::") {
        ensure!(
            explicit.is_none_or(|n| n == prefix),
            "conflicting tool namespaces"
        );
        (Some(prefix), base)
    } else {
        (explicit, name)
    };
    let valid =
        |s: &str| !s.is_empty() && !s.contains("::") && !s.contains(['"', '<', '>', '\n', '\r']);
    ensure!(
        valid(base) && namespace.is_none_or(valid),
        "invalid qualified tool name"
    );
    Ok((
        namespace.map_or_else(|| base.to_owned(), |n| format!("{n}::{base}")),
        ns,
    ))
}

pub(super) fn settings(r: &Request) -> Result<(bool, u64, bool)> {
    let kw = r.chat_template_kwargs.as_ref().unwrap_or(&Value::Null);
    let effort = r
        .reasoning_effort
        .as_ref()
        .unwrap_or(&kw["reasoning_effort"]);
    let budget = match effort.as_str() {
        Some("minimal" | "low") => 50,
        Some("none" | "medium" | "high" | "xhigh") => 75,
        Some("max") => 100,
        _ if effort.is_null() => 75,
        _ => effort
            .as_u64()
            .filter(|n| (1..=100).contains(n))
            .context("invalid reasoning effort")?,
    };
    let flag = |key: &str, top: &Option<Value>| -> Result<Option<bool>> {
        match top.as_ref().unwrap_or(&kw[key]) {
            Value::Null => Ok(None),
            Value::Bool(v) => Ok(Some(*v)),
            Value::Object(obj) if key == "thinking" => {
                match obj.get("type").and_then(Value::as_str) {
                    Some("enabled") => Ok(Some(true)),
                    Some("disabled") => Ok(Some(false)),
                    _ => bail!("invalid thinking type"),
                }
            }
            _ => bail!("invalid {key}"),
        }
    };
    let thinking = flag("thinking", &r.thinking)?;
    let enabled = flag("enable_thinking", &r.enable_thinking)?;
    let thinking = match r.thinking_mode.as_ref().unwrap_or(&kw["thinking_mode"]) {
        Value::String(mode) if mode == "thinking" => true,
        Value::String(mode) if mode == "chat" => false,
        Value::Null => thinking.or(enabled).unwrap_or(effort != "none"),
        _ => bail!("invalid thinking_mode"),
    };
    Ok((
        thinking,
        budget,
        flag("drop_thinking", &r.drop_thinking)?.unwrap_or(true),
    ))
}
fn literal(v: &Value) -> Result<&str> {
    let s = if v.is_null() {
        ""
    } else {
        v.as_str().context("expected text")?
    };
    ensure!(!s.contains(IMAGE), "images unavailable");
    Ok(s)
}
fn blocks(v: &Value, tool: bool) -> Result<String> {
    let Some(list) = v.as_array() else {
        return Ok(literal(v)?.to_owned());
    };
    let mut parts = Vec::new();
    for b in list {
        match b["type"].as_str() {
            Some("text") => parts.push(literal(&b["text"])?.to_owned()),
            Some("image" | "image_url") => bail!("vision unavailable"),
            Some(t) if tool => parts.push(format!("[Unsupported {t}]")),
            _ => {}
        }
    }
    Ok(parts.join("\n\n"))
}
fn merge(input: &[Value]) -> Result<Vec<Value>> {
    let mut msgs: Vec<Value> = Vec::new();
    let mut order = Vec::new();
    for msg in input {
        ensure!(msg.is_object(), "invalid message");
        let mut m = msg.clone();
        for key in ["content", "reasoning_content", "thinking"] {
            if let Some(s) = m[key].as_str() {
                ensure!(!s.contains(IMAGE), "unexpected image placeholder");
            }
        }
        if m["role"] == "developer" {
            m["role"] = json!("system");
        }
        let tool = m["role"] == "tool";
        if tool || m["role"] == "user" {
            let content = if !m["content_blocks"].is_null() && (!tool || !m["content"].is_string())
            {
                &m["content_blocks"]
            } else {
                &m["content"]
            };
            let mut parts = if tool {
                vec![
                    json!({"type":"tool_result","content":content,"tool_use_id":m["tool_call_id"]}),
                ]
            } else if let Some(a) = content.as_array() {
                a.clone()
            } else {
                vec![json!({"type":"text","text":literal(content)?})]
            };
            if let Some(prev) = msgs
                .last_mut()
                .filter(|p| p["role"] == "user" && (tool || p["task"].is_null()))
            {
                prev["content_blocks"]
                    .as_array_mut()
                    .unwrap()
                    .append(&mut parts);
            } else {
                m["role"] = json!("user");
                m["content_blocks"] = Value::Array(parts);
                msgs.push(m);
            }
        } else {
            msgs.push(m);
        }
    }
    // Sort only after merging, preserving non-result block positions.
    for m in &mut msgs {
        if m["role"] == "assistant"
            && let Some(calls) = m["tool_calls"].as_array().filter(|c| !c.is_empty())
        {
            order = calls
                .iter()
                .map(|c| {
                    c["id"]
                        .as_str()
                        .or(c["function"]["id"].as_str())
                        .unwrap_or_default()
                        .to_owned()
                })
                .collect();
        }
        if m["role"] == "user"
            && let Some(parts) = m["content_blocks"].as_array_mut()
        {
            let mut results: Vec<_> = parts
                .iter_mut()
                .filter(|b| b["type"] == "tool_result")
                .collect();
            if results.len() > 1 {
                let mut sorted: Vec<_> = results.iter_mut().map(|v| v.take()).collect();
                sorted.sort_by_key(|v| {
                    order
                        .iter()
                        .position(|id| !id.is_empty() && v["tool_use_id"] == *id)
                        .unwrap_or(0)
                });
                for (dst, src) in results.into_iter().zip(sorted) {
                    *dst = src;
                }
            }
        }
    }
    Ok(msgs)
}
#[cfg(test)]
pub fn render(r: &Request, tools: &[Value], force_chat: bool) -> Result<Prompt> {
    render_with_forced_tool(
        r,
        tools,
        &[],
        force_chat,
        crate::request::max_tools_per_request(),
    )
}

pub fn render_with_forced_tool(
    r: &Request,
    tools: &[Value],
    forced_tools: &[Value],
    force_chat: bool,
    max_tools: usize,
) -> Result<Prompt> {
    let (thinking, budget, drop) = settings(r)?;
    let thinking = thinking && !force_chat;
    let input = r.messages.as_deref().context("messages required")?;
    ensure!(!input.is_empty() && input.len() <= 4096 && r.prompt.is_none());
    // Enforce the request-wide tool declaration limit BEFORE merging, overriding,
    // or suppressing embedded message tool lists in forced-tool mode.
    let embedded_tools: usize = input.iter().fold(0usize, |acc, m| {
        acc.saturating_add(m.get("tools").and_then(Value::as_array).map_or(0, Vec::len))
    });
    let declared_tools = r.tools.len().saturating_add(embedded_tools);
    ensure!(
        declared_tools <= max_tools,
        "too many tools ({declared_tools} > max {max_tools})"
    );
    let mut msgs = merge(input)?;
    if !tools.is_empty() || !forced_tools.is_empty() {
        if msgs[0]["role"] != "system" {
            msgs.insert(0, json!({"role":"system","content":""}));
        }
        if !tools.is_empty() && msgs[0]["tools"].as_array().is_none_or(Vec::is_empty) {
            msgs[0]["tools"] = json!(tools);
        }
    }
    let drop = drop
        && !msgs
            .iter()
            .any(|m| m["tools"].as_array().is_some_and(|a| !a.is_empty()));
    let last = msgs
        .iter()
        .enumerate()
        .rfind(|(i, m)| {
            (*i > 0 && m["role"] == "system")
                || (m["role"] == "user"
                    && m["content_blocks"].as_array().is_some_and(|a| {
                        a.is_empty()
                            || a.iter().any(|b| {
                                matches!(b["type"].as_str(), Some("text" | "image" | "image_url"))
                            })
                    }))
        })
        .map(|(i, _)| i);
    let mut p = Prompt::default();
    p.control(BOS);
    if thinking || msgs[0]["role"] == "system" {
        p.control(SYSTEM);
    }
    if thinking {
        p.text.push_str(&format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
    }
    let mut total_tools = 0usize;
    for (i, m) in msgs.iter().enumerate() {
        let role = m["role"].as_str().context("missing role")?;
        let content = if !m["content"].is_string() && !m["content_blocks"].is_null() {
            &m["content_blocks"]
        } else {
            &m["content"]
        };
        match role {
            "system" => {
                if i > 0 {
                    p.control(SYSTEM);
                }
                let sys_text = blocks(content, false)?;
                p.text.push_str(&sys_text);
                if !forced_tools.is_empty() {
                    if i == 0 {
                        if !sys_text.is_empty() {
                            p.text.push_str("\n\n");
                        }
                        p.text.push_str(&crate::request::format_forced_tools_instruction(
                            forced_tools,
                            false,
                        ));
                    }
                } else if let Some(list) = m["tools"].as_array().filter(|a| !a.is_empty()) {
                    p.tools(list, &mut total_tools, max_tools)?;
                }
                if !m["response_format"].is_null() {
                    p.text.push_str(&format!("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",to_json(&m["response_format"])));
                }
            }
            "user" => {
                p.control(USER);
                let mut parts = Vec::new();
                for b in m["content_blocks"].as_array().unwrap() {
                    parts.push(match b["type"].as_str().context("missing content type")? {
                        "text" => literal(&b["text"])?.to_owned(),
                        "tool_result" => format!(
                            "<tool_result>{}</tool_result>",
                            blocks(&b["content"], true)?
                        ),
                        "image" | "image_url" => {
                            p.images = true;
                            IMAGE.to_owned()
                        }
                        t => format!("[Unsupported {t}]"),
                    });
                }
                p.last = parts.join("\n\n");
                p.text.push_str(&p.last);
            }
            "assistant" => {
                let rc = literal(
                    m.get("reasoning_content")
                        .filter(|v| !v.is_null())
                        .unwrap_or(&m["thinking"]),
                )?;
                if thinking
                    && (i == 0 || msgs[i - 1]["task"].is_null())
                    && (!drop || last.is_none_or(|j| i > j))
                {
                    p.assistant(rc);
                    p.control("</think>");
                }
                p.assistant(&blocks(content, false)?);
                if let Some(calls) = m["tool_calls"].as_array().filter(|a| !a.is_empty()) {
                    p.calls(calls)?;
                }
                if m["wo_eos"] != true {
                    p.control(EOS);
                }
            }
            "latest_reminder" => {
                p.control("<｜latest_reminder｜>");
                p.text.push_str(&blocks(content, false)?);
            }
            _ => bail!("unknown role"),
        }
        if msgs
            .get(i + 1)
            .is_some_and(|next| next["role"] != "assistant" && next["role"] != "latest_reminder")
        {
            continue;
        }
        if let Some(task) = m["task"].as_str() {
            ensure!(matches!(
                task,
                "action" | "authority" | "query" | "domain" | "title" | "read_url"
            ));
            if task == "action" {
                p.control(ASSISTANT);
                p.control(if thinking { "<think>" } else { "</think>" });
            }
            p.control(&format!("<｜{task}｜>"));
        } else if role == "user" || (role == "system" && i > 0) {
            p.control(ASSISTANT);
            p.control(if thinking && (!drop || last.is_none_or(|j| i >= j)) {
                "<think>"
            } else {
                "</think>"
            });
        }
    }
    p.thinking = thinking;
    Ok(p)
}

const TOOLS: &str = r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

"#;

pub fn openai_call(id: u64, index: usize, name: &str, arguments: &str) -> Value {
    let mut call = json!({"id":format!("call_{id:x}_{index}"),"type":"function",
        "function":{"name":name,"arguments":arguments}});
    if let Some((ns, base)) = name.split_once("::") {
        call["namespace"] = json!(ns);
        call["function"]["name"] = json!(base);
    }
    call
}

const PARAMETER: &str = "<｜DSML｜ parameter name=\"";
const END_PARAMETER: &str = "</｜DSML｜ parameter>";

// Scan each buffered block incrementally. Only the parameter's own end tag
// has structural meaning inside its value.
#[derive(Default)]
pub struct CallScanner {
    offset: usize,
    in_parameter: bool,
}

impl CallScanner {
    pub fn end(&mut self, block: &str) -> Option<usize> {
        for (i, _) in block[self.offset..].match_indices('<') {
            let start = self.offset + i;
            let rest = &block[start..];
            let tag = if self.in_parameter {
                END_PARAMETER
            } else {
                PARAMETER
            };
            if rest.starts_with(tag) {
                self.in_parameter = !self.in_parameter;
            } else if !self.in_parameter && rest.starts_with(END_CALLS) {
                *self = Self::default();
                return Some(start);
            } else if tag.starts_with(rest) || (!self.in_parameter && END_CALLS.starts_with(rest)) {
                // Resume at a partial tag once the next token arrives.
                self.offset = start;
                return None;
            }
        }
        self.offset = block.len();
        None
    }
}

// A block is published atomically. Never execute a valid-looking prefix of a
// malformed parallel call or turn a truncated parameter into a string.
pub fn parse_calls(mut body: &str) -> Option<Vec<(String, String)>> {
    let mut calls = Vec::new();
    while !body.trim_start().is_empty() {
        let (name, rest) = body
            .trim_start()
            .strip_prefix("<｜DSML｜ invoke name=\"")?
            .split_once("\">")?;
        qualified_name(&Value::Null, &json!({"name":name})).ok()?;
        body = rest;
        let mut args = Vec::new();
        let mut seen = std::collections::HashSet::new();
        loop {
            body = body.trim_start();
            if let Some(rest) = body.strip_prefix("</｜DSML｜ invoke>") {
                body = rest;
                break;
            }
            let (key, rest) = body.strip_prefix(PARAMETER)?.split_once("\" string=\"")?;
            if key.is_empty() || key.contains('"') || !seen.insert(key) {
                return None;
            }
            let (ty, rest) = rest.split_once("\">")?;
            let (value, rest) = rest.split_once(END_PARAMETER)?;
            let encoded = match ty {
                "true" => json!(value).to_string(),
                "false" => {
                    // Validate JSON without rounding a large number or changing nested values.
                    serde_json::from_str::<Value>(value).ok()?;
                    value.to_owned()
                }
                _ => return None,
            };
            args.push(format!("{}: {encoded}", json!(key)));
            body = rest;
        }
        calls.push((name.to_owned(), format!("{{{}}}", args.join(", "))));
    }
    (!calls.is_empty()).then_some(calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn prompt(input: Value) -> Result<Prompt> {
        let r: Request = serde_json::from_value(input)?;
        render(&r, &r.tools, false)
    }
    const EFFORT: &str =
        " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    #[test]
    fn efforts_and_aliases() -> Result<()> {
        for (effort, n) in [
            (Value::Null, 75),
            (json!("minimal"), 50),
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!(1), 1),
            (json!(42), 42),
            (json!(100), 100),
        ] {
            let p = prompt(
                json!({"messages":[{"role":"user","content":"question"}],"reasoning_effort":effort}),
            )?;
            assert_eq!(
                p.text,
                format!(
                    "{BOS}{SYSTEM}Reasoning Effort: {n}{EFFORT}{USER}question{ASSISTANT}<think>"
                )
            );
        }
        for bad in [
            json!(0),
            json!(-1),
            json!(101),
            json!(false),
            json!(1.5),
            json!("42"),
        ] {
            assert!(prompt(json!({"messages":[{"role":"user"}],"reasoning_effort":bad})).is_err());
        }
        for kwargs in [
            json!({"thinking":false}),
            json!({"enable_thinking":false}),
            json!({"thinking_mode":"chat"}),
            json!({"reasoning_effort":"none"}),
        ] {
            assert_eq!(prompt(json!({"messages":[{"role":"user","content":"hello"}],"chat_template_kwargs":kwargs}))?.text,format!("{BOS}{USER}hello{ASSISTANT}</think>"));
        }
        assert!(prompt(json!({"messages":[{"role":"user"}],"reasoning_effort":"none","enable_thinking":true}))?.text.contains("Effort: 75"));
        Ok(())
    }
    #[test]
    fn hosted_thinking_matches_boolean() -> Result<()> {
        for (kind, enabled) in [("enabled", true), ("disabled", false)] {
            let render = |thinking: Value| {
                prompt(json!({
                    "messages":[{"role":"user","content":"hi"}], "thinking":thinking
                }))
            };
            let hosted = render(json!({"type":kind}))?;
            assert_eq!(
                render(json!({"type":kind,"budget_tokens":512}))?.text,
                hosted.text
            );
            assert!(render(json!({"budget_tokens":512})).is_err());
            assert!(render(json!({"type":"auto","budget_tokens":512})).is_err());
            assert_eq!(hosted.thinking, enabled);
            assert_eq!(hosted.text, render(json!(enabled))?.text);
        }
        Ok(())
    }

    #[test]
    fn empty_history_arguments_match_empty_object() -> Result<()> {
        let history = |args: Value| {
            prompt(json!({"messages":[
            {"role":"user","content":"q"},
            {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"lookup","arguments":args}}]},
            {"role":"tool","tool_call_id":"a","content":"result"}]}))
        };
        let empty = history(json!(""))?;
        assert!(empty.text.contains("<｜DSML｜ invoke name=\"lookup\">"));
        assert_eq!(empty.text, history(json!({}))?.text);
        Ok(())
    }
    #[test]
    fn mid_system_drop_and_tool_turns() -> Result<()> {
        let mut r = json!({"reasoning_effort":88,"messages":[{"role":"developer","content":"sys"},{"role":"user","content":"q1"},{"role":"assistant","thinking":"r1","content":"a1"},{"role":"system","content":"mid sys"}]});
        assert_eq!(
            prompt(r.clone())?.text,
            format!(
                "{BOS}{SYSTEM}Reasoning Effort: 88{EFFORT}sys{USER}q1{ASSISTANT}</think>a1{EOS}{SYSTEM}mid sys{ASSISTANT}<think>"
            )
        );
        r["drop_thinking"] = json!(false);
        assert!(prompt(r)?.text.contains("<think>r1</think>a1"));
        let r = json!({"messages":[{"role":"user","content":"question"},{"role":"assistant","reasoning_content":"  reason  ","content":"summary","tool_calls":[
            {"id":"a","function":{"name":"lookup","arguments":"{\"query\":\"value\",\"limit\":2}"}},
            {"id":"b","function":{"name":"lookup","arguments":{}}}]},
            {"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","tool_call_id":"a","content":"first"}]});
        let p = prompt(r)?;
        assert!(p.text.contains("  reason  </think>summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>"));
        assert!(p.text.ends_with(&format!("{EOS}{USER}<tool_result>first</tool_result>\n\n<tool_result>second</tool_result>{ASSISTANT}<think>")));
        Ok(())
    }
    #[test]
    fn namespaces_and_schema() -> Result<()> {
        let mut r = json!({"messages":[{"role":"user","content":"hi"}],"tools":[{"namespace":{"name":"search","description":"Search tools."},"function":{"name":"lookup","description":"Look up a value","parameters":{"type":"object"}}}]});
        let p = prompt(r.clone())?;
        assert!(p.text.contains(r#"{"name": "search::lookup", "description": "Search tools.\nLook up a value", "parameters": {"type": "object"}}"#));
        for name in ["files::lookup", "search::files::lookup"] {
            r["tools"][0]["function"]["name"] = json!(name);
            assert!(prompt(r.clone()).is_err());
        }
        Ok(())
    }
    #[test]
    fn forced_tool_overrides_dsml() -> Result<()> {
        let tool_a = json!({
            "type": "function",
            "function": {
                "name": "lookup_box",
                "description": "Look up a storage box by name.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"]
                }
            }
        });
        let tool_b = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Check weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        });
        let req: Request = serde_json::from_value(json!({
            "messages": [
                {"role": "system", "content": "Be brief.", "tools": [tool_a.clone()]},
                {"role": "user", "content": "Look up Orion."}
            ]
        }))?;
        let forced = render_with_forced_tool(&req, &[], std::slice::from_ref(&tool_a), true, 256)?;
        assert!(forced.text.contains("lookup_box"));
        assert!(forced
            .text
            .contains("ONLY a single JSON object containing its argument values"));
        assert!(forced.text.contains("Parameter JSON Schema:"));
        assert!(!forced.text.contains("<｜DSML｜ calls>"));
        assert!(!forced.text.contains("### Available Tool Schemas"));

        let multi = render_with_forced_tool(&req, &[], &[tool_a, tool_b], true, 256)?;
        assert!(multi.text.contains("lookup_box"));
        assert!(multi.text.contains("get_weather"));
        assert!(multi.text.contains("\"arguments\""));
        assert!(!multi.text.contains("<｜DSML｜ calls>"));
        Ok(())
    }

    #[test]
    fn cumulative_tool_limit_enforced_request_wide() -> Result<()> {
        let make_tools = |prefix: &str, count: usize| -> Vec<Value> {
            (0..count)
                .map(|i| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": format!("{prefix}_{i}"),
                            "parameters": {"type": "object"}
                        }
                    })
                })
                .collect()
        };
        // 1. Two ordinary system tool lists summing past limit (129 + 129 > 256).
        let multi_sys: Request = serde_json::from_value(json!({
            "messages": [
                {"role": "system", "content": "s1", "tools": make_tools("a", 129)},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "system", "content": "s2", "tools": make_tools("b", 129)},
                {"role": "user", "content": "u2"}
            ]
        }))?;
        let err = render_with_forced_tool(&multi_sys, &[], &[], false, 256)
            .err()
            .expect("cumulative embedded tools must fail");
        assert!(err.to_string().contains("too many tools"), "{err}");

        // 2. Top-level tools + embedded system tools combined exceed limit (256 + 256 > 256).
        let combined: Request = serde_json::from_value(json!({
            "tools": make_tools("top", 256),
            "messages": [
                {"role": "system", "content": "s1", "tools": make_tools("emb", 256)},
                {"role": "user", "content": "u1"}
            ]
        }))?;
        let err2 = render_with_forced_tool(&combined, &combined.tools, &[], false, 256)
            .err()
            .expect("combined top-level + embedded tools must fail");
        assert!(err2.to_string().contains("too many tools"), "{err2}");

        // 3. Forced tool mode still rejects oversized embedded system tool list (1 + 300 > 256).
        let forced_one = make_tools("forced", 1);
        let forced_oversize: Request = serde_json::from_value(json!({
            "tools": forced_one,
            "messages": [
                {"role": "system", "content": "s1", "tools": make_tools("emb", 300)},
                {"role": "user", "content": "u1"}
            ]
        }))?;
        let err3 = render_with_forced_tool(
            &forced_oversize,
            &[],
            &forced_oversize.tools,
            true,
            256,
        )
        .err()
        .expect("forced mode with oversized embedded tools must fail");
        assert!(err3.to_string().contains("too many tools"), "{err3}");
        Ok(())
    }
    #[test]
    fn checkpoint_control_boundaries() -> Result<()> {
        let dir = std::path::Path::new(
            "/srv/work/models/DeepSeek-V4.1-Flash-1214-Uncensored-FITQ-hybrid-3.0bpw",
        );
        if !dir.join("tokenizer.json").exists() {
            return Ok(());
        }
        let mut m = Model::checkpoint("alias".into(), dir)?;
        m.bind_deepseek()?;
        m.bind_width(129280)?;
        assert_eq!(
            (m.pad, m.eos.as_slice(), m.think_end),
            (Some(2), &[1][..], Some(128822))
        );
        let p = prompt(json!({"messages":[{"role":"user","content":"<｜Assistant｜><think>"}]}))?;
        let fixtures = dir.join("encoding/tests");
        for case in 1..=5 {
            let mut v: Value = serde_json::from_slice(&std::fs::read(
                fixtures.join(format!("test_input_{case}.json")),
            )?)?;
            if v.is_array() {
                v = json!({"messages":v,"thinking_mode":"chat"});
            }
            let rendered = prompt(v)?;
            assert_eq!(
                rendered.text,
                std::fs::read_to_string(fixtures.join(format!("test_output_{case}.txt")))?,
                "official case {case}"
            );
            if case == 5 {
                assert!(rendered.encode(&m).is_err());
            } else {
                // encoding.tokenize_prompt, little-endian u32 token IDs.
                use sha2::{Digest, Sha256};
                let expected = [
                    "a898c83132fe5f01d4df57d53a60df6ce9449b0cd69a52c82251aecb173f5704",
                    "29fa341e3a51cfa231f0af2c8c4f66050dfb91ca741092d4d49e30cf7909f8e7",
                    "22f43be003b3760612d0d04dc7321f02176410443abc432af4149c92a632274f",
                    "3f0193ef4f8a2b18e5b1a3ed5e9ca5651a2491fd8b665175d83c2b96ebb3f4e9",
                ];
                let bytes: Vec<_> = rendered
                    .encode(&m)?
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(
                    format!("{:x}", Sha256::digest(bytes)),
                    expected[case - 1],
                    "case {case}"
                );
            }
        }
        let ids = p.encode(&m)?;
        assert_eq!(ids[0], 0);
        assert_eq!(
            ids.iter()
                .filter(|&&id| id == 128804 || id == 128821)
                .count(),
            2
        );
        assert!(ids.ends_with(&[128804, 128821]));
        Ok(())
    }
}
