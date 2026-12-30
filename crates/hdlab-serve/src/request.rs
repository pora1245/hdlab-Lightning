use crate::{
    model::Model,
    vision::Bounds,
};
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{
    grammar::{Grammar, Vocabulary},
    sampling::{LangGuard, SamplerC, Script, StopMatcher, validate},
};
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(feature = "capability-vision")]
use crate::vision;
#[cfg(feature = "capability-vision")]
use sha2::{Digest, Sha256};

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct Request {
    pub lora: Option<String>,
    pub lora_scale: Option<f32>,
    pub model: String,
    pub prompt: Option<String>,
    pub messages: Option<Vec<Value>>,
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub stop: Option<Value>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: u32,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<i64>,
    pub logprobs: Option<Value>,
    pub top_logprobs: Option<u32>,
    pub tools: Vec<Value>,
    pub tool_choice: Option<Value>,
    pub response_format: Option<Value>,
    #[serde(alias = "lang-guard")]
    pub lang_guard: Option<String>,
    pub n: Option<u32>,
    pub user: Option<String>,
    pub cache_salt: Option<String>,
    pub kv_transfer_params: Option<Value>,
    pub chat_template_kwargs: Option<Value>,
    pub priority: Option<i32>,
    pub reasoning_effort: Option<Value>,
    pub thinking_mode: Option<Value>,
    pub enable_thinking: Option<Value>,
    pub thinking: Option<Value>,
    pub drop_thinking: Option<Value>,
    pub thinking_budget: Option<u32>,
}
impl Request {
    /// Preserve the legacy numeric priority API. An explicit header wins.
    pub fn route_priority(&mut self, headers: &axum::http::HeaderMap, model: &str) -> Result<()> {
        if self.model != model && self.model.strip_suffix("-priority") == Some(model) {
            self.model.truncate(model.len());
            self.priority = Some(-10);
        }
        let mut values = headers.get_all("x-hdlab-priority").iter();
        if let Some(value) = values.next() {
            ensure!(values.next().is_none(), "duplicate X-Hdlab-Priority");
            self.priority = Some(match value.to_str()?.trim() {
                "1" => -10,
                "0" => 0,
                _ => bail!("X-Hdlab-Priority must be 0 or 1"),
            });
        }
        Ok(())
    }
}
#[test]
fn priority_header_and_alias() -> Result<()> {
    let mut h = axum::http::HeaderMap::new();
    let mut r = Request {
        model: "flash-priority".into(),
        ..Default::default()
    };
    r.route_priority(&h, "flash")?;
    assert_eq!((&*r.model, r.priority), ("flash", Some(-10)));
    for (value, n) in [("0", 0), ("1", -10)] {
        h.insert("x-hdlab-priority", value.parse()?);
        r.route_priority(&h, "flash")?;
        assert_eq!(r.priority, Some(n));
    }
    h.insert("x-hdlab-priority", "-1".parse()?);
    assert!(r.route_priority(&h, "flash").is_err());
    Ok(())
}
#[derive(Deserialize, Default)]
#[serde(default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ForcedTool {
    /// Single forced function (`tool_choice: {"type":"function",...}` or single-tool
    /// `"required"`): the model generates ONLY the function's JSON arguments object.
    Single(String),
    /// Multi-tool `tool_choice: "required"`: the model generates a grammar-constrained
    /// `{"name": "<fn>", "arguments": { ... }}` envelope selecting any declared tool.
    AnyOf,
}

pub struct Prepared {
    pub images: Vec<hdlab_worker::ImageSpan>,
    pub lora_pack: u32,
    pub lora_key: Option<String>,
    pub prompt: Vec<u32>,
    pub target: Vec<u32>,
    pub priority: bool,
    pub tool: Option<ForcedTool>,
    pub grammar: Option<Grammar>,
    pub stop: StopMatcher,
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub guard: Option<LangGuard>,
    pub sampler: SamplerC,
    pub stream: bool,
    pub usage: bool,
    pub chat: bool,
    pub thinking_enabled: bool,
    pub thinking_budget: Option<u32>,
    pub muse_glimmer: bool,
    pub glimmer_prefilled_user: bool,
    // @card internal
    pub gemma4: bool,
    // @end
    // @card model_deepseek_v41_flash
    pub deepseek_v41: bool,
    // @end
    pub auto_tools: bool,
    pub tool_properties: std::collections::HashMap<String, Value>,
    pub affinity: Option<String>,
}

fn text(v: &Value) -> Result<&str> {
    v.as_str().context("expected string")
}
pub(super) fn format_tool_call_xml(name: &str, args: &Value) -> String {
    let mut out = format!("<tool_call>\n<function={name}>\n");
    if let Some(map) = args.as_object() {
        for (k, v) in map {
            out.push_str(&format!("<parameter={k}>\n"));
            if let Some(s) = v.as_str() {
                out.push_str(s);
            } else {
                out.push_str(&v.to_string());
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

fn format_tools_header(tools: &[Value]) -> String {
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools {
        s.push('\n');
        s.push_str(&tool.to_string());
    }
    s.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
    s
}

pub(crate) fn format_forced_tools_instruction(tools: &[Value], escape_glimmer: bool) -> String {
    if tools.len() == 1 {
        return format_forced_tool_instruction(&tools[0], escape_glimmer);
    }
    let mut s = String::from(
        "You MUST call one of the functions listed below by outputting ONLY a single JSON object of the form {\"name\": \"<function_name>\", \"arguments\": { ... }}. Choose the function that best fits the user's request, put its exact name in \"name\", and put its argument values matching that function's parameter schema in \"arguments\". Extract argument values from the conversation; do not put a function name into an argument value unless the user explicitly requested it.\nAvailable functions:",
    );
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("function");
        let desc = f
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|d| !d.is_empty());
        let params = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object"}));
        s.push_str("\n- `");
        s.push_str(name);
        s.push('`');
        if let Some(d) = desc {
            s.push_str(": ");
            s.push_str(d);
        }
        s.push_str("\n  Parameter JSON Schema: ");
        s.push_str(&params.to_string());
    }
    // @card model_muse_glimmer15
    if escape_glimmer {
        esc_glimmer(&s)
    } else {
        s
    }
    // @end let _ = escape_glimmer; s
}

pub(crate) fn format_forced_tool_instruction(tool: &Value, escape_glimmer: bool) -> String {
    let f = tool.get("function").unwrap_or(tool);
    let name = f.get("name").and_then(Value::as_str).unwrap_or("function");
    let desc = f
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let params = f
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| json!({"type": "object"}));
    let mut s = format!(
        "Call the function `{name}` by outputting ONLY a single JSON object containing its argument values matching the parameter schema below. Extract argument values from the conversation; do not wrap the output in a function-call envelope and do not put the function name into an argument value unless the user explicitly requested it."
    );
    if let Some(d) = desc {
        s.push_str("\nFunction description: ");
        s.push_str(d);
    }
    s.push_str("\nParameter JSON Schema:\n");
    s.push_str(&params.to_string());
    // @card model_muse_glimmer15
    if escape_glimmer {
        esc_glimmer(&s)
    } else {
        s
    }
    // @end let _ = escape_glimmer; s
}

fn push_tool_result(prompt: &mut String, content: &str) {
    prompt.push_str("<|im_start|>user\n<tool_response>\n");
    prompt.push_str(content);
    prompt.push_str("\n</tool_response><|im_end|>\n");
}

fn flush_tool_results(
    prompt: &mut String,
    pending_order: &mut Vec<String>,
    pending_results: &mut Vec<(String, String)>,
) {
    if pending_results.is_empty() {
        return;
    }
    let mut results: std::collections::HashMap<_, _> = pending_results.drain(..).collect();
    pending_order.retain(|id| {
        let Some(content) = results.remove(id) else {
            return true;
        };
        push_tool_result(prompt, &content);
        false
    });
}

#[cfg(test)]
fn messages(
    input: &[Value],
    bounds: Bounds,
    model: &Model,
    chat_template_kwargs: Option<&Value>,
    reasoning_effort: Option<&str>,
    auto_tools: &[Value],
) -> Result<(String, String, bool)> {
    messages_with_options(
        input,
        bounds,
        model,
        chat_template_kwargs,
        None,
        reasoning_effort,
        auto_tools,
        &[],
        true,
    )
    .map(|(prompt, last, thinking, _)| (prompt, last, thinking))
}

#[allow(clippy::too_many_arguments)]
fn messages_with_options(
    input: &[Value],
    bounds: Bounds,
    model: &Model,
    chat_template_kwargs: Option<&Value>,
    thinking_override: Option<bool>,
    reasoning_effort: Option<&str>,
    auto_tools: &[Value],
    forced_tools: &[Value],
    allow_glimmer_direct_prefill: bool,
) -> Result<(String, String, bool, bool)> {
    ensure!(!input.is_empty() && input.len() <= 4096);
    ensure!(model.supports_chat(), "unsupported chat template");
    let explicit_kw_thinking = chat_template_kwargs
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool);
    let thinking_enabled = model.thinking_template
        && thinking_override
            .or(explicit_kw_thinking)
            // @card internal
            .unwrap_or(!model.gemma4);
            // @end .unwrap_or(true);
    // @card model_gemma4
    if model.gemma4 {
        ensure!(
            auto_tools.is_empty(),
            "Gemma 4 does not support automatic tool calling"
        );
        let (prompt, last, thinking) =
            render_gemma4_with_forced_tool(input, thinking_enabled, forced_tools)?;
        return Ok((prompt, last, thinking, false));
    }
    // @end
    // @card model_muse_glimmer15
    if model.muse_glimmer {
        // Prefill the direct user/JSON message channel whenever thinking is disabled and
        // automatic ATEM tool selection is inactive — including forced JSON-grammar tool
        // calls so the model generates arguments inside a trained message body rather than
        // directly after raw `<|start|>assistant`.
        let prefill_user =
            (!thinking_enabled && auto_tools.is_empty() && allow_glimmer_direct_prefill)
                || !forced_tools.is_empty();
        let (prompt, last, thinking) = render_muse_glimmer_with_prefill(
            input,
            thinking_enabled,
            reasoning_effort,
            auto_tools,
            forced_tools,
            prefill_user,
        )?;
        return Ok((prompt, last, thinking, prefill_user));
    }
    // @end let _ = allow_glimmer_direct_prefill;
    let mut urls = Vec::new();
    let mut prompt = String::new();
    let mut last = String::new();
    let mut calls = std::collections::HashSet::new();
    let mut pending_order = Vec::new();
    let mut pending_results = Vec::new();

    let effort_instr = if thinking_enabled {
        match reasoning_effort {
            Some("low") => {
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
            }
            Some("xhigh") | Some("high") => {
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
            }
            _ => "",
        }
    } else {
        ""
    };

    let tools_header = if !model.chatml {
        String::new()
    } else if !auto_tools.is_empty() {
        format_tools_header(auto_tools)
    } else if !forced_tools.is_empty() {
        format_forced_tools_instruction(forced_tools, false)
    } else {
        String::new()
    };
    let has_tools_prompt = !tools_header.is_empty();

    for (idx, m) in input.iter().enumerate() {
        let role = text(&m["role"])?;
        ensure!(matches!(
            role,
            "system" | "user" | "assistant" | "tool" | "developer"
        ));
        if role != "tool" {
            flush_tool_results(&mut prompt, &mut pending_order, &mut pending_results);
        }
        last.clear();
        match &m["content"] {
            Value::String(s) => last.push_str(s),
            Value::Array(parts) => {
                for part in parts {
                    match text(&part["type"])? {
                        "text" | "input_text" => last.push_str(text(&part["text"])?),
                        "image_url" if role == "user" => {
                            // @card internal
                            if model.live {
                                ensure!(
                                    model.qwen38 && bounds.max_tiles > 0,
                                    "live image spans unavailable"
                                );
                                last.push_str("<|image_pad|>");
                                continue;
                            }
                            // @end ensure!(!model.live, "live image spans unavailable");
                            ensure!(urls.len() < max_images_per_request());
                            urls.push(text(&part["image_url"]["url"])?.to_string());
                            last.push_str("<image>")
                        }
                        _ => bail!("unsupported modality"),
                    }
                }
            }
            Value::Null if role == "assistant" => {}
            _ => bail!("invalid message content"),
        }

        if idx == 0 && (has_tools_prompt || !effort_instr.is_empty()) && model.chatml {
            if role == "system" || role == "developer" {
                prompt.push_str("<|im_start|>system\n");
                if !effort_instr.is_empty() {
                    prompt.push_str(effort_instr);
                    prompt.push_str("\n\n");
                }
                if has_tools_prompt {
                    prompt.push_str(&tools_header);
                    if !last.trim().is_empty() {
                        prompt.push_str("\n\n");
                    }
                }
                prompt.push_str(&last);
                prompt.push_str("<|im_end|>\n");
                continue;
            } else {
                prompt.push_str("<|im_start|>system\n");
                if !effort_instr.is_empty() {
                    prompt.push_str(effort_instr);
                    if has_tools_prompt {
                        prompt.push_str("\n\n");
                    }
                }
                if has_tools_prompt {
                    prompt.push_str(&tools_header);
                }
                prompt.push_str("<|im_end|>\n");
            }
        }

        if role == "tool" {
            let cid = text(&m["tool_call_id"])?;
            ensure!(calls.remove(cid), "unknown tool call");
            if model.live {
                pending_results.push((cid.to_owned(), last.clone()));
                continue;
            }
            if model.chatml {
                push_tool_result(&mut prompt, &last);
                continue;
            }
        }

        if model.chatml {
            let eff_role = if role == "developer" { "system" } else { role };
            prompt.push_str(&format!("<|im_start|>{eff_role}\n"));
            if role == "assistant"
                && let Some(rc) = m.get("reasoning_content").and_then(Value::as_str)
                && !rc.trim().is_empty()
            {
                prompt.push_str("<think>\n");
                prompt.push_str(rc.trim());
                prompt.push_str("\n</think>\n\n");
            }
        }
        if let Some(list) = m.get("tool_calls") {
            ensure!(role == "assistant");
            if model.chatml && model.live {
                prompt.push_str(&last);
                for (ci, call) in list.as_array().context("invalid calls")?.iter().enumerate() {
                    ensure!(call["type"] == "function");
                    let cid = text(&call["id"])?;
                    ensure!(calls.insert(cid), "duplicate tool call");
                    pending_order.push(cid.to_owned());
                    let fname = text(&call["function"]["name"])?;
                    let args: Value = match &call["function"]["arguments"] {
                        Value::String(s) => serde_json::from_str(s)?,
                        v if v.is_object() => v.clone(),
                        _ => bail!("invalid tool arguments"),
                    };
                    ensure!(args.is_object(), "invalid tool arguments");
                    if ci == 0 && !last.trim().is_empty() {
                        prompt.push_str("\n\n");
                    } else if ci > 0 {
                        prompt.push('\n');
                    }
                    prompt.push_str(&format_tool_call_xml(fname, &args));
                }
                prompt.push_str("<|im_end|>\n");
                continue;
            } else {
                for call in list.as_array().context("invalid calls")? {
                    ensure!(call["type"] == "function" && calls.insert(text(&call["id"])?));
                    let args: Value = serde_json::from_str(text(&call["function"]["arguments"])?)?;
                    ensure!(args.is_object());
                    text(&call["function"]["name"])?;
                    prompt.push_str(&call.to_string());
                }
            }
        }
        if model.chatml {
            prompt.push_str(&last);
            prompt.push_str("<|im_end|>\n");
        } else {
            prompt.push_str(&format!("<{role}>{last}\n"));
        }
    }
    flush_tool_results(&mut prompt, &mut pending_order, &mut pending_results);
    #[cfg(not(feature = "capability-vision"))]
    {
        let _ = bounds;
        ensure!(urls.is_empty(), "image input disabled");
    }
    #[cfg(feature = "capability-vision")]
    {
    let mut media = String::new();
    for image in vision::preprocess(&urls, bounds)? {
        let mut h = Sha256::new();
        for n in image.grid {
            h.update(n.to_le_bytes())
        }
        for v in image.rgb_bf16 {
            h.update(v.to_le_bytes())
        }
        media.push_str(&format!("<image:{:x}>", h.finalize()));
    }
    prompt.insert_str(0, &media);
    }
    prompt.push_str(if model.chatml {
        "<|im_start|>assistant\n"
    } else {
        "<assistant>"
    });
    if model.chatml && model.thinking_template {
        prompt.push_str(if !thinking_enabled {
            "<think>\n\n</think>\n\n"
        } else {
            "<think>\n"
        });
    }
    Ok((prompt, last, thinking_enabled, false))
}
// The fixture proposes one minimal value. Every generated ID must still pass
// llguidance, and the final object must parse and reach an accepting state.
fn example(s: &Value, depth: usize) -> Result<Value> {
    ensure!(depth < 24 && s.is_object());
    if let Some(first) = s
        .get("anyOf")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        return example(first, depth + 1);
    }
    if let Some(v) = s.get("const").or_else(|| s["enum"].as_array()?.first()) {
        return Ok(v.clone());
    }
    Ok(match s["type"].as_str().unwrap_or("object") {
        "object" => {
            let mut v = json!({});
            if let Some(required) = s.get("required") {
                for name in required.as_array().context("required must be an array")? {
                    let key = text(name)?;
                    v[key] = example(&s["properties"][key], depth + 1)?;
                }
            }
            v
        }
        "array" => json!([]),
        "integer" | "number" => s.get("minimum").cloned().unwrap_or(json!(0)),
        "string" => json!("value"),
        "boolean" => json!(true),
        "null" => Value::Null,
        _ => bail!("unsupported schema type"),
    })
}
fn structure_with_limit(
    r: &Request,
    vocab: &Vocabulary,
    live: bool,
    max_tools: usize,
) -> Result<(Option<ForcedTool>, Option<Value>, bool)> {
    ensure!(
        r.tools.len() <= max_tools,
        "too many tools ({} > max {})",
        r.tools.len(),
        max_tools
    );
    let mut tools = Vec::with_capacity(r.tools.len());
    let mut seen_names = std::collections::HashSet::with_capacity(r.tools.len());
    for tool in &r.tools {
        let f = &tool["function"];
        let name = text(&f["name"])?;
        ensure!(
            tool["type"] == "function"
                && (1..=64).contains(&name.len())
                && name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        );
        let schema = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type":"object"}));
        ensure!(
            schema["type"] == "object" && seen_names.insert(name),
            "invalid or duplicate tool schema"
        );
        if !live {
            vocab.grammar(schema.clone())?;
        }
        tools.push((name, schema));
    }
    let schema = if let Some(format) = &r.response_format {
        match text(&format["type"])? {
            "text" => None,
            "json_object" => Some(json!({"type":"object"})),
            "json_schema" => {
                let s = &format["json_schema"]["schema"];
                ensure!(s["type"] == "object");
                Some(s.clone())
            }
            _ => bail!("invalid response_format"),
        }
    } else {
        None
    };
    let mut auto_tools = false;
    let selected: Option<(ForcedTool, Value)> = match &r.tool_choice {
        Some(Value::String(s)) if s == "none" => None,
        Some(Value::String(s)) if s == "required" => {
            ensure!(!tools.is_empty(), "tools required");
            if tools.len() == 1 {
                Some((ForcedTool::Single(tools[0].0.to_string()), tools[0].1.clone()))
            } else {
                let branches: Vec<Value> = tools
                    .iter()
                    .map(|(name, params)| {
                        json!({
                            "type": "object",
                            "properties": {
                                "name": { "const": name },
                                "arguments": params,
                            },
                            "required": ["name", "arguments"],
                            "additionalProperties": false
                        })
                    })
                    .collect();
                Some((ForcedTool::AnyOf, json!({ "anyOf": branches })))
            }
        }
        None if !live && schema.is_none() => tools
            .first()
            .map(|(name, params)| (ForcedTool::Single((*name).to_string()), params.clone())),
        None | Some(Value::String(_)) => {
            if let Some(Value::String(s)) = &r.tool_choice {
                ensure!(s == "auto", "invalid tool_choice");
            }
            auto_tools = schema.is_none() && !tools.is_empty();
            None
        }
        Some(v) if v["type"] == "function" => {
            let (name, params) = tools
                .iter()
                .find(|(n, _)| v["function"]["name"] == *n)
                .context("unknown function")?;
            Some((ForcedTool::Single((*name).to_string()), params.clone()))
        }
        _ => bail!("invalid tool_choice"),
    };
    if let Some((forced, parameters)) = selected {
        ensure!(schema.is_none());
        vocab.grammar(parameters.clone())?;
        return Ok((Some(forced), Some(parameters), false));
    }
    Ok((None, schema, auto_tools))
}

const DEFAULT_THINKING_BUDGET: u32 = 16_384;
const AUTO_THINKING_BUDGET_MIN_MAX_TOKENS: u32 = 2_048;

fn default_thinking_budget() -> u32 {
    std::env::var("HDLAB_THINKING_BUDGET")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_THINKING_BUDGET)
}

fn max_images_per_request() -> usize {
    std::env::var("HDLAB_MAX_IMAGES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 256))
        .unwrap_or(16)
}

fn max_stop_sequences() -> usize {
    std::env::var("HDLAB_MAX_STOP_SEQUENCES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 64))
        .unwrap_or(4)
}

fn parse_max_tools_value(raw: Option<&str>) -> Result<usize> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(256);
    };
    let n: usize = raw
        .parse()
        .with_context(|| format!("invalid HDLAB_MAX_TOOLS {raw:?}"))?;
    ensure!(
        (1..=2048).contains(&n),
        "HDLAB_MAX_TOOLS must be 1..=2048 (got {n})"
    );
    Ok(n)
}

pub fn parse_max_tools_env() -> Result<usize> {
    let raw = std::env::var("HDLAB_MAX_TOOLS").ok();
    parse_max_tools_value(raw.as_deref())
}

#[cfg(test)]
pub(crate) fn max_tools_per_request() -> usize {
    parse_max_tools_env().unwrap_or(256)
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
}

pub(crate) fn resolve_thinking_budget(
    active: bool,
    max_tokens: u32,
    requested: Option<u32>,
    default_budget: u32,
) -> Option<u32> {
    if !active || max_tokens < 2 {
        return None;
    }
    match requested {
        Some(0) => None,
        Some(b) => Some(b.min(max_tokens - 1)),
        None if default_budget > 0 && max_tokens >= AUTO_THINKING_BUDGET_MIN_MAX_TOKENS => {
            let reserve = (max_tokens / 4).min(2_048);
            Some(
                default_budget
                    .min(max_tokens.saturating_sub(reserve))
                    .max(1),
            )
        }
        None => None,
    }
}

#[cfg(test)]
pub fn prepare(
    r: Request,
    chat: bool,
    model: &Model,
    bounds: Bounds,
    context: usize,
) -> Result<Prepared> {
    prepare_with_loras_and_limit(&[], r, chat, model, bounds, context, max_tools_per_request())
}
#[cfg(test)]
pub fn prepare_with_loras(
    adapters: &[crate::lora::Adapter],
    r: Request,
    chat: bool,
    model: &Model,
    bounds: Bounds,
    context: usize,
) -> Result<Prepared> {
    prepare_with_loras_and_limit(
        adapters,
        r,
        chat,
        model,
        bounds,
        context,
        max_tools_per_request(),
    )
}
pub fn prepare_with_loras_and_limit(
    adapters: &[crate::lora::Adapter],
    r: Request,
    chat: bool,
    model: &Model,
    bounds: Bounds,
    context: usize,
    max_tools: usize,
) -> Result<Prepared> {
    // @card model_deepseek_v41_flash
    if model.deepseek_v41 && !chat {
        crate::deepseek::settings(&r)?;
    }
    // @end
    let scale = r.lora_scale.unwrap_or(1.);
    ensure!(
        scale.is_finite() && (0.0..=2.0).contains(&scale),
        "invalid lora_scale"
    );
    let milli = (scale * 1000.).round() as u32;
    let (lora_pack, lora_key) = if let Some(name) = &r.lora {
        let a = adapters
            .iter()
            .find(|a| a.name == *name)
            .context("unknown lora")?;
        if milli == 0 {
            (0, None)
        } else {
            (
                u32::from(a.slot_id) | (milli << 16),
                Some(format!("__lora:{name}:{milli}")),
            )
        }
    } else {
        (0, None)
    };
    let vocab = &model.vocab;
    ensure!(r.n.unwrap_or(1) == 1 && (r.stream || r.stream_options.is_none()));
    ensure!(r.max_completion_tokens.is_none() || (chat && r.max_tokens.is_none()));
    // @card model_deepseek_v41_flash
    let deepseek = model.deepseek_v41 && chat;
    let (tool, schema, auto_tools) = if deepseek
        && !r.tools.is_empty()
        && r.tool_choice
            .as_ref()
            .is_none_or(|c| c == "auto" || c == "none")
    {
        ensure!(
            r.tools.len() <= max_tools,
            "too many tools ({} > max {})",
            r.tools.len(),
            max_tools
        );
        ensure!(
            r.response_format
                .as_ref()
                .is_none_or(|v| v["type"] == "text")
        );
        (
            None,
            None,
            r.tool_choice.as_ref().is_none_or(|c| c != "none"),
        )
    } else {
    // @end let (tool, schema, auto_tools) = {
        structure_with_limit(&r, vocab, model.live, max_tools)?
    };
    let forced_tools: &[Value] = match &tool {
        Some(ForcedTool::Single(name)) => r
            .tools
            .iter()
            .find(|t| t["function"]["name"].as_str() == Some(name.as_str()))
            .map(std::slice::from_ref)
            .unwrap_or(&[]),
        Some(ForcedTool::AnyOf) => &r.tools,
        None => &[],
    };
    #[cfg_attr(not(feature = "capability-vision"), allow(unused_mut))]
    // @card model_deepseek_v41_flash
    let (mut prompt, last, thinking_enabled, glimmer_prefilled_user) = if deepseek {
        let p = crate::deepseek::render_with_forced_tool(
            &r,
            if auto_tools { &r.tools } else { &[] },
            forced_tools,
            schema.is_some() || tool.is_some(),
            max_tools,
        )?;
        (p.encode(model)?, p.last, p.thinking, false)
    } else if chat {
    // @end let (mut prompt, last, thinking_enabled, glimmer_prefilled_user) = if chat {
        ensure!(r.prompt.is_none());
        let tool_defs: &[Value] = if auto_tools { &r.tools } else { &[] };
        let default_effort_env = std::env::var("HDLAB_DEFAULT_REASONING_EFFORT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let req_effort = match r.reasoning_effort.as_ref() {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let norm = s.trim().to_ascii_lowercase();
                (!norm.is_empty()).then_some(norm)
            }
            Some(_) => bail!("expected reasoning effort string"),
        };
        let nested_enable_thinking = r
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool);
        let top_enable_thinking = r.enable_thinking.as_ref().and_then(Value::as_bool);
        let explicit_enable_thinking = nested_enable_thinking.or(top_enable_thinking);
        let known_level = |s: &str| matches!(s, "minimal" | "low" | "medium" | "high" | "xhigh");
        let default_level = default_effort_env.as_deref().filter(|s| known_level(s));
        // Normalize unknown effort strings to None so server defaults (including "off") apply.
        let recognized_req_effort = req_effort
            .as_deref()
            .filter(|s| known_level(s) || matches!(*s, "off" | "none"));
        let req_disables_thinking = matches!(recognized_req_effort, Some("off" | "none"));
        let eff_effort: Option<&str> = match recognized_req_effort {
            Some(e) if known_level(e) => Some(e),
            Some("off" | "none") => {
                if explicit_enable_thinking == Some(true) {
                    default_level
                } else {
                    None
                }
            }
            _ => default_level,
        };
        let default_off_thinking = recognized_req_effort.is_none()
            && explicit_enable_thinking.is_none()
            && default_effort_env.as_deref() == Some("off");
        let thinking_override = if schema.is_some() || tool.is_some() {
            Some(false)
        } else if let Some(b) = explicit_enable_thinking {
            Some(b)
        } else if req_disables_thinking || default_off_thinking {
            Some(false)
        } else {
            None
        };
        let (text, last, thinking, prefilled_user) = messages_with_options(
            r.messages.as_deref().context("messages required")?,
            bounds,
            model,
            r.chat_template_kwargs.as_ref(),
            thinking_override,
            eff_effort,
            tool_defs,
            forced_tools,
            tool.is_none(),
        )?;
        (vocab.encode(&text)?, last, thinking, prefilled_user)
    } else {
        ensure!(r.messages.is_none() && r.tools.is_empty() && r.tool_choice.is_none());
        let p = r.prompt.as_ref().context("prompt required")?;
        (vocab.encode(p)?, p.clone(), false, false)
    };
    #[cfg(not(feature = "capability-vision"))]
    let images = Vec::new();
    #[cfg(feature = "capability-vision")]
    let mut images = Vec::new();
    // @card internal
    let qwen = model.live && model.qwen38;
    if (model.muse_glimmer || qwen) && chat {
    // @end if model.muse_glimmer && chat {
        let mut urls = Vec::new();
        for m in r.messages.as_deref().unwrap_or_default() {
            if let Some(parts) = m["content"].as_array() {
                for p in parts {
                    if p["type"] == "image_url" {
                        ensure!(
                            m["role"] == "user" && bounds.max_tiles > 0 && urls.len() < max_images_per_request(),
                            "vision unavailable"
                        );
                        urls.push(text(&p["image_url"]["url"])?.to_owned());
                    }
                }
            }
        }
        #[cfg(not(feature = "capability-vision"))]
        ensure!(urls.is_empty(), "image input disabled");
        #[cfg(feature = "capability-vision")]
        if !urls.is_empty() {
            // @card internal
            // @card model_muse_glimmer15
            images = if qwen {
                vision::qwen38(&urls, bounds)?
            } else {
                vision::glimmer(&urls, bounds)?
            };
            // @end images = vision::qwen38(&urls, bounds)?;
            prompt = expand_images(prompt, &mut images, qwen)?;
            // @end images = vision::glimmer(&urls, bounds)?; prompt = expand_images(prompt, &mut images, false)?;
        }
    }
    // @card internal
    if qwen && images.is_empty() {
        ensure!(!prompt.contains(&248056), "unexpected image marker");
    }
    // @end
    ensure!(!model.live || !prompt.is_empty(), "empty live prompt");
    let max = match r.max_completion_tokens.or(r.max_tokens) {
        Some(m) => m,
        None => {
            let fallback = if model.live { 4096 } else { 256 };
            let cap = std::env::var("HDLAB_DEFAULT_MAX_TOKENS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(fallback);
            let rem = context.saturating_sub(prompt.len());
            let chosen = if cap == 0 { rem } else { rem.min(cap) };
            chosen.clamp(1, u32::MAX as usize) as u32
        }
    };
    ensure!(max > 0);
    ensure!(
        prompt.len() + max as usize <= context,
        "context_length_exceeded: prompt ({}) + max_tokens ({}) = {} exceeds max_model_len ({})",
        prompt.len(),
        max,
        prompt.len() + max as usize,
        context
    );
    // Accept client metadata without changing cache policy or prompt rendering.
    drop(r.kv_transfer_params);
    let mut target = Vec::new();
    let grammar = if let Some(s) = schema {
        ensure!(r.stop.is_none() && r.stop_token_ids.is_empty() && !r.ignore_eos);
        let grammar = vocab.grammar(s.clone())?;
        if !model.live {
            let from_last = (!last.is_empty())
                .then(|| {
                    let ids = vocab.encode(&last).ok()?;
                    let mut trial = grammar.clone();
                    for &id in &ids {
                        trial.commit(id).ok()?;
                    }
                    trial.accepting().ok()?.then_some(ids)
                })
                .flatten();
            if let Some(ids) = from_last {
                target = ids;
            } else {
                target = vocab.encode(&example(&s, 0)?.to_string())?;
                let mut trial = grammar.clone();
                for &id in &target {
                    trial.commit(id)?;
                }
                ensure!(trial.accepting()?, "schema not satisfiable by fixture");
            }
        }
        Some(grammar)
    } else {
        if !model.live {
            target = vocab.encode(if last.is_empty() { "OK" } else { &last })?;
        }
        None
    };
    let stops = match r.stop {
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(values)) => values
            .iter()
            .map(|s| Ok(text(s)?.to_owned()))
            .collect::<Result<Vec<_>>>()?,
        None => vec![],
        _ => bail!("invalid stop"),
    };
    ensure!(
        stops.len() <= max_stop_sequences()
            && stops.iter().all(|s| s.len() <= 512)
            && r.stop_token_ids.len() <= 64
            && r.stop_token_ids
                .iter()
                .all(|&i| (i as usize) < model.width || model.eos.contains(&i))
    );
    let (logs, k) = match r.logprobs {
        None => (false, 0),
        // @card internal
        Some(Value::Bool(v)) if chat || model.deepseek_v41 => (v, r.top_logprobs.unwrap_or(0)),
        // @end Some(Value::Bool(v)) if chat => (v, r.top_logprobs.unwrap_or(0)),
        Some(Value::Number(n)) if !chat => {
            (true, n.as_u64().context("invalid logprobs")?.try_into()?)
        }
        _ => bail!("invalid logprobs"),
    };
    ensure!(r.top_logprobs.is_none() || (logs && chat));
    ensure!(
        (-2.0..=2.0).contains(&r.presence_penalty) && (-2.0..=2.0).contains(&r.frequency_penalty)
    );
    let guard = match r.lang_guard.as_deref() {
        None | Some("off") => None,
        Some(policy) => {
            let mut g = LangGuard::default();
            g.script = match policy {
                "auto" => None,
                "latin" => Some(Script::Latin),
                "han" => Some(Script::Han),
                "hangul" => Some(Script::Hangul),
                "cyrillic" => Some(Script::Cyrillic),
                _ => bail!("invalid language policy"),
            };
            Some(g)
        }
    };
    let top_k = if r.top_k != 0 {
        r.top_k
    } else {
        env_u32("HDLAB_DEFAULT_TOP_K").unwrap_or(0)
    };
    let sampler = SamplerC {
        temperature: r.temperature.or_else(|| env_f32("HDLAB_DEFAULT_TEMPERATURE")).unwrap_or(0.),
        top_p: r.top_p.or_else(|| env_f32("HDLAB_DEFAULT_TOP_P")).unwrap_or(1.),
        min_p: r.min_p.or_else(|| env_f32("HDLAB_DEFAULT_MIN_P")).unwrap_or(0.),
        repetition_penalty: r
            .repetition_penalty
            .or_else(|| env_f32("HDLAB_DEFAULT_REPETITION_PENALTY"))
            .unwrap_or(1.),
        presence_penalty: r.presence_penalty,
        frequency_penalty: r.frequency_penalty,
        top_k,
        rng_seed: r.seed.unwrap_or(0) as u64,
        remaining_tokens: max,
        logprobs_requested: logs.into(),
        logprobs_k: k,
        stop_flags: u32::from(!r.ignore_eos)
            | u32::from(!r.stop_token_ids.is_empty()) << 1
            | u32::from(!stops.is_empty()) << 2,
        lang_guard_flags: guard.is_some().into(),
        stop_count: r.stop_token_ids.len() as u32,
        ..Default::default()
    };
    ensure!(
        top_k as usize <= model.width,
        "top_k ({}) exceeds vocabulary size ({})",
        top_k,
        model.width
    );
    validate(&sampler, model.width, 20)?;
    let thinking_enabled = thinking_enabled && tool.is_none() && grammar.is_none();
    let thinking_budget = resolve_thinking_budget(
        thinking_enabled && !model.muse_glimmer && model.think_end.is_some(),
        max,
        r.thinking_budget,
        default_thinking_budget(),
    );
    Ok(Prepared {
        images,
        lora_pack,
        lora_key,
        prompt,
        target,
        priority: r.priority.is_some_and(|p| p <= -10),
        tool,
        grammar,
        stop: StopMatcher::new(&stops)?,
        stop_ids: r.stop_token_ids,
        ignore_eos: r.ignore_eos,
        guard,
        sampler,
        stream: r.stream,
        usage: r.stream_options.is_some_and(|x| x.include_usage),
        chat,
        thinking_enabled,
        thinking_budget,
        muse_glimmer: model.muse_glimmer && chat,
        glimmer_prefilled_user: model.muse_glimmer && chat && glimmer_prefilled_user,
        // @card internal
        gemma4: model.gemma4 && chat,
        // @end
        // @card model_deepseek_v41_flash
        deepseek_v41: deepseek,
        // @end
        auto_tools,
        tool_properties: r
            .tools
            .into_iter()
            // @card model_deepseek_v41_flash
            .filter(|_| !deepseek)
            // @end
            .map(|mut tool| {
                let f = &mut tool["function"];
                (
                    f["name"].as_str().unwrap().to_owned(),
                    f["parameters"]
                        .get_mut("properties")
                        .map(Value::take)
                        .unwrap_or_default(),
                )
            })
            .collect(),
        affinity: r.cache_salt.or(r.user),
    })
}

#[test]
fn forced_tool_accepts_text_and_ignores_unknown_effort() {
    let model = Model::mock().unwrap();
    let run = |effort| {
        let req = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"f"}}],
            "tool_choice":{"type":"function","function":{"name":"f"}},
            "response_format":{"type":"text"}, "reasoning_effort":effort
        }))
        .unwrap();
        prepare(req, true, &model, Bounds::default(), 4096)
    };
    let medium = run("medium").unwrap();
    assert_eq!(medium.tool, Some(ForcedTool::Single("f".into())));
    assert_eq!(run("turbo").unwrap().prompt, medium.prompt);
}

#[test]
fn live_chatml_orders_parallel_results() {
    let mut model = Model::mock().unwrap();
    model.live = true;
    model.chatml = true;
    let assistant = json!({"role":"assistant","tool_calls":[
        {"id":"call_a","type":"function","function":{"name":"a","arguments":"{}"}},
        {"id":"call_b","type":"function","function":{"name":"b","arguments":{}}}
    ]});
    let a = json!({"role":"tool","tool_call_id":"call_a","content":"res_a"});
    let b = json!({"role":"tool","tool_call_id":"call_b","content":"res_b"});
    let render = |input: &[Value]| {
        messages(input, Bounds::default(), &model, None, None, &[])
            .unwrap()
            .0
    };
    let mut input = vec![assistant, a, b];
    let ordered = render(&input);
    input.swap(1, 2);
    assert_eq!(render(&input), ordered);
    assert!(ordered.find("res_a").unwrap() < ordered.find("res_b").unwrap());
    input.push(json!({"role":"user","content":"next"}));
    let prompt = render(&input);
    assert!(prompt.contains("res_a\n</tool_response><|im_end|>\n<|im_start|>user\n<tool_response>\nres_b\n</tool_response><|im_end|>\n<|im_start|>user\nnext"));
}

#[test]
fn live_chatml_rejects_invalid_tool_history() {
    let mut model = Model::mock().unwrap();
    model.live = true;
    model.chatml = true;
    let rejected =
        |input: &[Value]| messages(input, Bounds::default(), &model, None, None, &[]).is_err();
    let call = json!({"id":"a","type":"function","function":{"name":"f","arguments":"{}"}});
    let mut assistant = json!({"role":"assistant","tool_calls":[call]});
    let result = json!({"role":"tool","tool_call_id":"a","content":"ok"});
    assert!(rejected(std::slice::from_ref(&result)));
    assert!(rejected(&[assistant.clone(), result.clone(), result]));
    assert!(rejected(&[
        json!({"role":"assistant","tool_calls":[call,call]})
    ]));
    for args in [
        json!("{"),
        json!("[]"),
        json!("null"),
        json!(42),
        Value::Null,
    ] {
        assistant["tool_calls"][0]["function"]["arguments"] = args;
        assert!(rejected(std::slice::from_ref(&assistant)));
    }
}

// @card model_muse_glimmer15
fn esc_glimmer(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_glimmer_header(value: &str) -> String {
    esc_glimmer(value).replace(['\r', '\n'], " ")
}

fn esc_glimmer_attr(value: &str) -> String {
    esc_glimmer_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn format_atem_call(name: &str, args: &Value) -> String {
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_glimmer_attr(name)
    );
    if let Some(map) = args.as_object() {
        for (k, v) in map {
            out.push_str(&format!(
                "<atem:parameter name=\"{}\">",
                esc_glimmer_attr(k)
            ));
            if let Some(s) = v.as_str() {
                out.push_str(&esc_glimmer(s));
            } else {
                out.push_str(&esc_glimmer(&v.to_string()));
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}
// @end

// @card model_gemma4
#[cfg(test)]
fn render_gemma4(input: &[Value], thinking: bool) -> Result<(String, String, bool)> {
    render_gemma4_with_forced_tool(input, thinking, &[])
}

fn render_gemma4_with_forced_tool(
    mut input: &[Value],
    thinking: bool,
    forced_tools: &[Value],
) -> Result<(String, String, bool)> {
    fn content(v: &Value) -> Result<String> {
        if let Some(parts) = v.as_array() {
            let mut result = String::new();
            for part in parts {
                ensure!(
                    matches!(text(&part["type"])?, "text" | "input_text"),
                    "expected Gemma text"
                );
                result.push_str(text(&part["text"])?);
            }
            Ok(result)
        } else {
            Ok(text(v)?.to_owned())
        }
    }
    let mut prompt = String::from("<bos>");
    let system = matches!(input[0]["role"].as_str(), Some("system" | "developer"));
    if thinking || system || !forced_tools.is_empty() {
        prompt.push_str("<|turn>system\n");
        if thinking {
            prompt.push_str("<|think|>\n");
        }
        let mut sys_body = String::new();
        if system {
            sys_body.push_str(content(&input[0]["content"])?.trim());
            input = &input[1..];
        }
        if !forced_tools.is_empty() {
            if !sys_body.is_empty() {
                sys_body.push_str("\n\n");
            }
            sys_body.push_str(&format_forced_tools_instruction(forced_tools, false));
        }
        prompt.push_str(&sys_body);
        prompt.push_str("<turn|>\n");
    }
    let mut last = String::new();
    for msg in input {
        let role = match msg["role"].as_str() {
            Some("user") => "user",
            Some("assistant") => "model",
            _ => anyhow::bail!("unsupported Gemma role"),
        };
        last = content(&msg["content"])?;
        if role == "model" {
            while let Some(start) = last.find("<|channel>") {
                let Some(end) = last[start..].find("<channel|>") else {
                    last.truncate(start);
                    break;
                };
                last.replace_range(start..start + end + "<channel|>".len(), "");
            }
        }
        prompt.push_str(&format!("<|turn>{role}\n{}<turn|>\n", last.trim()));
    }
    prompt.push_str("<|turn>model\n");
    if !thinking {
        prompt.push_str("<|channel>thought\n<channel|>");
    }
    Ok((prompt, last, thinking))
}
// @end
#[test]
fn gemma_prompt() {
    let history = serde_json::json!([
        {"role":"developer","content":" rules "},
        {"role":"user","content":[{"type":"text","text":"question"}]},
        {"role":"assistant","content":"<|channel>thought\nprivate<channel|>answer<|channel>unfinished"},
        {"role":"user","content":"hi"}
    ]);
    assert_eq!(
        render_gemma4(history.as_array().unwrap(), true).unwrap().0,
        "<bos><|turn>system\n<|think|>\nrules<turn|>\n<|turn>user\nquestion<turn|>\n<|turn>model\nanswer<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n"
    );
    let m = [serde_json::json!({"role":"user","content":"hi"})];
    let mut model = Model::mock().unwrap();
    model.gemma4 = true;
    model.thinking_template = true;
    let render = |kwargs: Option<&Value>, tools: &[Value]| {
        messages(&m, Bounds::default(), &model, kwargs, None, tools)
    };
    assert!(!render(None, &[]).unwrap().2);
    assert!(!render(Some(&json!({})), &[]).unwrap().2);
    assert!(
        render(Some(&json!({"enable_thinking":true})), &[])
            .unwrap()
            .2
    );
    assert!(
        render(None, &[json!({})])
            .unwrap_err()
            .to_string()
            .contains("automatic tool")
    );
    assert_eq!(
        render_gemma4(&m, false).unwrap().0,
        "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    assert_eq!(
        render_gemma4(&m, true).unwrap().0,
        "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n"
    );
}
#[cfg(any(test, feature = "capability-vision"))]
fn expand_images(
    ids: Vec<u32>,
    images: &mut [hdlab_worker::ImageSpan],
    // @card internal
    qwen: bool,
    // @end _: bool,
) -> Result<Vec<u32>> {
    // @card internal
    let (start, pad, end) = if qwen {
        (248053, 248056, 248054)
    } else {
        (200080, 200092, 200081)
    };
    // @end let (start, pad, end) = (200080, 200092, 200081);
    let mut expanded = Vec::with_capacity(ids.len());
    let mut next = images.iter_mut();
    for token in ids {
        if token == pad {
            let img = next.next().context("unexpected image marker")?;
            expanded.push(start);
            img.first_token = expanded.len().try_into()?;
            expanded.extend(std::iter::repeat_n(token, img.token_count as usize));
            expanded.push(end);
        } else {
            expanded.push(token)
        }
    }
    ensure!(next.next().is_none(), "missing image marker");
    Ok(expanded)
}

// @card model_muse_glimmer15
#[cfg(test)]
fn render_muse_glimmer(
    input: &[Value],
    thinking_enabled: bool,
    reasoning_effort: Option<&str>,
    auto_tools: &[Value],
) -> Result<(String, String, bool)> {
    let prefill_user = !thinking_enabled && auto_tools.is_empty();
    render_muse_glimmer_with_prefill(
        input,
        thinking_enabled,
        reasoning_effort,
        auto_tools,
        &[],
        prefill_user,
    )
}

fn render_muse_glimmer_with_prefill(
    input: &[Value],
    thinking_enabled: bool,
    reasoning_effort: Option<&str>,
    auto_tools: &[Value],
    forced_tools: &[Value],
    prefill_user: bool,
) -> Result<(String, String, bool)> {
    let mut prompt = String::new();
    let mut last = String::new();
    let strength = if !thinking_enabled {
        // Keep the system prompt in-distribution with Glimmer's trained template
        // (lowest native strength = 8) while direct-answer prefilling skips `to=self`
        // on plain chat requests.
        8
    } else {
        match reasoning_effort {
            Some("low") | Some("minimal") => 8,
            Some("medium") => 32,
            Some("high") => 256,
            _ => 512,
        }
    };
    let mut sys_parts = Vec::new();
    let mut custom_sys_text = String::new();
    let mut start_idx = 0usize;
    if let Some(first) = input.first()
        && matches!(text(&first["role"])?, "system" | "developer")
    {
        if let Value::String(s) = &first["content"] {
            if !s.trim().is_empty() {
                let escaped = esc_glimmer(s);
                custom_sys_text.push_str(&escaped);
                sys_parts.push(escaped);
            }
        } else if let Value::Array(parts) = &first["content"] {
            let mut buf = String::new();
            for part in parts {
                match text(&part["type"])? {
                    "text" | "input_text" => buf.push_str(text(&part["text"])?),
                    _ => bail!("unsupported modality"),
                }
            }
            if !buf.trim().is_empty() {
                let escaped = esc_glimmer(&buf);
                custom_sys_text.push_str(&escaped);
                sys_parts.push(escaped);
            }
        }
        start_idx = 1;
    }
    if !auto_tools.is_empty() {
        let mut td = String::from(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nHere are the functions available in JSONSchema format:\n",
        );
        for tool in auto_tools {
            let f = tool.get("function").unwrap_or(tool);
            td.push_str(&esc_glimmer(&f.to_string()));
            td.push('\n');
        }
        sys_parts.push(td);
    } else if !forced_tools.is_empty() {
        sys_parts.push(format_forced_tools_instruction(forced_tools, true));
    }
    if forced_tools.is_empty()
        && !custom_sys_text
            .to_ascii_lowercase()
            .contains("reasoning strength:")
    {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    if !auto_tools.is_empty() && forced_tools.is_empty() {
        let first_name = auto_tools
            .first()
            .and_then(|t| t.get("function").unwrap_or(t).get("name"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(esc_glimmer_header);
        let func_recip = match first_name {
            Some(ref n) => format!("\"[func_name] (e.g., {n})\""),
            None => "\"[func_name]\"".to_owned(),
        };
        sys_parts.push(format!(
            "Use the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n\
             - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
             - \"tool\" or \"[tool name]\": the name of the tool to call.\n\
             - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
             # Valid recipients: \"self\", \"commentary\", {func_recip}, \"user\"."
        ));
    }
    prompt.push_str("<|start|>system<|message|>");
    prompt.push_str(&sys_parts.join("\n\n"));
    prompt.push_str("<|eot|>");

    // Populate tool_call_id -> function name incrementally from preceding assistant messages only.
    let mut call_names = std::collections::HashMap::<String, String>::new();

    for (i, m) in input[start_idx..].iter().enumerate() {
        let role = text(&m["role"])?;
        ensure!(matches!(
            role,
            "system" | "developer" | "user" | "assistant" | "tool"
        ));
        last.clear();
        let mut rendered = String::new();
        match &m["content"] {
            Value::String(s) => {
                last.push_str(s);
                rendered = esc_glimmer(s);
            }
            Value::Array(parts) => {
                for part in parts {
                    match text(&part["type"])? {
                        "text" | "input_text" | "output_text" => {
                            let value = text(&part["text"])?;
                            last.push_str(value);
                            // A special token can also straddle adjacent text parts.
                            if rendered.ends_with('<') && value.starts_with('|') {
                                rendered.push(' ');
                            }
                            rendered.push_str(&esc_glimmer(value));
                        }
                        "image_url" if role == "user" => {
                            text(&part["image_url"]["url"])?;
                            rendered.push_str("<|patch|>");
                        }
                        _ => bail!("unsupported modality"),
                    }
                }
            }
            Value::Null if role == "assistant" => {}
            _ => bail!("invalid message content"),
        }
        let end_tok = if matches!(role, "system" | "developer") {
            "<|eot|>"
        } else if i + 1 < input.len() - start_idx
            && text(&input[start_idx + i + 1]["role"])? == role
        {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" | "user" => {
                prompt.push_str(&format!("<|start|>{role}<|message|>{}{end_tok}", rendered));
            }
            "tool" => {
                let raw_name = m
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        m.get("tool_call_id")
                            .and_then(Value::as_str)
                            .and_then(|cid| call_names.get(cid).map(String::as_str))
                            .filter(|s| !s.is_empty())
                    })
                    .or_else(|| m.get("tool_call_id").and_then(Value::as_str))
                    .unwrap_or("tool");
                let hdr_name = esc_glimmer_header(raw_name);
                let attr_name = esc_glimmer_attr(raw_name);
                prompt.push_str(&format!(
                    "<|start|>tool {hdr_name}<|message|><tool_output name=\"{attr_name}\">\n{}\n</tool_output><|eot|>",
                    esc_glimmer(&last)
                ));
            }
            "assistant" => {
                let has_reasoning = if let Some(rc) = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    prompt.push_str(&format!(
                        "<|start|>assistant to=self<|message|>{}<|eom|>",
                        esc_glimmer(rc)
                    ));
                    true
                } else {
                    false
                };
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array)
                    && !tcs.is_empty()
                {
                    if !last.is_empty() {
                        prompt.push_str(&format!(
                            "<|start|>assistant to=commentary<|message|>{}<|eom|>",
                            esc_glimmer(&last)
                        ));
                    }
                    for (j, tc) in tcs.iter().enumerate() {
                        let f = &tc["function"];
                        let fname = f.get("name").and_then(Value::as_str).unwrap_or("");
                        if let Some(cid) = tc.get("id").and_then(Value::as_str)
                            && !cid.is_empty()
                        {
                            ensure!(
                                call_names.insert(cid.to_owned(), fname.to_owned()).is_none(),
                                "duplicate tool call"
                            );
                        }
                        let hdr_fname = esc_glimmer_header(fname);
                        let args_val = match f.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or(json!({}))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        let et = if j + 1 == tcs.len() {
                            end_tok
                        } else {
                            "<|eom|>"
                        };
                        prompt.push_str(&format!(
                            "<|start|>assistant to={hdr_fname}<|message|>{}{et}",
                            format_atem_call(fname, &args_val)
                        ));
                    }
                } else if !last.is_empty() || !has_reasoning {
                    prompt.push_str(&format!(
                        "<|start|>assistant to=user<|message|>{}<|eot|>",
                        esc_glimmer(&last)
                    ));
                }
            }
            _ => {}
        }
    }
    if prefill_user {
        prompt.push_str("<|start|>assistant to=user<|message|>");
    } else {
        prompt.push_str("<|start|>assistant");
    }
    Ok((prompt, last, thinking_enabled))
}
// @end

#[cfg(test)]
mod thinking_budget_tests {
    use super::resolve_thinking_budget;

    #[test]
    fn resolves_auto_and_explicit_budgets() {
        assert_eq!(resolve_thinking_budget(false, 65536, None, 16384), None);
        assert_eq!(resolve_thinking_budget(true, 1024, None, 16384), None);
        assert_eq!(resolve_thinking_budget(true, 8192, None, 16384), Some(6144));
        assert_eq!(
            resolve_thinking_budget(true, 16384, None, 16384),
            Some(14336)
        );
        assert_eq!(
            resolve_thinking_budget(true, 32768, None, 16384),
            Some(16384)
        );
        assert_eq!(
            resolve_thinking_budget(true, 65536, None, 16384),
            Some(16384)
        );
        assert_eq!(resolve_thinking_budget(true, 65536, Some(0), 16384), None);
        assert_eq!(resolve_thinking_budget(true, 65536, None, 0), None);
        assert_eq!(
            resolve_thinking_budget(true, 8192, Some(512), 16384),
            Some(512)
        );
        assert_eq!(
            resolve_thinking_budget(true, 8192, Some(99999), 16384),
            Some(8191)
        );
        assert_eq!(
            resolve_thinking_budget(true, 1, Some(10), 16384),
            None
        );
    }
}

#[test]
fn glimmer_reasoning_effort_and_thinking_controls() -> Result<()> {
    let bytes = Vocabulary::byte_level()?
        .tokenizer
        .to_string(false)
        .unwrap();
    let cfg = json!({"chat_template": "<|start|>system<|message|>Reasoning strength: {{ reasoning_effort }}.<|eot|><|start|>assistant"});
    let model = Model::from_bytes("muse-glimmer-1.5".into(), bytes.as_bytes(), &cfg)?;
    let run = |body: Value| -> Result<(Prepared, String)> {
        let req: Request = serde_json::from_value(body)?;
        let prep = prepare(req, true, &model, Bounds::default(), 2048)?;
        let text = model.vocab.tokenizer.decode(&prep.prompt, false).unwrap();
        Ok((prep, text))
    };

    // off / none / enable_thinking=false (both nested & top-level) disable thinking and prefill user channel.
    for body in [
        json!({"messages":[{"role":"user","content":"17+25"}],"reasoning_effort":"off"}),
        json!({"messages":[{"role":"user","content":"17+25"}],"reasoning_effort":"none"}),
        json!({"messages":[{"role":"user","content":"17+25"}],"chat_template_kwargs":{"enable_thinking":false}}),
        json!({"messages":[{"role":"user","content":"17+25"}],"enable_thinking":false}),
    ] {
        let (prep, prompt) = run(body)?;
        assert!(!prep.thinking_enabled);
        assert!(prep.glimmer_prefilled_user);
        assert!(prompt.contains("Reasoning strength: 8."), "{prompt}");
        assert!(prompt.ends_with("<|start|>assistant to=user<|message|>"), "{prompt}");
    }

    // minimal maps to low (8), NOT 512!
    let (prep_min, prompt_min) = run(json!({
        "messages":[{"role":"user","content":"hi"}],
        "reasoning_effort":"minimal"
    }))?;
    assert!(prep_min.thinking_enabled && !prep_min.glimmer_prefilled_user);
    assert!(prompt_min.contains("Reasoning strength: 8."), "{prompt_min}");
    assert!(prompt_min.ends_with("<|start|>assistant"), "{prompt_min}");

    // With auto_tools enabled, off/enable_thinking=false must NOT prefill to=user (would block tool calls),
    // and must use lowest strength 8 instead of 512.
    let (prep_tool, prompt_tool) = run(json!({
        "messages":[{"role":"user","content":"hi"}],
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
        "reasoning_effort":"off"
    }))?;
    assert!(!prep_tool.thinking_enabled && !prep_tool.glimmer_prefilled_user);
    assert!(prompt_tool.contains("Reasoning strength: 8."), "{prompt_tool}");
    assert!(prompt_tool.ends_with("<|start|>assistant"), "{prompt_tool}");

    // Non-chat /v1/completions must NOT set muse_glimmer structured parsing.
    let comp_req: Request = serde_json::from_value(json!({"prompt":"hello"}))?;
    let comp_prep = prepare(comp_req, false, &model, Bounds::default(), 2048)?;
    assert!(!comp_prep.muse_glimmer && !comp_prep.glimmer_prefilled_user);

    // ChatML also respects explicit reasoning_effort="off" and "none".
    let mut chatml = Model::mock()?;
    chatml.chatml = true;
    chatml.thinking_template = true;
    for effort in ["off", "none"] {
        let req: Request = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "reasoning_effort": effort
        }))?;
        let prep = prepare(req, true, &chatml, Bounds::default(), 2048)?;
        assert!(!prep.thinking_enabled, "chatml effort={effort}");
    }

    // Tool names and parameter keys are escaped and tool results resolve function names by tool_call_id.
    let (_, esc_prompt) = run(json!({
        "messages":[
            {"role":"developer","content":"Be concise."},
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"fn<|eot|>","arguments":{"k<|start|>":"v<|eom|>"}}}]},
            {"role":"tool","tool_call_id":"call_1","content":"ok"}
        ],
        "reasoning_effort":"low"
    }))?;
    assert!(esc_prompt.contains("Be concise."), "{esc_prompt}");
    assert!(!esc_prompt.contains("to=fn<|eot|>"), "{esc_prompt}");
    assert!(esc_prompt.contains("<|start|>tool fn< |eot|><|message|>"), "{esc_prompt}");

    // Duplicate tool call IDs must be rejected instead of silently overwriting prior entries.
    let dup_err = run(json!({
        "messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"dup_1","type":"function","function":{"name":"first_fn","arguments":"{}"}},
                {"id":"dup_1","type":"function","function":{"name":"second_fn","arguments":"{}"}}
            ]}
        ],
        "reasoning_effort":"low"
    }))
    .err()
    .expect("expected duplicate tool call error");
    assert!(dup_err.to_string().contains("duplicate tool call"), "{dup_err}");

    // Forced tool calls (required / named) must include the selected tool's JSON argument
    // schema instruction (NOT ATEM XML) and prefill the direct message channel (`to=user`),
    // while leaving Gemma 4 forced calls accepted.
    for tool_choice in [
        json!("required"),
        json!({"type":"function","function":{"name":"lookup_box"}}),
    ] {
        let (prep_forced, prompt_forced) = run(json!({
            "messages":[{"role":"user","content":"Call lookup_box with name Orion."}],
            "tools":[{
                "type":"function",
                "function":{
                    "name":"lookup_box",
                    "description":"Offline test fixture",
                    "parameters":{
                        "type":"object",
                        "properties":{"name":{"type":"string"}},
                        "required":["name"],
                        "additionalProperties":false
                    }
                }
            }],
            "tool_choice": tool_choice,
            "reasoning_effort":"off"
        }))?;
        assert_eq!(prep_forced.tool, Some(ForcedTool::Single("lookup_box".into())));
        assert!(!prep_forced.auto_tools);
        assert!(prep_forced.glimmer_prefilled_user);
        assert!(prompt_forced.contains("lookup_box"), "{prompt_forced}");
        assert!(prompt_forced.contains("Offline test fixture"), "{prompt_forced}");
        assert!(prompt_forced.contains("\"properties\""), "{prompt_forced}");
        assert!(!prompt_forced.contains("<atem:function_calls>"), "{prompt_forced}");
        assert!(!prompt_forced.contains("Reasoning strength:"), "{prompt_forced}");
        assert!(
            prompt_forced.ends_with("<|start|>assistant to=user<|message|>"),
            "{prompt_forced}"
        );
    }

    // Multi-tool `tool_choice: "required"` uses a discriminated `anyOf` JSON envelope
    // so the model can choose ANY declared function (including the 2nd tool) rather
    // than silently forcing the first tool.
    let multi_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "lookup_box",
                "description": "Look up a box",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Check weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }
    ]);
    let (prep_multi, prompt_multi) = run(json!({
        "messages": [{"role": "user", "content": "Check the weather in Seoul."}],
        "tools": multi_tools,
        "tool_choice": "required",
        "reasoning_effort": "off"
    }))?;
    assert_eq!(prep_multi.tool, Some(ForcedTool::AnyOf));
    assert!(prompt_multi.contains("lookup_box"), "{prompt_multi}");
    assert!(prompt_multi.contains("get_weather"), "{prompt_multi}");
    assert!(prompt_multi.contains("\"name\""), "{prompt_multi}");
    assert!(prompt_multi.ends_with("<|start|>assistant to=user<|message|>"));
    // Verify the compiled `anyOf` grammar accepts the 2nd tool and rejects unknown names.
    let mut g_ok = prep_multi.grammar.clone().expect("anyOf grammar");
    for id in model
        .vocab
        .encode(r#"{"name":"get_weather","arguments":{"city":"Seoul"}}"#)?
    {
        g_ok.commit(id)?;
    }
    assert!(g_ok.accepting()?);
    let mut g_bad = prep_multi.grammar.clone().expect("anyOf grammar");
    let bad_commit = model
        .vocab
        .encode(r#"{"name":"unknown_fn","arguments":{}}"#)?
        .into_iter()
        .try_for_each(|id| g_bad.commit(id));
    assert!(bad_commit.is_err());

    // ChatML forced tool call also includes JSON-argument schema conditioning.
    let chatml_forced = prepare(
        serde_json::from_value(json!({
            "messages":[{"role":"user","content":"Call lookup_box with name Orion."}],
            "tools":[{
                "type":"function",
                "function":{
                    "name":"lookup_box",
                    "description":"Offline test fixture",
                    "parameters":{"type":"object","properties":{"name":{"type":"string"}}}
                }
            }],
            "tool_choice":{"type":"function","function":{"name":"lookup_box"}}
        }))?,
        true,
        &chatml,
        Bounds::default(),
        2048,
    )?;
    let chatml_forced_text = chatml.vocab.tokenizer.decode(&chatml_forced.prompt, false).unwrap();
    assert!(chatml_forced_text.contains("lookup_box"), "{chatml_forced_text}");
    assert!(chatml_forced_text.contains("Parameter JSON Schema"), "{chatml_forced_text}");
    assert!(!chatml_forced_text.contains("<tool_call>"), "{chatml_forced_text}");

    // Startup validation for HDLAB_MAX_TOOLS rejects malformed and out-of-range values.
    assert_eq!(parse_max_tools_value(None)?, 256);
    assert_eq!(parse_max_tools_value(Some("  "))?, 256);
    assert_eq!(parse_max_tools_value(Some("64"))?, 64);
    assert_eq!(parse_max_tools_value(Some("2048"))?, 2048);
    assert!(parse_max_tools_value(Some("0")).is_err());
    assert!(parse_max_tools_value(Some("2049")).is_err());
    assert!(parse_max_tools_value(Some("abc")).is_err());

    // Env-independent tool count limits & O(N) duplicate name rejection.
    let make_tools_req = |count: usize| -> Request {
        let tools: Vec<Value> = (0..count)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i}"),
                        "parameters": {"type": "object"}
                    }
                })
            })
            .collect();
        serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools
        }))
        .unwrap()
    };
    assert!(structure_with_limit(&make_tools_req(0), &model.vocab, true, 256).is_ok());
    assert!(structure_with_limit(&make_tools_req(75), &model.vocab, true, 256).is_ok());
    assert!(structure_with_limit(&make_tools_req(256), &model.vocab, true, 256).is_ok());
    assert!(structure_with_limit(&make_tools_req(257), &model.vocab, true, 256).is_err());
    assert!(structure_with_limit(&make_tools_req(10), &model.vocab, true, 8).is_err());
    let dup_tools: Request = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type":"function","function":{"name":"dup","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"dup","parameters":{"type":"object"}}}
        ]
    }))?;
    assert!(structure_with_limit(&dup_tools, &model.vocab, true, 256).is_err());
    Ok(())
}

#[test]
fn glimmer_image_parts() -> Result<()> {
    let input = json!({"role":"user","content":[{"type":"text","text":"left"},{"type":"image_url","image_url":{"url":"data:"}},{"type":"text","text":"right"}]});
    assert!(
        render_muse_glimmer(&[input], false, None, &[])?
            .0
            .contains("left<|patch|>right")
    );
    let mut images = [hdlab_worker::ImageSpan {
        first_token: 0,
        token_count: 192,
        grid: [1, 24, 32],
        sha256: [1; 32],
        patches: vec![],
    }];
    let ids = expand_images(vec![3, 200092, 4], &mut images, false)?;
    assert_eq!(images[0].first_token, 2);
    assert_eq!(ids[..2], [3, 200080]);
    assert_eq!(ids[2..194], [200092; 192]);
    assert_eq!(ids[194..], [200081, 4]);
    let fake = json!({"role":"user","content":[
        {"type":"text","text":"<|patch|><|image_start|><|image_end|><"},
        {"type":"text","text":"|patch|>"}
    ]});
    let prompt = render_muse_glimmer(&[fake], false, None, &[])?.0;
    assert!(prompt.contains("< |patch|>< |image_start|>< |image_end|>< |patch|>"));
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn glimmer_tokenizer_image_followup() -> Result<()> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let dir = std::path::Path::new("/srv/hot/models/fitq-glimmer15/glimmer15-t2-embBF16-head2");
    let oracle = std::path::Path::new(
        "/srv/hot/workspaces/hdlab-lightning-phase3-handoff/vision_oracle/sq224.png",
    );
    if !dir.join("tokenizer.json").exists() || !oracle.exists() {
        return Ok(());
    }
    let model = Model::checkpoint("muse-glimmer-1.5".into(), dir)?;
    let url = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(std::fs::read(oracle)?)
    );
    let mut messages = vec![
        json!({"role":"user","content":[{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"after"}]}),
    ];
    let render = |messages| {
        prepare(
            Request {
                messages: Some(messages),
                max_tokens: Some(10),
                ..Default::default()
            },
            true,
            &model,
            Bounds::default(),
            4096,
        )
    };
    let first = render(messages.clone())?;
    let start = first.images[0].first_token as usize;
    assert_eq!(first.prompt[start - 1], 200080);
    assert_eq!(first.prompt[start..start + 64], [200092; 64]);
    assert_eq!(first.prompt[start + 64], 200081);
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(224, 224).write_to(&mut png, image::ImageFormat::Png)?;
    let other_url = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    );
    let mut different = messages.clone();
    different[0]["content"][1]["image_url"]["url"] = json!(other_url);
    let second = render(different)?;
    assert_eq!(first.prompt, second.prompt);
    assert_ne!(first.images[0].media_tag(), second.images[0].media_tag());

    messages.push(json!({"role":"assistant","content":"description"}));
    messages.push(json!({"role":"user","content":[
        {"type":"image_url","image_url":{"url":other_url}},
        {"type":"text","text":"more?"}
    ]}));
    let followup = render(messages)?;
    let first_tag = first.images[0].media_tag();
    let tags: Vec<_> = followup
        .images
        .iter()
        .map(hdlab_worker::ImageSpan::media_tag)
        .collect();
    assert_eq!(tags[0], first_tag);
    assert_ne!(tags[1], first_tag);
    let ns = hdlab_core::state::Namespace {
        cache_salt: 1,
        namespace_epoch: 1,
        nonce: 1,
    };
    let mut index = hdlab_core::state::PrefixIndex::default();
    index.insert_with_media(ns, 1, &first.prompt[..start + 64], &[first_tag], 1);
    assert_eq!(
        index.longest_with_media(ns, 1, &followup.prompt, &tags),
        Some(1)
    );
    assert_eq!(
        index.longest_with_media(ns, 1, &second.prompt, &[second.images[0].media_tag()]),
        None
    );
    assert_eq!(first.prompt[..start + 64], followup.prompt[..start + 64]);
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
fn qwen38_image_url() -> Result<String> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(96, 64).write_to(&mut png, image::ImageFormat::Png)?;
    let url = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    );
    Ok(url)
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn qwen38_image_with_custom_alias() -> Result<()> {
    let mut tokenizer = serde_json::to_value(Model::mock()?.vocab.tokenizer)?;
    tokenizer["model"]["vocab"]["<|vision_start|>"] = json!(248053);
    tokenizer["model"]["vocab"]["<|vision_end|>"] = json!(248054);
    tokenizer["model"]["vocab"]["<|image_pad|>"] = json!(248056);
    tokenizer["added_tokens"] = json!([{
        "id":248056, "content":"<|image_pad|>", "special":true,
        "single_word":false, "lstrip":false, "rstrip":false, "normalized":false
    }]);
    let mut model = Model::from_bytes(
        "qwen38-fn-uncensored-maxiq".into(),
        &serde_json::to_vec(&tokenizer)?,
        &json!({}),
    )?;
    assert!(model.qwen38 && !model.muse_glimmer);
    let url = qwen38_image_url()?;
    let render = |model: &Model| {
        prepare(
            Request {
                messages: Some(vec![json!({"role":"user","content":[
                    {"type":"image_url","image_url":{"url":url}}
                ]})]),
                ..Default::default()
            },
            true,
            model,
            Bounds::default(),
            4096,
        )
    };
    let live = render(&model)?;
    assert_eq!(live.images.len(), 1);
    let start = live.images[0].first_token as usize;
    assert_eq!(live.prompt[start - 1], 248053);
    assert_eq!(live.prompt[start + 70], 248054);

    model.qwen38 = false;
    let err = render(&model).err().expect("expected image rejection");
    assert_eq!(err.to_string(), "live image spans unavailable");
    Ok(())
}

#[cfg(all(test, feature = "capability-vision"))]
#[test]
fn qwen38_image_expansion() -> Result<()> {
    let url = qwen38_image_url()?;
    let mut images = vision::qwen38(std::slice::from_ref(&url), Bounds::default())?;
    let ids = expand_images(vec![1, 248056, 2], &mut images, true)?;
    assert_eq!(images[0].first_token, 2);
    let mut expected = vec![1, 248053];
    expected.extend([248056; 70]);
    expected.extend([248054, 2]);
    assert_eq!(ids, expected);
    let dir = std::path::Path::new(
        "/srv/storage/workspaces/qwen38-reopt/quant_out/qwen38-fn-uncensored-4.53bpw-maxiq",
    );
    if dir.join("tokenizer.json").exists() {
        let model = Model::checkpoint("qwen38-fn".into(), dir)?;
        let render = |bounds| {
            prepare(
                Request {
                    messages: Some(vec![
                        json!({"role":"user","content":[{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"after"}]}),
                    ]),
                    max_tokens: Some(10),
                    ..Default::default()
                },
                true,
                &model,
                bounds,
                4096,
            )
        };
        assert!(
            render(Bounds {
                max_tiles: 0,
                ..Bounds::default()
            })
            .is_err()
        );
        let live = render(Bounds::default())?;
        let i = live.images[0].first_token as usize;
        let wrapped = &ids[1..ids.len() - 1];
        assert_eq!(&live.prompt[i - 1..i - 1 + wrapped.len()], wrapped);
    }
    Ok(())
}

#[test]
fn gemma4_forced_tool_conditioning() -> Result<()> {
    // Gemma 4 forced tool call must still be accepted without tripping the auto-tool guard.
    let mut gemma = Model::mock()?;
    gemma.gemma4 = true;
    gemma.thinking_template = true;
    let gemma_forced = prepare(
        serde_json::from_value(json!({
            "messages":[{"role":"user","content":"Call lookup_box with name Orion."}],
            "tools":[{
                "type":"function",
                "function":{
                    "name":"lookup_box",
                    "parameters":{"type":"object","properties":{"name":{"type":"string"}}}
                }
            }],
            "tool_choice":"required"
        }))?,
        true,
        &gemma,
        Bounds::default(),
        2048,
    )?;
    assert_eq!(gemma_forced.tool, Some(ForcedTool::Single("lookup_box".into())));
    let gemma_forced_text = gemma
        .vocab
        .tokenizer
        .decode(&gemma_forced.prompt, false)
        .unwrap();
    assert!(gemma_forced_text.contains("lookup_box"), "{gemma_forced_text}");
    assert!(
        gemma_forced_text.contains("Parameter JSON Schema"),
        "{gemma_forced_text}"
    );
    Ok(())
}
