use crate::{
    model::Model,
    vision::{self, Bounds},
};
use anyhow::{Context, Result, bail, ensure};
use hdlab_core::{
    grammar::{Grammar, Vocabulary},
    sampling::{LangGuard, SamplerC, Script, StopMatcher, validate},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct Request {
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
    pub reasoning_effort: Option<String>,
    pub thinking_budget: Option<u32>,
}
#[derive(Deserialize, Default)]
#[serde(default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

pub struct Prepared {
    pub prompt: Vec<u32>,
    pub target: Vec<u32>,
    pub priority: bool,
    pub tool: Option<String>,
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

fn messages(
    input: &[Value],
    bounds: Bounds,
    model: &Model,
    chat_template_kwargs: Option<&Value>,
    reasoning_effort: Option<&str>,
    auto_tools: &[Value],
) -> Result<(String, String, bool)> {
    ensure!(!input.is_empty() && input.len() <= 4096);
    ensure!(model.supports_chat(), "unsupported chat template");
    let thinking_enabled = model.thinking_template
        && chat_template_kwargs
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
            != Some(false);
    if model.muse_glimmer {
        return render_muse_glimmer(input, thinking_enabled, reasoning_effort, auto_tools);
    }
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

    let has_tools_prompt = model.chatml && !auto_tools.is_empty();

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
                            ensure!(!model.live, "live image spans unavailable");
                            ensure!(urls.len() < 16);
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
                    prompt.push_str(&format_tools_header(auto_tools));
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
                    prompt.push_str(&format_tools_header(auto_tools));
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
    Ok((prompt, last, thinking_enabled))
}
// The fixture proposes one minimal value. Every generated ID must still pass
// llguidance, and the final object must parse and reach an accepting state.
fn example(s: &Value, depth: usize) -> Result<Value> {
    ensure!(depth < 24 && s.is_object());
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
fn structure(
    r: &Request,
    vocab: &Vocabulary,
    live: bool,
) -> Result<(Option<String>, Option<Value>, bool)> {
    ensure!(r.tools.len() <= 64);
    let mut tools = Vec::new();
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
        ensure!(schema["type"] == "object" && !tools.iter().any(|(k, _)| *k == name));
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
    let selected = match &r.tool_choice {
        Some(Value::String(s)) if s == "none" => None,
        Some(Value::String(s)) if s == "required" => Some(tools.first().context("tools required")?),
        None if !live && schema.is_none() => tools.first(),
        None | Some(Value::String(_)) => {
            if let Some(Value::String(s)) = &r.tool_choice {
                ensure!(s == "auto", "invalid tool_choice");
            }
            auto_tools = schema.is_none() && !tools.is_empty();
            None
        }
        Some(v) if v["type"] == "function" => Some(
            tools
                .iter()
                .find(|(n, _)| v["function"]["name"] == *n)
                .context("unknown function")?,
        ),
        _ => bail!("invalid tool_choice"),
    };
    if let Some((name, parameters)) = selected {
        ensure!(schema.is_none());
        vocab.grammar(parameters.clone())?;
        return Ok((Some(name.to_string()), Some(parameters.clone()), false));
    }
    Ok((None, schema, auto_tools))
}

const DEFAULT_THINKING_BUDGET: u32 = 16_384;
const AUTO_THINKING_BUDGET_MIN_MAX_TOKENS: u32 = 2_048;

fn default_thinking_budget() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HDLAB_THINKING_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_THINKING_BUDGET)
    })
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
            Some(default_budget.min(max_tokens.saturating_sub(reserve)).max(1))
        }
        None => None,
    }
}

pub fn prepare(
    r: Request,
    chat: bool,
    model: &Model,
    bounds: Bounds,
    context: usize,
) -> Result<Prepared> {
    let vocab = &model.vocab;
    ensure!(r.n.unwrap_or(1) == 1 && (r.stream || r.stream_options.is_none()));
    ensure!(r.max_completion_tokens.is_none() || (chat && r.max_tokens.is_none()));
    let (tool, schema, auto_tools) = structure(&r, vocab, model.live)?;
    let (prompt, last, thinking_enabled) = if chat {
        ensure!(r.prompt.is_none());
        let tool_defs: &[Value] = if auto_tools { &r.tools } else { &[] };
        let disabled = json!({"enable_thinking":false});
        messages(
            r.messages.as_deref().context("messages required")?,
            bounds,
            model,
            if schema.is_some() || tool.is_some() {
                Some(&disabled)
            } else {
                r.chat_template_kwargs.as_ref()
            },
            r.reasoning_effort.as_deref(),
            tool_defs,
        )?
    } else {
        ensure!(r.messages.is_none() && r.tools.is_empty() && r.tool_choice.is_none());
        let p = r.prompt.as_ref().context("prompt required")?;
        (p.clone(), p.clone(), false)
    };
    let prompt = vocab.encode(&prompt)?;
    ensure!(!model.live || !prompt.is_empty(), "empty live prompt");
    let max = match r.max_completion_tokens.or(r.max_tokens) {
        Some(m) => m,
        None if model.live => context.saturating_sub(prompt.len()).min(4096).max(1) as u32,
        None => 256,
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
            target = vocab.encode(&example(&s, 0)?.to_string())?;
            let mut trial = grammar.clone();
            for &id in &target {
                trial.commit(id)?;
            }
            ensure!(trial.accepting()?, "schema not satisfiable by fixture");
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
        stops.len() <= 4
            && stops.iter().all(|s| s.len() <= 512)
            && r.stop_token_ids.len() <= 64
            && r.stop_token_ids
                .iter()
                .all(|&i| (i as usize) < model.width || model.eos.contains(&i))
    );
    let (logs, k) = match r.logprobs {
        None => (false, 0),
        Some(Value::Bool(v)) if chat => (v, r.top_logprobs.unwrap_or(0)),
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
    let sampler = SamplerC {
        temperature: r.temperature.unwrap_or(0.),
        top_p: r.top_p.unwrap_or(1.),
        min_p: r.min_p.unwrap_or(0.),
        repetition_penalty: r.repetition_penalty.unwrap_or(1.),
        presence_penalty: r.presence_penalty,
        frequency_penalty: r.frequency_penalty,
        top_k: r.top_k,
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
        r.top_k as usize <= model.width,
        "top_k ({}) exceeds vocabulary size ({})",
        r.top_k,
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
        muse_glimmer: model.muse_glimmer,
        auto_tools,
        tool_properties: r
            .tools
            .into_iter()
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
    assert_eq!(medium.tool.as_deref(), Some("f"));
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

fn esc_glimmer(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn format_atem_call(name: &str, args: &Value) -> String {
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
    if let Some(map) = args.as_object() {
        for (k, v) in map {
            out.push_str(&format!("<atem:parameter name=\"{k}\">"));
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

fn render_muse_glimmer(
    input: &[Value],
    thinking_enabled: bool,
    reasoning_effort: Option<&str>,
    auto_tools: &[Value],
) -> Result<(String, String, bool)> {
    let mut prompt = String::new();
    let mut last = String::new();
    let strength = match reasoning_effort {
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        _ => 512,
    };
    let mut sys_parts = Vec::new();
    let mut start_idx = 0usize;
    if let Some(first) = input.first()
        && text(&first["role"])? == "system"
    {
        if let Value::String(s) = &first["content"] {
            if !s.trim().is_empty() {
                sys_parts.push(esc_glimmer(s));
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
                sys_parts.push(esc_glimmer(&buf));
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
            td.push_str(&f.to_string());
            td.push('\n');
        }
        sys_parts.push(td);
    }
    if thinking_enabled {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    prompt.push_str("<|start|>system<|message|>");
    prompt.push_str(&sys_parts.join("\n\n"));
    prompt.push_str("<|eot|>");

    for (i, m) in input[start_idx..].iter().enumerate() {
        let role = text(&m["role"])?;
        ensure!(matches!(
            role,
            "system" | "developer" | "user" | "assistant" | "tool"
        ));
        last.clear();
        match &m["content"] {
            Value::String(s) => last.push_str(s),
            Value::Array(parts) => {
                for part in parts {
                    match text(&part["type"])? {
                        "text" | "input_text" | "output_text" => {
                            last.push_str(text(&part["text"])?)
                        }
                        _ => bail!("unsupported modality"),
                    }
                }
            }
            Value::Null if role == "assistant" => {}
            _ => bail!("invalid message content"),
        }
        let end_tok = if i + 1 < input.len() - start_idx
            && text(&input[start_idx + i + 1]["role"])? == role
        {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match role {
            "system" | "developer" | "user" => {
                prompt.push_str(&format!(
                    "<|start|>{role}<|message|>{}{end_tok}",
                    esc_glimmer(&last)
                ));
            }
            "tool" => {
                let tname = m
                    .get("name")
                    .and_then(Value::as_str)
                    .or_else(|| m.get("tool_call_id").and_then(Value::as_str))
                    .unwrap_or("tool");
                prompt.push_str(&format!(
                    "<|start|>tool {tname}<|message|><tool_output name=\"{tname}\">\n{}\n</tool_output><|eot|>",
                    esc_glimmer(&last)
                ));
            }
            "assistant" => {
                if let Some(rc) = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    prompt.push_str(&format!(
                        "<|start|>assistant to=self<|message|>{}<|eom|>",
                        esc_glimmer(rc)
                    ));
                }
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
                            "<|start|>assistant to={fname}<|message|>{}{et}",
                            format_atem_call(fname, &args_val)
                        ));
                    }
                } else {
                    prompt.push_str(&format!(
                        "<|start|>assistant to=user<|message|>{}<|eot|>",
                        esc_glimmer(&last)
                    ));
                }
            }
            _ => {}
        }
    }
    prompt.push_str("<|start|>assistant");
    Ok((prompt, last, thinking_enabled))
}

#[cfg(test)]
mod thinking_budget_tests {
    use super::resolve_thinking_budget;

    #[test]
    fn resolves_auto_and_explicit_budgets() {
        assert_eq!(resolve_thinking_budget(false, 65536, None, 16384), None);
        assert_eq!(resolve_thinking_budget(true, 1024, None, 16384), None);
        assert_eq!(resolve_thinking_budget(true, 8192, None, 16384), Some(6144));
        assert_eq!(resolve_thinking_budget(true, 16384, None, 16384), Some(14336));
        assert_eq!(resolve_thinking_budget(true, 32768, None, 16384), Some(16384));
        assert_eq!(resolve_thinking_budget(true, 65536, None, 16384), Some(16384));
        assert_eq!(resolve_thinking_budget(true, 65536, Some(0), 16384), None);
        assert_eq!(resolve_thinking_budget(true, 65536, None, 0), None);
        assert_eq!(resolve_thinking_budget(true, 8192, Some(512), 16384), Some(512));
        assert_eq!(resolve_thinking_budget(true, 8192, Some(99999), 16384), Some(8191));
        assert_eq!(resolve_thinking_budget(true, 1, Some(10), 16384), None);
    }
}
