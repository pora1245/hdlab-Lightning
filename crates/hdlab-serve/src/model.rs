use anyhow::{Context, Result, ensure};
use hdlab_core::grammar::Vocabulary;
use serde_json::Value;
use std::{fs, io::ErrorKind, path::Path, sync::Arc};

pub(crate) struct Model {
    pub name: String,
    pub vocab: Vocabulary,
    pub live: bool,
    pub pad: Option<u32>,
    pub eos: Vec<u32>,
    pub width: usize,
    pub valid_ids: Arc<[u32]>,
    pub chatml: bool,
    pub muse_glimmer: bool,
    // @card internal
    pub qwen38: bool,
    pub gemma4: bool,
    pub deepseek_v41: bool,
    // @end
    // @card model_deepseek_v41_flash
    pub literal: Option<hdlab_core::grammar::LiteralEncoder>,
    // @end
    pub thinking_template: bool,
    pub reasoning_efforts: Vec<String>,
    pub think_end: Option<u32>,
}
impl Model {
    pub fn mock() -> Result<Self> {
        Ok(Self {
            name: super::MOCK_MODEL.into(),
            vocab: Vocabulary::byte_level()?,
            live: false,
            pad: None,
            eos: vec![256],
            width: 256,
            valid_ids: Arc::from([]),
            chatml: false,
            muse_glimmer: false,
            // @card internal
            qwen38: false,
            gemma4: false,
            deepseek_v41: false,
            // @end
            // @card model_deepseek_v41_flash
            literal: None,
            // @end
            thinking_template: false,
            reasoning_efforts: Vec::new(),
            think_end: None,
        })
    }

    /// Exclude matrix padding, holes in added-token IDs and a distinct pad
    /// token. A dense vocabulary needs no mask for unconstrained sampling.
    pub fn bind_width(&mut self, width: usize) -> Result<()> {
        let len = self.vocab.tokenizer.get_vocab_size(true);
        ensure!(
            width >= self.width && width >= len,
            "tokenizer exceeds backend vocabulary"
        );
        if width > len || self.pad.is_some_and(|id| !self.eos.contains(&id)) {
            let mut valid_ids = vec![0u32; width.div_ceil(32)];
            for id in self.vocab.tokenizer.get_vocab(true).into_values() {
                if self.pad != Some(id) || self.eos.contains(&id) {
                    valid_ids[id as usize / 32] |= 1 << (id % 32);
                }
            }
            self.valid_ids = Arc::from(valid_ids);
        }
        if let Some(id) = self.think_end
            && !self.valid_ids.is_empty()
            && !hdlab_core::sampling::allowed(&self.valid_ids, id)
        {
            self.think_end = None;
        }
        self.width = width;
        Ok(())
    }

    pub fn checkpoint(name: String, dir: &Path) -> Result<Self> {
        // Original Qwen4 ships the HuggingFace JSON tokenizer alongside its
        // template in tokenizer-compat, with a tiktoken model at the root.
        let compat = dir.join("tokenizer-compat");
        let dir = if !dir.join("tokenizer.json").exists() && compat.join("tokenizer.json").exists()
        {
            compat.as_path()
        } else {
            dir
        };
        let mut config: Value = match fs::read(dir.join("tokenizer_config.json")) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(e) if e.kind() == ErrorKind::NotFound => Value::Null,
            Err(e) => return Err(e.into()),
        };
        let bytes = fs::read(dir.join("tokenizer.json")).context("reading tokenizer.json")?;
        if config["chat_template"].is_null() {
            match fs::read_to_string(dir.join("chat_template.jinja")) {
                Ok(template) => config["chat_template"] = Value::String(template),
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        if let Some(source) = config["chat_template"].as_str()
            && source.contains("<|turn>")
            && source.contains("<turn|>")
            && dir.join("config.json").is_file()
        {
            let checkpoint: Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
            if let Some(ids) = checkpoint.get("eos_token_id") {
                config["eos_token_id"] = ids.clone();
            }
        }
        Self::from_bytes(name, &bytes, &config)
    }

    // @card model_deepseek_v41_flash
    pub fn bind_deepseek(&mut self) -> Result<()> {
        use hdlab_worker::profile::{DEEPSEEK_BOS_ID, DEEPSEEK_EOS_ID, DEEPSEEK_PAD_ID};
        self.deepseek_v41 = true;
        self.thinking_template = true;
        self.reasoning_efforts = crate::deepseek::LEVELS.map(str::to_owned).to_vec();
        if self.live {
            ensure!(
                self.vocab.tokenizer.token_to_id("<｜begin▁of▁sentence｜>")
                    == Some(DEEPSEEK_BOS_ID)
                    && self.vocab.tokenizer.token_to_id(crate::deepseek::EOS)
                        == Some(DEEPSEEK_EOS_ID)
                    && self.vocab.tokenizer.token_to_id("<｜▁pad▁｜>") == Some(DEEPSEEK_PAD_ID),
                "incompatible DeepSeek tokenizer"
            );
            self.vocab.eos = DEEPSEEK_EOS_ID;
            self.eos = vec![DEEPSEEK_EOS_ID];
            // tokenizer_config aliases padding to EOS. Engram and config.json use ID 2.
            self.pad = Some(DEEPSEEK_PAD_ID);
            self.think_end = self.vocab.tokenizer.token_to_id("</think>");
            self.literal = Some(hdlab_core::grammar::LiteralEncoder::new(&self.vocab)?);
        }
        Ok(())
    }
    // @end
    pub fn supports_chat(&self) -> bool {
        // @card internal
        !self.live || self.chatml || self.muse_glimmer || self.gemma4 || self.deepseek_v41
        // @end !self.live || self.chatml || self.muse_glimmer
    }

    fn has_thinking(template: &str) -> bool {
        [
            "reasoning_effort",
            "enable_thinking",
            "thinking_level",
            "Reasoning strength",
            "<|channel|>analysis",
            "<think>",
            "<|think|>",
        ]
        .iter()
        .any(|marker| template.contains(marker))
    }

    fn reasoning_efforts(templates: &[&str]) -> Vec<String> {
        // Look for complete quoted levels in effort expressions. An on/off
        // switch alone doesn't declare levels, and "xhigh" doesn't imply "high".
        let expressions = templates
            .iter()
            .flat_map(|template| template.split(['%', '}']))
            .filter(|expr| expr.contains("reasoning_effort") || expr.contains("thinking_level"));
        ["low", "medium", "high", "xhigh"]
            .into_iter()
            .filter(|level| {
                let single = format!("'{level}'");
                let double = format!("\"{level}\"");
                expressions
                    .clone()
                    .any(|expr| expr.contains(&single) || expr.contains(&double))
            })
            .map(str::to_owned)
            .collect()
    }

    pub(crate) fn from_bytes(name: String, bytes: &[u8], config: &Value) -> Result<Self> {
        let mut vocab = Vocabulary::from_bytes(bytes, 0)?;
        let resolve = |value: &Value| -> Result<u32> {
            if let Some(n) = value.as_u64() {
                let id = u32::try_from(n)?;
                ensure!(
                    vocab.tokenizer.id_to_token(id).is_some(),
                    "unknown special token ID"
                );
                return Ok(id);
            }
            let text = value
                .as_str()
                .or_else(|| value["content"].as_str())
                .context("invalid special token")?;
            vocab
                .tokenizer
                .token_to_id(text)
                .context("unknown special token")
        };
        let mut eos = Vec::new();
        for key in ["eos_token_id", "eos_token"] {
            match &config[key] {
                Value::Null => {}
                Value::Array(ids) => {
                    for id in ids {
                        eos.push(resolve(id)?);
                    }
                }
                token => eos.push(resolve(token)?),
            }
        }
        let template = &config["chat_template"];
        let template = template
            .as_array()
            .and_then(|items| match items.as_slice() {
                [only] => Some(only),
                _ => items.iter().find(|t| t["name"] == "default"),
            })
            .map_or(template, |t| &t["template"]);
        let template = template.get("default").unwrap_or(template);
        let source = template.as_str().unwrap_or_default();
        // A tokenizer may declare thinking controls only in its named tool
        // template. Keep the default for format selection, but inspect both.
        let mut sources = vec![source];
        if let Some(items) = config["chat_template"].as_array() {
            sources.extend(
                items
                    .iter()
                    .filter_map(|item| item["template"].as_str())
                    .filter(|s| *s != source),
            );
        }
        let thinking_template = sources.iter().any(|s| Self::has_thinking(s));
        let reasoning_efforts = Self::reasoning_efforts(&sources);
        // @card internal
        let gemma4 = source.contains("<|turn>") && source.contains("<turn|>");
        // @end
        let muse_glimmer = source.contains("<|start|>")
            && source.contains("<|message|>")
            && source.contains("<|eot|>");
        let lookup = |name: &str| vocab.tokenizer.token_to_id(name);
        // @card internal
        let qwen38 = lookup("<|vision_start|>") == Some(248053)
            && lookup("<|vision_end|>") == Some(248054)
            && lookup("<|image_pad|>") == Some(248056);
        let think_end = if thinking_template && gemma4 {
            lookup("<channel|>")
        } else if thinking_template && !muse_glimmer {
        // @end let think_end = if thinking_template && !muse_glimmer {
            lookup("</think>")
        } else {
            None
        };
        // For Muse-Glimmer, <|eom|> is an inter-channel delimiter (e.g. to=self -> to=user),
        // NOT end-of-turn. Only <|eot|> (and <|end_of_text|> from config) terminates generation.
        // @card internal
        let stop_tags: &[&str] = if gemma4 {
            eos.retain(|&id| id == 1 || id == 106);
            &["<turn|>", "<eos>"]
        } else if muse_glimmer {
        // @end let stop_tags: &[&str] = if muse_glimmer {
            &["<|im_end|>", "<|eot|>"]
        } else {
            &["<|im_end|>", "<|eot|>", "<|eom|>"]
        };
        for tok in stop_tags {
            if let Some(id) = lookup(tok) {
                eos.push(id);
            }
        }
        if eos.is_empty() {
            eos.extend(
                ["<|endoftext|>", "</s>", "[EOS]"]
                    .into_iter()
                    .filter_map(lookup),
            );
        }
        // @card internal
        if gemma4 {
            eos.sort_unstable();
        }
        // @end
        eos.dedup();
        let pad = ["pad_token_id", "pad_token"]
            .into_iter()
            .map(|k| &config[k])
            .find(|v| !v.is_null())
            .map(resolve)
            .transpose()?;
        // @card internal
        let chatml = !gemma4
            && !muse_glimmer
        // @end let chatml = !muse_glimmer
            && (template.is_null()
                || (template["turn_start"] == "<|im_start|>"
                    && template["turn_end"] == "<|im_end|>")
                || (source.contains("<|im_start|>") && source.contains("<|im_end|>")));
        let width = vocab.bytes.len();
        // A tokenizer without an EOS can still serve bounded plain text.
        // Reserve a virtual EOS only for the grammar trie in that case.
        vocab.eos = if let Some(&id) = eos.first() {
            id
        } else {
            vocab.bytes.push(b"\xff<|end|>".to_vec());
            width.try_into()?
        };
        Ok(Self {
            name,
            vocab,
            live: true,
            pad,
            eos,
            width,
            chatml,
            muse_glimmer,
            // @card internal
            qwen38,
            gemma4,
            deepseek_v41: false,
            // @end
            // @card model_deepseek_v41_flash
            literal: None,
            // @end
            thinking_template,
            reasoning_efforts,
            think_end,
            valid_ids: Arc::from([]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{request, vision::Bounds};
    use hdlab_core::{grammar::IncrementalDecoder, sampling::allowed};
    use serde_json::json;

    #[test]
    fn gemma_template() {
        let bytes = Vocabulary::byte_level()
            .unwrap()
            .tokenizer
            .to_string(false)
            .unwrap();
        let m = Model::from_bytes(
            "gemma4".into(),
            bytes.as_bytes(),
            &json!({"chat_template":"<|turn><turn|>","eos_token_id":[1,106,50]}),
        )
        .unwrap();
        assert!(m.gemma4 && m.supports_chat() && !m.chatml);
        assert_eq!(m.eos, [1, 106]);
    }
    #[test]
    fn gemma_special_channels() {
        let mut spec: Value = serde_json::from_str(
            &Vocabulary::byte_level()
                .unwrap()
                .tokenizer
                .to_string(false)
                .unwrap(),
        )
        .unwrap();
        let added = spec["added_tokens"].as_array_mut().unwrap();
        let base = added
            .iter()
            .filter_map(|v| v["id"].as_u64())
            .max()
            .unwrap_or(255)
            + 1;
        for (i, token) in ["<|channel>", "<channel|>", "<turn|>", "<eos>"]
            .iter()
            .enumerate()
        {
            added.push(json!({"id":base+i as u64,"content":token,"special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false}));
        }
        let model = Model::from_bytes(
            "gemma4".into(),
            spec.to_string().as_bytes(),
            &json!({"chat_template":"<|turn><|think|><turn|>"}),
        )
        .unwrap();
        assert_eq!(model.think_end, Some(base as u32 + 1));
        let raw = "<|channel>thought\nplan<channel|>reply";
        let mut decoder = IncrementalDecoder::default();
        let mut decoded = String::new();
        for id in model.vocab.encode(raw).unwrap() {
            if let Some(piece) = decoder.push_with_specials(&model.vocab, id, true).unwrap() {
                decoded.push_str(&piece);
            }
        }
        assert_eq!(decoded, raw);
    }
    #[test]
    fn independent_thinking_markers_and_explicit_efforts() {
        for marker in [
            "{{ reasoning_effort }}",
            "{% if enable_thinking %}",
            "{{ thinking_level }}",
            "Reasoning strength: 32.",
            "<|channel|>analysis",
            "<think>",
            "<|think|>",
        ] {
            assert!(Model::has_thinking(marker), "{marker}");
            assert!(Model::reasoning_efforts(&[marker]).is_empty(), "{marker}");
        }
        let branches = concat!(
            r#"{% if thinking_level in ["xhigh", 'low', "low"] %}"#,
            "{% elif detail == 'high' %}{% endif %}"
        );
        assert_eq!(Model::reasoning_efforts(&[branches]), ["low", "xhigh"]);
    }

    #[test]
    fn qwen4_compat_tokenizer() -> Result<()> {
        if let Some(path) = std::env::var_os("HDLAB_TEST_QWEN4_BF16_DIR") {
            let model = Model::checkpoint("qwen4-35b-a3b".into(), Path::new(&path))?;
            assert!(model.supports_chat());
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("hdlab-qwen4-{}", std::process::id()));
        let compat = dir.join("tokenizer-compat");
        fs::create_dir_all(&compat)?;
        let tokenizer = Vocabulary::byte_level()?.tokenizer;
        fs::write(
            compat.join("tokenizer.json"),
            tokenizer.to_string(false).unwrap(),
        )?;
        fs::write(compat.join("chat_template.jinja"), "<think>")?;
        assert!(Model::checkpoint("qwen4-35b-a3b".into(), &dir)?.thinking_template);
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn standalone_thinking_template() {
        let dir = std::env::temp_dir().join(format!("hdlab-template-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let tokenizer = Vocabulary::byte_level().unwrap().tokenizer;
        fs::write(
            dir.join("tokenizer.json"),
            tokenizer.to_string(false).unwrap(),
        )
        .unwrap();
        let load = || Model::checkpoint("test".into(), &dir);
        assert!(!load().unwrap().thinking_template);
        let path = dir.join("chat_template.jinja");
        fs::write(&path, "<think>").unwrap();
        assert!(load().unwrap().thinking_template);
        fs::write(&path, "{% if enable_thinking %}<think>{% endif %}").unwrap();
        assert!(load().unwrap().thinking_template);
        fs::write(&path, [0xff]).unwrap();
        assert!(load().is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn thinking_chatml_prefix() {
        let bytes = Vocabulary::byte_level()
            .unwrap()
            .tokenizer
            .to_string(false)
            .unwrap();
        let template = "<|im_start|><|im_end|>{% if enable_thinking %}<think>{% endif %}";
        for config in [
            json!({"chat_template": template}),
            json!({"chat_template": {"default": template}}),
            json!({"chat_template": [{"template":template}]}),
            json!({"chat_template": [{"name":"tools"}, {"name":"default", "template":template}]}),
            json!({"chat_template": [
                {"name":"default", "template":"<|im_start|><|im_end|>"},
                {"name":"tools", "template":template}
            ]}),
        ] {
            let model = Model::from_bytes("test".into(), bytes.as_bytes(), &config).unwrap();
            assert!(model.thinking_template);
            for mut request in [
                json!({"response_format":{"type":"json_object"}}),
                json!({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"}),
            ] {
                request["messages"] = json!([{"role":"user","content":"hello"}]);
                let prepared = request::prepare(
                    serde_json::from_value(request).unwrap(),
                    true,
                    &model,
                    Bounds::default(),
                    512,
                )
                .unwrap();
                assert!(prepared.grammar.is_some() && !prepared.thinking_enabled);
                assert!(
                    prepared
                        .prompt
                        .ends_with(&model.vocab.encode("<think>\n\n</think>\n\n").unwrap())
                );
            }
            for (enabled, suffix) in [
                (None, "<think>\n"),
                (Some(true), "<think>\n"),
                (Some(false), "<think>\n\n</think>\n\n"),
            ] {
                let req = serde_json::from_value(json!({
                    "messages":[{"role":"user","content":"hello"}],
                    "chat_template_kwargs": enabled.map(|v| json!({"enable_thinking":v})),
                }))
                .unwrap();
                let prepared = request::prepare(req, true, &model, Bounds::default(), 512).unwrap();
                let expected =
                    format!("<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n{suffix}");
                assert_eq!(prepared.prompt, model.vocab.encode(&expected).unwrap());
            }
        }
    }

    #[test]
    fn hf_chatml_metadata_and_multibyte_streaming() {
        let tokenizer = Vocabulary::byte_level().unwrap().tokenizer;
        let mut spec: Value = serde_json::from_str(&tokenizer.to_string(false).unwrap()).unwrap();
        for (id, name) in [(256, "<|im_start|>"), (257, "<|im_end|>"), (258, "<|pad|>")] {
            spec["added_tokens"].as_array_mut().unwrap().push(json!({
                "id":id, "content":name, "special":true,
                "single_word":false, "lstrip":false, "rstrip":false, "normalized":false
            }));
        }
        let config = json!({
            "eos_token":{"content":"<|im_end|>"},
            "pad_token_id":258,
            "chat_template":"<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>"
        });
        let mut model =
            Model::from_bytes("test".into(), &serde_json::to_vec(&spec).unwrap(), &config).unwrap();
        model.bind_width(320).unwrap();
        assert_eq!(model.vocab.eos, 257);
        assert!(allowed(&model.valid_ids, 257));
        assert!(!allowed(&model.valid_ids, 258));
        assert!(!allowed(&model.valid_ids, 319));
        let r = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"가😀"}],
            "max_completion_tokens":10, "stream":true, "temperature":0.7
        }))
        .unwrap();
        let prepared = request::prepare(r, true, &model, Bounds::default(), 100).unwrap();
        assert_eq!(prepared.prompt[0], 256);
        assert!(prepared.target.is_empty());
        let text = model
            .vocab
            .tokenizer
            .decode(&prepared.prompt, false)
            .unwrap();
        assert_eq!(
            text,
            "<|im_start|>user\n가😀<|im_end|>\n<|im_start|>assistant\n"
        );
        let mut decoder = IncrementalDecoder::default();
        let encoded = model.vocab.encode("가😀").unwrap();
        assert_eq!(encoded.len(), 7);
        let parts: Vec<_> = encoded
            .into_iter()
            .map(|id| decoder.push(&model.vocab, id).unwrap())
            .collect();
        assert_eq!(
            parts,
            [
                None,
                None,
                Some("가".into()),
                None,
                None,
                None,
                Some("😀".into())
            ]
        );
    }
}
