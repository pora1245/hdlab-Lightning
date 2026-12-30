use crate::sampling::LangGuard;
use anyhow::{Result, anyhow, ensure};
use llguidance::{
    Matcher, ParserFactory,
    api::TopLevelGrammar,
    toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie},
};
use serde_json::Value;
use std::sync::{Arc, OnceLock};
use tokenizers::Tokenizer;

pub struct Vocabulary {
    pub tokenizer: Tokenizer,
    pub bytes: Vec<Vec<u8>>,
    pub eos: u32,
    masks: [OnceLock<Vec<u32>>; 5],
    continuations: OnceLock<Vec<usize>>,
}
impl Vocabulary {
    pub fn load(json: &[u8], eos: u32) -> Result<Self> {
        Self::from_bytes(json, eos)
    }
    pub fn from_bytes(json: &[u8], eos: u32) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(json).map_err(|e| anyhow!("{e}"))?;
        // Serving accounts for every input ID and budgets its own context.
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("{e}"))?;
        let spec: Value = serde_json::from_slice(json)?;
        let bytes = if spec["model"]["type"] == "WordLevel" {
            let mut bytes = vec![Vec::new(); tokenizer.get_vocab_size(true)];
            for (word, id) in tokenizer.get_vocab(true) {
                let slot = bytes
                    .get_mut(id as usize)
                    .ok_or_else(|| anyhow!("sparse word-level IDs"))?;
                *slot = word.into_bytes();
            }
            bytes
        } else {
            llguidance::token_bytes_from_tokenizer_json(&spec)?
        };
        ensure!(bytes.len() >= tokenizer.get_vocab_size(true) && (eos as usize) < bytes.len());
        Ok(Self {
            masks: Default::default(),
            continuations: Default::default(),
            tokenizer,
            bytes,
            eos,
        })
    }
    fn channel_control_tag(&self, id: u32) -> Option<&'static str> {
        match self.bytes.get(id as usize)?.as_slice() {
            b"\xff<|channel>" | b"<|channel>" => Some("<|channel>"),
            b"\xff<channel|>" | b"<channel|>" => Some("<channel|>"),
            // @card model_muse_glimmer15
            _ => self.glimmer_control_tag(id),
            // @end _ => None,
        }
    }
    // @card model_muse_glimmer15
    pub fn glimmer_control_tag(&self, id: u32) -> Option<&'static str> {
        let bytes = self.bytes.get(id as usize)?;
        match bytes.as_slice() {
            b"\xff<|message|>" => return Some("<|message|>"),
            b"\xff<|eom|>" => return Some("<|eom|>"),
            b"\xff<|eot|>" => return Some("<|eot|>"),
            b"\xff<|start|>" => return Some("<|start|>"),
            _ => {}
        }
        let decoder = self.tokenizer.get_added_vocabulary().get_added_tokens_decoder();
        let content = decoder.get(&id)?.content.as_str();
        match content {
            "<|message|>" => Some("<|message|>"),
            "<|eom|>" => Some("<|eom|>"),
            "<|eot|>" => Some("<|eot|>"),
            "<|start|>" => Some("<|start|>"),
            _ => None,
        }
    }
    // @end
    pub fn is_suppressed_special(&self, id: u32) -> bool {
        let bytes = &self.bytes[id as usize];
        bytes != b"\xff</think>"
            && (bytes.starts_with(&[0xff])
                || self
                    .tokenizer
                    .get_added_vocabulary()
                    .get_added_tokens_decoder()
                    .get(&id)
                    .is_some_and(|t| t.special))
    }
    /// Cache the normal UTF-8 boundary masks on the shared tokenizer.
    /// Inside a split scalar only continuation bytes and controls are viable.
    pub fn guard_mask(
        &self,
        guard: &LangGuard,
        mask: &mut [u32],
        eos: &[u32],
        ignore_eos: bool,
    ) -> Result<()> {
        let viable = |i: usize| {
            eos.contains(&(i as u32)) || guard.clone().advance(&self.bytes[i], false).is_ok()
        };
        if guard.incomplete() {
            let mut filtered = vec![0; mask.len()];
            for &i in self.continuations.get_or_init(|| {
                self.bytes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| {
                        (matches!(b.first(), Some(0x80..=0xbf | 0xff))
                            || b == b"</think>"
                            || eos.contains(&(i as u32)))
                        .then_some(i)
                    })
                    .collect()
            }) {
                if i / 32 < mask.len() && viable(i) {
                    filtered[i / 32] |= mask[i / 32] & (1 << (i % 32));
                }
            }
            mask.copy_from_slice(&filtered);
        } else {
            let cached = self.masks[guard.script.map_or(0, |s| s as usize + 1)].get_or_init(|| {
                let mut words = vec![0; self.bytes.len().div_ceil(32)];
                for i in 0..self.bytes.len() {
                    if viable(i) {
                        words[i / 32] |= 1 << (i % 32);
                    }
                }
                words
            });
            for (word, allowed) in mask.iter_mut().zip(cached) {
                *word &= allowed;
            }
        }
        // Cached masks are shared across requests with different EOS policies.
        if ignore_eos {
            for &id in eos {
                if let Some(word) = mask.get_mut(id as usize / 32) {
                    *word &= !(1 << (id % 32));
                }
            }
        }
        ensure!(mask.iter().any(|&w| w != 0), "empty guard mask");
        Ok(())
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
    pub fn grammar(&self, schema: Value) -> Result<Grammar> {
        let info = TokRxInfo::new(self.bytes.len().try_into()?, self.eos);
        Grammar::new(
            Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &self.bytes))),
            schema,
        )
    }
}
#[derive(Clone)]
pub struct Grammar {
    matcher: Matcher,
    vocab: usize,
}
impl Grammar {
    pub fn bytes(schema: Value) -> Result<Self> {
        Self::new(ApproximateTokEnv::single_byte_env(), schema)
    }
    fn new(env: TokEnv, schema: Value) -> Result<Self> {
        ensure!(schema.is_object());
        let mut factory = ParserFactory::new(&env, Default::default(), &[])?;
        let parser = factory
            .quiet()
            .create_parser(TopLevelGrammar::from_json_schema(schema))?;
        let matcher = Matcher::new(Ok(parser));
        ensure!(!matcher.is_error());
        Ok(Self {
            matcher,
            vocab: env.tok_trie().vocab_size(),
        })
    }
    pub fn mask(&mut self) -> Result<Vec<u32>> {
        let m = self.matcher.compute_mask_or_eos()?;
        let mut words = m.as_slice()[..self.vocab.div_ceil(32)].to_vec();
        if !self.vocab.is_multiple_of(32) {
            *words.last_mut().unwrap() &= (1 << (self.vocab % 32)) - 1
        }
        ensure!(words.iter().any(|&v| v != 0), "empty grammar mask");
        Ok(words)
    }
    pub fn commit(&mut self, id: u32) -> Result<()> {
        ensure!(
            (id as usize) < self.vocab && crate::sampling::allowed(&self.mask()?, id),
            "token excluded by grammar"
        );
        self.matcher.consume_token(id)
    }
    pub fn accepting(&mut self) -> Result<bool> {
        self.matcher.is_accepting()
    }
}
impl Vocabulary {
    /// Asset-free BPE with one byte per token. Used only by the mock deployment.
    pub fn byte_level() -> Result<Self> {
        use tokenizers::{
            models::bpe::{BPE, Vocab},
            pre_tokenizers::byte_level::ByteLevel,
        };
        let mut extra = 256;
        let vocab: Vocab = (0u32..256)
            .map(|id| {
                let c = match id {
                    33..=126 | 161..=172 | 174..=255 => id,
                    _ => {
                        extra += 1;
                        extra - 1
                    }
                };
                (char::from_u32(c).unwrap().to_string(), id)
            })
            .collect();
        let model = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .map_err(|e| anyhow!("{e}"))?;
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        let mut bytes: Vec<_> = (0..=255).map(|b| vec![b]).collect();
        bytes.push(b"\xff<|end|>".to_vec());
        Ok(Self {
            masks: Default::default(),
            continuations: Default::default(),
            tokenizer,
            bytes,
            eos: 256,
        })
    }
}

/// Owned state for the HF streaming decoder. The vocabulary is shared by
/// concurrent responses, while the undecoded suffix belongs to one stream.
#[derive(Default)]
pub struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}
impl IncrementalDecoder {
    pub fn push(&mut self, vocab: &Vocabulary, id: u32) -> Result<Option<String>> {
        self.push_with_specials(vocab, id, false)
    }

    /// Preserve model channel delimiters even when marked as special tokens.
    pub fn push_with_specials(
        &mut self,
        vocab: &Vocabulary,
        id: u32,
        preserve_channel_tags: bool,
    ) -> Result<Option<String>> {
        ensure!((id as usize) < vocab.bytes.len(), "unknown token");
        if vocab.bytes[id as usize] == b"\xff</think>" {
            return Ok(Some("</think>".into()));
        }
        if preserve_channel_tags && let Some(tag) = vocab.channel_control_tag(id) {
            let mut out = String::new();
            if !self.ids.is_empty() {
                if let Ok(full) = vocab.tokenizer.decode(&self.ids, true)
                    && full.len() > self.prefix.len()
                    && full.is_char_boundary(self.prefix.len())
                {
                    out.push_str(&full[self.prefix.len()..]);
                }
                self.ids.clear();
                self.prefix.clear();
                self.prefix_index = 0;
            }
            out.push_str(tag);
            return Ok(Some(out));
        }
        tokenizers::step_decode_stream(
            &vocab.tokenizer,
            id,
            true,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|e| anyhow!("{e}"))
    }
}

#[test]
fn korean_mask_keeps_controls_and_jamo() {
    use crate::sampling::{Script, allowed};
    let mut vocab = Vocabulary::byte_level().unwrap();
    vocab.bytes = [
        "end", "</think>", "한", "ㅋㅋ", "ㅎㅎ", "ᄀ", "ꥠ", "ힰ", "A", "汉",
    ]
    .map(|s| s.as_bytes().to_vec())
    .to_vec();
    vocab.bytes.push(b"\xffcontrol".to_vec());
    let mut guard = LangGuard::default();
    guard.script = Some(Script::Hangul);
    for _ in 0..2 {
        let mut mask = [u32::MAX];
        vocab.guard_mask(&guard, &mut mask, &[0], false).unwrap();
        for i in 0..11 {
            assert_eq!(allowed(&mask, i), !matches!(i, 8 | 9));
        }
    }
}

#[test]
fn ignored_eos_is_excluded_from_cached_guard() {
    let vocab = Vocabulary::byte_level().unwrap();
    let mut guard = LangGuard::default();
    for partial in [false, true] {
        if partial {
            guard.advance(&[0xe2], false).unwrap();
        }
        for ignore in [false, true, false] {
            let mut mask = [u32::MAX; 9];
            vocab.guard_mask(&guard, &mut mask, &[256], ignore).unwrap();
            assert_eq!(crate::sampling::allowed(&mask, 256), !ignore);
        }
    }
}

/// Encode untrusted text without interpreting any added token as a control.
pub struct LiteralEncoder(Tokenizer);
impl LiteralEncoder {
    pub fn new(vocab: &Vocabulary) -> Result<Self> {
        let mut spec = serde_json::to_value(&vocab.tokenizer)?;
        spec["added_tokens"] = Value::Array(Vec::new());
        Ok(Self(
            Tokenizer::from_bytes(serde_json::to_vec(&spec)?).map_err(|e| anyhow!("{e}"))?,
        ))
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .0
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
}
