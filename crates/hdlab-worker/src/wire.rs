//! Versioned ring payloads are little-endian integers, never ABI records.
//! Only the final, checked transition into StepPlanC uses signed token IDs.
use anyhow::{Context, Result, ensure};
use hdlab_core::sampling::{Draw, STOP_FLAGS_MASK};
use hdlab_sys::{HDLAB_NONE, SamplerC};

pub fn encode(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|id| id.to_le_bytes()).collect()
}

pub fn decode(bytes: &[u8]) -> Result<Vec<u32>> {
    let (words, rest) = bytes.as_chunks::<4>();
    ensure!(rest.is_empty(), "partial token");
    Ok(words.iter().map(|word| u32::from_le_bytes(*word)).collect())
}

const USE_CACHED_MASK_FLAG: u32 = 1u32 << 31;

pub struct Sample {
    pub input: u32,
    pub page: Option<u32>,
    pub sampler: SamplerC,
    pub mask: Vec<u32>,
    pub use_cached_mask: bool,
}

impl Sample {
    // Thirteen scalar fields followed by two 64-bit RNG values.
    const HEADER_WORDS: usize = 13 + 2 * 2;
    pub const HEADER_BYTES: usize = Self::HEADER_WORDS * 4;
    fn pack_header_bytes(
        input: u32,
        page: Option<u32>,
        s: &SamplerC,
        stop_word: u32,
    ) -> [u8; Self::HEADER_BYTES] {
        let mut out = [0u8; Self::HEADER_BYTES];
        let words = [
            input,
            page.unwrap_or(HDLAB_NONE),
            s.temperature.to_bits(),
            s.top_p.to_bits(),
            s.min_p.to_bits(),
            s.repetition_penalty.to_bits(),
            s.presence_penalty.to_bits(),
            s.frequency_penalty.to_bits(),
            s.top_k,
            s.logprobs_requested,
            s.logprobs_k,
            s.remaining_tokens,
            stop_word,
        ];
        for (i, word) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out[52..60].copy_from_slice(&s.rng_seed.to_le_bytes());
        out[60..68].copy_from_slice(&s.rng_offset.to_le_bytes());
        out
    }
    pub fn pack(input: u32, page: Option<u32>, s: &SamplerC, mask: &[u32]) -> Result<Vec<u8>> {
        ensure!(
            s.stop_flags & !STOP_FLAGS_MASK == 0,
            "unknown stop_flags bits set"
        );
        let header = Self::pack_header_bytes(input, page, s, s.stop_flags);
        let mut data = Vec::with_capacity(Self::HEADER_BYTES + mask.len() * 4);
        data.extend_from_slice(&header);
        data.extend(mask.iter().flat_map(|word| word.to_le_bytes()));
        Ok(data)
    }
    pub fn pack_cached_bytes(
        input: u32,
        page: Option<u32>,
        s: &SamplerC,
    ) -> Result<[u8; Self::HEADER_BYTES]> {
        ensure!(
            s.stop_flags & !STOP_FLAGS_MASK == 0,
            "unknown stop_flags bits set"
        );
        Ok(Self::pack_header_bytes(
            input,
            page,
            s,
            s.stop_flags | USE_CACHED_MASK_FLAG,
        ))
    }
    #[cfg(test)]
    pub fn pack_cached(input: u32, page: Option<u32>, s: &SamplerC) -> Result<Vec<u8>> {
        Ok(Self::pack_cached_bytes(input, page, s)?.to_vec())
    }

    pub fn unpack_with_cache(data: &[u8], vocab: u32, has_cached_mask: bool) -> Result<Self> {
        let mut words = decode(data)?;
        ensure!(words.len() >= Self::HEADER_WORDS && words[0] < vocab);
        let mask = words.split_off(Self::HEADER_WORDS);
        let use_cached_mask = (words[12] & USE_CACHED_MASK_FLAG) != 0;
        let raw_stop_flags = words[12] & !USE_CACHED_MASK_FLAG;
        ensure!(
            raw_stop_flags & !STOP_FLAGS_MASK == 0,
            "unknown stop_flags bits set"
        );
        if use_cached_mask {
            ensure!(
                mask.is_empty() && has_cached_mask,
                "invalid cached mask reference"
            );
        } else {
            ensure!(
                mask.is_empty()
                    || (mask.len() == vocab.div_ceil(32) as usize && mask.iter().any(|&w| w != 0))
            );
        }
        let sampler = SamplerC {
            temperature: f32::from_bits(words[2]),
            top_p: f32::from_bits(words[3]),
            min_p: f32::from_bits(words[4]),
            repetition_penalty: f32::from_bits(words[5]),
            presence_penalty: f32::from_bits(words[6]),
            frequency_penalty: f32::from_bits(words[7]),
            top_k: words[8],
            logprobs_requested: words[9],
            logprobs_k: words[10],
            remaining_tokens: words[11],
            // Explicit token and string stops are matched by the gateway.
            stop_flags: raw_stop_flags & 1,
            rng_seed: u64::from_le_bytes(data[52..60].try_into()?),
            rng_offset: u64::from_le_bytes(data[60..68].try_into()?),
            ..Default::default()
        };
        hdlab_core::sampling::validate(&sampler, vocab as usize, 20)?;
        Ok(Self {
            input: words[0],
            page: (words[1] != HDLAB_NONE).then_some(words[1]),
            sampler,
            mask,
            use_cached_mask,
        })
    }

    #[cfg(test)]
    pub fn unpack(data: &[u8], vocab: u32) -> Result<Self> {
        Self::unpack_with_cache(data, vocab, false)
    }
}

fn encode_draw(draw: &Draw, top: impl Iterator<Item = (u32, f32)>, data: &mut [u8]) {
    data[..4].copy_from_slice(&draw.token.to_le_bytes());
    data[4..8].copy_from_slice(&(draw.logprob as f32).to_le_bytes());
    data[8..16].copy_from_slice(&draw.next_offset.to_le_bytes());
    for (pair, (id, score)) in data[16..].chunks_exact_mut(8).zip(top) {
        pair[..4].copy_from_slice(&id.to_le_bytes());
        pair[4..].copy_from_slice(&score.to_le_bytes());
    }
}

pub fn result<'a>(draw: &Draw, data: &'a mut [u8; 16 + 20 * 8]) -> Result<&'a [u8]> {
    ensure!(draw.top.len() <= 20);
    let data = &mut data[..16 + 8 * draw.top.len()];
    encode_draw(
        draw,
        draw.top.iter().map(|&(id, score)| (id, score as f32)),
        data,
    );
    Ok(data)
}

pub fn draw(data: &[u8], vocab: u32) -> Result<Draw> {
    ensure!((16..=16 + 20 * 8).contains(&data.len()) && data.len().is_multiple_of(8));
    let score = |pair: &[u8]| -> Result<(u32, f64)> {
        let id = u32::from_le_bytes(pair[..4].try_into()?);
        let logprob = f32::from_le_bytes(pair[4..].try_into()?);
        ensure!(id < vocab && logprob.is_finite());
        Ok((id, logprob.into()))
    };
    let (token, logprob) = score(&data[..8])?;
    Ok(Draw {
        token,
        logprob,
        next_offset: u64::from_le_bytes(data[8..16].try_into()?),
        top: data[16..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| score(b))
            .collect::<Result<_>>()?,
    })
}

const CHAIN_BYTES: usize = 1 + crate::dspark::CHAIN_ROWS as usize * (1 + 16 + 20 * 8);

/// Fixed reply for authoritative draws with up to 20 alternatives each.
pub struct ChainReply {
    data: [u8; CHAIN_BYTES],
    len: usize,
}
impl ChainReply {
    pub fn new() -> Self {
        Self {
            data: [0; CHAIN_BYTES],
            len: 1,
        }
    }
    pub fn proposed(&mut self, n: u32) {
        self.data[0] = n as u8;
    }
    pub fn bytes(&self) -> &[u8] {
        &self.data[..self.len]
    }
    pub fn push(
        &mut self,
        draw: &Draw,
        top: impl ExactSizeIterator<Item = (u32, f32)>,
    ) -> Result<()> {
        let size = 16 + 8 * top.len();
        ensure!(top.len() <= 20 && self.len + 1 + size <= self.data.len());
        self.data[self.len] = size as u8;
        let data = &mut self.data[self.len + 1..][..size];
        encode_draw(draw, top, data);
        self.len += size + 1;
        Ok(())
    }
}

pub fn chain_draws(mut bytes: &[u8], vocab: u32, depth: u32) -> Result<Vec<Draw>> {
    let (&proposed, rest) = bytes.split_first().context("missing draft count")?;
    ensure!(u32::from(proposed) <= depth);
    bytes = rest;
    let mut draws = Vec::with_capacity(depth as usize + 1);
    while let Some((&n, rest)) = bytes.split_first() {
        ensure!(draws.len() <= usize::from(proposed) && rest.len() >= n as usize);
        draws.push(draw(&rest[..n as usize], vocab)?);
        bytes = &rest[n as usize..];
    }
    ensure!(!draws.is_empty());
    Ok(draws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::Endpoint;
    #[test]
    fn chain_framing_preserves_rng_and_top_scores() {
        for depth in [6, 15] {
            let mut reply = ChainReply::new();
            reply.proposed(depth);
            for i in 0..=depth {
                let draw = Draw {
                    token: i,
                    logprob: -0.5,
                    next_offset: 100 + u64::from(i),
                    top: vec![],
                };
                reply.push(&draw, (0..20).map(|id| (id, -2.0))).unwrap();
            }
            let bytes = reply.bytes();
            let draws = chain_draws(bytes, 32, depth).unwrap();
            let last = draws.last().unwrap();
            assert_eq!(
                (draws.len(), last.next_offset, last.top.len()),
                (depth as usize + 1, 100 + u64::from(depth), 20)
            );
            assert!(chain_draws(bytes, 32, depth - 1).is_err());
            assert!(chain_draws(&bytes[..bytes.len() - 1], 32, depth).is_err());
        }
    }
    #[test]
    fn full_width_prefill_sample_mask_and_reply() {
        let (mut client, file) = Endpoint::fresh(42).unwrap();
        let mut server = Endpoint::attach(&file, 42).unwrap();
        let ids = [248044u32, 256, 0, 248319];
        client
            .command(1, crate::PREFILL, &encode(&ids), false)
            .unwrap();
        let request = server.receive().unwrap().unwrap();
        assert_eq!(request.data.len(), 4 * ids.len());
        assert_eq!(&request.data[..4], &248044u32.to_le_bytes());
        assert_eq!(decode(&request.data).unwrap(), ids);
        assert!(decode(&request.data[1..]).is_err());
        let mut mask = vec![0; 248320 / 32];
        mask[248044 / 32] = 1 << (248044 % 32);
        let s = SamplerC {
            temperature: 0.75,
            top_p: 1.,
            repetition_penalty: 1.,
            rng_seed: u64::MAX,
            ..Default::default()
        };
        client
            .command(
                1,
                crate::TOKEN,
                &Sample::pack(ids[0], Some(5), &s, &mask).unwrap(),
                false,
            )
            .unwrap();
        let sample = Sample::unpack(&server.receive().unwrap().unwrap().data, 248320).unwrap();
        assert_eq!(sample.input, 248044);
        assert_eq!(sample.page, Some(5));
        assert_eq!(sample.mask, mask);
        assert_eq!(sample.sampler.temperature, s.temperature);
        assert_eq!(sample.sampler.rng_seed, s.rng_seed);
        let output = Draw {
            token: ids[0],
            logprob: -1.,
            next_offset: 1,
            top: vec![(ids[3], -2.)],
        };
        server
            .reply(
                1,
                crate::TOKEN,
                result(&output, &mut [0; 16 + 20 * 8]).unwrap(),
            )
            .unwrap();
        assert_eq!(
            draw(&client.result().unwrap().unwrap().data, 248320).unwrap(),
            output
        );
    }
    #[test]
    fn cached_mask_flag_round_trip_and_rejection() {
        let s = SamplerC {
            temperature: 0.0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            stop_flags: 5,
            ..Default::default()
        };
        let packed = Sample::pack_cached(42, Some(7), &s).unwrap();
        assert_eq!(packed.len(), Sample::HEADER_BYTES);
        assert!(Sample::unpack_with_cache(&packed, 248320, false).is_err());
        let unpacked = Sample::unpack_with_cache(&packed, 248320, true).unwrap();
        assert_eq!(unpacked.input, 42);
        assert_eq!(unpacked.page, Some(7));
        assert!(unpacked.use_cached_mask);
        assert!(unpacked.mask.is_empty());
        assert_eq!(unpacked.sampler.stop_flags, 1);

        let full = Sample::pack(42, Some(7), &s, &[]).unwrap();
        let unpacked_full = Sample::unpack_with_cache(&full, 248320, false).unwrap();
        assert!(!unpacked_full.use_cached_mask);
        assert_eq!(unpacked_full.sampler.stop_flags, 1);

        for bad_flags in [1 | USE_CACHED_MASK_FLAG, 1 << 3, 1 << 30, 8] {
            let bad = SamplerC {
                stop_flags: bad_flags,
                ..s
            };
            assert!(Sample::pack(42, None, &bad, &[]).is_err());
            assert!(Sample::pack_cached(42, None, &bad).is_err());
        }
        let mut corrupted = packed.clone();
        let bad_word = (1u32 << 3) | USE_CACHED_MASK_FLAG;
        corrupted[48..52].copy_from_slice(&bad_word.to_le_bytes());
        assert!(Sample::unpack_with_cache(&corrupted, 248320, true).is_err());
    }
}
