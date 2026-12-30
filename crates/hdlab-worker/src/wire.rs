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

pub const BEGIN_BYTES: usize = 24; // salt, epoch, shared page count, LoRA selection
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
    // @card capability_drafter
    pub fn proposed_count(&self) -> u32 {
        self.data[0].into()
    }
    // @end
    // @card capability_drafter
    pub fn proposed(&mut self, n: u32) {
        self.data[0] = n as u8;
    }
    // @end #[cfg(test)] pub fn proposed(&mut self, n: u32) { self.data[0] = n as u8; }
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

// Vision images live outside the ring. A PREFILL beginning with u32::MAX
// identifies a sealed memfd or named Windows section before the descriptors and IDs.
pub struct ImageSpan {
    pub first_token: u32,
    pub token_count: u32,
    pub grid: [u32; 3],
    pub sha256: [u8; 32],
    pub patches: Vec<u16>,
}
impl ImageSpan {
    pub fn media_tag(&self) -> hdlab_core::state::MediaTag {
        hdlab_core::state::MediaTag {
            first_token: self.first_token,
            token_count: self.token_count,
            grid: self.grid,
            codec: if self.patches.len() == self.token_count as usize * 4 * 1536 {
                2
            } else {
                1
            },
            sha256: self.sha256,
        }
    }
}

// @card capability_vision
#[cfg(windows)]
use crate::win32::MappedRegion;
#[cfg(not(windows))]
use memmap2::Mmap as MappedRegion;
// @end

#[cfg(windows)]
static IMAGE_PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

#[cfg(windows)]
pub(crate) fn set_image_parent(pid: u32) -> Result<()> {
    ensure!(
        pid != 0 && IMAGE_PARENT.set(pid).is_ok(),
        "invalid image parent"
    );
    Ok(())
}

pub(crate) struct Staging {
    #[cfg(target_os = "linux")]
    _file: std::fs::File,
    #[cfg(windows)]
    _section: std::os::windows::io::OwnedHandle,
    header: Vec<u8>,
}
impl Staging {
    #[cfg(any(target_os = "linux", windows))]
    pub fn new(images: &[ImageSpan]) -> Result<Self> {
        ensure!((1..=16).contains(&images.len()));
        let mut header = encode(&[u32::MAX, 0, images.len() as u32, 0]);
        let mut offset = 0u32;
        for (i, img) in images.iter().enumerate() {
            let [t, h, w] = img.grid;
            let len = u32::try_from(std::mem::size_of_val(img.patches.as_slice()))?;
            header.extend(encode(&[
                img.first_token,
                img.token_count,
                t,
                h,
                w,
                i as u32 + 1,
                offset,
                len,
            ]));
            offset = offset.checked_add(len).context("image payload too large")?;
        }
        ensure!((1..=16 * 4096 * 4 * 1536 * 2).contains(&offset));
        #[cfg(target_os = "linux")]
        let (_file, id) = Self::stage_linux(images)?;
        #[cfg(windows)]
        let (_section, id) = crate::win32::stage_images(images, offset)?;
        header[4..8].copy_from_slice(&id.to_le_bytes());
        Ok(Self {
            #[cfg(target_os = "linux")]
            _file,
            #[cfg(windows)]
            _section,
            header,
        })
    }
    #[cfg(target_os = "linux")]
    fn stage_linux(images: &[ImageSpan]) -> Result<(std::fs::File, u32)> {
        use std::{io::Write, os::fd::AsRawFd};
        let mut file = hdlab_sys::files::temporary(c"hdlab-glimmer")?;
        for img in images {
            // SAFETY: native BF16 words are initialized and have no padding.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    img.patches.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(img.patches.as_slice()),
                )
            };
            file.write_all(bytes)?;
        }
        let seals =
            libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        ensure!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } == 0,
            "image seal"
        );
        let id = file.as_raw_fd() as u32;
        Ok((file, id))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn new(_: &[ImageSpan]) -> Result<Self> {
        anyhow::bail!("Image staging requires Linux or Windows")
    }
    pub fn frame(&self, ids: &[u32], swap: bool, cache_base: u32) -> Vec<u8> {
        let mut frame = self.header.clone();
        frame[12..16].copy_from_slice(&(cache_base | (u32::from(swap) << 31)).to_le_bytes());
        frame.extend(encode(ids));
        frame
    }
}
pub(crate) struct Images {
    data: MappedRegion,
    spans: Vec<[u32; 8]>,
    lease: u32,
}
impl Images {
    #[cfg(target_os = "linux")]
    fn map(fd: u32, len: usize) -> Result<MappedRegion> {
        use std::os::fd::AsRawFd;
        let parent = unsafe { libc::getppid() };
        let file = std::fs::File::open(format!("/proc/{parent}/fd/{fd}"))?;
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let required = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW;
        ensure!(seals >= 0 && seals & required == required && file.metadata()?.len() == len as u64);
        // SAFETY: immutable size and contents enforced by kernel seals.
        Ok(unsafe { memmap2::Mmap::map(&file) }?)
    }
    #[cfg(windows)]
    fn map(id: u32, len: usize) -> Result<MappedRegion> {
        MappedRegion::open(
            *IMAGE_PARENT.get().context("missing image parent")?,
            id,
            len,
        )
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    fn map(_: u32, _: usize) -> Result<MappedRegion> {
        anyhow::bail!("unsupported image transport")
    }
    pub fn parse(ids: &mut Vec<u32>) -> Result<Self> {
        ensure!(ids.len() >= 4 && ids[0] == u32::MAX && (1..=16).contains(&ids[2]));
        let end = 4 + ids[2] as usize * 8;
        ensure!(end < ids.len());
        let spans = ids[4..end].as_chunks::<8>().0.to_vec();
        let mut cursor = 0;
        let mut prev = 0;
        for (i, &[start, n, t, h, w, id, off, len]) in spans.iter().enumerate() {
            ensure!(
                start >= prev
                    && (1..=4096).contains(&n)
                    && t == 1
                    && h % 2 == 0
                    && w % 2 == 0
                    && h.checked_mul(w) == Some(4 * n)
                    && id == i as u32 + 1
                    && off == cursor
                    && (len == n * 4 * 1176 * 2 || len == n * 4 * 1536 * 2)
            );
            prev = start.checked_add(n).context("image end")?;
            cursor += len;
        }
        let data = Self::map(ids[1], cursor as usize)?;
        ensure!(cursor as usize == data.len());
        let lease = ids[3];
        ids.drain(..end);
        Ok(Self { data, spans, lease })
    }
    pub fn append<'a>(
        &'a self,
        dst: &mut Vec<hdlab_sys::VisionInput<'a>>,
        slot: u32,
        d: &hdlab_sys::SlotStepDescC,
    ) {
        // @card internal
        let mut delta = 0i64;
        // @end
        for &[start, n, t, h, w, id, off, len] in &self.spans {
            // @card internal
            // Qwen keeps the incoming delta until the last row of the image.
            // Every frame includes earlier grids, even after a prefix restore.
            let qwen = len == n * 4 * 1536 * 2;
            if qwen && d.committed_pos + u64::from(d.row_count) >= u64::from(start + n) {
                delta += i64::from(h.max(w) / 2) - i64::from(n);
            }
            // @end
            let lo = d.committed_pos.max(start.into());
            let hi = (d.committed_pos + u64::from(d.row_count)).min(u64::from(start + n));
            if lo >= hi {
                continue;
            }
            // SAFETY: page aligned mapping, even offsets/lengths bounded in parse.
            let bf16 = unsafe {
                std::slice::from_raw_parts(
                    self.data.as_ptr().add(off as usize).cast::<u16>(),
                    len as usize / 2,
                )
            };
            dst.push(hdlab_sys::VisionInput {
                bf16,
                positions: &[],
                meta: hdlab_sys::VisionSpanC {
                    slot_index: slot,
                    first_row: d.row_start + (lo - d.committed_pos) as u32,
                    token_count: (hi - lo) as u32,
                    grid_t: t,
                    grid_h: h,
                    grid_w: w,
                    encoding: 1,
                    // @card internal
                    hidden: if qwen { 2560 } else { 6656 },
                    // @end hidden: 6656,
                    image_id: u64::from(id),
                    // Qwen uses the lease for the merged row offset.
                    // Glimmer lease tag, occupied-tail bit and optional
                    // one-based first page of the continuation buffer.
                    data: hdlab_sys::BufferC {
                        // @card internal
                        lease: if qwen {
                            lo - u64::from(start)
                        } else {
                            0x474c_4d52_0000_0000 | u64::from(self.lease)
                        },
                        // @end lease: 0x474c_4d52_0000_0000 | u64::from(self.lease),
                        ..Default::default()
                    },
                    // @card internal
                    rope_delta: if qwen {
                        delta
                    } else {
                        (lo - u64::from(start)) as i64
                    },
                    // @end rope_delta: (lo - u64::from(start)) as i64,
                    ..Default::default()
                },
            });
        }
    }
}

#[cfg(all(test, any(target_os = "linux", windows)))]
#[test]
fn sealed_image_prefill() -> Result<()> {
    const KEY: &str = "HDLAB_TEST_IMAGE_FRAME";
    if let Ok(frame) = std::env::var(KEY) {
        #[cfg(windows)]
        set_image_parent(std::env::var("HDLAB_TEST_IMAGE_PARENT")?.parse()?)?;
        let mut words = frame
            .split(',')
            .map(|n| n.parse())
            .collect::<std::result::Result<Vec<u32>, _>>()?;
        let images = Images::parse(&mut words)?;
        // @card internal
        assert_restored_suffix(&images, words == [248056; 2]);
        if words == [248056; 2] {
            return qwen38_partial_and_restored_image_spans(&images);
        }
        // @end assert_restored_suffix(&images);
        assert_eq!(words, [200092; 2]);
        let mut input = Vec::new();
        images.append(
            &mut input,
            2,
            &hdlab_sys::SlotStepDescC {
                committed_pos: 30,
                row_start: 3,
                row_count: 2,
                ..Default::default()
            },
        );
        assert_eq!(input.len(), 1);
        assert_eq!(input[0].meta.first_row, 3);
        assert_eq!(input[0].meta.image_id, 1);
        assert_eq!(input[0].meta.data.lease, 0x474c_4d52_8000_000c);
        assert_eq!(input[0].meta.rope_delta, 20);
        assert_eq!(input[0].meta.token_count, 2);
        assert_eq!(input[0].bf16, [123; 256 * 1176]);
        return Ok(());
    }
    let stage = Staging::new(&[ImageSpan {
        first_token: 10,
        token_count: 64,
        grid: [1, 16, 16],
        sha256: [0; 32],
        patches: vec![123; 256 * 1176],
    }])?;
    let send = |frame: Vec<u8>| -> Result<()> {
        assert!(frame.len() < crate::MAX_BYTES);
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "wire::sealed_image_prefill"])
            .env("HDLAB_TEST_IMAGE_PARENT", std::process::id().to_string())
            .env(
                KEY,
                decode(&frame)?
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .status()?;
        ensure!(status.success());
        Ok(())
    };
    send(stage.frame(&[200092; 2], true, 12))?;
    // @card internal
    let qwen = Staging::new(
        &[(4, [1, 4, 6]), (14, [1, 6, 4])].map(|(first_token, grid)| ImageSpan {
            first_token,
            grid,
            token_count: 6,
            sha256: [0; 32],
            patches: vec![first_token as u16; 6 * 4 * 1536],
        }),
    )?;
    send(qwen.frame(&[248056; 2], false, 0))
    // @end Ok(())
}

// @card internal
#[cfg(all(test, any(target_os = "linux", windows)))]
fn qwen38_partial_and_restored_image_spans(images: &Images) -> Result<()> {
    for (pos, rows, offset, count, delta) in [
        (2, 4, 0, 2, 0),
        (6, 6, 2, 4, -3),
        (14, 3, 0, 3, -3),
        (17, 5, 3, 3, -6),
    ] {
        let mut input = Vec::new();
        images.append(
            &mut input,
            0,
            &hdlab_sys::SlotStepDescC {
                committed_pos: pos,
                row_count: rows,
                ..Default::default()
            },
        );
        assert_eq!(input.len(), 1);
        let m = &input[0].meta;
        assert_eq!((m.encoding, m.hidden, m.grid_t), (1, 2560, 1));
        assert_eq!(
            (m.data.lease, m.token_count, m.rope_delta),
            (offset, count, delta)
        );
        assert_eq!(input[0].bf16.len(), 6 * 4 * 1536);
        assert_eq!(input[0].bf16[0], if pos < 14 { 4 } else { 14 });
    }
    Ok(())
}
// @end

#[cfg(all(test, any(target_os = "linux", windows)))]
// @card internal
fn assert_restored_suffix(images: &Images, qwen: bool) {
    // Compare absolute rows and offsets in a cold frame with the suffix
    // after restoring a partially consumed image. Earlier Qwen grids still
    // contribute to the final position delta.
    let end = if qwen { 22 } else { 76 };
// @end fn assert_restored_suffix(images: &Images) { let end = 76;
    let rows = |start: u64| {
        let mut spans = Vec::new();
        images.append(
            &mut spans,
            0,
            &hdlab_sys::SlotStepDescC {
                committed_pos: start,
                row_count: (end - start) as u32,
                ..Default::default()
            },
        );
        let mut result = Vec::new();
        for span in spans {
            let m = span.meta;
            // @card internal
            let (offset, delta) = if qwen {
                (m.data.lease, m.rope_delta)
            } else {
                (m.rope_delta as u64, 0)
            };
            // @end let (offset, delta) = (m.rope_delta as u64, 0);
            for row in 0..u64::from(m.token_count) {
                result.push((
                    start + u64::from(m.first_row) + row,
                    m.image_id,
                    offset + row,
                    delta,
                    span.bf16[0],
                ));
            }
        }
        result
    };
    let cold = rows(0);
    // @card internal
    let cuts = if qwen { [6, 10, 17] } else { [30, 64, 74] };
    // @end let cuts = [30, 64, 74];
    for cut in cuts {
        let suffix = cold
            .iter()
            .copied()
            .filter(|r| r.0 >= cut)
            .collect::<Vec<_>>();
        assert_eq!(rows(cut), suffix);
    }
}
