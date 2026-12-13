#![forbid(unsafe_code)]

use dst_decoder::decoder::DstDecoder;
use rdsd2pcm::{DsdPcmConverter, DsdPcmOptions};
use symphonia_core::audio::sample::SampleFormat;
use symphonia_core::audio::{
    AsGenericAudioBufferRef, AudioBuffer, AudioMut, AudioSpec, GenericAudioBufferRef,
};
use symphonia_core::codecs::CodecInfo;
use symphonia_core::codecs::audio::{
    AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions, FinalizeResult,
};
use symphonia_core::codecs::registry::{
    CodecRegistry, RegisterableAudioDecoder, SupportedAudioCodec,
};
use symphonia_core::common::FourCc;
use symphonia_core::errors::{
    Error as SymphoniaError, Result as SymphoniaResult, decode_error, unsupported_error,
};
use symphonia_core::packet::PacketRef;
use symphonia_core::support_audio_codec;
use thiserror::Error;

pub const CODEC_ID_DST: AudioCodecId = AudioCodecId::new(FourCc::new(*b"DST "));
pub const DEFAULT_DST_PCM_RATE: u32 = 176_400;

#[derive(Debug, Error)]
#[error("DST-to-DSD decode failed: {message}")]
pub struct DstDecodeError {
    message: String,
    #[source]
    source: anyhow::Error,
}

impl DstDecodeError {
    fn new(source: anyhow::Error) -> Self {
        Self {
            message: source.to_string(),
            source,
        }
    }
}

fn to_symphonia_error<E>(error: E) -> SymphoniaError
where
    E: std::error::Error + Send + Sync + 'static,
{
    // Symphonia's error enum has no arbitrary source-carrying decode
    // variant; `IoError` is its only source-preserving channel.
    SymphoniaError::IoError(std::io::Error::other(error))
}

fn is_supported_sample_rate(sample_rate: usize) -> bool {
    matches!(sample_rate, 2_822_400 | 5_644_800 | 11_289_600)
}

/// Decoder for DST frames into packed channel-interleaved DSD bytes.
pub struct DstDsdDecoder {
    inner: DstDecoder,
    channel_count: usize,
    sample_rate: usize,
}

impl std::fmt::Debug for DstDsdDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DstDsdDecoder")
            .field("channel_count", &self.channel_count)
            .field("sample_rate", &self.sample_rate)
            .finish_non_exhaustive()
    }
}

impl DstDsdDecoder {
    /// Create a DST decoder for one supported DSD sample rate.
    ///
    /// # Errors
    ///
    /// Returns an error if the sample rate is unsupported or the DST
    /// decoder rejects the channel count.
    pub fn new(channel_count: usize, sample_rate: usize) -> Result<Self, DstDecodeError> {
        if !is_supported_sample_rate(sample_rate) {
            return Err(DstDecodeError::new(anyhow::anyhow!(
                "Unsupported sample rate: {sample_rate}"
            )));
        }
        let inner = DstDecoder::new(channel_count, sample_rate).map_err(DstDecodeError::new)?;
        Ok(Self {
            inner,
            channel_count,
            sample_rate,
        })
    }

    #[must_use]
    pub fn channel_count(&self) -> usize {
        self.channel_count
    }

    #[must_use]
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    #[must_use]
    pub fn dsd_frame_bytes(&self) -> usize {
        self.inner.dsd_frame_bytes()
    }

    /// Decode one DST frame into `decoded`.
    ///
    /// # Errors
    ///
    /// Returns an error if the encoded frame or output buffer is invalid.
    pub fn decode_frame(
        &mut self,
        encoded: &[u8],
        decoded: &mut [u8],
    ) -> Result<usize, DstDecodeError> {
        self.inner
            .decode_frame(encoded, decoded)
            .map_err(DstDecodeError::new)
    }
}

pub fn register_decoders(registry: &mut CodecRegistry) {
    registry.register_audio_decoder::<DstAudioDecoder>();
}

/// Symphonia audio decoder for SACD DST packets.
///
/// The decoder first expands DST to packed DSD bytes, then converts those DSD
/// bytes to planar `f32` PCM using rdsd2pcm. Use [`DstDsdDecoder`] directly if
/// a caller needs the preserved DSD byte stream instead of PCM.
pub struct DstAudioDecoder {
    params: AudioCodecParameters,
    decoder: DstDsdDecoder,
    decoded: Vec<u8>,
    pcm_converter: DsdPcmConverter,
    buffer: AudioBuffer<f32>,
}

impl std::fmt::Debug for DstAudioDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DstAudioDecoder")
            .field("params", &self.params)
            .field("decoder", &self.decoder)
            .finish_non_exhaustive()
    }
}

impl DstAudioDecoder {
    /// Create a DST-to-PCM decoder from Symphonia codec parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the codec, channel count, or DST sample rate
    /// is missing or unsupported, or if either decoder cannot initialize.
    pub fn try_new(params: &AudioCodecParameters) -> SymphoniaResult<Self> {
        if params.codec != CODEC_ID_DST {
            return unsupported_error("dst: codec is not DST");
        }

        let channels = params
            .channels
            .clone()
            .ok_or(SymphoniaError::DecodeError("dst: missing channel count"))?;
        let channel_count = channels.count();
        if channel_count == 0 {
            return decode_error("dst: channel count is zero");
        }

        let input_sample_rate = params
            .sample_rate
            .ok_or(SymphoniaError::DecodeError("dst: missing sample rate"))?;
        let Some(output_sample_rate) = output_sample_rate(input_sample_rate) else {
            return unsupported_error("dst: unsupported input sample rate");
        };
        let decoder = DstDsdDecoder::new(channel_count, input_sample_rate as usize)
            .map_err(to_symphonia_error)?;
        let dsd_bytes = vec![0u8; decoder.dsd_frame_bytes()];
        let pcm_converter = DsdPcmConverter::new(DsdPcmOptions {
            input_sample_rate,
            output_sample_rate,
            channels: channel_count,
            ..DsdPcmOptions::sacd(channel_count)
        })
        .map_err(to_symphonia_error)?;
        let capacity = pcm_converter.max_output_frames(dsd_bytes.len());
        let buffer = AudioBuffer::new(AudioSpec::new(output_sample_rate, channels), capacity);

        let mut params = params.clone();
        params.sample_rate = Some(output_sample_rate);
        params.sample_format = Some(SampleFormat::F32);
        params.bits_per_sample = Some(32);
        params.bits_per_coded_sample = Some(1);
        params.max_frames_per_packet = Some(capacity as u64);
        params.frames_per_block = Some(capacity as u64);

        Ok(Self {
            params,
            decoder,
            decoded: dsd_bytes,
            pcm_converter,
            buffer,
        })
    }

    fn decode_inner(&mut self, packet: &PacketRef<'_>) -> SymphoniaResult<()> {
        let written = self
            .decoder
            .decode_frame(packet.data, &mut self.decoded)
            .map_err(to_symphonia_error)?;
        if written % self.decoder.channel_count() != 0 {
            return decode_error("dst: decoded frame is not channel aligned");
        }
        let channel_count = self.pcm_converter.channels();
        let pcm = self
            .pcm_converter
            .convert_interleaved(&self.decoded[..written])
            .map_err(to_symphonia_error)?;

        let frames_per_channel = pcm.first().map_or(0, Vec::len);
        if pcm.len() != channel_count || pcm.iter().any(|source| source.len() != frames_per_channel)
        {
            return decode_error("dst: decoded PCM channel lengths are inconsistent");
        }
        self.buffer.grow_capacity(frames_per_channel);
        self.buffer.resize_uninit(frames_per_channel);

        for (channel, source) in pcm.iter().enumerate() {
            let Some(plane) = self.buffer.plane_mut(channel) else {
                return decode_error("dst: decoded PCM channel plane is missing");
            };
            plane.copy_from_slice(source);
        }

        Ok(())
    }
}

impl AudioDecoder for DstAudioDecoder {
    fn reset(&mut self) {
        self.buffer.clear();
        // Rebuild from the same parameters reset was constructed with, so
        // re-init cannot fail in practice. Build both halves first and only
        // swap them together; if either ever fails, keep the previous pair.
        let channel_count = self.decoder.channel_count();
        let sample_rate = self.decoder.sample_rate();
        let output_sample_rate = self.params.sample_rate.unwrap_or(DEFAULT_DST_PCM_RATE);
        let Ok(input_sample_rate) = u32::try_from(sample_rate) else {
            return;
        };
        let decoder = DstDsdDecoder::new(channel_count, sample_rate);
        let converter = DsdPcmConverter::new(DsdPcmOptions {
            input_sample_rate,
            output_sample_rate,
            channels: channel_count,
            ..DsdPcmOptions::sacd(channel_count)
        });
        if let (Ok(decoder), Ok(converter)) = (decoder, converter) {
            self.decoder = decoder;
            self.pcm_converter = converter;
        }
    }

    fn codec_info(&self) -> &CodecInfo {
        &Self::supported_codecs()
            .iter()
            .find(|desc| desc.id == self.params.codec)
            .unwrap()
            .info
    }

    fn codec_params(&self) -> &AudioCodecParameters {
        &self.params
    }

    fn decode_ref(&mut self, packet: &PacketRef<'_>) -> SymphoniaResult<GenericAudioBufferRef<'_>> {
        if let Err(error) = self.decode_inner(packet) {
            self.buffer.clear();
            return Err(error);
        }
        Ok(self.buffer.as_generic_audio_buffer_ref())
    }

    fn finalize(&mut self) -> FinalizeResult {
        FinalizeResult::default()
    }

    fn last_decoded(&self) -> GenericAudioBufferRef<'_> {
        self.buffer.as_generic_audio_buffer_ref()
    }
}

impl RegisterableAudioDecoder for DstAudioDecoder {
    fn try_registry_new(
        params: &AudioCodecParameters,
        _opts: &AudioDecoderOptions,
    ) -> SymphoniaResult<Box<dyn AudioDecoder>>
    where
        Self: Sized,
    {
        Ok(Box::new(Self::try_new(params)?))
    }

    fn supported_codecs() -> &'static [SupportedAudioCodec] {
        &[support_audio_codec!(
            CODEC_ID_DST,
            "dst",
            "Direct Stream Transfer (DST) to PCM"
        )]
    }
}

/// DST (post-expansion DSD)-to-PCM rate mapping. The DST decoder only
/// supports DSD64, DSD128, and DSD256; each maps to 176.4kHz so one SACD
/// frame always yields 2352 PCM frames. Anything else is unsupported.
fn output_sample_rate(input_sample_rate: u32) -> Option<u32> {
    is_supported_sample_rate(input_sample_rate as usize).then_some(DEFAULT_DST_PCM_RATE)
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use symphonia_core::audio::sample::SampleFormat;
    use symphonia_core::audio::{Audio, Channels, GenericAudioBufferRef};
    use symphonia_core::codecs::audio::{AudioCodecParameters, AudioDecoder, AudioDecoderOptions};
    use symphonia_core::codecs::registry::CodecRegistry;
    use symphonia_core::errors::Error as SymphoniaError;
    use symphonia_core::packet::Packet;
    use symphonia_core::units::{Duration, Timestamp};

    use super::{CODEC_ID_DST, DstAudioDecoder, DstDecodeError, DstDsdDecoder, register_decoders};

    fn dst_params(sample_rate: Option<u32>) -> AudioCodecParameters {
        let mut params = AudioCodecParameters::new();
        params
            .for_codec(CODEC_ID_DST)
            .with_bits_per_sample(1)
            .with_bits_per_coded_sample(1)
            .with_channels(Channels::Discrete(2u16))
            .with_max_frames_per_packet(37_632)
            .with_frames_per_block(37_632);
        if let Some(sample_rate) = sample_rate {
            params.with_sample_rate(sample_rate);
        }
        params
    }

    fn uncompressed_dst_frame() -> Vec<u8> {
        let mut payload = vec![0u8; 1 + 2 * 4704];
        payload[1..].fill(0x69);
        payload
    }

    fn error_chain_contains(error: &SymphoniaError, needle: &str) -> bool {
        let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
        while let Some(err) = current {
            if err.to_string().contains(needle) {
                return true;
            }
            current = err.source();
        }
        false
    }

    #[test]
    fn registry_constructs_dst_decoder() {
        let mut registry = CodecRegistry::new();
        register_decoders(&mut registry);

        let params = dst_params(Some(2_822_400));

        let decoder = registry
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .unwrap();
        assert_eq!(decoder.codec_params().codec, CODEC_ID_DST);
        assert!(matches!(
            decoder.codec_params().sample_format,
            Some(SampleFormat::F32)
        ));
        assert_eq!(decoder.codec_params().sample_rate, Some(176_400));
        assert_eq!(decoder.codec_params().max_frames_per_packet, Some(2352));
        assert_eq!(decoder.codec_params().frames_per_block, Some(2352));
        assert_eq!(decoder.codec_info().short_name, "dst");
    }

    #[test]
    fn dst_decode_error_preserves_source_chain() {
        let Err(err) = DstDsdDecoder::new(0, 2_822_400) else {
            panic!("expected channel-count rejection");
        };
        assert!(
            err.source().is_some(),
            "DstDecodeError must preserve its anyhow source"
        );
        assert_ne!(err.to_string(), "");

        let mut decoder = DstDsdDecoder::new(2, 2_822_400).unwrap();
        let mut out = vec![0u8; decoder.dsd_frame_bytes()];
        let err = decoder.decode_frame(&[], &mut out).unwrap_err();
        assert!(err.source().is_some());
    }

    #[test]
    fn supported_dst_rates_report_one_sacd_frame_of_pcm() {
        for sample_rate in [2_822_400, 5_644_800, 11_289_600] {
            let params = dst_params(Some(sample_rate));
            let decoder = DstAudioDecoder::try_new(&params).unwrap();
            assert_eq!(decoder.codec_params().sample_rate, Some(176_400));
            assert_eq!(decoder.codec_params().max_frames_per_packet, Some(2352));
            assert_eq!(decoder.codec_params().frames_per_block, Some(2352));
        }
    }

    #[test]
    fn rejects_missing_and_unsupported_input_rates() {
        let missing = dst_params(None);
        assert!(matches!(
            DstAudioDecoder::try_new(&missing),
            Err(SymphoniaError::DecodeError("dst: missing sample rate"))
        ));

        for sample_rate in [0, 44_100, 3_072_000, 22_579_200] {
            let params = dst_params(Some(sample_rate));
            assert!(
                matches!(
                    DstAudioDecoder::try_new(&params),
                    Err(SymphoniaError::Unsupported(
                        "dst: unsupported input sample rate"
                    ))
                ),
                "rate {sample_rate} must be rejected as unsupported"
            );
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn dst_dsd_decoder_rejects_wrapped_sample_rate() {
        let wrapped = (1usize << 32) + 2_822_400;
        DstDsdDecoder::new(2, wrapped).unwrap_err();
    }

    #[test]
    fn failed_decode_clears_last_buffer_and_preserves_error_chain() {
        let params = dst_params(Some(2_822_400));
        let mut decoder = DstAudioDecoder::try_new(&params).unwrap();
        let packet = Packet::new(
            1,
            Timestamp::ZERO,
            Duration::new(1),
            uncompressed_dst_frame(),
        );
        let output_ref = decoder.decode_ref(&packet.as_packet_ref()).unwrap();
        let GenericAudioBufferRef::F32(buffer) = output_ref else {
            panic!("expected f32 buffer");
        };
        assert_eq!(buffer.frames(), 2352);

        let mut malformed = uncompressed_dst_frame();
        malformed[0] = 0x01;
        let bad_packet = Packet::new(1, Timestamp::ZERO, Duration::new(1), malformed);
        let Err(err) = decoder.decode_ref(&bad_packet.as_packet_ref()) else {
            panic!("expected decode error");
        };
        let SymphoniaError::IoError(io_error) = &err else {
            panic!("expected source-preserving IoError, got {err:?}");
        };
        let typed = io_error
            .get_ref()
            .and_then(|source| source.downcast_ref::<DstDecodeError>())
            .expect("io error must retain DstDecodeError");
        assert!(typed.source().is_some());
        assert!(error_chain_contains(&err, "stuffing pattern"));

        let GenericAudioBufferRef::F32(buffer) = decoder.last_decoded() else {
            panic!("expected f32 buffer");
        };
        assert_eq!(buffer.frames(), 0);
    }
}
