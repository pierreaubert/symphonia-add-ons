#![forbid(unsafe_code)]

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

pub const CODEC_ID_DSD: AudioCodecId = AudioCodecId::new(FourCc::new(*b"DSD "));
pub const DEFAULT_DSD64_PCM_RATE: u32 = 176_400;

#[derive(Debug, Error)]
#[error("DSD-to-PCM decode failed: {message}")]
pub struct DsdDecodeError {
    message: String,
    #[source]
    source: rdsd2pcm::DsdPcmError,
}

impl DsdDecodeError {
    fn new(source: rdsd2pcm::DsdPcmError) -> Self {
        Self {
            message: source.to_string(),
            source,
        }
    }
}

fn to_symphonia_error(error: DsdDecodeError) -> SymphoniaError {
    // Symphonia's error enum has no arbitrary source-carrying decode
    // variant; `IoError` is its only source-preserving channel.
    SymphoniaError::IoError(std::io::Error::other(error))
}

fn output_frames_for_coded_frames(
    coded_frames: u64,
    input_sample_rate: u32,
    output_sample_rate: u32,
) -> u64 {
    // DSD samples travel eight bits to a byte, so conversion is charged
    // for whole interleaved bytes even for a non-multiple-of-eight count.
    let coded_bits = u128::from(coded_frames.div_ceil(8)) * 8;
    let scaled = coded_bits * u128::from(output_sample_rate);
    let frames = scaled.div_ceil(u128::from(input_sample_rate));
    u64::try_from(frames).unwrap_or(u64::MAX)
}

pub fn register_decoders(registry: &mut CodecRegistry) {
    registry.register_audio_decoder::<DsdPcmAudioDecoder>();
}

pub struct DsdPcmAudioDecoder {
    params: AudioCodecParameters,
    converter: DsdPcmConverter,
    buffer: AudioBuffer<f32>,
}

impl std::fmt::Debug for DsdPcmAudioDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DsdPcmAudioDecoder")
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl DsdPcmAudioDecoder {
    /// Create a DSD-to-PCM decoder from Symphonia codec parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the codec, channel count, or DSD sample rate
    /// is missing or unsupported, or if the converter cannot initialize.
    pub fn try_new(params: &AudioCodecParameters) -> SymphoniaResult<Self> {
        if params.codec != CODEC_ID_DSD {
            return unsupported_error("dsd: codec is not DSD");
        }

        let channels = params
            .channels
            .clone()
            .ok_or(SymphoniaError::DecodeError("dsd: missing channel count"))?;
        let channel_count = channels.count();
        if channel_count == 0 {
            return decode_error("dsd: channel count is zero");
        }

        let input_sample_rate = params
            .sample_rate
            .ok_or(SymphoniaError::DecodeError("dsd: missing sample rate"))?;
        let Some(output_sample_rate) = output_sample_rate(input_sample_rate) else {
            return unsupported_error("dsd: unsupported input sample rate");
        };
        let converter = DsdPcmConverter::new(DsdPcmOptions {
            input_sample_rate,
            output_sample_rate,
            channels: channel_count,
            ..DsdPcmOptions::sacd(channel_count)
        })
        .map_err(DsdDecodeError::new)
        .map_err(to_symphonia_error)?;

        // Symphonia frame counts are DSD sample-frames at the input rate,
        // not packed bytes. Size the reusable buffer for one SACD frame
        // (1/75 second) without trusting an advertised maximum, then let
        // decode grow it for larger packets if a demuxer produces them.
        let sacd_coded_frames = input_sample_rate / 75;
        let sacd_interleaved_bytes = (sacd_coded_frames as usize / 8) * channel_count;
        let capacity = converter.max_output_frames(sacd_interleaved_bytes);
        let buffer = AudioBuffer::new(AudioSpec::new(output_sample_rate, channels), capacity);

        let coded_max_frames = params
            .max_frames_per_packet
            .unwrap_or(u64::from(sacd_coded_frames));
        let coded_frames_per_block = params
            .frames_per_block
            .or(params.max_frames_per_packet)
            .unwrap_or(u64::from(sacd_coded_frames));
        let mut params = params.clone();
        params.sample_rate = Some(output_sample_rate);
        params.sample_format = Some(SampleFormat::F32);
        params.bits_per_sample = Some(32);
        params.bits_per_coded_sample = Some(1);
        params.max_frames_per_packet = Some(output_frames_for_coded_frames(
            coded_max_frames,
            input_sample_rate,
            output_sample_rate,
        ));
        params.frames_per_block = Some(output_frames_for_coded_frames(
            coded_frames_per_block,
            input_sample_rate,
            output_sample_rate,
        ));

        Ok(Self {
            params,
            converter,
            buffer,
        })
    }

    fn decode_inner(&mut self, packet: &PacketRef<'_>) -> SymphoniaResult<()> {
        let channel_count = self.converter.channels();
        let pcm = self
            .converter
            .convert_interleaved(packet.data)
            .map_err(DsdDecodeError::new)
            .map_err(to_symphonia_error)?;
        let frames = pcm.first().map_or(0, Vec::len);
        if pcm.len() != channel_count || pcm.iter().any(|source| source.len() != frames) {
            return decode_error("dsd: decoded channel lengths are inconsistent");
        }

        self.buffer.grow_capacity(frames);
        self.buffer.resize_uninit(frames);

        for (channel, source) in pcm.iter().enumerate() {
            let Some(plane) = self.buffer.plane_mut(channel) else {
                return decode_error("dsd: decoded channel plane is missing");
            };
            plane.copy_from_slice(source);
        }

        Ok(())
    }
}

impl AudioDecoder for DsdPcmAudioDecoder {
    fn reset(&mut self) {
        self.buffer.clear();
        if let Ok(converter) = DsdPcmConverter::new(DsdPcmOptions {
            input_sample_rate: self.converter.input_sample_rate(),
            output_sample_rate: self.converter.output_sample_rate(),
            channels: self.converter.channels(),
            ..DsdPcmOptions::sacd(self.converter.channels())
        }) {
            self.converter = converter;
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

impl RegisterableAudioDecoder for DsdPcmAudioDecoder {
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
            CODEC_ID_DSD,
            "dsd",
            "Direct Stream Digital (DSD) to PCM"
        )]
    }
}

/// DSD-to-PCM rate mapping (output = DSD input decimated to the filter's
/// supported PCM grid):
///
/// | input     | output  | decim |
/// |-----------|---------|-------|
/// | DSD64     | 176.4k  | /16   |
/// | DSD128    | 176.4k  | /32   |
/// | DSD256    | 176.4k  | /64   |
/// | DSD512    | 352.8k  | /64   |
/// | other     | -       | (unsupported) |
fn output_sample_rate(input_sample_rate: u32) -> Option<u32> {
    match input_sample_rate {
        2_822_400 | 5_644_800 | 11_289_600 => Some(DEFAULT_DSD64_PCM_RATE),
        22_579_200 => Some(352_800),
        _ => None,
    }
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

    use super::{CODEC_ID_DSD, DsdDecodeError, DsdPcmAudioDecoder, register_decoders};

    fn sacd_params(sample_rate: Option<u32>, coded_frames: Option<u64>) -> AudioCodecParameters {
        let mut params = AudioCodecParameters::new();
        params
            .for_codec(CODEC_ID_DSD)
            .with_bits_per_sample(1)
            .with_bits_per_coded_sample(1)
            .with_channels(Channels::Discrete(2u16));
        if let Some(sample_rate) = sample_rate {
            params.with_sample_rate(sample_rate);
        }
        if let Some(coded_frames) = coded_frames {
            params
                .with_max_frames_per_packet(coded_frames)
                .with_frames_per_block(coded_frames);
        }
        params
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
    fn registry_constructs_dsd_decoder() {
        let mut registry = CodecRegistry::new();
        register_decoders(&mut registry);

        let params = sacd_params(Some(2_822_400), Some(37_632));

        let decoder = registry
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .unwrap();
        assert_eq!(decoder.codec_params().codec, CODEC_ID_DSD);
        assert_eq!(decoder.codec_params().sample_rate, Some(176_400));
        assert_eq!(decoder.codec_params().max_frames_per_packet, Some(2352));
        assert_eq!(decoder.codec_params().frames_per_block, Some(2352));
        assert!(matches!(
            decoder.codec_params().sample_format,
            Some(SampleFormat::F32)
        ));
    }

    #[test]
    fn dsd_decode_error_preserves_source_chain() {
        let err = DsdDecodeError::new(rdsd2pcm::DsdPcmError::InvalidChannelCount);
        assert!(err.source().is_some());
        assert!(err.to_string().contains("DSD-to-PCM"));
    }

    #[test]
    fn decodes_sacd_frame_to_f32_pcm() {
        let params = sacd_params(Some(2_822_400), Some(37_632));
        let mut decoder = DsdPcmAudioDecoder::try_new(&params).unwrap();
        let data = vec![0x69; 2 * 4704];
        let packet = Packet::new(1, Timestamp::ZERO, Duration::new(1), data);
        let output_ref = decoder.decode_ref(&packet.as_packet_ref()).unwrap();
        let GenericAudioBufferRef::F32(buffer) = output_ref else {
            panic!("expected f32 buffer");
        };
        assert_eq!(buffer.spec().rate(), 176_400);
        assert_eq!(buffer.frames(), 2352);
        assert_eq!(buffer.spec().channels().count(), 2);
    }

    #[test]
    fn supported_rates_report_one_sacd_frame_of_pcm() {
        for (input_rate, coded_frames, output_rate, output_frames) in [
            (2_822_400, 37_632, 176_400, 2352),
            (5_644_800, 75_264, 176_400, 2352),
            (11_289_600, 150_528, 176_400, 2352),
            (22_579_200, 301_056, 352_800, 4704),
        ] {
            let params = sacd_params(Some(input_rate), Some(coded_frames));
            let decoder = DsdPcmAudioDecoder::try_new(&params).unwrap();
            assert_eq!(decoder.codec_params().sample_rate, Some(output_rate));
            assert_eq!(
                decoder.codec_params().max_frames_per_packet,
                Some(output_frames)
            );
            assert_eq!(decoder.codec_params().frames_per_block, Some(output_frames));
        }
    }

    #[test]
    fn rejects_missing_and_unsupported_input_rates() {
        let missing = sacd_params(None, Some(37_632));
        assert!(matches!(
            DsdPcmAudioDecoder::try_new(&missing),
            Err(SymphoniaError::DecodeError("dsd: missing sample rate"))
        ));

        for sample_rate in [0, 44_100, 3_072_000, 45_158_400] {
            let params = sacd_params(Some(sample_rate), Some(37_632));
            assert!(
                matches!(
                    DsdPcmAudioDecoder::try_new(&params),
                    Err(SymphoniaError::Unsupported(
                        "dsd: unsupported input sample rate"
                    ))
                ),
                "rate {sample_rate} must be rejected as unsupported"
            );
        }
    }

    #[test]
    fn huge_coded_frame_count_does_not_overflow() {
        let params = sacd_params(Some(2_822_400), Some(u64::MAX));
        let decoder = DsdPcmAudioDecoder::try_new(&params).unwrap();
        assert_eq!(decoder.codec_params().max_frames_per_packet, Some(1 << 60));
    }

    #[test]
    fn failed_decode_clears_last_buffer_and_preserves_error_chain() {
        let params = sacd_params(Some(2_822_400), Some(37_632));
        let mut decoder = DsdPcmAudioDecoder::try_new(&params).unwrap();
        let packet = Packet::new(1, Timestamp::ZERO, Duration::new(1), vec![0x69; 2 * 4704]);
        decoder.decode_ref(&packet.as_packet_ref()).unwrap();
        let GenericAudioBufferRef::F32(buffer) = decoder.last_decoded() else {
            panic!("expected f32 buffer");
        };
        assert_eq!(buffer.frames(), 2352);

        let bad_packet = Packet::new(1, Timestamp::ZERO, Duration::new(1), vec![0x69; 3]);
        let Err(err) = decoder.decode_ref(&bad_packet.as_packet_ref()) else {
            panic!("expected decode error");
        };
        let SymphoniaError::IoError(io_error) = &err else {
            panic!("expected source-preserving IoError, got {err:?}");
        };
        let typed = io_error
            .get_ref()
            .and_then(|source| source.downcast_ref::<DsdDecodeError>())
            .expect("io error must retain DsdDecodeError");
        assert!(typed.source().is_some());
        assert!(error_chain_contains(&err, "channel aligned"));

        let GenericAudioBufferRef::F32(buffer) = decoder.last_decoded() else {
            panic!("expected f32 buffer");
        };
        assert_eq!(buffer.frames(), 0);
    }
}
