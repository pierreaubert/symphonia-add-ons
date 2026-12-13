use super::iamf_descriptors::IamfDescriptors;
use super::misc::MAX_PARAMETER_SUBBLOCKS;
use super::misc::bounded_capacity;
use super::obu_type::ObuType;
use super::read::read_bytes;
use super::read::read_i16_be;
use super::read::read_leb128_u32;
use super::read::read_string;
use super::read::read_u8;
use super::read::read_u16_be;
use super::read::read_u32_be;
use super::types::ObuHeader;
use super::types::TemporalUnit;
use crate::error::{IamfError, IamfResult};
use crate::obu::bitreader::BitReader;
use crate::types::{
    AmbisonicsConfig, AmbisonicsMode, AnimationType, AudioElement, AudioElementType, AudioFrameObu,
    ChannelLayer, CodecConfig, CodecId, ElementConfig, ElementMixConfig, IamfChannelLayout,
    LoudnessInfo, MixAnnotation, MixGainConfig, MixPresentation, ParameterBlock,
    ParameterBlockSpec, ParameterData, ParameterDataKind, ParameterDefinition, ParameterSubblock,
    ReconGainLayout, ReconLayerGains, ScalableChannelConfig, SubMix, SubMixLayout,
};
use std::collections::HashMap;
use std::hash::BuildHasher;

/// MPEG-4 `samplingFrequencyIndex` values 0 through 12, in Hz. Indices
/// 13 and 14 are reserved; 15 introduces an explicit rate and is not
/// allowed for IAMF AAC decoder configurations.
const AAC_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

/// Sample rates allowed in an IAMF LPCM `decoder_config`.
const LPCM_SAMPLE_RATES: [u32; 5] = [96_000, 48_000, 44_100, 32_000, 16_000];

/// Reject bytes that remain after parsing a complete structured payload.
///
/// OBU payload lengths are exact. Silently accepting a tail can hide a
/// size-accounting error and make a later parser interpret the same bytes
/// as a different structure.
fn ensure_consumed(data: &[u8], pos: usize, context: &str) -> IamfResult<()> {
    if pos == data.len() {
        Ok(())
    } else {
        Err(IamfError::ParseError(format!(
            "{context} has {} trailing byte(s)",
            data.len().saturating_sub(pos)
        )))
    }
}

/// Parse an OBU header from a byte stream.
/// Returns the header and the header size in bytes, so the full OBU spans
/// `header_size + header.payload_size` bytes.
///
/// Per IAMF v1.0 section 3.2, `obu_size` counts every byte after the size
/// field itself, including the trimming and extension header fields. The
/// returned `payload_size` excludes those fields.
///
/// # Errors
/// Returns `IamfError::EndOfStream` for empty input, or an error if the
/// OBU type is reserved, a length field is truncated, the trimming or
/// extension fields overrun `obu_size`, or the declared OBU exceeds the
/// available data.
pub fn parse_obu_header(data: &[u8]) -> IamfResult<(ObuHeader, usize)> {
    if data.is_empty() {
        return Err(IamfError::EndOfStream);
    }

    let mut pos = 0;
    let first_byte = read_u8(data, &mut pos)?;

    let obu_type_val = (first_byte >> 3) & 0x1F;
    let obu_type = ObuType::from_u8(obu_type_val)?;
    let redundant_copy = (first_byte >> 2) & 1 != 0;
    let trimming_status = (first_byte >> 1) & 1 != 0;
    let extension_flag = first_byte & 1 != 0;

    let obu_size = read_leb128_u32(data, &mut pos)? as usize;
    let body_end = pos
        .checked_add(obu_size)
        .ok_or_else(|| IamfError::ParseError("obu_size overflow".into()))?;
    if body_end > data.len() {
        return Err(IamfError::TruncatedObu {
            expected: body_end,
            available: data.len(),
        });
    }
    // Trimming and extension fields live inside `obu_size`; bound their
    // parsing to this OBU so they cannot borrow bytes from the next one.
    let body = &data[..body_end];

    let mut trim_end = 0u32;
    let mut trim_start = 0u32;

    if trimming_status {
        trim_end = read_leb128_u32(body, &mut pos)?;
        trim_start = read_leb128_u32(body, &mut pos)?;
    }

    if extension_flag {
        let ext_size = read_leb128_u32(body, &mut pos)? as usize;
        pos = pos
            .checked_add(ext_size)
            .filter(|&end| end <= body_end)
            .ok_or_else(|| IamfError::ParseError("extension header exceeds obu_size".into()))?;
    }

    let header_size = pos;
    let payload_size = body_end - header_size;

    Ok((
        ObuHeader {
            obu_type,
            redundant_copy,
            trimming_status,
            extension_flag,
            payload_size,
            trim_start,
            trim_end,
        },
        header_size,
    ))
}

/// Parse sequence header OBU payload.
///
/// # Errors
/// Returns `IamfError::InvalidMagic` if the payload does not start with
/// `iamf`, or `IamfError::ParseError` if it is shorter than 6 bytes.
pub fn parse_sequence_header(data: &[u8]) -> IamfResult<(u8, u8)> {
    let mut pos = 0;
    let ia_code = read_u32_be(data, &mut pos)?;
    if ia_code != u32::from_be_bytes(*b"iamf") {
        return Err(IamfError::InvalidMagic);
    }
    let primary_profile = read_u8(data, &mut pos)?;
    let additional_profile = read_u8(data, &mut pos)?;
    ensure_consumed(data, pos, "sequence header")?;
    Ok((primary_profile, additional_profile))
}

/// Parse `codec_config` OBU payload.
///
/// # Errors
/// Returns an error if the payload is truncated, the codec ID is unknown,
/// or a length field is implausible.
///
/// # Panics
/// Panics if the 4-byte codec ID cannot convert to an array, which cannot
/// happen because `read_bytes` guarantees the requested length.
pub fn parse_codec_config(data: &[u8]) -> IamfResult<CodecConfig> {
    let mut pos = 0;
    let codec_config_id = read_leb128_u32(data, &mut pos)?;

    let codec_id_bytes: [u8; 4] = read_bytes(data, &mut pos, 4)?.try_into().unwrap();
    let codec_id = CodecId::from_bytes(codec_id_bytes).ok_or_else(|| {
        IamfError::UnsupportedCodec(String::from_utf8_lossy(&codec_id_bytes).to_string())
    })?;

    let num_samples_per_frame = read_leb128_u32(data, &mut pos)?;
    let audio_roll_distance = read_i16_be(data, &mut pos)?;

    // Parse the codec-specific decoder configuration. FLAC retains only
    // its STREAMINFO block for the substream decoder. AAC retains its
    // complete AudioSpecificConfig, and LPCM retains all six bytes so
    // downstream code can recover the byte-order flag.
    let decoder_config_start = pos;
    let (sample_rate, bit_depth, decoder_config) = match codec_id {
        CodecId::Opus => parse_opus_decoder_config(data, &mut pos)?,
        CodecId::Flac => parse_flac_decoder_config(&data[pos..])?,
        CodecId::AacLc => parse_aac_decoder_config(&data[pos..])?,
        CodecId::Lpcm => parse_lpcm_decoder_config(data, &mut pos, decoder_config_start)?,
    };

    Ok(CodecConfig {
        codec_config_id,
        codec_id,
        num_samples_per_frame,
        audio_roll_distance,
        sample_rate,
        bit_depth,
        decoder_config,
    })
}

fn parse_opus_decoder_config(data: &[u8], pos: &mut usize) -> IamfResult<(u32, u16, Vec<u8>)> {
    // Fixed OpusHead suffix: version(1), output_channel_count(1),
    // pre_skip(2), input_sample_rate(4), output_gain(2), and
    // mapping_family(1). IAMF requires mapping family 0, which has no
    // channel-mapping table after these fields.
    let _version = read_u8(data, pos)?;
    let _ch_count = read_u8(data, pos)?;
    let _pre_skip = read_u16_be(data, pos)?;
    let _input_sample_rate = read_u32_be(data, pos)?;
    let _output_gain = read_i16_be(data, pos)?;
    let mapping_family = read_u8(data, pos)?;
    if mapping_family != 0 {
        return Err(IamfError::ParseError(format!(
            "unsupported Opus mapping family {mapping_family}"
        )));
    }
    ensure_consumed(data, *pos, "Opus decoder config")?;
    // Opus decoders output at 48 kHz; the OpusHead rate describes the
    // original input, not the decoded IAMF stream. Opus also has no
    // codec-defined integer bit depth (0 = unknown).
    Ok((48_000, 0, Vec::new()))
}

fn parse_aac_decoder_config(asc: &[u8]) -> IamfResult<(u32, u16, Vec<u8>)> {
    let mut reader = BitReader::new(asc);
    let audio_object_type = reader.read_bits(5)?;
    if audio_object_type == 31 {
        let _audio_object_type_extension = reader.read_bits(6)?;
    }
    let sampling_frequency_index = reader.read_bits(4)? as usize;
    let sample_rate = AAC_SAMPLE_RATES
        .get(sampling_frequency_index)
        .copied()
        .ok_or_else(|| {
            IamfError::ParseError(format!(
                "invalid AAC sampling frequency index {sampling_frequency_index}"
            ))
        })?;
    // Confirm the generic AudioSpecificConfig prefix is complete.
    let _channel_configuration = reader.read_bits(4)?;
    // AAC has no codec-defined integer bit depth (0 = unknown).
    Ok((sample_rate, 0, asc.to_vec()))
}

fn parse_lpcm_decoder_config(
    data: &[u8],
    pos: &mut usize,
    decoder_config_start: usize,
) -> IamfResult<(u32, u16, Vec<u8>)> {
    // sample_format_flags(1), sample_size(1), sample_rate(4). Only the
    // low flag bit is defined: 0 = big-endian, 1 = little-endian.
    let format_flags = read_u8(data, pos)?;
    if format_flags > 1 {
        return Err(IamfError::ParseError(format!(
            "invalid LPCM sample format flags {format_flags:#04x}"
        )));
    }
    let sample_size = read_u8(data, pos)?;
    if !matches!(sample_size, 16 | 24 | 32) {
        return Err(IamfError::ParseError(format!(
            "invalid LPCM sample size {sample_size}"
        )));
    }
    let sample_rate = read_u32_be(data, pos)?;
    if !LPCM_SAMPLE_RATES.contains(&sample_rate) {
        return Err(IamfError::ParseError(format!(
            "invalid LPCM sample rate {sample_rate}"
        )));
    }
    ensure_consumed(data, *pos, "LPCM decoder config")?;
    Ok((
        sample_rate,
        u16::from(sample_size),
        data[decoder_config_start..*pos].to_vec(),
    ))
}

fn parse_flac_decoder_config(raw: &[u8]) -> IamfResult<(u32, u16, Vec<u8>)> {
    // Metadata blocks each have a 4-byte header: last-block flag, 7-bit
    // type, and 24-bit length. STREAMINFO must be the first block and is
    // exactly 34 bytes.
    let mut streaminfo: Option<&[u8]> = None;
    let mut cursor = 0usize;
    let mut first_block = true;
    loop {
        let header = raw
            .get(cursor..cursor + 4)
            .ok_or_else(|| IamfError::ParseError("truncated FLAC metadata block header".into()))?;
        let last = header[0] & 0x80 != 0;
        let block_type = header[0] & 0x7F;
        let len = ((u32::from(header[1]) << 16)
            | (u32::from(header[2]) << 8)
            | u32::from(header[3])) as usize;
        let payload_start = cursor + 4;
        let payload_end = payload_start
            .checked_add(len)
            .ok_or_else(|| IamfError::ParseError("FLAC metadata block length overflow".into()))?;
        if payload_end > raw.len() {
            return Err(IamfError::ParseError(
                "truncated FLAC metadata block".into(),
            ));
        }
        if first_block && block_type != 0 {
            return Err(IamfError::ParseError(
                "FLAC decoder config must start with STREAMINFO".into(),
            ));
        }
        if block_type == 0 {
            if len != 34 {
                return Err(IamfError::ParseError(format!(
                    "FLAC STREAMINFO length {len} != 34"
                )));
            }
            if streaminfo
                .replace(&raw[payload_start..payload_end])
                .is_some()
            {
                return Err(IamfError::ParseError(
                    "duplicate FLAC STREAMINFO block".into(),
                ));
            }
        }
        first_block = false;
        cursor = payload_end;
        if last {
            break;
        }
    }
    ensure_consumed(raw, cursor, "FLAC decoder config")?;
    let streaminfo = streaminfo
        .ok_or_else(|| IamfError::ParseError("FLAC decoder config has no STREAMINFO".into()))?;
    let sample_rate = (u32::from(streaminfo[10]) << 12)
        | (u32::from(streaminfo[11]) << 4)
        | (u32::from(streaminfo[12]) >> 4);
    if sample_rate == 0 {
        return Err(IamfError::ParseError(
            "FLAC STREAMINFO sample rate is zero".into(),
        ));
    }
    let bps_minus_one = (u16::from(streaminfo[12] & 0x01) << 4) | (u16::from(streaminfo[13]) >> 4);
    let bit_depth = bps_minus_one + 1;
    if !(4..=32).contains(&bit_depth) {
        return Err(IamfError::ParseError(format!(
            "invalid FLAC bit depth {bit_depth}"
        )));
    }
    Ok((sample_rate, bit_depth, streaminfo.to_vec()))
}

/// Parse `audio_element` OBU payload.
///
/// # Errors
/// Returns an error if the payload is truncated, declares an unknown
/// element or parameter type, or carries an implausible bounded count.
pub fn parse_audio_element(data: &[u8]) -> IamfResult<AudioElement> {
    let mut pos = 0;
    let audio_element_id = read_leb128_u32(data, &mut pos)?;

    // type byte: audio_element_type (3 bits) + reserved (5 bits) — per IAMF
    // §3.6.2. We use the bit reader so reserved bits are skipped explicitly
    // rather than incidentally trimmed by a `>> 6` shift.
    let type_byte_slice = read_bytes(data, &mut pos, 1)?;
    let element_type_val = {
        let mut br = BitReader::new(type_byte_slice);
        br.read_bits_u8(3)?
    };
    let element_type = match element_type_val {
        0 => AudioElementType::Channel,
        1 => AudioElementType::Scene,
        other => return Err(IamfError::UnsupportedElementType(other)),
    };

    let codec_config_id = read_leb128_u32(data, &mut pos)?;
    let num_substreams = read_leb128_u32(data, &mut pos)?;

    let cap = bounded_capacity(num_substreams, data.len().saturating_sub(pos))?;
    let mut substream_ids = Vec::with_capacity(cap);
    for _ in 0..num_substreams {
        substream_ids.push(read_leb128_u32(data, &mut pos)?);
    }

    // Parse num_parameters and parameter definitions
    let num_parameters = read_leb128_u32(data, &mut pos)?;
    let cap = bounded_capacity(num_parameters, data.len().saturating_sub(pos))?;
    let mut parameter_definitions = Vec::with_capacity(cap);
    for _ in 0..num_parameters {
        // parameter_definition_type is leb128 per IAMF §3.6.4. We dispatch on
        // it later when parsing parameter blocks.
        let pdt_raw = read_leb128_u32(data, &mut pos)?;
        let parameter_kind = ParameterDataKind::from_u32(pdt_raw).ok_or_else(|| {
            IamfError::ParseError(format!("Unknown parameter_definition_type: {pdt_raw}"))
        })?;
        let parameter_id = read_leb128_u32(data, &mut pos)?;
        let parameter_rate = read_leb128_u32(data, &mut pos)?;
        let mode_byte = read_u8(data, &mut pos)?;
        let param_definition_mode = (mode_byte >> 7) & 1 != 0;
        let mut duration = 0;
        let mut constant_subblock_duration = 0;
        let mut subblock_durations = Vec::new();
        if !param_definition_mode {
            duration = read_leb128_u32(data, &mut pos)?;
            constant_subblock_duration = read_leb128_u32(data, &mut pos)?;
            if constant_subblock_duration == 0 {
                let num_subblocks = read_leb128_u32(data, &mut pos)?;
                let cap = bounded_capacity(num_subblocks, data.len().saturating_sub(pos))?;
                subblock_durations.reserve(cap);
                let mut used = 0u32;
                for _ in 0..cap.saturating_sub(1) {
                    let subblock_dur = read_leb128_u32(data, &mut pos)?;
                    used = used.saturating_add(subblock_dur);
                    subblock_durations.push(subblock_dur);
                }
                if cap > 0 {
                    subblock_durations.push(duration.saturating_sub(used));
                }
            }
        }
        // Demixing definitions carry DefaultDemixingInfoParameterData:
        // the default dmixp_mode byte (3 bits + 5 reserved) plus the
        // default_w nibble (4 bits + 4 reserved).
        let (default_dmixp_mode, default_w) = if parameter_kind == ParameterDataKind::DemixingInfo {
            let mode_byte = read_bytes(data, &mut pos, 1)?;
            let mut br = BitReader::new(mode_byte);
            let mode = br.read_bits_u8(3)?;
            let w_byte = read_bytes(data, &mut pos, 1)?;
            let mut br = BitReader::new(w_byte);
            let w = br.read_bits_u8(4)?;
            (Some(mode), Some(w))
        } else {
            (None, None)
        };
        parameter_definitions.push(ParameterDefinition {
            parameter_id,
            parameter_rate,
            param_definition_mode,
            duration,
            constant_subblock_duration,
            subblock_durations,
            parameter_kind,
            default_dmixp_mode,
            default_w,
        });
    }

    // Parse element-specific config
    let element_config = match element_type {
        AudioElementType::Channel => {
            let config = parse_scalable_channel_config(data, &mut pos)?;
            ElementConfig::Channel(config)
        }
        AudioElementType::Scene => {
            let config = parse_ambisonics_config(data, &mut pos)?;
            ElementConfig::Scene(config)
        }
    };
    ensure_consumed(data, pos, "audio element")?;

    Ok(AudioElement {
        audio_element_id,
        element_type,
        codec_config_id,
        num_substreams,
        substream_ids,
        element_config,
        parameter_definitions,
    })
}

fn parse_scalable_channel_config(
    data: &[u8],
    pos: &mut usize,
) -> IamfResult<ScalableChannelConfig> {
    // First byte: num_layers (3 bits) + reserved (5 bits)
    let header_byte = read_bytes(data, pos, 1)?;
    let num_layers = {
        let mut br = BitReader::new(header_byte);
        let n = br.read_bits_u8(3)?;
        // Remaining 5 reserved bits intentionally ignored.
        n
    };

    let mut layers = Vec::with_capacity(num_layers as usize);
    for _ in 0..num_layers {
        // Per-layer header (16 bits total):
        //   loudspeaker_layout (4) + output_gain_is_present (1)
        //   + recon_gain_is_present (1) + reserved (2)
        //   + substream_count (8) + coupled_substream_count (8)
        let layer_bytes = read_bytes(data, pos, 3)?;
        let mut br = BitReader::new(layer_bytes);
        let layout_idx = br.read_bits_u8(4)?;
        let loudspeaker_layout = IamfChannelLayout::from_layout_index(layout_idx)
            .ok_or_else(|| IamfError::ParseError(format!("Unknown layout index: {layout_idx}")))?;
        let output_gain_is_present = br.read_bool()?;
        let recon_gain_is_present = br.read_bool()?;
        br.skip_bits(2)?; // reserved
        let substream_count = br.read_bits_u8(8)?;
        let coupled_substream_count = br.read_bits_u8(8)?;

        let (output_gain_flags, output_gain_db) = if output_gain_is_present {
            // output_gain_flags (6 bits per-channel mask) + reserved (2)
            // + output_gain (i16 Q7.8)
            let og_bytes = read_bytes(data, pos, 3)?;
            let mut br = BitReader::new(og_bytes);
            let flags = br.read_bits_u8(6)?;
            br.skip_bits(2)?;
            let raw_bits = br.read_bits(16)?;
            let gain_bits = u16::try_from(raw_bits).map_err(|error| {
                IamfError::ParseError(format!("output_gain {raw_bits} exceeds 16 bits: {error}"))
            })?;
            let raw = i16::from_be_bytes(gain_bits.to_be_bytes());
            (flags, f32::from(raw) / 256.0)
        } else {
            (0, 0.0)
        };

        layers.push(ChannelLayer {
            loudspeaker_layout,
            output_gain_is_present,
            recon_gain_is_present,
            substream_count,
            coupled_substream_count,
            output_gain_flags,
            output_gain_db,
        });
    }

    Ok(ScalableChannelConfig { num_layers, layers })
}

fn parse_ambisonics_config(data: &[u8], pos: &mut usize) -> IamfResult<AmbisonicsConfig> {
    // ambisonics_mode is uleb128: 0 = mono, 1 = projection.
    let mode_val = read_leb128_u32(data, pos)?;
    let ambisonics_mode = match mode_val {
        0 => AmbisonicsMode::Mono,
        1 => AmbisonicsMode::Projection,
        _ => {
            return Err(IamfError::ParseError(format!(
                "Unknown ambisonics mode: {mode_val}"
            )));
        }
    };

    // Mono and projection configs differ: mono carries a per-channel
    // mapping and no coupled count; projection carries a demixing matrix
    // and no mapping.
    let output_channel_count = read_u8(data, pos)?;
    let substream_count = read_u8(data, pos)?;

    if ambisonics_mode == AmbisonicsMode::Mono {
        let mapping_len = output_channel_count as usize;
        if mapping_len > data.len().saturating_sub(*pos) {
            return Err(IamfError::ParseError(format!(
                "ambisonics mapping length {mapping_len} > remaining bytes"
            )));
        }
        let mut channel_mapping = Vec::with_capacity(mapping_len);
        for _ in 0..output_channel_count {
            channel_mapping.push(read_u8(data, pos)?);
        }
        return Ok(AmbisonicsConfig {
            ambisonics_mode,
            output_channel_count,
            substream_count,
            coupled_substream_count: 0,
            channel_mapping,
            demixing_matrix: Vec::new(),
        });
    }

    let coupled_substream_count = read_u8(data, pos)?;
    if coupled_substream_count > substream_count {
        return Err(IamfError::ParseError(format!(
            "ambisonics coupled count {coupled_substream_count} > substream count {substream_count}"
        )));
    }
    let coupled = coupled_substream_count as usize;
    let uncoupled = (substream_count as usize).saturating_sub(coupled);
    let substream_channels = coupled * 2 + uncoupled;
    let matrix_size = output_channel_count as usize * substream_channels;
    if matrix_size.saturating_mul(2) > data.len().saturating_sub(*pos) {
        return Err(IamfError::ParseError(format!(
            "ambisonics matrix size {matrix_size} exceeds remaining bytes"
        )));
    }
    let mut demixing_matrix = Vec::with_capacity(matrix_size);
    for _ in 0..matrix_size {
        let val = read_i16_be(data, pos)?;
        demixing_matrix.push(f32::from(val) / 32768.0); // Q15 to float
    }

    Ok(AmbisonicsConfig {
        ambisonics_mode,
        output_channel_count,
        substream_count,
        coupled_substream_count,
        channel_mapping: Vec::new(),
        demixing_matrix,
    })
}

/// Read the language tags, then the per-language labels, of a mix
/// presentation annotation block.
fn parse_mix_annotations(
    data: &[u8],
    pos: &mut usize,
    count_label: u32,
) -> IamfResult<Vec<MixAnnotation>> {
    let cap = bounded_capacity(count_label, data.len().saturating_sub(*pos))?;
    let mut languages = Vec::with_capacity(cap);
    for _ in 0..count_label {
        languages.push(read_string(data, pos));
    }
    let mut annotations = Vec::with_capacity(cap);
    for language in languages {
        let label = read_string(data, pos);
        annotations.push(MixAnnotation { language, label });
    }
    Ok(annotations)
}

/// Parse `mix_presentation` OBU payload.
///
/// # Errors
/// Returns an error if the payload is truncated or carries an unknown
/// mix layout type or an implausible bounded count.
pub fn parse_mix_presentation(data: &[u8]) -> IamfResult<MixPresentation> {
    let mut pos = 0;
    let mix_presentation_id = read_leb128_u32(data, &mut pos)?;

    let count_label = read_leb128_u32(data, &mut pos)?;
    let annotations = parse_mix_annotations(data, &mut pos, count_label)?;

    let num_sub_mixes = read_leb128_u32(data, &mut pos)?;
    let cap = bounded_capacity(num_sub_mixes, data.len().saturating_sub(pos))?;
    let mut sub_mixes = Vec::with_capacity(cap);
    let mut parameter_definitions = Vec::new();

    for _ in 0..num_sub_mixes {
        let num_audio_elements = read_leb128_u32(data, &mut pos)?;
        let cap = bounded_capacity(num_audio_elements, data.len().saturating_sub(pos))?;
        let mut element_mix_configs = Vec::with_capacity(cap);

        for _ in 0..num_audio_elements {
            let audio_element_id = read_leb128_u32(data, &mut pos)?;

            // Element annotations (skip for now)
            for _ in 0..count_label {
                let _label = read_string(data, &mut pos);
            }

            // rendering_config
            let _headphones_rendering_mode_byte = read_u8(data, &mut pos)?;
            let rendering_config_extension_size = read_leb128_u32(data, &mut pos)?;
            let _ = bounded_capacity(
                rendering_config_extension_size,
                data.len().saturating_sub(pos),
            )?;
            pos += rendering_config_extension_size as usize;

            // element mix gain
            let (mix_gain, mix_gain_def) = parse_mix_gain_config(data, &mut pos)?;
            parameter_definitions.push(mix_gain_def);

            element_mix_configs.push(ElementMixConfig {
                audio_element_id,
                mix_gain,
            });
        }

        // output mix gain
        let (output_mix_gain, output_mix_gain_def) = parse_mix_gain_config(data, &mut pos)?;
        parameter_definitions.push(output_mix_gain_def);

        // v1.1 loudness layouts: a count followed by one Layout +
        // loudness pair each. The Layout is a 2-bit type (0/1 reserved,
        // 2 = BS.2051 sound system, 3 = binaural) plus variant bits.
        let num_layouts = read_leb128_u32(data, &mut pos)?;
        let cap = bounded_capacity(num_layouts, data.len().saturating_sub(pos))?;
        let mut layouts = Vec::with_capacity(cap);
        for _ in 0..num_layouts {
            let layout_bytes = read_bytes(data, &mut pos, 1)?;
            let mut br = BitReader::new(layout_bytes);
            let layout_type = br.read_bits_u8(2)?;
            let layout = match layout_type {
                2 => {
                    let sound_system = br.read_bits_u8(4)?;
                    br.skip_bits(2)?; // reserved
                    // Unknown BS.2051 systems are accepted but dropped:
                    // only renderable layouts drive output, and an
                    // all-unknown list falls back to stereo below.
                    let Some(layout) = IamfChannelLayout::from_sound_system(sound_system) else {
                        let _loudness = parse_loudness_info(data, &mut pos)?;
                        continue;
                    };
                    layout
                }
                3 => {
                    br.skip_bits(6)?; // reserved
                    IamfChannelLayout::Binaural
                }
                t => {
                    return Err(IamfError::ParseError(format!(
                        "Unknown mix layout type: {t}"
                    )));
                }
            };
            let loudness = parse_loudness_info(data, &mut pos)?;
            layouts.push(SubMixLayout { layout, loudness });
        }

        // Render target and reported loudness follow the first layout;
        // an empty list (spec-invalid) or an all-unknown one falls back
        // to stereo like the reference decoder does.
        let (output_layout, loudness) = layouts.first().map_or(
            (
                IamfChannelLayout::Stereo,
                LoudnessInfo {
                    info_type: 0,
                    integrated_loudness: 0.0,
                    digital_peak: 0.0,
                    true_peak: None,
                },
            ),
            |l| (l.layout, l.loudness.clone()),
        );

        sub_mixes.push(SubMix {
            num_audio_elements,
            element_mix_configs,
            output_mix_gain,
            layouts,
            output_layout,
            loudness,
        });
    }
    ensure_consumed(data, pos, "mix presentation")?;

    Ok(MixPresentation {
        mix_presentation_id,
        annotations,
        sub_mixes,
        parameter_definitions,
    })
}

fn parse_mix_gain_config(
    data: &[u8],
    pos: &mut usize,
) -> IamfResult<(MixGainConfig, ParameterDefinition)> {
    let parameter_id = read_leb128_u32(data, pos)?;
    let parameter_rate = read_leb128_u32(data, pos)?;
    let mode_byte = read_u8(data, pos)?;
    let param_definition_mode = (mode_byte >> 7) & 1 != 0;
    let mut duration = 0;
    let mut constant_subblock_duration = 0;
    let mut subblock_durations = Vec::new();
    if !param_definition_mode {
        duration = read_leb128_u32(data, pos)?;
        constant_subblock_duration = read_leb128_u32(data, pos)?;
        if constant_subblock_duration == 0 {
            let num_subblocks = read_leb128_u32(data, pos)?;
            let cap = bounded_capacity(num_subblocks, data.len().saturating_sub(*pos))?;
            subblock_durations.reserve(cap);
            let mut used = 0u32;
            for _ in 0..cap.saturating_sub(1) {
                let dur = read_leb128_u32(data, pos)?;
                used = used.saturating_add(dur);
                subblock_durations.push(dur);
            }
            if cap > 0 {
                subblock_durations.push(duration.saturating_sub(used));
            }
        }
    }
    let gain_raw = read_i16_be(data, pos)?;
    let default_mix_gain_db = f32::from(gain_raw) / 256.0; // Q7.8

    Ok((
        MixGainConfig {
            parameter_id,
            default_mix_gain_db,
        },
        ParameterDefinition {
            parameter_id,
            parameter_rate,
            param_definition_mode,
            duration,
            constant_subblock_duration,
            subblock_durations,
            parameter_kind: ParameterDataKind::MixGain,
            default_dmixp_mode: None,
            default_w: None,
        },
    ))
}

fn parse_loudness_info(data: &[u8], pos: &mut usize) -> IamfResult<LoudnessInfo> {
    let info_type = read_u8(data, pos)?;
    let integrated_raw = read_i16_be(data, pos)?;
    let peak_raw = read_i16_be(data, pos)?;

    let integrated_loudness = f32::from(integrated_raw) / 256.0; // Q7.8
    let digital_peak = f32::from(peak_raw) / 256.0;

    let true_peak = if info_type & 1 != 0 {
        let tp_raw = read_i16_be(data, pos)?;
        Some(f32::from(tp_raw) / 256.0)
    } else {
        None
    };

    // Skip anchored loudness if present (info_type bit 1)
    if info_type & 2 != 0 {
        let num_anchored = read_u8(data, pos)?;
        for _ in 0..num_anchored {
            let _anchor_element = read_u8(data, pos)?;
            let _anchored_loudness = read_i16_be(data, pos)?;
        }
    }

    // Skip layout extension if present (info_type bit 2)
    if info_type & 4 != 0 {
        let ext_size = read_leb128_u32(data, pos)?;
        let _ = bounded_capacity(ext_size, data.len().saturating_sub(*pos))?;
        *pos += ext_size as usize;
    }

    Ok(LoudnessInfo {
        info_type,
        integrated_loudness,
        digital_peak,
        true_peak,
    })
}

/// Parse a `parameter_block` OBU payload using full descriptor specs.
///
/// `specs` maps `parameter_id` to its descriptor definition, including
/// `param_definition_mode == 0` timing inherited from descriptors.
/// Parameter ids that aren't in the map fall back to `MixGain`
/// (mix-presentation parameters live outside the `audio_element` kind
/// map and are always `MixGain` in v1.1.0).
///
/// On a typed match the payload is parsed with the spec-correct shape:
/// `DemixingInfo` → `dmixp_mode (3 bits) + reserved (5)`, `ReconGain` → per-layer
/// `recon_gain_flags` bitmask plus one u8 gain per set bit, sized by the
/// owning audio element's layer flags (`recon_layouts`).
///
/// # Errors
/// Returns an error if the payload is truncated, a `ReconGain` parameter
/// has no descriptor layout, its flags exceed the 12 defined channel bits,
/// or a subblock count is implausible.
pub fn parse_parameter_block_with_specs<S1: BuildHasher, S2: BuildHasher>(
    data: &[u8],
    specs: &HashMap<u32, ParameterBlockSpec, S1>,
    recon_layouts: &HashMap<u32, ReconGainLayout, S2>,
) -> IamfResult<ParameterBlock> {
    let mut pos = 0;
    let parameter_id = read_leb128_u32(data, &mut pos)?;

    let spec = specs.get(&parameter_id);
    let mode_zero = spec.is_some_and(|s| !s.param_definition_mode);
    let kind = spec.map_or(ParameterDataKind::MixGain, |s| s.parameter_kind);

    let (duration, constant_subblock_duration, num_subblocks, preset_durations): (
        u32,
        u32,
        u32,
        Option<&[u32]>,
    ) = if let Some(s) = spec.filter(|s| !s.param_definition_mode) {
        let num_sb = if s.constant_subblock_duration == 0 {
            u32::try_from(s.subblock_durations.len()).unwrap_or(u32::MAX)
        } else if s.duration > 0 {
            s.duration.div_ceil(s.constant_subblock_duration)
        } else {
            1
        };
        (
            s.duration,
            s.constant_subblock_duration,
            num_sb,
            (s.constant_subblock_duration == 0).then_some(s.subblock_durations.as_slice()),
        )
    } else {
        let duration = read_leb128_u32(data, &mut pos)?;
        let constant_subblock_duration = read_leb128_u32(data, &mut pos)?;
        let num_subblocks = if constant_subblock_duration == 0 {
            read_leb128_u32(data, &mut pos)?
        } else if constant_subblock_duration > 0 && duration > 0 {
            duration.div_ceil(constant_subblock_duration)
        } else {
            1
        };
        (duration, constant_subblock_duration, num_subblocks, None)
    };

    // Bound the number of subblocks to prevent unbounded allocation and
    // iteration. Subblock durations sum to `duration` and each spans at
    // least one tick, so a count above `duration` is impossible; the
    // absolute ceiling additionally stops zero-byte ReconGain subblocks
    // (all layers absent), which the remaining-bytes cap cannot bound.
    if num_subblocks > MAX_PARAMETER_SUBBLOCKS || num_subblocks > duration.max(1) {
        return Err(IamfError::ParseError(format!(
            "Refusing num_subblocks {num_subblocks} for duration {duration} \
             (max {MAX_PARAMETER_SUBBLOCKS})"
        )));
    }
    let recon_all_absent = kind == ParameterDataKind::ReconGain
        && recon_layouts
            .get(&parameter_id)
            .is_none_or(|layout| layout.layers_present.iter().all(|present| !present));
    let cap_n = if recon_all_absent {
        num_subblocks as usize
    } else {
        bounded_capacity(num_subblocks, data.len().saturating_sub(pos))?
    };
    let mut subblocks = Vec::with_capacity(cap_n);
    for i in 0..num_subblocks {
        let subblock_duration = if let Some(durs) = preset_durations {
            durs.get(i as usize).copied().unwrap_or(0)
        } else if constant_subblock_duration != 0 {
            constant_subblock_duration
        } else if !mode_zero && i + 1 < num_subblocks {
            read_leb128_u32(data, &mut pos)?
        } else {
            let used = subblocks.iter().fold(0u32, |used, sb: &ParameterSubblock| {
                used.saturating_add(sb.subblock_duration)
            });
            duration.saturating_sub(used)
        };

        let param_data = match kind {
            ParameterDataKind::MixGain => parse_mix_gain_payload(data, &mut pos)?,
            ParameterDataKind::DemixingInfo => {
                // dmixp_mode (3 bits) + reserved (5 bits)
                let byte = read_bytes(data, &mut pos, 1)?;
                let mut br = BitReader::new(byte);
                let dmixp_mode = br.read_bits_u8(3)?;
                ParameterData::DemixingInfo { dmixp_mode }
            }
            ParameterDataKind::ReconGain => {
                parse_recon_gain_payload(data, &mut pos, parameter_id, recon_layouts)?
            }
        };

        subblocks.push(ParameterSubblock {
            subblock_duration,
            param_data,
        });
    }
    ensure_consumed(data, pos, "parameter block")?;

    Ok(ParameterBlock {
        parameter_id,
        duration,
        constant_subblock_duration,
        subblocks,
    })
}

/// Parse a `parameter_block` OBU payload using a kind-only lookup.
///
/// Each known parameter is treated as `param_definition_mode == 1`, so
/// block timing is read from the payload; use
/// [`parse_parameter_block_with_specs`] when descriptor timing matters.
///
/// # Errors
/// Returns an error if the payload is truncated, a `ReconGain` parameter
/// has no descriptor layout, its flags exceed the 12 defined channel bits,
/// or a subblock count is implausible.
pub fn parse_parameter_block_with_kind<S: BuildHasher>(
    data: &[u8],
    kind_lookup: &HashMap<u32, ParameterDataKind, S>,
    recon_layouts: &HashMap<u32, ReconGainLayout, S>,
) -> IamfResult<ParameterBlock> {
    let specs: HashMap<u32, ParameterBlockSpec> = kind_lookup
        .iter()
        .map(|(&id, &kind)| {
            (
                id,
                ParameterBlockSpec {
                    parameter_kind: kind,
                    param_definition_mode: true,
                    duration: 0,
                    constant_subblock_duration: 0,
                    subblock_durations: Vec::new(),
                },
            )
        })
        .collect();
    parse_parameter_block_with_specs(data, &specs, recon_layouts)
}

/// Backwards-compatible wrapper: every parameter is decoded as `MixGain`.
/// Prefer `parse_parameter_block_with_kind` whenever descriptors are
/// available.
///
/// # Errors
/// Returns an error if the payload is truncated or a subblock count is
/// implausible.
pub fn parse_parameter_block(data: &[u8]) -> IamfResult<ParameterBlock> {
    let empty = HashMap::new();
    let no_recon = HashMap::new();
    parse_parameter_block_with_kind(data, &empty, &no_recon)
}

/// Parse one `ReconGain` subblock payload per v1.1.0 §3.8.3.
///
/// For each of the owning element's layers with `recon_gain_is_present`, the
/// payload carries a leb128 `recon_gain_flags` bitmask (only the 12 defined
/// channel bits b0..b11 are valid) followed by one u8 gain per set bit, in
/// bit order. Each gain byte maps to linear gain as `byte / 255`.
/// Layers without the present flag consume no bytes.
fn parse_recon_gain_payload<S: BuildHasher>(
    data: &[u8],
    pos: &mut usize,
    parameter_id: u32,
    recon_layouts: &HashMap<u32, ReconGainLayout, S>,
) -> IamfResult<ParameterData> {
    let layout = recon_layouts.get(&parameter_id).ok_or_else(|| {
        IamfError::ParseError(format!(
            "ReconGain parameter {parameter_id} has no descriptor layout"
        ))
    })?;
    let mut layers = Vec::with_capacity(layout.num_layers as usize);
    for layer in 0..layout.num_layers as usize {
        let present = layout.layers_present.get(layer).copied().unwrap_or(false);
        if !present {
            layers.push(None);
            continue;
        }
        let flags = read_leb128_u32(data, pos)?;
        if flags > 0xFFF {
            return Err(IamfError::ParseError(format!(
                "ReconGain flags {flags:#x} exceed the 12 defined channel bits"
            )));
        }
        let count = flags.count_ones() as usize;
        let bytes = read_bytes(data, pos, count)?;
        layers.push(Some(ReconLayerGains {
            flags,
            gains: bytes.iter().map(|byte| f32::from(*byte) / 255.0).collect(),
        }));
    }
    Ok(ParameterData::ReconGain { layers })
}

fn parse_mix_gain_payload(data: &[u8], pos: &mut usize) -> IamfResult<ParameterData> {
    let animation_byte = read_u8(data, pos)?;
    let animation_type =
        AnimationType::from_u8(animation_byte & 0x07).unwrap_or(AnimationType::Step);

    let start_raw = read_i16_be(data, pos)?;
    let start_point_value = f32::from(start_raw) / 256.0;

    let (end_point_value, control_point_value, control_point_relative_time) = match animation_type {
        AnimationType::Step => (start_point_value, 0.0, 0.0),
        AnimationType::Linear => {
            let end_raw = read_i16_be(data, pos)?;
            (f32::from(end_raw) / 256.0, 0.0, 0.0)
        }
        AnimationType::Bezier => {
            let end_raw = read_i16_be(data, pos)?;
            let ctrl_raw = read_i16_be(data, pos)?;
            let ctrl_time_raw = read_u8(data, pos)?;
            (
                f32::from(end_raw) / 256.0,
                f32::from(ctrl_raw) / 256.0,
                f32::from(ctrl_time_raw) / 255.0,
            )
        }
    };

    Ok(ParameterData::MixGain {
        animation_type,
        start_point_value,
        end_point_value,
        control_point_value,
        control_point_relative_time,
    })
}

/// Parse all descriptor OBUs from the beginning of an IAMF stream.
/// Returns the descriptors and the byte offset where temporal units begin.
///
/// # Errors
/// Returns `IamfError::InvalidMagic` if no sequence header precedes the
/// temporal units, or an error if any descriptor payload is malformed.
pub fn parse_descriptors(data: &[u8]) -> IamfResult<(IamfDescriptors, usize)> {
    let mut pos = 0;
    let mut primary_profile = 0u8;
    let mut additional_profile = 0u8;
    let mut codec_configs = Vec::new();
    let mut audio_elements = Vec::new();
    let mut mix_presentations = Vec::new();
    let mut found_header = false;

    while pos < data.len() {
        let remaining = &data[pos..];
        let (header, header_size) = match parse_obu_header(remaining) {
            Ok(h) => h,
            Err(IamfError::EndOfStream) => break,
            Err(e) => return Err(e),
        };

        let payload_start = pos + header_size;
        let payload_end = payload_start + header.payload_size;
        if payload_end > data.len() {
            return Err(IamfError::TruncatedObu {
                expected: payload_end,
                available: data.len(),
            });
        }
        let payload = &data[payload_start..payload_end];

        match header.obu_type {
            ObuType::SequenceHeader => {
                let (pp, ap) = parse_sequence_header(payload)?;
                primary_profile = pp;
                additional_profile = ap;
                found_header = true;
            }
            ObuType::CodecConfig => {
                codec_configs.push(parse_codec_config(payload)?);
            }
            ObuType::AudioElement => {
                audio_elements.push(parse_audio_element(payload)?);
            }
            ObuType::MixPresentation => {
                mix_presentations.push(parse_mix_presentation(payload)?);
            }
            ObuType::TemporalDelimiter
            | ObuType::AudioFrame
            | ObuType::AudioFrameId(_)
            | ObuType::ParameterBlock => {
                // Reached temporal unit section — stop descriptor parsing
                break;
            }
        }

        pos = payload_end;
    }

    if !found_header {
        return Err(IamfError::InvalidMagic);
    }

    Ok((
        IamfDescriptors {
            primary_profile,
            additional_profile,
            codec_configs,
            audio_elements,
            mix_presentations,
        },
        pos,
    ))
}

/// Parse a single temporal unit starting at the given offset.
/// Returns the temporal unit and the byte offset after it.
///
/// `parameter_kinds` dispatches parameter-block payloads by kind. Build it
/// from descriptors via [`IamfDescriptors::parameter_kinds`]; an empty map
/// degrades to MixGain-only parsing. `recon_layouts` sizes `ReconGain`
/// payloads; build it via [`IamfDescriptors::recon_layouts`].
///
/// # Errors
/// Returns `IamfError::EndOfStream` if no audio frames remain, or an
/// error if an OBU header is malformed.
/// Parse a single temporal unit using full descriptor parameter specs
/// (supporting both `param_definition_mode == 0` and `param_definition_mode == 1`).
///
/// # Errors
/// Returns `IamfError::EndOfStream` if no audio frames remain, or an
/// error if an OBU header is malformed.
pub fn parse_temporal_unit_with_specs<S1: BuildHasher, S2: BuildHasher>(
    data: &[u8],
    parameter_specs: &HashMap<u32, ParameterBlockSpec, S1>,
    recon_layouts: &HashMap<u32, ReconGainLayout, S2>,
) -> IamfResult<(TemporalUnit, usize)> {
    let mut pos = 0;
    let mut parameter_blocks = Vec::new();
    let mut audio_frames = Vec::new();
    let mut first_obu = true;

    while pos < data.len() {
        let remaining = &data[pos..];
        let (header, header_size) = match parse_obu_header(remaining) {
            Ok(h) => h,
            Err(IamfError::EndOfStream) => break,
            Err(e) => return Err(e),
        };

        // A temporal delimiter marks the start of a new temporal unit
        if header.obu_type == ObuType::TemporalDelimiter {
            if first_obu {
                // This is our delimiter — consume it and continue
                pos += header_size + header.payload_size;
                first_obu = false;
                continue;
            }
            // Next temporal unit's delimiter — stop
            break;
        }
        first_obu = false;

        let payload_start = pos + header_size;
        let payload_end = payload_start + header.payload_size;
        if payload_end > data.len() {
            break;
        }
        let payload = &data[payload_start..payload_end];

        match header.obu_type {
            ObuType::ParameterBlock => {
                parameter_blocks.push(parse_parameter_block_with_specs(
                    payload,
                    parameter_specs,
                    recon_layouts,
                )?);
            }
            ObuType::AudioFrame => {
                let mut frame_pos = 0;
                let substream_id = read_leb128_u32(payload, &mut frame_pos)?;
                audio_frames.push(AudioFrameObu {
                    substream_id,
                    samples_to_trim_start: header.trim_start,
                    samples_to_trim_end: header.trim_end,
                    payload: payload[frame_pos..].to_vec(),
                });
            }
            ObuType::AudioFrameId(id) => {
                audio_frames.push(AudioFrameObu {
                    substream_id: u32::from(id),
                    samples_to_trim_start: header.trim_start,
                    samples_to_trim_end: header.trim_end,
                    payload: payload.to_vec(),
                });
            }
            _ => {
                // Skip descriptor OBUs that appear in temporal units (redundant copies)
            }
        }

        pos = payload_end;
    }

    if audio_frames.is_empty() && pos >= data.len() {
        return Err(IamfError::EndOfStream);
    }

    Ok((
        TemporalUnit {
            parameter_blocks,
            audio_frames,
        },
        pos,
    ))
}

/// Parse a single temporal unit using kind-only parameter hints.
///
/// Each known parameter is treated as `param_definition_mode == 1`; use
/// [`parse_temporal_unit_with_specs`] when descriptor timing matters.
///
/// # Errors
/// Returns `IamfError::EndOfStream` if no audio frames remain, or an
/// error if an OBU header or a parameter block is malformed.
pub fn parse_temporal_unit_with_kinds<S: BuildHasher>(
    data: &[u8],
    parameter_kinds: &HashMap<u32, ParameterDataKind, S>,
    recon_layouts: &HashMap<u32, ReconGainLayout, S>,
) -> IamfResult<(TemporalUnit, usize)> {
    let specs: HashMap<u32, ParameterBlockSpec> = parameter_kinds
        .iter()
        .map(|(&id, &kind)| {
            (
                id,
                ParameterBlockSpec {
                    parameter_kind: kind,
                    param_definition_mode: true,
                    duration: 0,
                    constant_subblock_duration: 0,
                    subblock_durations: Vec::new(),
                },
            )
        })
        .collect();
    parse_temporal_unit_with_specs(data, &specs, recon_layouts)
}

/// Legacy wrapper: parse a temporal unit with no parameter-kind hints.
///
/// # Errors
/// Returns `IamfError::EndOfStream` if no audio frames remain, or an
/// error if an OBU header is malformed.
pub fn parse_temporal_unit(data: &[u8]) -> IamfResult<(TemporalUnit, usize)> {
    let empty: HashMap<u32, ParameterDataKind> = HashMap::new();
    let no_recon: HashMap<u32, ReconGainLayout> = HashMap::new();
    parse_temporal_unit_with_kinds(data, &empty, &no_recon)
}
