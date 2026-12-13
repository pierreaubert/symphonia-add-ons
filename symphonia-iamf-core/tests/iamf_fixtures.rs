//! Real-fixture regression tests for OBU framing.
//!
//! Oracle values (OBU counts, audio-frame counts, trim values) come from
//! walking the committed `tests/data/*.iamf` files under the IAMF v1.0
//! `obu_size` semantics: `obu_size` counts every byte after the size field,
//! including the trimming and extension header fields.

use symphonia_iamf_core::error::IamfError;
use symphonia_iamf_core::obu::parser::{
    ObuType, parse_descriptors, parse_obu_header, parse_temporal_unit,
};

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    total_obus: usize,
    audio_frames: usize,
    /// `(trim_end, trim_start)` of every trimming-flagged OBU, in order.
    trims: &'static [(u32, u32)],
    codec_configs: usize,
    audio_elements: usize,
    mix_presentations: usize,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "noise_1024samp_5p1_opus",
        bytes: include_bytes!("data/noise_1024samp_5p1_opus.iamf"),
        total_obus: 12,
        audio_frames: 8,
        trims: &[
            (0, 312),
            (0, 312),
            (0, 312),
            (0, 312),
            (584, 0),
            (584, 0),
            (584, 0),
            (584, 0),
        ],
        codec_configs: 1,
        audio_elements: 1,
        mix_presentations: 1,
    },
    Fixture {
        name: "noise_1024samp_stereo_flac",
        bytes: include_bytes!("data/noise_1024samp_stereo_flac.iamf"),
        total_obus: 5,
        audio_frames: 1,
        trims: &[],
        codec_configs: 1,
        audio_elements: 1,
        mix_presentations: 1,
    },
    Fixture {
        name: "noise_3s_stereo_opus",
        bytes: include_bytes!("data/noise_3s_stereo_opus.iamf"),
        total_obus: 91,
        audio_frames: 87,
        trims: &[(0, 120), (96, 0)],
        codec_configs: 1,
        audio_elements: 1,
        mix_presentations: 1,
    },
    Fixture {
        name: "tones_100ms_3OA_stereo_opus",
        bytes: include_bytes!("data/tones_100ms_3OA_stereo_opus.iamf"),
        total_obus: 35,
        audio_frames: 30,
        trims: &[
            (0, 312),
            (0, 312),
            (0, 312),
            (0, 312),
            (0, 312),
            (648, 0),
            (648, 0),
            (648, 0),
            (648, 0),
            (648, 0),
        ],
        codec_configs: 1,
        audio_elements: 2,
        mix_presentations: 1,
    },
    Fixture {
        name: "tones_256samp_5p1_pcm",
        bytes: include_bytes!("data/tones_256samp_5p1_pcm.iamf"),
        total_obus: 8,
        audio_frames: 4,
        trims: &[],
        codec_configs: 1,
        audio_elements: 1,
        mix_presentations: 1,
    },
];

#[test]
fn obu_walk_reaches_clean_eof_on_all_fixtures() {
    for fixture in FIXTURES {
        let mut pos = 0;
        let mut total = 0;
        let mut audio_frames = 0;
        let mut trims = Vec::new();
        while pos < fixture.bytes.len() {
            let (header, header_size) = parse_obu_header(&fixture.bytes[pos..])
                .unwrap_or_else(|e| panic!("{}: OBU at {pos} must parse: {e}", fixture.name));
            total += 1;
            if matches!(
                header.obu_type,
                ObuType::AudioFrame | ObuType::AudioFrameId(_)
            ) {
                audio_frames += 1;
            }
            if header.trimming_status {
                trims.push((header.trim_end, header.trim_start));
            }
            pos += header_size + header.payload_size;
        }
        assert_eq!(
            pos,
            fixture.bytes.len(),
            "{}: walk must end at EOF",
            fixture.name
        );
        assert_eq!(total, fixture.total_obus, "{}: OBU count", fixture.name);
        assert_eq!(
            audio_frames, fixture.audio_frames,
            "{}: frame count",
            fixture.name
        );
        assert_eq!(trims, fixture.trims, "{}: trim values", fixture.name);
    }
}

#[test]
fn descriptors_and_temporal_units_parse_all_fixtures() {
    for fixture in FIXTURES {
        let (descriptors, mut pos) = parse_descriptors(fixture.bytes)
            .unwrap_or_else(|e| panic!("{}: descriptors must parse: {e}", fixture.name));
        assert_eq!(
            descriptors.codec_configs.len(),
            fixture.codec_configs,
            "{}: codec configs",
            fixture.name
        );
        assert_eq!(
            descriptors.audio_elements.len(),
            fixture.audio_elements,
            "{}: audio elements",
            fixture.name
        );
        assert_eq!(
            descriptors.mix_presentations.len(),
            fixture.mix_presentations,
            "{}: mix presentations",
            fixture.name
        );

        let mut frames = 0;
        while pos < fixture.bytes.len() {
            match parse_temporal_unit(&fixture.bytes[pos..]) {
                Ok((unit, consumed)) => {
                    assert!(consumed > 0, "{}: temporal unit must advance", fixture.name);
                    frames += unit.audio_frames.len();
                    pos += consumed;
                }
                Err(IamfError::EndOfStream) => break,
                Err(e) => panic!("{}: temporal unit at {pos} must parse: {e}", fixture.name),
            }
        }
        assert_eq!(
            frames, fixture.audio_frames,
            "{}: decoded frames",
            fixture.name
        );
    }
}

#[test]
fn trimming_fields_are_inside_obu_size() {
    // Type byte 0x2A: AudioFrame, trimming_status=1. obu_size=6 covers the
    // two trim bytes plus the 4-byte payload (IAMF v1.0 section 3.2).
    let data = [0x2A, 6, 2, 1, 0xAA, 0xBB, 0xCC, 0xDD];
    let (header, header_size) = parse_obu_header(&data).expect("trimmed OBU parses");
    assert_eq!(header.trim_end, 2);
    assert_eq!(header.trim_start, 1);
    assert_eq!(header.payload_size, 4);
    assert_eq!(header_size, 4);
    assert_eq!(header_size + header.payload_size, data.len());
}

#[test]
fn extension_fields_are_inside_obu_size() {
    // Type byte 0xF9: SequenceHeader, extension_flag=1. obu_size=9 covers
    // extension_header_size(1) + extension bytes(2) + payload(6).
    let data = [0xF9, 9, 2, 0xAB, 0xCD, b'i', b'a', b'm', b'f', 0, 0];
    let (header, header_size) = parse_obu_header(&data).expect("extended OBU parses");
    assert_eq!(header.payload_size, 6);
    assert_eq!(header_size, 5);
    assert_eq!(header_size + header.payload_size, data.len());
}

#[test]
fn trimming_fields_overrunning_obu_size_are_rejected() {
    // obu_size=1 cannot hold both trimming leb128 fields; the parser must
    // not borrow bytes from the following OBU.
    let data = [0x2A, 1, 2, 1, 0xAA, 0xBB];
    parse_obu_header(&data).unwrap_err();
}
