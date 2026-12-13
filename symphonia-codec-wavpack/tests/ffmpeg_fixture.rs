//! End-to-end decode of a file produced by an independent encoder.
//!
//! `data/ramp_noise_stereo_ffmpeg.wv` was encoded with `ffmpeg`'s `WavPack`
//! encoder from a synthetic stereo s16 WAV (lossless round-trip verified
//! with `ffmpeg` itself at generation time). The expected samples below
//! re-derive that WAV's samples; segments cover a ramp, silence, a
//! square wave at near-full scale, and hash noise.

use std::io::Cursor;

use symphonia_codec_wavpack::{WavPackDecoder, WavPackReader};
use symphonia_core::audio::{Audio, Channels, GenericAudioBufferRef};
use symphonia_core::codecs::CodecParameters;
use symphonia_core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia_core::formats::{FormatOptions, FormatReader};
use symphonia_core::io::{MediaSourceStream, MediaSourceStreamOptions};

const FRAMES: usize = 4096;

fn expected_sample(i: usize, channel: usize) -> i16 {
    let j = i + 512 * channel;
    let value: i32 = if i < 1024 {
        i32::try_from(j % 2048).unwrap() * 16 - 16384
    } else if i < 2048 {
        0
    } else if i < 3072 {
        if (j / 32).is_multiple_of(2) {
            30000
        } else {
            -30000
        }
    } else {
        let mut x = u32::try_from(j).unwrap().wrapping_mul(2_654_435_761);
        x ^= x >> 13;
        x = x.wrapping_mul(2_246_822_519);
        x ^= x >> 16;
        x.cast_signed() >> 16
    };
    i16::try_from(value.clamp(-32768, 32767)).unwrap()
}

#[test]
fn ffmpeg_encoded_fixture_decodes_bit_exact() {
    let data = include_bytes!("data/ramp_noise_stereo_ffmpeg.wv");
    let cursor = Cursor::new(data.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), MediaSourceStreamOptions::default());
    let mut reader = WavPackReader::try_new(mss, FormatOptions::default()).expect("open fixture");
    let track = reader.tracks().first().expect("one track");
    let Some(CodecParameters::Audio(params)) = track.codec_params.clone() else {
        panic!("expected audio codec params");
    };
    assert_eq!(params.sample_rate, Some(44100));
    assert_eq!(params.channels.as_ref().map(Channels::count), Some(2));

    let mut decoder =
        WavPackDecoder::try_new(&params, &AudioDecoderOptions::default()).expect("decoder");
    let mut output_samples: [Vec<i16>; 2] = [Vec::new(), Vec::new()];
    while let Some(packet) = reader.next_packet().expect("next packet") {
        let buffer = decoder
            .decode_ref(&packet.as_packet_ref())
            .expect("decode packet");
        let GenericAudioBufferRef::S16(buffer) = buffer else {
            panic!("expected s16 buffer");
        };
        for (channel, out) in output_samples.iter_mut().enumerate() {
            out.extend_from_slice(buffer.plane(channel).expect("plane"));
        }
    }

    for (channel, samples) in output_samples.iter().enumerate() {
        assert_eq!(samples.len(), FRAMES, "channel {channel} frame count");
        for (i, &sample) in samples.iter().enumerate() {
            assert_eq!(
                sample,
                expected_sample(i, channel),
                "channel {channel} frame {i}"
            );
        }
    }
}
