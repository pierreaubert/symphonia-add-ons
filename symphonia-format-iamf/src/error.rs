//! Error type for IAMF BMFF demuxing.

use symphonia_core::errors::{Error as SymphoniaError, SeekErrorKind};
use symphonia_iamf_core::error::IamfError;
use thiserror::Error;

/// Errors raised while demuxing an IAMF ISO-BMFF file.
#[derive(Debug, Error)]
pub enum IamfMp4Error {
    /// Underlying I/O failure while reading boxes or samples.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// Box structure is malformed or truncated.
    #[error("malformed box {0}: {1}")]
    MalformedBox(&'static str, &'static str),
    /// A required box is missing.
    #[error("missing required box: {0}")]
    MissingBox(&'static str),
    /// The `ftyp` box carries no `iamf` brand.
    #[error("not an IAMF file: ftyp has no iamf brand")]
    NotIamf,
    /// Box nesting exceeds the supported depth.
    #[error("box nesting too deep")]
    NestingTooDeep,
    /// Box payload exceeds the supported in-memory limit.
    #[error("box too large: {0} bytes")]
    BoxTooLarge(u64),
    /// No audio track found in the movie box.
    #[error("no IAMF audio track found")]
    NoAudioTrack,
    /// Sample table is inconsistent (e.g. chunk offset beyond EOF).
    #[error("inconsistent sample table: {0}")]
    BadSampleTable(&'static str),
    /// Descriptor OBUs rejected by `sotf-iamf`.
    #[error("invalid IAMF descriptors: {0}")]
    BadDescriptors(#[from] IamfError),
    /// The track is encrypted: an `enca` sample entry names a protection
    /// scheme the demuxer cannot remove.
    #[error("protected IAMF track: scheme {scheme} v{version}, original format {original}")]
    Protected {
        /// `schm` scheme `FourCC` (e.g. `cenc`), lossy UTF-8.
        scheme: String,
        /// `schm` scheme version.
        version: u32,
        /// `frma` original sample-entry format, lossy UTF-8.
        original: String,
    },
    /// The file uses a feature the demuxer does not support.
    #[error("unsupported: {0}")]
    Unsupported(&'static str),
}

/// Map a demux error onto the Symphonia error taxonomy.
///
/// Symphonia's non-I/O error variants carry only `&'static str`, so this
/// mapping intentionally uses the static messages already stored in
/// [`IamfMp4Error`]. It must not format and leak a new string for every
/// malformed file a caller probes.
#[must_use]
pub fn to_symphonia_error(err: IamfMp4Error) -> SymphoniaError {
    match err {
        IamfMp4Error::Io(e) => SymphoniaError::IoError(e),
        IamfMp4Error::NotIamf => SymphoniaError::Unsupported("iamf: not an IAMF file"),
        IamfMp4Error::NoAudioTrack => SymphoniaError::Unsupported("iamf: no audio track"),
        IamfMp4Error::Unsupported(what) => SymphoniaError::Unsupported(what),
        IamfMp4Error::Protected {
            scheme,
            version,
            original,
        } => {
            let message = match (scheme.as_str(), version, original.as_str()) {
                ("cenc", 1, "iamf") => {
                    Some("iamf: protected IAMF track: scheme cenc v1, original format iamf")
                }
                ("cens", 1, "iamf") => {
                    Some("iamf: protected IAMF track: scheme cens v1, original format iamf")
                }
                ("cbc1", 1, "iamf") => {
                    Some("iamf: protected IAMF track: scheme cbc1 v1, original format iamf")
                }
                ("cbcs", 1, "iamf") => {
                    Some("iamf: protected IAMF track: scheme cbcs v1, original format iamf")
                }
                _ => None,
            };
            if let Some(message) = message {
                SymphoniaError::Unsupported(message)
            } else {
                // Preserve arbitrary scheme details in the typed source
                // instead of leaking a formatted string to manufacture a
                // `&'static str`.
                SymphoniaError::IoError(std::io::Error::other(IamfMp4Error::Protected {
                    scheme,
                    version,
                    original,
                }))
            }
        }
        IamfMp4Error::MalformedBox(_, message)
        | IamfMp4Error::MissingBox(message)
        | IamfMp4Error::BadSampleTable(message) => SymphoniaError::DecodeError(message),
        IamfMp4Error::NestingTooDeep => SymphoniaError::DecodeError("iamf: box nesting too deep"),
        IamfMp4Error::BoxTooLarge(_) => SymphoniaError::DecodeError("iamf: box too large"),
        IamfMp4Error::BadDescriptors(_) => {
            SymphoniaError::DecodeError("iamf: invalid IAMF descriptors")
        }
    }
}

/// Build a seek failure directly.
#[must_use]
pub fn seek_err(kind: SeekErrorKind) -> SymphoniaError {
    SymphoniaError::SeekError(kind)
}

#[cfg(test)]
mod tests {
    use super::{IamfMp4Error, to_symphonia_error};
    use symphonia_core::errors::Error as SymphoniaError;

    #[test]
    fn symphonia_errors_do_not_require_leaked_formatting() {
        assert!(matches!(
            to_symphonia_error(IamfMp4Error::MalformedBox("ftyp", "multiple ftyp boxes")),
            SymphoniaError::DecodeError("multiple ftyp boxes")
        ));
        assert!(matches!(
            to_symphonia_error(IamfMp4Error::BoxTooLarge(9_000_000)),
            SymphoniaError::DecodeError("iamf: box too large")
        ));
        assert!(matches!(
            to_symphonia_error(IamfMp4Error::Protected {
                scheme: "cenc".to_string(),
                version: 1,
                original: "iamf".to_string(),
            }),
            SymphoniaError::Unsupported(
                "iamf: protected IAMF track: scheme cenc v1, original format iamf"
            )
        ));

        let unknown = to_symphonia_error(IamfMp4Error::Protected {
            scheme: "zzzz".to_string(),
            version: 9,
            original: "iamf".to_string(),
        });
        let SymphoniaError::IoError(error) = unknown else {
            panic!("unknown protected scheme must retain its typed source");
        };
        let source = error
            .get_ref()
            .and_then(|source| source.downcast_ref::<IamfMp4Error>())
            .expect("typed IAMF error");
        assert!(matches!(
            source,
            IamfMp4Error::Protected {
                scheme,
                version: 9,
                ..
            } if scheme == "zzzz"
        ));
    }
}
