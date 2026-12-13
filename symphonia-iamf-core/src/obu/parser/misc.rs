use crate::error::{IamfError, IamfResult};

/// Hard upper bound on any `Vec::with_capacity(leb128)` allocation. 64 MiB
/// (capacity is in *elements*, so this is a per-vector ceiling — adversarial
/// leb128 sizes like `0xFFFF_FFFF` would otherwise request multi-GiB).
pub const MAX_LEB128_CAPACITY: usize = 64 * 1024 * 1024;

/// Hard upper bound on subblocks in one `parameter_block` OBU.
///
/// Each subblock spans at least one tick and the subblock durations sum
/// to the block `duration` (IAMF v1.0 section 3.6.1), so a count above
/// the duration is already impossible. This absolute ceiling covers
/// per-sample automation over the largest codec frame in scope (FLAC
/// blocks hold at most 65535 samples; Opus at most 2880), while stopping
/// zero-byte `ReconGain` subblocks from materializing millions of entries
/// from a tiny payload. Raising it only makes sense for a codec with
/// frames longer than 65536 ticks at the parameter rate.
pub const MAX_PARAMETER_SUBBLOCKS: u32 = 65_536;

/// Validate that a leb128-derived count is plausible:
///   - <= `MAX_LEB128_CAPACITY` (64M),
///   - <= `remaining_bytes` (every element consumes at least one byte).
///
/// Returns the count as `usize` on success.
///
/// # Errors
/// Returns `IamfError::ParseError` if `count` exceeds
/// `MAX_LEB128_CAPACITY` or `remaining_bytes`.
pub fn bounded_capacity(count: u32, remaining_bytes: usize) -> IamfResult<usize> {
    let n = count as usize;
    if n > MAX_LEB128_CAPACITY {
        return Err(IamfError::ParseError(format!(
            "Refusing leb128 capacity {n} > MAX_LEB128_CAPACITY ({MAX_LEB128_CAPACITY})"
        )));
    }
    if n > remaining_bytes {
        return Err(IamfError::ParseError(format!(
            "Refusing leb128 capacity {n} > remaining bytes {remaining_bytes}"
        )));
    }
    Ok(n)
}
