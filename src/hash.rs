// SPDX-License-Identifier: Apache-2.0
//! SHA-256 helpers (lower-case hex, as in `metadata.json` and `sha256sum`).

use sha2::{Digest, Sha256};
use std::path::Path;

/// SHA-256 of `bytes` as 64 lower-case hex digits.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(Sha256::digest(bytes).as_slice())
}

/// SHA-256 of a file's bytes.
pub fn sha256_file(path: &Path) -> crate::Result<String> {
    Ok(sha256_hex(&crate::read_file(path)?))
}

/// SHA-256 of spectrum counts serialised as consecutive int32 little-endian
/// values: the byte layout of the RawData record whose hash the exporter
/// stored as `raw_data.sha256_of_bytes`.
///
/// Returns `None` if a count does not fit in an `i32`.
pub fn counts_i32_le_sha256(counts: &[i64]) -> Option<String> {
    let mut bytes = Vec::with_capacity(counts.len() * 4);
    for &c in counts {
        bytes.extend_from_slice(&i32::try_from(c).ok()?.to_le_bytes());
    }
    Some(sha256_hex(&bytes))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn counts_are_int32_le() {
        // 1, 256 -> 01 00 00 00 | 00 01 00 00
        assert_eq!(
            counts_i32_le_sha256(&[1, 256]),
            Some(sha256_hex(&[1, 0, 0, 0, 0, 1, 0, 0]))
        );
        assert_eq!(counts_i32_le_sha256(&[i64::from(i32::MAX) + 1]), None);
    }
}
