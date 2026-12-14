// SPDX-License-Identifier: Apache-2.0
//! Minimal baseline-TIFF reader: the first IFD's tags and the raw strip bytes.
//!
//! Written for uncompressed 8-bit greyscale images. It reads tag field types
//! BYTE, ASCII, SHORT, LONG, RATIONAL and UNDEFINED, in either byte order, and
//! leaves interpretation (compression, photometric, ...) to the caller: the
//! replay checks assert those tags rather than this reader assuming them.

use std::collections::BTreeMap;
use std::path::Path;

pub const IMAGE_WIDTH: u16 = 256;
pub const IMAGE_LENGTH: u16 = 257;
pub const BITS_PER_SAMPLE: u16 = 258;
pub const COMPRESSION: u16 = 259;
pub const PHOTOMETRIC: u16 = 262;
pub const IMAGE_DESCRIPTION: u16 = 270;
pub const STRIP_OFFSETS: u16 = 273;
pub const SAMPLES_PER_PIXEL: u16 = 277;
pub const STRIP_BYTE_COUNTS: u16 = 279;
pub const X_RESOLUTION: u16 = 282;
pub const Y_RESOLUTION: u16 = 283;
pub const RESOLUTION_UNIT: u16 = 296;

/// A tag's values.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Byte(Vec<u8>),
    /// ASCII text with trailing NULs removed.
    Ascii(String),
    Short(Vec<u16>),
    Long(Vec<u32>),
    /// (numerator, denominator) pairs.
    Rational(Vec<(u32, u32)>),
    Undefined(Vec<u8>),
}

impl Value {
    /// SHORT/LONG/BYTE values widened to `u32`.
    pub fn uints(&self) -> Option<Vec<u32>> {
        match self {
            Value::Byte(v) | Value::Undefined(v) => Some(v.iter().map(|&x| x.into()).collect()),
            Value::Short(v) => Some(v.iter().map(|&x| x.into()).collect()),
            Value::Long(v) => Some(v.clone()),
            _ => None,
        }
    }
}

/// The first IFD of a TIFF file and its strip data.
#[derive(Debug, Clone)]
pub struct Tiff {
    pub little_endian: bool,
    pub tags: BTreeMap<u16, Value>,
    /// Offset of the next IFD; 0 for a single-image file.
    pub next_ifd: u32,
    /// Concatenated bytes of all strips, as listed by StripOffsets/StripByteCounts.
    pub strip_bytes: Vec<u8>,
}

impl Tiff {
    pub fn read(path: &Path) -> crate::Result<Tiff> {
        parse(&crate::read_file(path)?).map_err(|m| crate::Error::format(path, m))
    }

    /// A tag's SHORT/LONG values.
    pub fn uints(&self, tag: u16) -> Option<Vec<u32>> {
        self.tags.get(&tag)?.uints()
    }

    /// The first SHORT/LONG value of a tag.
    pub fn uint(&self, tag: u16) -> Option<u32> {
        self.uints(tag)?.first().copied()
    }

    /// An ASCII tag's text.
    pub fn ascii(&self, tag: u16) -> Option<&str> {
        match self.tags.get(&tag)? {
            Value::Ascii(s) => Some(s),
            _ => None,
        }
    }

    /// The first RATIONAL of a tag as `f64`.
    pub fn rational(&self, tag: u16) -> Option<f64> {
        match self.tags.get(&tag)? {
            Value::Rational(v) => v.first().map(|&(n, d)| n as f64 / d as f64),
            _ => None,
        }
    }

    pub fn width(&self) -> Option<u32> {
        self.uint(IMAGE_WIDTH)
    }

    pub fn height(&self) -> Option<u32> {
        self.uint(IMAGE_LENGTH)
    }

    /// The first `width * height` strip bytes: row-major 8-bit pixels, if the
    /// strips hold at least that many bytes.
    pub fn pixels_u8(&self) -> Option<&[u8]> {
        let n = self.width()? as usize * self.height()? as usize;
        self.strip_bytes.get(..n)
    }
}

/// Parses TIFF bytes.
pub fn parse(b: &[u8]) -> Result<Tiff, String> {
    let le = match b.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return Err("not a TIFF (no II/MM byte-order mark)".into()),
    };
    let r = Reader { b, le };
    let magic = r.u16(2)?;
    if magic != 42 {
        return Err(format!("TIFF magic {magic}"));
    }
    let ifd = r.u32(4)? as usize;
    let n = r.u16(ifd)? as usize;
    let mut tags = BTreeMap::new();
    for i in 0..n {
        let e = ifd + 2 + 12 * i;
        let (tag, typ, cnt) = (r.u16(e)?, r.u16(e + 2)?, r.u32(e + 4)? as usize);
        let size: usize = match typ {
            1 | 2 | 7 => 1,
            3 => 2,
            4 => 4,
            5 => 8,
            _ => return Err(format!("tag {tag}: unsupported field type {typ}")),
        };
        let total = size
            .checked_mul(cnt)
            .ok_or_else(|| format!("tag {tag}: count overflow"))?;
        let off = if total <= 4 {
            e + 8
        } else {
            r.u32(e + 8)? as usize
        };
        let data = r.slice(off, total).map_err(|m| format!("tag {tag}: {m}"))?;
        let value = match typ {
            1 => Value::Byte(data.to_vec()),
            7 => Value::Undefined(data.to_vec()),
            2 => {
                let end = data.iter().rposition(|&c| c != 0).map_or(0, |p| p + 1);
                let text = &data[..end];
                if !text.is_ascii() {
                    return Err(format!("tag {tag}: ASCII field holds non-ASCII bytes"));
                }
                Value::Ascii(String::from_utf8(text.to_vec()).expect("ASCII"))
            }
            3 => Value::Short(
                (0..cnt)
                    .map(|k| r.u16(off + 2 * k))
                    .collect::<Result<_, _>>()?,
            ),
            4 => Value::Long(
                (0..cnt)
                    .map(|k| r.u32(off + 4 * k))
                    .collect::<Result<_, _>>()?,
            ),
            5 => Value::Rational(
                (0..cnt)
                    .map(|k| Ok((r.u32(off + 8 * k)?, r.u32(off + 8 * k + 4)?)))
                    .collect::<Result<_, String>>()?,
            ),
            _ => unreachable!(),
        };
        tags.insert(tag, value);
    }
    let next_ifd = r.u32(ifd + 2 + 12 * n)?;
    let mut t = Tiff {
        little_endian: le,
        tags,
        next_ifd,
        strip_bytes: Vec::new(),
    };
    let offsets = t.uints(STRIP_OFFSETS).ok_or("StripOffsets missing")?;
    let counts = t
        .uints(STRIP_BYTE_COUNTS)
        .ok_or("StripByteCounts missing")?;
    if offsets.len() != counts.len() {
        return Err("StripOffsets and StripByteCounts differ in length".into());
    }
    let mut strips = Vec::new();
    for (&o, &c) in offsets.iter().zip(&counts) {
        strips.extend_from_slice(
            r.slice(o as usize, c as usize)
                .map_err(|m| format!("strip: {m}"))?,
        );
    }
    t.strip_bytes = strips;
    Ok(t)
}

struct Reader<'a> {
    b: &'a [u8],
    le: bool,
}

impl Reader<'_> {
    fn slice(&self, off: usize, len: usize) -> Result<&[u8], String> {
        off.checked_add(len)
            .and_then(|end| self.b.get(off..end))
            .ok_or_else(|| {
                format!(
                    "{len} bytes at offset {off} run past the end of the file ({})",
                    self.b.len()
                )
            })
    }

    fn u16(&self, off: usize) -> Result<u16, String> {
        let s: [u8; 2] = self.slice(off, 2)?.try_into().unwrap();
        Ok(if self.le {
            u16::from_le_bytes(s)
        } else {
            u16::from_be_bytes(s)
        })
    }

    fn u32(&self, off: usize) -> Result<u32, String> {
        let s: [u8; 4] = self.slice(off, 4)?.try_into().unwrap();
        Ok(if self.le {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3x2 8-bit image, both byte orders, one strip, a RATIONAL and an ASCII tag.
    fn tiny(le: bool) -> Vec<u8> {
        let w16 = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let w32 = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let mut b = Vec::new();
        b.extend_from_slice(if le { b"II" } else { b"MM" });
        b.extend_from_slice(&w16(42));
        b.extend_from_slice(&w32(8));
        let entries: [(u16, u16, u32, u32); 9] = [
            (256, 3, 1, 3),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (270, 2, 6, 0), // "hello\0" -> offset filled below
            (273, 4, 1, 0), // strip offset filled below
            (279, 4, 1, 6),
            (282, 5, 1, 0), // rational offset filled below
        ];
        let ifd_len = 2 + 12 * entries.len() + 4;
        let text_off = (8 + ifd_len) as u32;
        let rat_off = text_off + 6;
        let strip_off = rat_off + 8;
        b.extend_from_slice(&w16(entries.len() as u16));
        for (tag, typ, cnt, val) in entries {
            b.extend_from_slice(&w16(tag));
            b.extend_from_slice(&w16(typ));
            b.extend_from_slice(&w32(cnt));
            let val = match tag {
                270 => text_off,
                273 => strip_off,
                282 => rat_off,
                _ => val,
            };
            if typ == 3 && cnt == 1 {
                b.extend_from_slice(&w16(val as u16));
                b.extend_from_slice(&[0, 0]);
            } else {
                b.extend_from_slice(&w32(val));
            }
        }
        b.extend_from_slice(&w32(0));
        b.extend_from_slice(b"hello\0");
        b.extend_from_slice(&w32(25000));
        b.extend_from_slice(&w32(1));
        b.extend_from_slice(&[0, 1, 2, 253, 254, 255]);
        b
    }

    #[test]
    fn reads_both_byte_orders() {
        for le in [true, false] {
            let t = parse(&tiny(le)).unwrap();
            assert_eq!(t.little_endian, le);
            assert_eq!((t.width(), t.height()), (Some(3), Some(2)));
            assert_eq!(t.uints(BITS_PER_SAMPLE), Some(vec![8]));
            assert_eq!(t.ascii(IMAGE_DESCRIPTION), Some("hello"));
            assert_eq!(t.rational(X_RESOLUTION), Some(25000.0));
            assert_eq!(t.next_ifd, 0);
            assert_eq!(t.pixels_u8(), Some(&[0u8, 1, 2, 253, 254, 255][..]));
        }
    }

    #[test]
    fn rejects_truncated_and_foreign_files() {
        let good = tiny(true);
        assert!(
            parse(&good[..good.len() - 1]).is_err(),
            "strip runs past the end"
        );
        assert!(parse(b"BM\0\0").is_err());
        let mut bad_magic = good.clone();
        bad_magic[2] = 43;
        assert!(parse(&bad_magic).is_err());
        let mut bad_type = good;
        bad_type[8 + 2 + 2] = 11; // first entry: FLOAT
        assert!(
            parse(&bad_type)
                .unwrap_err()
                .contains("unsupported field type 11")
        );
    }
}
