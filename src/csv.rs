// SPDX-License-Identifier: Apache-2.0
//! Reader for spectrum CSV files with the header `channel,energy_keV,counts`.
//!
//! Deliberately narrow: ASCII, comma-separated, no quoting, exactly three
//! fields per row. Records end with CRLF, LF or a bare CR (as Python's `csv`
//! module splits them); the counts of CRLF and LF in the file are kept so the
//! line-ending rule can be checked separately.

use std::path::Path;

/// The expected header row.
pub const HEADER: [&str; 3] = ["channel", "energy_keV", "counts"];

/// A parsed spectrum CSV.
#[derive(Debug, Clone, Default)]
pub struct SpectrumCsv {
    /// Fields of the first record.
    pub header: Vec<String>,
    /// Channel index of each data row.
    pub channel: Vec<i64>,
    /// Energy (keV) of each data row, as written.
    pub energy_kev: Vec<f64>,
    /// Counts of each data row.
    pub counts: Vec<i64>,
    /// Number of records, header included.
    pub records: usize,
    /// Occurrences of `\r\n` in the file.
    pub crlf: usize,
    /// Occurrences of `\n` in the file.
    pub lf: usize,
}

impl SpectrumCsv {
    /// Reads and parses a file.
    pub fn read(path: &Path) -> crate::Result<SpectrumCsv> {
        parse(&crate::read_file(path)?).map_err(|m| crate::Error::format(path, m))
    }

    /// Number of data rows.
    pub fn len(&self) -> usize {
        self.channel.len()
    }

    pub fn is_empty(&self) -> bool {
        self.channel.is_empty()
    }
}

/// Parses CSV bytes.
pub fn parse(raw: &[u8]) -> Result<SpectrumCsv, String> {
    if let Some(pos) = raw.iter().position(|b| !b.is_ascii()) {
        return Err(format!("non-ASCII byte at {pos}"));
    }
    let text = std::str::from_utf8(raw).expect("ASCII is valid UTF-8");
    let mut out = SpectrumCsv {
        crlf: text.matches("\r\n").count(),
        lf: text.matches('\n').count(),
        ..Default::default()
    };
    for (i, rec) in records(text).into_iter().enumerate() {
        let lineno = i + 1;
        if rec.contains('"') {
            return Err(format!("record {lineno}: quoted fields are not supported"));
        }
        let fields: Vec<&str> = rec.split(',').collect();
        if i == 0 {
            out.header = fields.iter().map(|s| s.to_string()).collect();
        } else {
            if fields.len() != 3 {
                return Err(format!(
                    "record {lineno}: {} fields, expected 3",
                    fields.len()
                ));
            }
            let bad = |what: &str| format!("record {lineno}: {what} '{rec}' unreadable");
            out.channel
                .push(fields[0].parse().map_err(|_| bad("channel in"))?);
            out.energy_kev
                .push(fields[1].parse().map_err(|_| bad("energy in"))?);
            out.counts
                .push(fields[2].parse().map_err(|_| bad("counts in"))?);
        }
        out.records += 1;
    }
    if out.records == 0 {
        return Err("empty file".into());
    }
    Ok(out)
}

/// Splits text into records ending in CRLF, LF or CR; a final unterminated
/// record is kept, an empty one after the last terminator is not.
fn records(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < b.len() {
        match b[i] {
            b'\r' => {
                out.push(&text[start..i]);
                i += if b.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
                start = i;
            }
            b'\n' => {
                out.push(&text[start..i]);
                i += 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < b.len() {
        out.push(&text[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_counts_line_endings() {
        let c = parse(b"channel,energy_keV,counts\r\n0,0.004291,0\r\n1,0.014289,7\r\n").unwrap();
        assert_eq!(c.header, HEADER);
        assert_eq!(c.channel, vec![0, 1]);
        assert_eq!(c.energy_kev, vec![0.004291, 0.014289]);
        assert_eq!(c.counts, vec![0, 7]);
        assert_eq!((c.records, c.crlf, c.lf), (3, 3, 3));

        let c = parse(b"channel,energy_keV,counts\n0,0.1,0\r1,0.2,3").unwrap();
        assert_eq!((c.records, c.crlf, c.lf), (3, 0, 1));
    }

    #[test]
    fn rejects_malformed_rows() {
        assert!(parse(b"channel,energy_keV,counts\r\n0,0.1\r\n").is_err());
        assert!(parse(b"channel,energy_keV,counts\r\n0,0.1,x\r\n").is_err());
        assert!(parse(b"channel,energy_keV,counts\r\n\"0\",0.1,1\r\n").is_err());
        assert!(parse(b"channel,energy_keV,counts\r\n\r\n").is_err());
        assert!(parse("channel,énergie,counts\r\n".as_bytes()).is_err());
    }
}
