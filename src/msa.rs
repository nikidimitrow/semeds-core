// SPDX-License-Identifier: Apache-2.0
//! Strict reader for EMSA/MAS spectral data files (ISO 22029, `.msa`).
//!
//! The reader never fails on a malformed file: it collects every violation in
//! [`Msa::problems`] and keeps whatever it could read. A file is valid when
//! `problems` is empty.
//!
//! Rules checked (the replay specification):
//! * ASCII only; every line ends with CRLF, including the last; no bare CR or LF
//! * no line longer than 80 characters
//! * header lines match `#KEYWORD [-unit] : value` (`##` for user keywords);
//!   whitespace around the unit is free, `: ` (colon, space) is required
//! * `FORMAT`, `VERSION` are the first two keywords; `FORMAT` is
//!   `EMSA/MAS Spectral Data File`
//! * the 13 required keywords are present; no keyword is repeated except
//!   `COMMENT` and `TITLE`, whose lines are joined with a space
//! * `DATE` is `DD-MMM-YYYY` with an English month, `TIME` is `HH:MM[:SS]`,
//!   `TITLE` is at most 64 characters
//! * `#SPECTRUM` opens the data block; values are separated by commas and/or
//!   whitespace; no keyword line inside the data block
//! * `#ENDOFDATA` is the last line; `NPOINTS` equals the number of values
//! * `DATATYPE` is `Y` and `NCOLUMNS` is 1

use std::collections::BTreeMap;
use std::path::Path;

/// Keywords every file must carry.
pub const REQUIRED: [&str; 13] = [
    "FORMAT", "VERSION", "TITLE", "DATE", "TIME", "OWNER", "NPOINTS", "NCOLUMNS", "XUNITS",
    "YUNITS", "DATATYPE", "XPERCHAN", "OFFSET",
];

const MONTHS: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];

/// A parsed `.msa` file.
#[derive(Debug, Clone, Default)]
pub struct Msa {
    /// Standard (`#`) keywords with surrounding whitespace removed.
    /// `COMMENT` and `TITLE` lines are joined with a single space.
    pub keywords: BTreeMap<String, String>,
    /// Standard keywords in the order their lines appear (repeats included).
    pub order: Vec<String>,
    /// User (`##`) keywords; a repeated user keyword keeps its last value.
    pub user: BTreeMap<String, String>,
    /// The data values, in file order.
    pub values: Vec<f64>,
    /// Every violation of the strict rules; empty for a valid file.
    pub problems: Vec<String>,
}

impl Msa {
    /// Reads and parses a file. Only I/O errors are returned as `Err`.
    pub fn read(path: &Path) -> crate::Result<Msa> {
        Ok(parse(&crate::read_file(path)?))
    }

    /// A standard keyword's value.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.keywords.get(key).map(String::as_str)
    }

    /// A standard keyword parsed as a number.
    pub fn number(&self, key: &str) -> Option<f64> {
        self.get(key)?.parse().ok()
    }

    /// A user (`##`) keyword parsed as a number.
    pub fn user_number(&self, key: &str) -> Option<f64> {
        self.user.get(key)?.parse().ok()
    }

    /// The data values as integer counts, if every value is a whole number
    /// that fits in an `i64`.
    pub fn integer_counts(&self) -> Option<Vec<i64>> {
        self.values
            .iter()
            .map(|&v| {
                let ok = v.is_finite() && v.fract() == 0.0 && v.abs() < 9.2e18;
                ok.then_some(v as i64)
            })
            .collect()
    }

    /// Energy of channel `i` in the file's x units: `OFFSET + XPERCHAN * i`.
    pub fn energy(&self, channel: usize) -> Option<f64> {
        Some(self.number("OFFSET")? + self.number("XPERCHAN")? * channel as f64)
    }
}

/// Parses `.msa` bytes. Never fails; see [`Msa::problems`].
pub fn parse(raw: &[u8]) -> Msa {
    let mut m = Msa::default();
    if let Some(pos) = raw.iter().position(|b| !b.is_ascii()) {
        m.problems.push(format!("non-ASCII byte at {pos}"));
        return m;
    }
    let text = std::str::from_utf8(raw).expect("ASCII is valid UTF-8");
    let body = match text.strip_suffix("\r\n") {
        Some(b) => b,
        None => {
            m.problems.push("file does not end with CRLF".into());
            text
        }
    };
    let lines: Vec<&str> = body.split("\r\n").collect();
    if lines.iter().any(|l| l.contains('\n') || l.contains('\r')) {
        m.problems
            .push("bare LF/CR inside a line (mixed line endings)".into());
    }
    let longest = lines.iter().map(|l| l.len()).max().unwrap_or(0);
    if longest > 80 {
        m.problems
            .push(format!("line longer than 80 chars ({longest})"));
    }

    #[derive(PartialEq)]
    enum State {
        Header,
        Data,
        End,
    }
    let mut state = State::Header;
    for (i, ln) in lines.iter().enumerate() {
        let lineno = i + 1;
        match state {
            State::Header => {
                let Some(k) = keyword_line(ln) else {
                    let head: String = ln.chars().take(40).collect();
                    m.problems
                        .push(format!("line {lineno}: not a keyword line: '{head}'"));
                    continue;
                };
                if k.user {
                    m.user
                        .insert(k.key.to_string(), py_strip(k.value).to_string());
                    continue;
                }
                if k.key == "SPECTRUM" {
                    state = State::Data;
                    continue;
                }
                let joinable = k.key == "COMMENT" || k.key == "TITLE";
                let value = py_strip(k.value);
                match m.keywords.get_mut(k.key) {
                    Some(prev) if joinable => {
                        let joined = format!("{prev} {value}");
                        *prev = py_strip(&joined).to_string();
                    }
                    Some(prev) => {
                        m.problems.push(format!("duplicate keyword {}", k.key));
                        *prev = value.to_string();
                    }
                    None => {
                        m.keywords.insert(k.key.to_string(), value.to_string());
                    }
                }
                m.order.push(k.key.to_string());
            }
            State::Data => {
                if ln.starts_with('#') {
                    if keyword_line(ln).is_some_and(|k| k.key == "ENDOFDATA") {
                        state = State::End;
                        if lineno != lines.len() {
                            m.problems.push("#ENDOFDATA is not the last line".into());
                        }
                    } else {
                        m.problems
                            .push(format!("line {lineno}: keyword inside data block"));
                    }
                    continue;
                }
                for tok in ln
                    .split(|c: char| c == ',' || is_py_space(c))
                    .filter(|t| !t.is_empty())
                {
                    match tok.parse::<f64>() {
                        Ok(v) => m.values.push(v),
                        Err(_) => m
                            .problems
                            .push(format!("line {lineno}: value '{tok}' is not a number")),
                    }
                }
            }
            State::End => {}
        }
    }
    if state != State::End {
        m.problems.push("missing #SPECTRUM or #ENDOFDATA".into());
    }
    let missing: Vec<String> = REQUIRED
        .iter()
        .filter(|k| !m.keywords.contains_key(**k))
        .map(|k| k.to_string())
        .collect();
    if !missing.is_empty() {
        m.problems.push(format!(
            "missing required keywords {}",
            crate::pyfmt::str_list(&missing)
        ));
    }
    if m.order.len() < 2 || m.order[0] != "FORMAT" || m.order[1] != "VERSION" {
        m.problems
            .push("first two keywords are not FORMAT, VERSION".into());
    }
    if m.get("FORMAT") != Some("EMSA/MAS Spectral Data File") {
        let shown = m
            .get("FORMAT")
            .map_or("None".to_string(), crate::pyfmt::str_repr);
        m.problems.push(format!("FORMAT = {shown}"));
    }
    let date = m.get("DATE").unwrap_or("");
    if !is_date(date) {
        m.problems.push(format!("DATE '{date}' is not DD-MMM-YYYY"));
    }
    let time = m.get("TIME").unwrap_or("");
    if !is_time(time) {
        m.problems.push(format!("TIME '{time}' is not HH:MM"));
    }
    if m.get("TITLE").unwrap_or("").len() > 64 {
        m.problems.push("TITLE longer than 64 chars".into());
    }
    match m.number("NPOINTS") {
        Some(n) if n.is_finite() => {
            if n.trunc() as i64 != m.values.len() as i64 {
                m.problems.push(format!(
                    "NPOINTS {} != {} data values",
                    m.get("NPOINTS").unwrap_or(""),
                    m.values.len()
                ));
            }
        }
        _ => m.problems.push("NPOINTS unreadable".into()),
    }
    let ncolumns: Option<f64> = m.get("NCOLUMNS").unwrap_or("0").parse().ok();
    if m.get("DATATYPE") != Some("Y") || ncolumns != Some(1.0) {
        m.problems.push(format!(
            "DATATYPE/NCOLUMNS {}/{} (expected Y/1)",
            m.get("DATATYPE").unwrap_or("None"),
            m.get("NCOLUMNS").unwrap_or("None")
        ));
    }
    m
}

struct KeywordLine<'a> {
    user: bool,
    key: &'a str,
    value: &'a str,
}

/// Matches `^(#{1,2})([A-Z][A-Z0-9_]*)\s*(-[A-Za-z]+)?\s*: (.*)$`.
fn keyword_line(ln: &str) -> Option<KeywordLine<'_>> {
    let b = ln.as_bytes();
    let hashes = b.iter().take_while(|&&c| c == b'#').count();
    if !(1..=2).contains(&hashes) {
        return None;
    }
    let mut i = hashes;
    if !b.get(i)?.is_ascii_uppercase() {
        return None;
    }
    let key_start = i;
    while b
        .get(i)
        .is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'_')
    {
        i += 1;
    }
    let key = &ln[key_start..i];
    let skip_space = |mut i: usize| {
        while b.get(i).is_some_and(|&c| is_py_space(c as char)) {
            i += 1;
        }
        i
    };
    i = skip_space(i);
    if b.get(i) == Some(&b'-') {
        let unit_start = i + 1;
        i = unit_start;
        while b.get(i).is_some_and(u8::is_ascii_alphabetic) {
            i += 1;
        }
        if i == unit_start {
            return None;
        }
        i = skip_space(i);
    }
    if b.get(i) != Some(&b':') || b.get(i + 1) != Some(&b' ') {
        return None;
    }
    Some(KeywordLine {
        user: hashes == 2,
        key,
        value: &ln[i + 2..],
    })
}

/// Python's `str.isspace()` for ASCII (used by `\s` and `str.strip()`).
fn is_py_space(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1f'
    )
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

fn digits(s: &str) -> bool {
    s.bytes().all(|c| c.is_ascii_digit())
}

/// `DD-MMM-YYYY` with an English upper-case month abbreviation.
fn is_date(d: &str) -> bool {
    let b = d.as_bytes();
    b.len() == 11
        && digits(&d[0..2])
        && b[2] == b'-'
        && MONTHS.contains(&&d[3..6])
        && b[6] == b'-'
        && digits(&d[7..11])
}

/// `HH:MM` or `HH:MM:SS`.
fn is_time(t: &str) -> bool {
    let b = t.as_bytes();
    let hm =
        |s: &str| s.len() == 5 && digits(&s[0..2]) && s.as_bytes()[2] == b':' && digits(&s[3..5]);
    match b.len() {
        5 => hm(t),
        8 => hm(&t[0..5]) && b[5] == b':' && digits(&t[6..8]),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good_lines() -> Vec<String> {
        [
            "#FORMAT      : EMSA/MAS Spectral Data File",
            "#VERSION     : 1.0",
            "#TITLE       : test",
            "#DATE        : 13-JUN-2023",
            "#TIME        : 13:13",
            "#OWNER       : me",
            "#NPOINTS     : 3",
            "#NCOLUMNS    : 1",
            "#XUNITS      : keV",
            "#YUNITS      : counts",
            "#DATATYPE    : Y",
            "#XPERCHAN    : 0.01",
            "#OFFSET      : 0.0",
            "#BEAMKV   -kV: 20.0",
            "#COMMENT     : one",
            "#COMMENT     : two",
            "##XPIXEL     : 1.5",
            "#SPECTRUM    : Spectral Data Starts Here",
            "1, 2,",
            "3,",
            "#ENDOFDATA   : ",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    fn crlf(lines: &[String]) -> Vec<u8> {
        let mut s = lines.join("\r\n");
        s.push_str("\r\n");
        s.into_bytes()
    }

    #[test]
    fn valid_file() {
        let m = parse(&crlf(&good_lines()));
        assert!(m.problems.is_empty(), "{:?}", m.problems);
        assert_eq!(m.values, vec![1.0, 2.0, 3.0]);
        assert_eq!(m.get("COMMENT"), Some("one two"));
        assert_eq!(m.get("BEAMKV"), Some("20.0"));
        assert_eq!(m.user_number("XPIXEL"), Some(1.5));
        assert_eq!(m.integer_counts(), Some(vec![1, 2, 3]));
        assert_eq!(m.energy(2), Some(0.02));
    }

    fn problems_after(edit: impl FnOnce(&mut Vec<String>)) -> Vec<String> {
        let mut l = good_lines();
        edit(&mut l);
        parse(&crlf(&l)).problems
    }

    #[test]
    fn rejects_each_violation() {
        let has = |p: Vec<String>, needle: &str| {
            assert!(
                p.iter().any(|x| x.contains(needle)),
                "expected '{needle}' in {p:?}"
            )
        };
        has(
            problems_after(|l| l[3] = "#DATE        : 13-Jun-2023".into()),
            "DATE",
        );
        has(
            problems_after(|l| l[3] = "#DATE        : 2026-01-01".into()),
            "DATE",
        );
        has(
            problems_after(|l| l[4] = "#TIME        : 1:13".into()),
            "TIME",
        );
        has(
            problems_after(|l| l[6] = "#NPOINTS     : 4".into()),
            "NPOINTS 4 != 3",
        );
        has(
            problems_after(|l| l[10] = "#DATATYPE    : XY".into()),
            "DATATYPE/NCOLUMNS",
        );
        has(problems_after(|l| l.swap(0, 1)), "first two keywords");
        has(
            problems_after(|l| l[5] = "#OWNER:me".into()),
            "not a keyword line",
        );
        has(
            problems_after(|l| l[12] = "#XPERCHAN    : 0.02".into()),
            "duplicate keyword XPERCHAN",
        );
        has(
            problems_after(|l| {
                l.remove(12);
            }),
            "missing required keywords ['OFFSET']",
        );
        has(
            problems_after(|l| {
                l.pop();
            }),
            "missing #SPECTRUM or #ENDOFDATA",
        );
        has(
            problems_after(|l| l.push("1,".into())),
            "#ENDOFDATA is not the last line",
        );
        has(
            problems_after(|l| l.insert(19, "#ZPOSITION : 1".into())),
            "keyword inside data block",
        );
        has(
            problems_after(|l| l[2] = format!("#TITLE       : {}", "x".repeat(66))),
            "line longer than 80",
        );
        has(
            problems_after(|l| l[2] = format!("#TITLE       : {}", "x".repeat(66))),
            "TITLE longer than 64",
        );
        has(problems_after(|l| l[18] = "1, two,".into()), "not a number");
    }

    #[test]
    fn rejects_line_endings_and_non_ascii() {
        let good = crlf(&good_lines());
        let lf: Vec<u8> = String::from_utf8(good.clone())
            .unwrap()
            .replace("\r\n", "\n")
            .into_bytes();
        let p = parse(&lf).problems;
        assert!(
            p.iter().any(|x| x.contains("does not end with CRLF")),
            "{p:?}"
        );
        assert!(p.iter().any(|x| x.contains("mixed line endings")), "{p:?}");

        let mut mixed = good.clone();
        mixed.splice(0..0, b"#FORMAT      : X\n".iter().copied());
        assert!(
            parse(&mixed)
                .problems
                .iter()
                .any(|x| x.contains("mixed line endings"))
        );

        let mut non_ascii = good;
        non_ascii[20] = 0xB5;
        assert_eq!(
            parse(&non_ascii).problems,
            vec!["non-ASCII byte at 20".to_string()]
        );
    }

    #[test]
    fn keyword_line_grammar() {
        let k = keyword_line("#BEAMKV   -kV: 20").unwrap();
        assert_eq!((k.user, k.key, k.value), (false, "BEAMKV", "20"));
        let k = keyword_line("##XPIXEL : 1").unwrap();
        assert_eq!((k.user, k.key), (true, "XPIXEL"));
        assert_eq!(keyword_line("#ENDOFDATA   : ").unwrap().value, "");
        assert!(keyword_line("###X : 1").is_none());
        assert!(keyword_line("#x : 1").is_none());
        assert!(keyword_line("#X - : 1").is_none());
        assert!(keyword_line("#X :1").is_none());
    }
}
