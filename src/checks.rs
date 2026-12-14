// SPDX-License-Identifier: Apache-2.0
//! Replay checks: prove that an exported session is read correctly.
//!
//! This is an independent Rust implementation of the checks specified by a
//! Python replay script (`replay_points.py`, kept with the private session data),
//! with the same check names and detail texts so the two reports can be compared
//! line by line:
//!
//! * integrity: SHA-256 of every artifact vs `metadata.json` and the frozen
//!   `REFERENCE_OUTPUTS.sha256`; exporter validation recorded without FAIL
//! * TIFF: own IFD reader; size, 8 bit, 1 sample, uncompressed, MinIsBlack,
//!   single IFD; resolution tags give the metadata pixel size; ImageDescription
//!   JSON; strip bytes equal an independent decoder's pixels
//! * per spectrum: strict MSA syntax; calibration, times and position equal to
//!   metadata; counts are non-negative integers whose int32-LE bytes hash to
//!   the original RawData record; CSV layout, energies and counts; point pixel
//!   position recomputed from mm
//! * physics: BSE grey level at each point rises with mean atomic number

use crate::hash;
use crate::metadata::Spectrum;
use crate::msa::Msa;
use crate::pyfmt::{self, fixed};
use crate::session::ExportedSession;
use crate::tiff::{self, Tiff};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Outcome of one check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    /// Not run: an optional input (reference hashes, pixel oracle) was not given.
    Skip,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::Fail => "FAIL",
            Status::Skip => "SKIP",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub status: Status,
    pub name: String,
    pub detail: String,
}

/// Values measured at one analysis point.
#[derive(Debug, Clone)]
pub struct PointSummary {
    pub point: String,
    pub source_file: String,
    pub x_px: f64,
    pub y_px: f64,
    pub x_mm: f64,
    pub y_mm: f64,
    /// Mean grey level in the 3x3 and 7x7 pixel windows around the point.
    pub bse_grey_3x3: f64,
    pub bse_grey_7x7: f64,
    /// Population standard deviation in the 7x7 window.
    pub bse_std_7x7: f64,
    /// Pixels at 255 in the 3x3 window.
    pub clipped_3x3: usize,
    /// Mass-weighted mean atomic number from the JEOL quantification.
    pub zbar_mass: f64,
    pub phase_hint: String,
    pub phase_max_dev_wt: Option<f64>,
    /// `El mass%` pairs, largest first, e.g. `S 53.6, Fe 46.4`.
    pub quant: String,
}

/// A decoder independent of [`crate::tiff`], returning `(width, height, pixels)`.
pub type PixelOracle<'a> = &'a dyn Fn(&Path) -> Result<(u32, u32, Vec<u8>), String>;

#[derive(Default)]
pub struct ReplayOptions<'a> {
    /// `REFERENCE_OUTPUTS.sha256` (`<sha256> *<file>` lines). When `None`,
    /// `<exports>/../REFERENCE_OUTPUTS.sha256` is used if it exists; otherwise
    /// that check is reported as SKIP.
    pub reference_sha256: Option<PathBuf>,
    /// Name and function of a second TIFF decoder for the pixel cross-check;
    /// without one that check is reported as SKIP.
    pub pixel_oracle: Option<(&'a str, PixelOracle<'a>)>,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    /// The report text, one entry per line (check lines included).
    pub lines: Vec<String>,
    pub results: Vec<CheckResult>,
    pub points: Vec<PointSummary>,
}

impl Report {
    fn log(&mut self, s: impl Into<String>) {
        self.lines.push(s.into());
    }

    fn record(&mut self, status: Status, name: String, detail: String) -> bool {
        let mut line = format!("  {}  {name}", status.as_str());
        if !detail.is_empty() {
            line.push_str("  -  ");
            line.push_str(&detail);
        }
        self.lines.push(line);
        self.results.push(CheckResult {
            status,
            name,
            detail,
        });
        status == Status::Pass
    }

    fn check(&mut self, name: impl Into<String>, ok: bool, detail: impl Into<String>) -> bool {
        let status = if ok { Status::Pass } else { Status::Fail };
        self.record(status, name.into(), detail.into())
    }

    fn skip(&mut self, name: impl Into<String>, detail: impl Into<String>) {
        self.record(Status::Skip, name.into(), detail.into());
    }

    fn count(&self, s: Status) -> usize {
        self.results.iter().filter(|r| r.status == s).count()
    }

    pub fn passed(&self) -> usize {
        self.count(Status::Pass)
    }

    pub fn failed(&self) -> usize {
        self.count(Status::Fail)
    }

    pub fn skipped(&self) -> usize {
        self.count(Status::Skip)
    }

    /// True when every check ran and passed.
    pub fn all_passed(&self) -> bool {
        !self.results.is_empty() && self.passed() == self.results.len()
    }

    /// The report as text, lines joined with `\n`, ending in a newline.
    pub fn render(&self) -> String {
        let mut s = self.lines.join("\n");
        s.push('\n');
        s
    }
}

const IFD_CHECK: &str =
    "own IFD parser: size / 8 bit / 1 sample / uncompressed / MinIsBlack / single IFD";
const RES_CHECK: &str = "resolution tags -> um/px == .asw ScanSize/Mag/1280";
const DESC_CHECK: &str = "ImageDescription JSON: source hash and um/px";

/// Runs every check on the export folder `exports`.
///
/// Returns `Err` only when `metadata.json` cannot be read; every other problem
/// is a failed check in the report.
pub fn replay(exports: &Path, opts: &ReplayOptions<'_>) -> crate::Result<Report> {
    let s = ExportedSession::open(exports)?;
    let meta = &s.metadata;
    let mut r = Report::default();
    let dir_name = s
        .dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    r.log(format!(
        "semeds-core {} replay  exports: {dir_name}/ ({} {})",
        env!("CARGO_PKG_VERSION"),
        meta.generator.script,
        meta.generator.version
    ));

    // ---------------- integrity
    r.log("");
    r.log("[integrity]");
    let matches = |name: &str, want: &str| {
        s.path(name)
            .ok()
            .and_then(|p| hash::sha256_file(&p).ok())
            .is_some_and(|h| h == want)
    };
    let bad: Vec<String> = meta
        .outputs_sha256
        .iter()
        .filter(|(f, h)| !matches(f, h))
        .map(|(f, _)| f.clone())
        .collect();
    let n = meta.outputs_sha256.len();
    let mut detail = format!("{}/{n}", n - bad.len());
    if !bad.is_empty() {
        detail.push_str(&format!(" bad {}", pyfmt::str_list(&bad)));
    }
    r.check(
        "artifacts match metadata.json outputs_sha256",
        bad.is_empty() && n > 0,
        detail,
    );

    const REF_CHECK: &str = "artifacts match frozen REFERENCE_OUTPUTS.sha256";
    let reference = opts.reference_sha256.clone().or_else(|| {
        s.dir
            .parent()
            .map(|p| p.join("REFERENCE_OUTPUTS.sha256"))
            .filter(|p| p.is_file())
    });
    match reference.as_deref().map(read_reference) {
        None => r.skip(REF_CHECK, "REFERENCE_OUTPUTS.sha256 not found"),
        Some(Err(e)) => {
            r.check(REF_CHECK, false, e);
        }
        Some(Ok(pairs)) => {
            let bad = pairs.iter().filter(|(h, f)| !matches(f, h)).count();
            let n = pairs.len();
            r.check(REF_CHECK, bad == 0 && n > 0, format!("{}/{n}", n - bad));
        }
    }

    let st: Vec<&str> = meta.validation.iter().map(|v| v.status.as_str()).collect();
    let cnt = |x: &str| st.iter().filter(|s| **s == x).count();
    r.check(
        "exporter validation recorded in metadata.json",
        cnt("FAIL") == 0 && meta.inputs_unchanged_after_run,
        format!(
            "{} PASS, {} WARN, {} FAIL, inputs unchanged {}",
            cnt("PASS"),
            cnt("WARN"),
            cnt("FAIL"),
            pyfmt::bool_(meta.inputs_unchanged_after_run)
        ),
    );

    // ---------------- TIFF
    r.log("");
    r.log("[TIFF]");
    let tif = s.image();
    let (w, h, pixels) = match &tif {
        Ok(t) => tiff_checks(&mut r, &s, t, opts),
        Err(e) => {
            for name in [IFD_CHECK, RES_CHECK, DESC_CHECK] {
                r.check(name, false, e.to_string());
            }
            r.check(oracle_check_name(opts), false, e.to_string());
            (0, 0, None)
        }
    };

    // ---------------- spectra
    for (fname, sp) in s.spectra() {
        r.log("");
        r.log(format!("[{fname}  point {}]", sp.point));
        if let Some(p) = spectrum_checks(&mut r, &s, fname, sp, w, h, pixels) {
            r.points.push(p);
        }
    }

    // ---------------- physics
    physics(&mut r, pixels, w, h);

    r.log("");
    let (np, nf, ns) = (r.passed(), r.failed(), r.skipped());
    let mut result = format!("RESULT: {np}/{} checks passed", r.results.len());
    if nf > 0 {
        result.push_str(&format!(", {nf} FAILED"));
    }
    if ns > 0 {
        result.push_str(&format!(", {ns} SKIPPED"));
    }
    r.log(result);
    Ok(r)
}

fn oracle_check_name(opts: &ReplayOptions<'_>) -> String {
    let name = opts.pixel_oracle.map_or("independent", |(n, _)| n);
    format!("strip bytes == {name} decode")
}

/// `<sha256> *<file>` lines.
fn read_reference(path: &Path) -> Result<Vec<(String, String)>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !raw.is_ascii() {
        return Err(format!("{}: not ASCII", path.display()));
    }
    let text = String::from_utf8(raw).expect("ASCII");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_once(" *")
                .map(|(h, f)| (h.to_string(), f.to_string()))
                .ok_or_else(|| format!("{}: line without ' *': {l:?}", path.display()))
        })
        .collect()
}

fn opt_list(v: Option<Vec<u32>>) -> String {
    v.map_or("None".into(), |v| pyfmt::int_list(&v))
}

fn tiff_checks<'t>(
    r: &mut Report,
    s: &ExportedSession,
    t: &'t Tiff,
    opts: &ReplayOptions<'_>,
) -> (u32, u32, Option<&'t [u8]>) {
    let view = &s.metadata.view;
    let um_px = view.um_per_px;
    let (w, h) = (t.width().unwrap_or(0), t.height().unwrap_or(0));
    let bps = t.uints(tiff::BITS_PER_SAMPLE);
    let comp = t.uints(tiff::COMPRESSION);
    let photo = t.uints(tiff::PHOTOMETRIC);
    let spp = t.uints(tiff::SAMPLES_PER_PIXEL).unwrap_or_else(|| vec![1]);
    let nbytes = t.strip_bytes.len();
    r.check(
        IFD_CHECK,
        [w, h] == view.image_px
            && bps == Some(vec![8])
            && spp == [1]
            && comp == Some(vec![1])
            && photo == Some(vec![1])
            && t.next_ifd == 0
            && nbytes == w as usize * h as usize,
        format!(
            "{w}x{h}, BitsPerSample {}, Compression {}, Photometric {}, strip bytes {nbytes}, next IFD {}",
            opt_list(bps),
            opt_list(comp),
            opt_list(photo),
            t.next_ifd
        ),
    );

    let unit = t.uints(tiff::RESOLUTION_UNIT);
    let xr = t.rational(tiff::X_RESOLUTION).unwrap_or(f64::NAN);
    let yr = t.rational(tiff::Y_RESOLUTION).unwrap_or(f64::NAN);
    r.check(
        RES_CHECK,
        unit == Some(vec![3]) && (1e4 / xr - um_px).abs() < 1e-9 && (1e4 / yr - um_px).abs() < 1e-9,
        format!(
            "{} px/cm (unit {}) -> {} um/px; metadata {}",
            pyfmt::g(xr),
            opt_list(unit),
            fixed(1e4 / xr, 9),
            fixed(um_px, 9)
        ),
    );

    let desc: Option<serde_json::Value> = t
        .ascii(tiff::IMAGE_DESCRIPTION)
        .and_then(|d| serde_json::from_str(d).ok());
    let field = |k: &str| desc.as_ref().and_then(|d| d.get(k).cloned());
    let src_ok =
        field("source_sha256").and_then(|v| v.as_str().map(|x| x == s.metadata.image.sha256));
    let um_ok = field("um_per_px")
        .and_then(|v| v.as_f64())
        .map(|u| (u - um_px).abs() < 1e-12);
    let source = field("source").and_then(|v| v.as_str().map(String::from));
    r.check(
        DESC_CHECK,
        src_ok == Some(true) && um_ok == Some(true),
        match (&desc, source) {
            (None, _) => "ImageDescription missing or not JSON".to_string(),
            (Some(_), src) => format!("source {}", src.as_deref().unwrap_or("None")),
        },
    );

    let own = t.pixels_u8();
    let name = oracle_check_name(opts);
    match opts.pixel_oracle {
        None => r.skip(name, "no independent decoder given"),
        Some((_, decode)) => {
            let path = s.path(&s.metadata.image.export).expect("already opened");
            match decode(&path) {
                Ok((ow, oh, px)) => {
                    let ok = own.is_some_and(|own| (ow, oh) == (w, h) && own == px.as_slice());
                    r.check(
                        name,
                        ok,
                        if ok {
                            String::new()
                        } else {
                            format!("decoder gave {ow}x{oh}")
                        },
                    );
                }
                Err(e) => {
                    r.check(name, false, e);
                }
            }
        }
    }
    (w, h, own)
}

fn spectrum_checks(
    r: &mut Report,
    s: &ExportedSession,
    fname: &str,
    sp: &Spectrum,
    w: u32,
    h: u32,
    pixels: Option<&[u8]>,
) -> Option<PointSummary> {
    let view = &s.metadata.view;
    let base = |p: &str| {
        Path::new(p)
            .file_name()
            .map_or(p.to_string(), |n| n.to_string_lossy().into_owned())
    };
    let msa_name = base(&sp.exports.msa);
    let m = s.read_msa(sp).unwrap_or_else(|e| Msa {
        problems: vec![e.to_string()],
        ..Default::default()
    });
    let kw = |k: &str| m.get(k).unwrap_or("None").to_string();
    let user = |k: &str| m.user.get(k).map_or("None".to_string(), String::clone);

    r.check(
        format!("{msa_name}: strict EMSA/MSA syntax"),
        m.problems.is_empty(),
        if m.problems.is_empty() {
            format!(
                "{} values, {} keywords + {} user (##) keywords",
                m.values.len(),
                m.keywords.len(),
                m.user.len()
            )
        } else {
            m.problems.join("; ")
        },
    );

    let cal = &sp.calibration;
    r.check(
        format!("{msa_name}: XPERCHAN/OFFSET == CoefA/CoefB (exact)"),
        m.number("XPERCHAN") == Some(cal.coef_a_kev_per_channel)
            && m.number("OFFSET") == Some(cal.coef_b_kev)
            && m.get("XUNITS") == Some("keV")
            && m.get("SIGNALTYPE") == Some("EDS"),
        format!("{} keV/ch, {} keV", kw("XPERCHAN"), kw("OFFSET")),
    );

    r.check(
        format!("{msa_name}: LIVETIME/REALTIME/BEAMKV == metadata"),
        m.number("LIVETIME") == Some(sp.live_time_s)
            && m.number("REALTIME") == Some(sp.real_time_s)
            && m.number("BEAMKV") == Some(sp.voltage_kv),
        format!(
            "LT {} s, RT {} s, {} kV",
            kw("LIVETIME"),
            kw("REALTIME"),
            kw("BEAMKV")
        ),
    );

    let pos = &sp.position;
    let near = |v: Option<f64>, want: f64, tol: f64| v.is_some_and(|v| (v - want).abs() < tol);
    r.check(
        format!("{msa_name}: XPOSITION/YPOSITION, ##XPIXEL/##YPIXEL == metadata"),
        near(m.number("XPOSITION"), pos.position_mm[0], 1e-6)
            && near(m.number("YPOSITION"), pos.position_mm[1], 1e-6)
            && near(m.user_number("XPIXEL"), pos.position_px[0], 1e-4)
            && near(m.user_number("YPIXEL"), pos.position_px[1], 1e-4),
        format!(
            "({}, {}) mm, ({}, {}) px",
            kw("XPOSITION"),
            kw("YPOSITION"),
            user("XPIXEL"),
            user("YPIXEL")
        ),
    );

    let counts = m.integer_counts().filter(|c| !c.is_empty());
    let (min, max, sum) = counts.as_ref().map_or((0, 0, 0), |c| {
        (
            *c.iter().min().unwrap(),
            *c.iter().max().unwrap(),
            c.iter().sum::<i64>(),
        )
    });
    r.check(
        format!("{msa_name}: counts are non-negative integers"),
        counts.is_some() && min >= 0,
        match &counts {
            Some(_) => format!("min {min}, max {max}, sum {sum}"),
            None => "values are missing or not all whole numbers".to_string(),
        },
    );

    let digest = counts.as_deref().and_then(hash::counts_i32_le_sha256);
    r.check(
        format!("{msa_name}: int32-LE counts hash == RawData record in .SP3"),
        digest.as_deref() == Some(sp.raw_data.sha256_of_bytes.as_str()) && sum == sp.raw_data.sum,
        match &digest {
            Some(d) => format!(
                "sha256 {}... (bit-identical to the original record)",
                &d[..16]
            ),
            None => "counts do not fit int32".to_string(),
        },
    );

    let csv_name = base(&sp.exports.csv);
    match s.read_csv(sp) {
        Ok(c) => {
            let n = c.len();
            let seq = c.channel.iter().enumerate().all(|(i, &ch)| ch == i as i64);
            r.check(
                format!("{csv_name}: header, channels 0..N-1, CRLF"),
                c.header == crate::csv::HEADER
                    && seq
                    && n == sp.num_channels
                    && c.crlf == c.records
                    && c.lf == c.records,
                format!("{n} rows"),
            );
            let max_de = c
                .channel
                .iter()
                .zip(&c.energy_kev)
                .map(|(&ch, &e)| (e - cal.energy_kev(ch as f64)).abs())
                .fold(f64::NEG_INFINITY, f64::max);
            r.check(
                format!("{csv_name}: energy == OFFSET + XPERCHAN*channel, counts == MSA"),
                n > 0 && max_de <= 5.0e-7 && counts.as_ref() == Some(&c.counts),
                format!(
                    "max |dE| {} ueV (6-decimal rounding)",
                    fixed(max_de * 1e6, 3)
                ),
            );
        }
        Err(e) => {
            r.check(
                format!("{csv_name}: header, channels 0..N-1, CRLF"),
                false,
                e.to_string(),
            );
            r.check(
                format!("{csv_name}: energy == OFFSET + XPERCHAN*channel, counts == MSA"),
                false,
                e.to_string(),
            );
        }
    }

    let [x_mm, y_mm] = pos.position_mm;
    let x_px = (x_mm - view.image_origin_mm[0]) * 1e3 / view.um_per_px;
    let y_px = (y_mm - view.image_origin_mm[1]) * 1e3 / view.um_per_px;
    r.check(
        format!(
            "point {}: px recomputed from mm == metadata, inside image",
            sp.point
        ),
        (x_px - pos.position_px[0]).abs() < 0.05
            && (y_px - pos.position_px[1]).abs() < 0.05
            && (0.0..w as f64).contains(&x_px)
            && (0.0..h as f64).contains(&y_px),
        format!(
            "({}, {}) vs ({}, {})",
            fixed(x_px, 3),
            fixed(y_px, 3),
            fixed(pos.position_px[0], 3),
            fixed(pos.position_px[1], 3)
        ),
    );

    // grey level around the point, for the physics checks
    let px = pixels?;
    let xi = pos.position_px[0].round_ties_even() as i64;
    let yi = pos.position_px[1].round_ties_even() as i64;
    let g3 = window(px, w as usize, h as usize, xi, yi, 1)?;
    let g7 = window(px, w as usize, h as usize, xi, yi, 3)?;
    let q = &sp.jeol_quant_mass_pct;
    let z = &sp.jeol_identified_elements;
    let qsum: f64 = q.values().sum();
    let zbar = q
        .iter()
        .map(|(e, v)| z.get(e).map(|&z| v * z as f64))
        .sum::<Option<f64>>()?
        / qsum;
    let (hint, dev) = phase_hint(q);
    let mut by_mass: Vec<(&String, &f64)> = q.iter().collect();
    by_mass.sort_by(|a, b| b.1.total_cmp(a.1));
    Some(PointSummary {
        point: sp.point.clone(),
        source_file: fname.to_string(),
        x_px: pos.position_px[0],
        y_px: pos.position_px[1],
        x_mm,
        y_mm,
        bse_grey_3x3: mean(&g3),
        bse_grey_7x7: mean(&g7),
        bse_std_7x7: std(&g7),
        clipped_3x3: g3.iter().filter(|&&g| g == 255.0).count(),
        zbar_mass: zbar,
        phase_hint: hint,
        phase_max_dev_wt: dev,
        quant: by_mass
            .iter()
            .map(|(e, v)| format!("{e} {}", fixed(**v, 1)))
            .collect::<Vec<_>>()
            .join(", "),
    })
}

/// The (2r+1)^2 pixels centred on (xi, yi), or `None` if the window leaves the image.
fn window(px: &[u8], w: usize, h: usize, xi: i64, yi: i64, r: i64) -> Option<Vec<f64>> {
    if xi - r < 0 || yi - r < 0 || xi + r >= w as i64 || yi + r >= h as i64 {
        return None;
    }
    let mut v = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
    for y in yi - r..=yi + r {
        for x in xi - r..=xi + r {
            v.push(f64::from(px[y as usize * w + x as usize]));
        }
    }
    Some(v)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn std(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// Closest ideal sulphide (pyrite, chalcopyrite) within 1.5 wt% per element, else
/// the elements in decreasing mass order. Annotation only; not a check.
fn phase_hint(q: &BTreeMap<String, f64>) -> (String, Option<f64>) {
    if q.is_empty() {
        return (String::new(), None);
    }
    const ATW: [(&str, f64); 3] = [("Fe", 55.845), ("S", 32.06), ("Cu", 63.546)];
    const IDEAL: [(&str, &[(&str, f64)]); 2] = [
        ("pyrite FeS2", &[("Fe", 1.0), ("S", 2.0)]),
        (
            "chalcopyrite CuFeS2",
            &[("Cu", 1.0), ("Fe", 1.0), ("S", 2.0)],
        ),
    ];
    let atw = |e: &str| {
        ATW.iter()
            .find(|(x, _)| *x == e)
            .map(|(_, w)| *w)
            .expect("listed")
    };
    let tot: f64 = q.values().sum();
    let meas: BTreeMap<&str, f64> = q
        .iter()
        .map(|(k, v)| (k.as_str(), 100.0 * v / tot))
        .collect();
    let mut best: Option<(&str, f64)> = None;
    for (name, f) in IDEAL {
        let same = f.len() == meas.len() && f.iter().all(|(e, _)| meas.contains_key(e));
        if !same {
            continue;
        }
        let m: f64 = f.iter().map(|(e, n)| atw(e) * n).sum();
        let dev = f
            .iter()
            .map(|(e, n)| (meas[e] - 100.0 * atw(e) * n / m).abs())
            .fold(f64::NEG_INFINITY, f64::max);
        if best.is_none_or(|(_, d)| dev < d) {
            best = Some((name, dev));
        }
    }
    match best {
        Some((name, dev)) if dev <= 1.5 => (format!("~{name}"), Some(dev)),
        _ => {
            let mut els: Vec<(&str, f64)> = meas.into_iter().collect();
            els.sort_by(|a, b| b.1.total_cmp(&a.1));
            (
                els.iter().map(|(e, _)| *e).collect::<Vec<_>>().join("-") + " phase",
                None,
            )
        }
    }
}

fn physics(r: &mut Report, pixels: Option<&[u8]>, w: u32, h: u32) {
    r.log("");
    r.log("[physics: BSE grey level at the analysis point vs mass-weighted mean Z]");
    r.log("  pt   Z-bar   grey 3x3  grey 7x7  sd 7x7  composition (JEOL quant, mass %)        phase hint");
    let mut sorted = r.points.clone();
    sorted.sort_by(|a, b| b.zbar_mass.total_cmp(&a.zbar_mass));
    for p in &sorted {
        let mut line = format!(
            "  {}  {:6.2}  {:8.1}  {:8.1}  {:6.1}  {:<38}  {}",
            p.point,
            p.zbar_mass,
            p.bse_grey_3x3,
            p.bse_grey_7x7,
            p.bse_std_7x7,
            p.quant,
            p.phase_hint
        );
        if let Some(d) = p.phase_max_dev_wt {
            line.push_str(&format!(" (max dev {} wt%)", fixed(d, 2)));
        }
        r.log(line);
    }
    if let Some(px) = pixels {
        let sat = px.iter().filter(|&&g| g == 255).count();
        let zero = px.iter().filter(|&&g| g == 0).count();
        let size = (w as usize * h as usize) as f64;
        r.log(format!(
            "  image saturation: {sat} px at 255 ({} %), {zero} px at 0",
            fixed(100.0 * sat as f64 / size, 3)
        ));
    }
    let notes: Vec<String> = r
        .points
        .iter()
        .filter(|p| p.clipped_3x3 > 0)
        .map(|p| {
            format!(
                "  NOTE point {}: {}/9 px clipped at 255 -> its grey is a lower bound \
                 (BSE contrast saturated for this phase; ordering still valid, magnitude is not)",
                p.point, p.clipped_3x3
            )
        })
        .collect();
    for n in notes {
        r.log(n);
    }

    const MONO: &str = "BSE grey increases with Z-bar between phases (Z-bar groups rounded to 1)";
    if r.points.is_empty() {
        r.check(MONO, false, "no analysis point could be measured");
        return;
    }
    // same phase -> same rounded Z-bar (Python round(): ties to even)
    let mut groups: BTreeMap<i64, Vec<PointSummary>> = BTreeMap::new();
    for p in &r.points {
        groups
            .entry(p.zbar_mass.round_ties_even() as i64)
            .or_default()
            .push(p.clone());
    }
    let grey = |g: &[PointSummary], pick: fn(f64, f64) -> f64, init: f64| {
        g.iter().map(|p| p.bse_grey_3x3).fold(init, pick)
    };
    let ordered: Vec<(&i64, &Vec<PointSummary>)> = groups.iter().collect();
    let mono = ordered
        .windows(2)
        .all(|p| grey(p[0].1, f64::max, f64::NEG_INFINITY) < grey(p[1].1, f64::min, f64::INFINITY));
    let detail = ordered
        .iter()
        .map(|(k, g)| {
            let greys: Vec<String> = g.iter().map(|p| fixed(p.bse_grey_3x3, 0)).collect();
            format!("Z{k}: {}", greys.join(", "))
        })
        .collect::<Vec<_>>()
        .join(" < ");
    r.check(MONO, mono, detail);
    for (k, g) in &ordered {
        if g.len() > 1 {
            let spread = grey(g, f64::max, f64::NEG_INFINITY) - grey(g, f64::min, f64::INFINITY);
            let pts: Vec<&str> = g.iter().map(|p| p.point.as_str()).collect();
            r.check(
                format!(
                    "same phase (Z-bar ~{k}, points {}) has the same grey",
                    pts.join(", ")
                ),
                spread <= 10.0,
                format!("spread {} grey levels (limit 10)", fixed(spread, 1)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_hint_matches_ideal_minerals() {
        let q = |v: &[(&str, f64)]| {
            v.iter()
                .map(|(k, x)| (k.to_string(), *x))
                .collect::<BTreeMap<_, _>>()
        };
        let (h, d) = phase_hint(&q(&[("S", 53.6), ("Fe", 46.4)]));
        assert_eq!(h, "~pyrite FeS2");
        assert!(d.unwrap() < 1.0);
        let (h, d) = phase_hint(&q(&[("Pb", 62.0), ("Zn", 21.0), ("S", 17.0)]));
        assert_eq!((h.as_str(), d), ("Pb-Zn-S phase", None));
    }

    #[test]
    fn window_stays_inside() {
        let px = vec![0u8; 25];
        assert_eq!(window(&px, 5, 5, 2, 2, 2).map(|v| v.len()), Some(25));
        assert!(window(&px, 5, 5, 1, 2, 2).is_none());
        assert!(window(&px, 5, 5, 2, 4, 1).is_none());
    }
}
