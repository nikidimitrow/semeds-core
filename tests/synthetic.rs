// SPDX-License-Identifier: Apache-2.0
//! Replay checks on a small **synthetic** export, so every check runs in CI
//! without private data. Every value is made up; nothing here is a measurement.
//!
//! [`build`] generates the export in memory: a 64x48 8-bit TIFF with two
//! "phases", three 256-channel spectra (EMSA/MSA + CSV) and `metadata.json`,
//! plus a `REFERENCE_OUTPUTS.sha256` next to the export folder. The same bytes
//! are committed in `tests/fixtures/` as a readable example of the format.
//! `synthetic_fixture_is_up_to_date` keeps the two in step; after changing the
//! generator, rewrite the committed files with
//!
//! ```text
//! SEMEDS_BLESS=1 cargo test --test synthetic synthetic_fixture_is_up_to_date
//! ```

mod common;

use common::{ORACLE, not_passed, status, tiff_crate_decode};
use semeds_core::checks::{ReplayOptions, Status, replay};
use semeds_core::hash::{counts_i32_le_sha256, sha256_hex};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const EXPORT_DIR: &str = "synthetic_export";
const REFERENCE: &str = "REFERENCE_OUTPUTS.sha256";

const W: u32 = 64;
const H: u32 = 48;
const UM_PER_PX: f64 = 0.5;
/// Stage position (mm) of the top-left pixel corner.
const ORIGIN_MM: [f64; 2] = [1.0, -2.0];
const CHANNELS: usize = 256;
const COEF_A: f64 = 0.04;
const COEF_B: f64 = 0.002;
const LIVE_S: f64 = 50.0;
const REAL_S: f64 = 62.5;
const BEAM_KV: f64 = 15.0;

/// Peak shape in percent of the peak height, centred on the middle entry.
const KERNEL: [i64; 9] = [2, 9, 30, 70, 100, 70, 30, 9, 2];

struct Point {
    label: &'static str,
    px: [f64; 2],
    /// element, mass %, Z
    quant: &'static [(&'static str, f64, u32)],
    /// centre channel, height in counts
    peaks: &'static [(usize, i64)],
}

/// Point 001 sits in the bright phase, 002 and 003 in the darker one.
const POINTS: [Point; 3] = [
    Point {
        label: "001",
        px: [16.0, 12.0],
        quant: &[("Pb", 86.6, 82), ("S", 13.4, 16)],
        peaks: &[(58, 4000), (61, 600)],
    },
    Point {
        label: "002",
        px: [40.0, 30.0],
        quant: &[("Zn", 67.1, 30), ("S", 32.9, 16)],
        peaks: &[(25, 1500), (58, 3000), (216, 1200), (239, 200)],
    },
    Point {
        label: "003",
        px: [48.0, 36.0],
        quant: &[("Zn", 67.1, 30), ("S", 32.9, 16)],
        peaks: &[(25, 1350), (58, 2700), (216, 1080), (239, 180)],
    },
];

fn source_name(p: &Point) -> String {
    format!("synthetic_{}.SP3", p.label)
}

fn msa_name(p: &Point) -> String {
    format!("P{}.msa", p.label)
}

fn csv_name(p: &Point) -> String {
    format!("P{}.csv", p.label)
}

fn position_mm(p: &Point) -> [f64; 2] {
    [
        ORIGIN_MM[0] + p.px[0] * UM_PER_PX / 1e3,
        ORIGIN_MM[1] + p.px[1] * UM_PER_PX / 1e3,
    ]
}

/// Integer-only spectrum: a sloping background with a little ripple, plus peaks.
fn counts(p: &Point) -> Vec<i64> {
    let mut c: Vec<i64> = (0..CHANNELS as i64)
        .map(|ch| (20 - ch / 16).max(4) + (ch * 7) % 5)
        .collect();
    for &(centre, height) in p.peaks {
        for (j, k) in KERNEL.iter().enumerate() {
            let ch = centre as i64 + j as i64 - 4;
            if (0..CHANNELS as i64).contains(&ch) {
                c[ch as usize] += height * k / 100;
            }
        }
    }
    c
}

/// Dark textured background, a bright square around point 001 and a mid-grey
/// rectangle around points 002 and 003.
fn pixels() -> Vec<u8> {
    let mut px = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            let g = if (10..=22).contains(&x) && (6..=18).contains(&y) {
                200 + (x + y) % 3
            } else if (34..=54).contains(&x) && (24..=42).contains(&y) {
                120 + (x + 2 * y) % 3
            } else {
                60 + (3 * x + 5 * y) % 7
            };
            px.push(g as u8);
        }
    }
    px
}

/// Little-endian baseline TIFF: one IFD, one strip, resolution in pixels per cm.
fn tiff(px: &[u8], description: &str) -> Vec<u8> {
    const SHORT: u16 = 3;
    const ASCII: u16 = 2;
    const LONG: u16 = 4;
    const RATIONAL: u16 = 5;
    let n_tags: u32 = 13;
    let ifd_len = 2 + 12 * n_tags + 4;
    let xres_off = 8 + ifd_len;
    let yres_off = xres_off + 8;
    let desc_off = yres_off + 8;
    let mut desc = description.as_bytes().to_vec();
    desc.push(0);
    let desc_len = desc.len() as u32;
    let strip_off = (desc_off + desc_len + 1) & !1;
    let px_per_cm = (1e4 / UM_PER_PX) as u32;

    let mut b = Vec::new();
    b.extend_from_slice(b"II");
    b.extend_from_slice(&42u16.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(n_tags as u16).to_le_bytes());
    let tags: [(u16, u16, u32, u32); 13] = [
        (256, SHORT, 1, W),
        (257, SHORT, 1, H),
        (258, SHORT, 1, 8),
        (259, SHORT, 1, 1),
        (262, SHORT, 1, 1),
        (270, ASCII, desc_len, desc_off),
        (273, LONG, 1, strip_off),
        (277, SHORT, 1, 1),
        (278, SHORT, 1, H),
        (279, LONG, 1, W * H),
        (282, RATIONAL, 1, xres_off),
        (283, RATIONAL, 1, yres_off),
        (296, SHORT, 1, 3),
    ];
    for (tag, typ, count, value) in tags {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&typ.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        if typ == SHORT {
            b.extend_from_slice(&(value as u16).to_le_bytes());
            b.extend_from_slice(&[0, 0]);
        } else {
            b.extend_from_slice(&value.to_le_bytes());
        }
    }
    b.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..2 {
        b.extend_from_slice(&px_per_cm.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
    }
    b.extend_from_slice(&desc);
    b.resize(strip_off as usize, 0);
    b.extend_from_slice(px);
    b
}

fn crlf(lines: &[String]) -> Vec<u8> {
    let mut s = lines.join("\r\n");
    s.push_str("\r\n");
    s.into_bytes()
}

fn msa(p: &Point, c: &[i64]) -> Vec<u8> {
    let kw = |k: &str, v: String| format!("#{k:<12}: {v}");
    let user = |k: &str, v: String| format!("##{k:<11}: {v}");
    let [x_mm, y_mm] = position_mm(p);
    let mut l = vec![
        kw("FORMAT", "EMSA/MAS Spectral Data File".into()),
        kw("VERSION", "1.0".into()),
        kw("TITLE", format!("Synthetic spectrum, point {}", p.label)),
        kw("DATE", "01-JAN-2026".into()),
        kw("TIME", "12:00:00".into()),
        kw("OWNER", "semeds-core synthetic fixture".into()),
        kw("NPOINTS", c.len().to_string()),
        kw("NCOLUMNS", "1".into()),
        kw("XUNITS", "keV".into()),
        kw("YUNITS", "counts".into()),
        kw("DATATYPE", "Y".into()),
        kw("XPERCHAN", format!("{COEF_A:?}")),
        kw("OFFSET", format!("{COEF_B:?}")),
        kw("SIGNALTYPE", "EDS".into()),
        kw("BEAMKV", format!("{BEAM_KV:?}")),
        kw("XPOSITION", format!("{x_mm:?}")),
        kw("YPOSITION", format!("{y_mm:?}")),
        kw("LIVETIME", format!("{LIVE_S:?}")),
        kw("REALTIME", format!("{REAL_S:?}")),
        kw(
            "COMMENT",
            "Synthetic test data: every value is made up.".into(),
        ),
        user("POINT", p.label.into()),
        user("XPIXEL", format!("{:?}", p.px[0])),
        user("YPIXEL", format!("{:?}", p.px[1])),
        user("UMPERPIXEL", format!("{UM_PER_PX:?}")),
        kw("SPECTRUM", "Spectral Data Starts Here".into()),
    ];
    l.extend(c.iter().map(|v| format!("{v},")));
    l.push(kw("ENDOFDATA", String::new()));
    crlf(&l)
}

fn csv(c: &[i64]) -> Vec<u8> {
    let mut l = vec!["channel,energy_keV,counts".to_string()];
    l.extend(
        c.iter()
            .enumerate()
            .map(|(ch, v)| format!("{ch},{:.6},{v}", COEF_B + COEF_A * ch as f64)),
    );
    crlf(&l)
}

/// The whole fixture: path relative to `tests/fixtures/` -> bytes.
fn build() -> BTreeMap<String, Vec<u8>> {
    let mut out: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let px = pixels();
    let image_sha = sha256_hex(&px);
    let desc = json!({"source": "synthetic", "source_sha256": image_sha, "um_per_px": UM_PER_PX});
    out.insert("image.tif".into(), tiff(&px, &desc.to_string()));

    let mut spectra = serde_json::Map::new();
    for p in &POINTS {
        let c = counts(p);
        out.insert(msa_name(p), msa(p, &c));
        out.insert(csv_name(p), csv(&c));
        let quant: BTreeMap<&str, f64> = p.quant.iter().map(|&(e, w, _)| (e, w)).collect();
        let z: BTreeMap<&str, u32> = p.quant.iter().map(|&(e, _, z)| (e, z)).collect();
        spectra.insert(
            source_name(p),
            json!({
                "point": p.label,
                "exports": {"msa": msa_name(p), "csv": csv_name(p)},
                "calibration": {"CoefA_keV_per_channel": COEF_A, "CoefB_keV": COEF_B},
                "live_time_s": LIVE_S,
                "real_time_s": REAL_S,
                "voltage_kV": BEAM_KV,
                "num_channels": CHANNELS,
                "position": {"position_mm": position_mm(p), "position_px": p.px},
                "raw_data": {
                    "dtype": "int32 little-endian",
                    "count": CHANNELS,
                    "sum": c.iter().sum::<i64>(),
                    "sha256_of_bytes": counts_i32_le_sha256(&c).expect("fits int32"),
                },
                "jeol_quant_mass_pct": quant,
                "jeol_identified_elements": z,
            }),
        );
    }

    let outputs: BTreeMap<&String, String> = out
        .iter()
        .map(|(name, bytes)| (name, sha256_hex(bytes)))
        .collect();
    let meta = json!({
        "schema": "semeds-core synthetic fixture",
        "note": "Synthetic test data: every value is made up; nothing here is a measurement.",
        "generator": {"script": "tests/synthetic.rs", "version": "1", "license": "Apache-2.0"},
        "inputs_unchanged_after_run": true,
        "outputs_sha256": outputs,
        "view": {
            "view": "synthetic",
            "Volt_kV": BEAM_KV,
            "um_per_px": UM_PER_PX,
            "image_origin_mm": ORIGIN_MM,
            "image_px": [W, H],
        },
        "image": {"file": "synthetic", "sha256": image_sha, "export": "image.tif", "signal": "BSE"},
        "spectra": spectra,
        "validation": [{"group": "synthetic", "name": "fixture generated", "status": "PASS"}],
    });
    let mut meta_bytes = serde_json::to_string_pretty(&meta)
        .expect("serialise")
        .into_bytes();
    meta_bytes.push(b'\n');
    out.insert("metadata.json".into(), meta_bytes);

    let reference: String = out
        .iter()
        .map(|(name, bytes)| format!("{} *{name}\n", sha256_hex(bytes)))
        .collect();
    let mut all: BTreeMap<String, Vec<u8>> = out
        .into_iter()
        .map(|(name, bytes)| (format!("{EXPORT_DIR}/{name}"), bytes))
        .collect();
    all.insert(REFERENCE.into(), reference.into_bytes());
    all
}

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

/// Writes the fixture under `root` (a fresh folder) and returns the export folder.
fn write_to(root: &Path) -> PathBuf {
    let _ = std::fs::remove_dir_all(root);
    for (rel, bytes) in build() {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }
    root.join(EXPORT_DIR)
}

fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn with_oracle() -> ReplayOptions<'static> {
    ReplayOptions {
        pixel_oracle: Some((ORACLE, &tiff_crate_decode)),
        ..Default::default()
    }
}

/// The committed files in `tests/fixtures/` equal the generator's output.
#[test]
fn synthetic_fixture_is_up_to_date() {
    let root = fixtures_dir();
    if std::env::var_os("SEMEDS_BLESS").is_some() {
        write_to(&root);
        println!("rewrote {}", root.display());
        return;
    }
    let want = build();
    let mut problems = Vec::new();
    for (rel, bytes) in &want {
        match std::fs::read(root.join(rel)) {
            Ok(have) if &have == bytes => {}
            Ok(_) => problems.push(format!("{rel}: differs")),
            Err(e) => problems.push(format!("{rel}: {e}")),
        }
    }
    for e in std::fs::read_dir(root.join(EXPORT_DIR)).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        if !want.contains_key(&format!("{EXPORT_DIR}/{name}")) {
            problems.push(format!(
                "{EXPORT_DIR}/{name}: not produced by the generator"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "tests/fixtures is out of date (rerun with SEMEDS_BLESS=1):\n{}",
        problems.join("\n")
    );
}

#[test]
fn synthetic_export_all_checks_pass() {
    let dir = write_to(&tmp("synthetic_pass"));
    let report = replay(&dir, &with_oracle()).expect("metadata.json readable");
    let text = report.render();
    std::fs::write(tmp("replay_report_synthetic.txt"), &text).unwrap();
    println!("{text}");
    let bad = not_passed(&report);
    assert!(bad.is_empty(), "checks not passed:\n{}", bad.join("\n"));
    // 3 integrity + 4 TIFF + 9 per spectrum x 3 + 2 physics
    assert_eq!(report.results.len(), 36, "number of checks");
    assert!(report.all_passed());
    assert_eq!(report.points.len(), 3, "three analysis points measured");
    // grey levels follow the made-up phases: Z-bar ~73 bright, ~25 darker
    let grey = |label: &str| {
        report
            .points
            .iter()
            .find(|p| p.point == label)
            .map(|p| p.bse_grey_3x3)
            .unwrap()
    };
    assert!(grey("001") > 199.0 && grey("002") < 123.0 && grey("003") < 123.0);
}

/// One changed count must fail the hashes and the CSV/MSA comparison, while the
/// MSA syntax and the untouched spectra still pass.
#[test]
fn synthetic_tampered_copy_fails() {
    let root = tmp("synthetic_tampered");
    let dir = write_to(&root);
    let msa = dir.join("P001.msa");
    let text = std::fs::read_to_string(&msa).unwrap();
    let marker = "Spectral Data Starts Here\r\n";
    let at = text.find(marker).expect("data block") + marker.len();
    let mut bytes = text.into_bytes();
    bytes[at] = if bytes[at] == b'9' {
        b'8'
    } else {
        bytes[at] + 1
    };
    std::fs::write(&msa, bytes).unwrap();

    let report = replay(&dir, &with_oracle()).unwrap();
    let st = |name: &str| status(&report, name);
    assert_eq!(
        st("artifacts match metadata.json outputs_sha256"),
        Some(Status::Fail)
    );
    assert_eq!(
        st("artifacts match frozen REFERENCE_OUTPUTS.sha256"),
        Some(Status::Fail)
    );
    assert_eq!(st("P001.msa: strict EMSA/MSA syntax"), Some(Status::Pass));
    assert_eq!(
        st("P001.msa: int32-LE counts hash == RawData record in .SP3"),
        Some(Status::Fail)
    );
    assert_eq!(
        st("P001.csv: energy == OFFSET + XPERCHAN*channel, counts == MSA"),
        Some(Status::Fail)
    );
    assert_eq!(
        st("P002.msa: int32-LE counts hash == RawData record in .SP3"),
        Some(Status::Pass)
    );
    assert_eq!(
        st(&format!("strip bytes == {ORACLE} decode")),
        Some(Status::Pass)
    );
    assert!(!report.all_passed());
    std::fs::remove_dir_all(&root).unwrap();
}

/// Without the optional inputs, the reference and pixel checks are SKIP, never PASS.
#[test]
fn synthetic_optional_checks_skip() {
    let root = tmp("synthetic_skip");
    let dir = write_to(&root);
    std::fs::remove_file(root.join(REFERENCE)).unwrap();
    let report = replay(&dir, &ReplayOptions::default()).unwrap();
    assert_eq!(report.failed(), 0, "{}", not_passed(&report).join("\n"));
    assert_eq!(report.skipped(), 2);
    assert_eq!(
        status(&report, "strip bytes == independent decode"),
        Some(Status::Skip)
    );
    assert!(!report.all_passed());
    std::fs::remove_dir_all(&root).unwrap();
}

/// A file name in metadata.json that leaves the export folder is refused.
#[test]
fn synthetic_metadata_cannot_escape_folder() {
    let root = tmp("synthetic_escape");
    let dir = write_to(&root);
    let meta_path = dir.join("metadata.json");
    let text = std::fs::read_to_string(&meta_path).unwrap();
    let text = text.replace("\"export\": \"image.tif\"", "\"export\": \"../image.tif\"");
    std::fs::write(&meta_path, text).unwrap();
    std::fs::copy(dir.join("image.tif"), root.join("image.tif")).unwrap();
    let report = replay(&dir, &with_oracle()).unwrap();
    let ifd = "own IFD parser: size / 8 bit / 1 sample / uncompressed / MinIsBlack / single IFD";
    assert_eq!(status(&report, ifd), Some(Status::Fail));
    assert!(
        report
            .results
            .iter()
            .any(|r| r.detail.contains("not inside the export folder")),
        "the refusal is reported"
    );
    std::fs::remove_dir_all(&root).unwrap();
}
