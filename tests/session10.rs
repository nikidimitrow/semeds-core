// SPDX-License-Identifier: Apache-2.0
//! Replays the checks of `replay_10/replay_points.py` against the exports of
//! JEOL session `10` and compares the result with the Python report.
//!
//! The session data is not part of this repository. It is read from
//! `$SEMEDS_SESSION10_DIR`, or by default from `../jeol_sp3_export/out` next to
//! this crate. If the variable is unset and the default folder is missing, the
//! tests print SKIP and pass; if the variable is set, the folder must exist.
//! The Python report is read from `$SEMEDS_PY_REPORT`, by default
//! `../replay_10/out/replay_report.txt`.

mod common;

use common::{ORACLE, tiff_crate_decode};
use semeds_core::checks::{ReplayOptions, Report, Status, replay};
use std::path::{Path, PathBuf};

/// Checks in `replay_10/out/replay_report.txt`.
const PYTHON_CHECKS: usize = 54;

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn exports_dir() -> Option<PathBuf> {
    match std::env::var_os("SEMEDS_SESSION10_DIR") {
        Some(p) => {
            let p = PathBuf::from(p);
            assert!(
                p.join("metadata.json").is_file(),
                "SEMEDS_SESSION10_DIR={} has no metadata.json",
                p.display()
            );
            Some(p)
        }
        None => {
            let p = manifest_dir()
                .join("..")
                .join("jeol_sp3_export")
                .join("out");
            if p.join("metadata.json").is_file() {
                Some(p)
            } else {
                eprintln!(
                    "SKIP: session 10 exports not found at {} (set SEMEDS_SESSION10_DIR)",
                    p.display()
                );
                None
            }
        }
    }
}

fn run(dir: &Path) -> Report {
    let opts = ReplayOptions {
        pixel_oracle: Some((ORACLE, &tiff_crate_decode)),
        ..Default::default()
    };
    let report = replay(dir, &opts).expect("metadata.json readable");
    let text = report.render();
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("replay_report_rust.txt");
    std::fs::write(&out, &text).expect("write report");
    println!("{text}\nreport written to {}", out.display());
    report
}

#[test]
fn session10_all_checks_pass() {
    let Some(dir) = exports_dir() else { return };
    let report = run(&dir);
    let not_passed: Vec<String> = report
        .results
        .iter()
        .filter(|r| r.status != Status::Pass)
        .map(|r| format!("{} {}: {}", r.status.as_str(), r.name, r.detail))
        .collect();
    assert!(
        not_passed.is_empty(),
        "checks not passed:\n{}",
        not_passed.join("\n")
    );
    assert_eq!(report.results.len(), PYTHON_CHECKS, "number of checks");
    assert!(report.all_passed());
    assert_eq!(report.points.len(), 5, "five analysis points measured");
}

/// The Rust report body (every section from `[integrity]` to the last check,
/// physics table included) must equal the Python report line for line. The one
/// expected difference is the name of the second TIFF decoder.
#[test]
fn session10_matches_python_report() {
    let Some(dir) = exports_dir() else { return };
    let py_path = std::env::var_os("SEMEDS_PY_REPORT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            manifest_dir()
                .join("..")
                .join("replay_10")
                .join("out")
                .join("replay_report.txt")
        });
    let Ok(py_text) = std::fs::read_to_string(&py_path) else {
        eprintln!("SKIP: Python report not found at {}", py_path.display());
        return;
    };
    let rs_text = run(&dir).render();

    let body = |text: &str, stop: &str| -> Vec<String> {
        text.lines()
            .skip_while(|l| *l != "[integrity]")
            .take_while(|l| !l.starts_with(stop))
            .map(|l| l.trim_end().to_string())
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .skip_while(|l| l.is_empty())
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    };
    let py: Vec<String> = body(&py_text, "outputs:")
        .into_iter()
        .map(|l| {
            l.replace(
                "strip bytes == Pillow decode",
                &format!("strip bytes == {ORACLE} decode"),
            )
        })
        .collect();
    let rs = body(&rs_text, "RESULT:");
    assert!(
        py.len() > PYTHON_CHECKS,
        "Python report body looks truncated ({} lines)",
        py.len()
    );

    let mut diffs = Vec::new();
    for i in 0..py.len().max(rs.len()) {
        let (a, b) = (py.get(i), rs.get(i));
        if a != b {
            diffs.push(format!(
                "line {}:\n  python: {}\n  rust:   {}",
                i + 1,
                a.map_or("<none>", |s| s),
                b.map_or("<none>", |s| s)
            ));
        }
    }
    assert!(
        diffs.is_empty(),
        "{} line(s) differ from {}:\n{}",
        diffs.len(),
        py_path.display(),
        diffs.join("\n")
    );

    let result = |text: &str| {
        text.lines()
            .find(|l| l.starts_with("RESULT:"))
            .map(str::to_string)
    };
    assert_eq!(result(&py_text), result(&rs_text), "RESULT line");
    println!("{} lines identical to {}", py.len(), py_path.display());
}

/// A tampered copy must fail: proves the checks can fail, on the real data.
#[test]
fn session10_tampered_copy_fails() {
    let Some(dir) = exports_dir() else { return };
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("session10_tampered");
    let out = tmp.join("out");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&out).unwrap();
    // only the open-format files this crate reads (not the exporter's .diff or trees)
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
        let name = p.file_name().unwrap().to_owned();
        if matches!(ext, "msa" | "csv" | "tif") || name == "metadata.json" {
            std::fs::copy(&p, out.join(name)).unwrap();
        }
    }
    // one count in the first spectrum: 0, -> 1,  (same length, still valid MSA syntax)
    let msa = out.join("P001_010000.msa");
    let text = std::fs::read_to_string(&msa).unwrap();
    let at = text
        .find("Spectral Data Starts Here\r\n0,")
        .expect("first count is 0")
        + "Spectral Data Starts Here\r\n".len();
    let mut tampered = text.into_bytes();
    tampered[at] = b'1';
    std::fs::write(&msa, tampered).unwrap();

    let report = replay(&out, &ReplayOptions::default()).unwrap();
    let status = |name: &str| {
        report
            .results
            .iter()
            .find(|r| r.name == name)
            .map(|r| r.status)
    };
    assert_eq!(
        status("artifacts match metadata.json outputs_sha256"),
        Some(Status::Fail)
    );
    assert_eq!(
        status("P001_010000.msa: strict EMSA/MSA syntax"),
        Some(Status::Pass)
    );
    assert_eq!(
        status("P001_010000.msa: int32-LE counts hash == RawData record in .SP3"),
        Some(Status::Fail)
    );
    assert_eq!(
        status("P001_010000.csv: energy == OFFSET + XPERCHAN*channel, counts == MSA"),
        Some(Status::Fail)
    );
    assert_eq!(
        status("P002_020000.msa: int32-LE counts hash == RawData record in .SP3"),
        Some(Status::Pass)
    );
    // no REFERENCE_OUTPUTS.sha256 next to the copy and no pixel oracle -> SKIP, never PASS
    assert_eq!(
        status("artifacts match frozen REFERENCE_OUTPUTS.sha256"),
        Some(Status::Skip)
    );
    assert_eq!(
        status("strip bytes == independent decode"),
        Some(Status::Skip)
    );
    assert!(!report.all_passed());
    std::fs::remove_dir_all(&tmp).unwrap();
}
