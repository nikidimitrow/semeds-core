// SPDX-License-Identifier: Apache-2.0
//! Helpers shared by the integration tests.

#![allow(dead_code)]

use semeds_core::checks::{Report, Status};
use std::path::Path;

/// Name of the second TIFF decoder used for the pixel cross-check.
pub const ORACLE: &str = "tiff-crate";

/// Second decoder for the pixel cross-check: the `tiff` crate, independent of
/// `semeds_core::tiff`.
pub fn tiff_crate_decode(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    use ::tiff::ColorType;
    use ::tiff::decoder::{Decoder, DecodingResult};
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut d = Decoder::new(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
    let (w, h) = d.dimensions().map_err(|e| e.to_string())?;
    match d.colortype().map_err(|e| e.to_string())? {
        ColorType::Gray(8) => {}
        other => {
            return Err(format!(
                "tiff crate: colour type {other:?}, expected Gray(8)"
            ));
        }
    }
    match d.read_image().map_err(|e| e.to_string())? {
        DecodingResult::U8(px) => Ok((w, h, px)),
        _ => Err("tiff crate: not 8-bit data".into()),
    }
}

/// Status of the check named `name`, if the report has one.
pub fn status(report: &Report, name: &str) -> Option<Status> {
    report
        .results
        .iter()
        .find(|r| r.name == name)
        .map(|r| r.status)
}

/// Every check that did not pass, one line each.
pub fn not_passed(report: &Report) -> Vec<String> {
    report
        .results
        .iter()
        .filter(|r| r.status != Status::Pass)
        .map(|r| format!("{} {}: {}", r.status.as_str(), r.name, r.detail))
        .collect()
}
