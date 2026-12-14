// SPDX-License-Identifier: Apache-2.0
//! The parts of an export's `metadata.json` this crate uses. Unknown fields are
//! ignored, so the exporter can add fields without breaking the reader.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Metadata {
    pub generator: Generator,
    /// Whether the exporter found its inputs unchanged after the run.
    pub inputs_unchanged_after_run: bool,
    /// File name (relative to the export folder) -> SHA-256 hex.
    pub outputs_sha256: BTreeMap<String, String>,
    pub view: View,
    pub image: Image,
    /// Source spectrum file name (e.g. `010000.SP3`) -> spectrum record.
    pub spectra: BTreeMap<String, Spectrum>,
    /// The exporter's own validation results.
    pub validation: Vec<Validation>,
    #[serde(default)]
    pub project: BTreeMap<String, serde_json::Value>,
}

impl Metadata {
    pub fn read(path: &Path) -> crate::Result<Metadata> {
        let bytes = crate::read_file(path)?;
        serde_json::from_slice(&bytes).map_err(|source| crate::Error::Json {
            path: path.to_path_buf(),
            source,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Generator {
    pub script: String,
    pub version: String,
    #[serde(default)]
    pub license: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct View {
    /// Name of the view, e.g. `View001`.
    #[serde(default)]
    pub view: Option<String>,
    #[serde(rename = "Mag", default)]
    pub mag: Option<f64>,
    #[serde(rename = "Volt_kV", default)]
    pub volt_kv: Option<f64>,
    /// Pixel size of the exported image in micrometres.
    pub um_per_px: f64,
    /// Stage coordinates (mm) of the image's top-left pixel corner; x right, y down.
    pub image_origin_mm: [f64; 2],
    /// Image size in pixels: [width, height].
    pub image_px: [u32; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Image {
    /// Source image path inside the original session.
    #[serde(default)]
    pub file: Option<String>,
    /// SHA-256 of the source image.
    pub sha256: String,
    /// Exported file name, e.g. `000000.tif`.
    pub export: String,
    #[serde(default)]
    pub signal: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Spectrum {
    /// Point label, e.g. `001`.
    pub point: String,
    pub exports: Exports,
    pub calibration: Calibration,
    pub live_time_s: f64,
    pub real_time_s: f64,
    #[serde(rename = "voltage_kV")]
    pub voltage_kv: f64,
    pub num_channels: usize,
    pub position: Position,
    pub raw_data: RawData,
    /// JEOL quantification, element symbol -> mass %.
    #[serde(default)]
    pub jeol_quant_mass_pct: BTreeMap<String, f64>,
    /// Identified elements, symbol -> atomic number.
    #[serde(default)]
    pub jeol_identified_elements: BTreeMap<String, u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Exports {
    pub msa: String,
    pub csv: String,
    #[serde(default)]
    pub tree_json: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Calibration {
    /// keV per channel (MSA `XPERCHAN`).
    #[serde(rename = "CoefA_keV_per_channel")]
    pub coef_a_kev_per_channel: f64,
    /// keV at channel 0 (MSA `OFFSET`).
    #[serde(rename = "CoefB_keV")]
    pub coef_b_kev: f64,
}

impl Calibration {
    /// `E = CoefB + CoefA * channel`, in keV.
    pub fn energy_kev(&self, channel: f64) -> f64 {
        self.coef_b_kev + self.coef_a_kev_per_channel * channel
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Position {
    /// Stage position of the analysis point in mm: [x, y].
    pub position_mm: [f64; 2],
    /// Position in image pixels: [x, y].
    pub position_px: [f64; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawData {
    /// SHA-256 of the original counts record (int32 little-endian).
    pub sha256_of_bytes: String,
    /// Sum of all counts.
    pub sum: i64,
    #[serde(default)]
    pub count: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Validation {
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// `PASS`, `WARN` or `FAIL`.
    pub status: String,
}
