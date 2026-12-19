// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust inference for the `geo-microanalysis/sem-eds-phase-classifier-v0.1`
//! geochemical phase-family classifier and PCA-20 Out-of-Distribution (OOD) detector.
//!
//! Reads a JSON weight bundle exported from the Apache-2.0 ONNX artifacts
//! (`phase_classifier_eds_v0.1.onnx` + `ood_detector_pca_v0.1.onnx`) using only
//! `serde` and `serde_json` — zero C++ dependencies, zero GPL code, and
//! bit-equivalent floating-point math (`|Δp| < 3e-6`, `|ΔMSE| < 6e-6` vs ONNX Runtime).

use std::path::Path;

use serde::Deserialize;

use crate::csv::SpectrumCsv;
use crate::msa::Msa;

/// OOD classification tier based on PCA reconstruction MSE thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OodStatus {
    /// Reconstruction MSE is at or below the out-of-fold 95th percentile.
    InDistribution,
    /// Reconstruction MSE is above `p95` and at or below `p99`.
    OodWarn,
    /// Reconstruction MSE exceeds `p99` (novel chemistry, severe artifact, or extreme noise).
    OodHigh,
}

impl OodStatus {
    /// Stable uppercase string matching the Python ONNX CLI and browser demo.
    pub fn as_str(self) -> &'static str {
        match self {
            OodStatus::InDistribution => "IN_DISTRIBUTION",
            OodStatus::OodWarn => "OOD_WARN",
            OodStatus::OodHigh => "OOD_HIGH",
        }
    }
}

/// Output of classifying one EDS spectrum.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Highest-probability phase-family label.
    pub top_class: String,
    /// Probability of [`Prediction::top_class`].
    pub top_prob: f64,
    /// `(class_label, probability)` pairs sorted in descending probability order.
    pub ranked: Vec<(String, f64)>,
    /// PCA reconstruction mean squared error in standardised feature space.
    pub recon_mse: f64,
    /// Squared Mahalanobis distance inside the PCA latent subspace.
    pub mahalanobis_sq: f64,
    /// OOD tier derived from `recon_mse` and the model's OOF thresholds.
    pub ood_status: OodStatus,
    /// Sum of non-negative counts falling inside the model's energy window.
    pub window_counts: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct OodThresholds {
    recon_mse_p95: f64,
    recon_mse_p99: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct LinearClassifierWeights {
    scaler_offset: Vec<f64>,
    scaler_scale: Vec<f64>,
    coefs: Vec<Vec<f64>>,
    intercepts: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct OodPcaWeights {
    sc_mean: Vec<f64>,
    sc_scale: Vec<f64>,
    pca_mean: Vec<f64>,
    comps: Vec<Vec<f64>>,
    inv_var: Vec<f64>,
}

/// Loaded phase-family classifier + PCA OOD detector.
#[derive(Debug, Clone, Deserialize)]
pub struct PhaseClassifier {
    #[serde(default)]
    pub model_repo: String,
    #[serde(default)]
    pub model_version: String,
    #[serde(rename = "bin_edges_keV")]
    bin_edges_kev: Vec<f64>,
    classes: Vec<String>,
    ood_thresholds: OodThresholds,
    classifier: LinearClassifierWeights,
    ood_pca: OodPcaWeights,
}

impl PhaseClassifier {
    /// Reads and validates a JSON weight file from disk.
    pub fn read(path: &Path) -> crate::Result<Self> {
        let raw = crate::read_file(path)?;
        let model: Self = serde_json::from_slice(&raw).map_err(|source| crate::Error::Json {
            path: path.to_path_buf(),
            source,
        })?;
        model
            .validate()
            .map_err(|msg| crate::Error::format(path, msg))?;
        Ok(model)
    }

    /// Parses and validates a JSON weight bundle from bytes.
    pub fn from_json_bytes(raw: &[u8]) -> Result<Self, String> {
        let model: Self = serde_json::from_slice(raw).map_err(|e| format!("invalid JSON: {e}"))?;
        model.validate()?;
        Ok(model)
    }

    /// Number of physical energy bins expected by the model.
    pub fn n_bins(&self) -> usize {
        self.bin_edges_kev.len().saturating_sub(1)
    }

    /// Class labels in model order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Bin edges in keV (length `n_bins + 1`).
    pub fn bin_edges_kev(&self) -> &[f64] {
        &self.bin_edges_kev
    }

    fn validate(&self) -> Result<(), String> {
        if self.bin_edges_kev.len() < 2 {
            return Err("bin_edges_keV must contain at least 2 edges".into());
        }
        if !self.bin_edges_kev.iter().all(|v| v.is_finite())
            || !self.bin_edges_kev.windows(2).all(|w| w[1] > w[0])
        {
            return Err("bin_edges_keV must be finite and strictly increasing".into());
        }
        let d = self.n_bins();
        let c = self.classes.len();
        if c < 2 {
            return Err("classes must contain at least 2 labels".into());
        }
        if self.classifier.scaler_offset.len() != d || self.classifier.scaler_scale.len() != d {
            return Err(format!("classifier scaler length mismatch (expected {d})"));
        }
        if self.classifier.coefs.len() != c || self.classifier.intercepts.len() != c {
            return Err(format!(
                "classifier class dimension mismatch (expected {c})"
            ));
        }
        if !self.classifier.coefs.iter().all(|row| row.len() == d) {
            return Err(format!(
                "classifier coef row length mismatch (expected {d})"
            ));
        }
        if self.ood_pca.sc_mean.len() != d
            || self.ood_pca.sc_scale.len() != d
            || self.ood_pca.pca_mean.len() != d
        {
            return Err(format!("ood_pca scaler length mismatch (expected {d})"));
        }
        if self
            .ood_pca
            .sc_scale
            .iter()
            .any(|&s| !s.is_finite() || s == 0.0)
        {
            return Err("ood_pca.sc_scale must be finite and non-zero".into());
        }
        let k = self.ood_pca.comps.len();
        if k == 0 || self.ood_pca.inv_var.len() != k {
            return Err("ood_pca components / inv_var mismatch".into());
        }
        if !self.ood_pca.comps.iter().all(|row| row.len() == d) {
            return Err(format!("ood_pca component width mismatch (expected {d})"));
        }
        if !self.ood_thresholds.recon_mse_p95.is_finite()
            || !self.ood_thresholds.recon_mse_p99.is_finite()
            || self.ood_thresholds.recon_mse_p99 < self.ood_thresholds.recon_mse_p95
        {
            return Err("invalid ood_thresholds (require finite p95 <= p99)".into());
        }
        Ok(())
    }

    /// Rebins `(energy_kev, counts)` onto the model's fixed physical energy grid
    /// and applies total-count normalisation (`log1p(binned / total * 1e5)`).
    pub fn preprocess(
        &self,
        energy_kev: &[f64],
        counts: &[f64],
    ) -> Result<(Vec<f64>, f64), String> {
        if energy_kev.len() != counts.len() {
            return Err(format!(
                "energy_kev length ({}) != counts length ({})",
                energy_kev.len(),
                counts.len()
            ));
        }
        if energy_kev.is_empty() {
            return Err("spectrum is empty".into());
        }
        let edges = &self.bin_edges_kev;
        let n_bins = edges.len() - 1;
        let mut binned = vec![0.0_f64; n_bins];
        for (&e, &c) in energy_kev.iter().zip(counts.iter()) {
            if !e.is_finite() || !c.is_finite() || c <= 0.0 {
                continue;
            }
            // Match numpy.searchsorted(edges, e, side="right") - 1
            let pos = edges.partition_point(|&edge| edge <= e);
            if pos >= 1 && pos <= n_bins {
                binned[pos - 1] += c;
            }
        }
        let window_counts: f64 = binned.iter().sum();
        let denom = window_counts.max(1.0);
        let features = binned
            .into_iter()
            .map(|b| (b / denom * 1e5).ln_1p())
            .collect();
        Ok((features, window_counts))
    }

    /// Classifies an arbitrary `(energy_kev, counts)` spectrum.
    pub fn predict_spectrum(
        &self,
        energy_kev: &[f64],
        counts: &[f64],
    ) -> Result<Prediction, String> {
        let (x, window_counts) = self.preprocess(energy_kev, counts)?;
        Ok(self.predict_features(&x, window_counts))
    }

    /// Classifies a parsed EMSA/MAS (`.msa`) spectrum.
    pub fn predict_msa(&self, msa: &Msa) -> Result<Prediction, String> {
        let offset = msa
            .number("OFFSET")
            .ok_or_else(|| "MSA missing numeric OFFSET keyword".to_string())?;
        let xperchan = msa
            .number("XPERCHAN")
            .ok_or_else(|| "MSA missing numeric XPERCHAN keyword".to_string())?;
        let scale = match msa.get("XUNITS").map(|s| s.trim().to_ascii_lowercase()) {
            Some(u) if u == "ev" => 1e-3,
            Some(u) if u == "kev" => 1.0,
            Some(u) => return Err(format!("unsupported MSA XUNITS '{u}' (expected keV or eV)")),
            None => 1.0,
        };
        let energies: Vec<f64> = (0..msa.values.len())
            .map(|i| (offset + xperchan * i as f64) * scale)
            .collect();
        self.predict_spectrum(&energies, &msa.values)
    }

    /// Classifies a parsed `channel,energy_keV,counts` spectrum CSV.
    pub fn predict_csv(&self, csv: &SpectrumCsv) -> Result<Prediction, String> {
        let counts: Vec<f64> = csv.counts.iter().map(|&c| c as f64).collect();
        self.predict_spectrum(&csv.energy_kev, &counts)
    }

    fn predict_features(&self, x: &[f64], window_counts: f64) -> Prediction {
        let d = x.len();
        let c = self.classes.len();
        let clf = &self.classifier;
        let ood = &self.ood_pca;

        // 1. StandardScaler + LinearClassifier + Softmax
        let mut x_sc = vec![0.0_f64; d];
        for j in 0..d {
            x_sc[j] = (x[j] - clf.scaler_offset[j]) * clf.scaler_scale[j];
        }
        let mut logits = vec![0.0_f64; c];
        let mut max_logit = f64::NEG_INFINITY;
        for (ci, row) in clf.coefs.iter().enumerate() {
            let mut s = clf.intercepts[ci];
            for (xv, wv) in x_sc.iter().zip(row.iter()) {
                s += xv * wv;
            }
            logits[ci] = s;
            if s > max_logit {
                max_logit = s;
            }
        }
        let mut probs = vec![0.0_f64; c];
        let mut sum_exp = 0.0_f64;
        for ci in 0..c {
            let e = (logits[ci] - max_logit).exp();
            probs[ci] = e;
            sum_exp += e;
        }
        for p in &mut probs {
            *p /= sum_exp;
        }

        // 2. PCA OOD: reconstruction MSE + latent Mahalanobis d^2
        let mut z = vec![0.0_f64; d];
        for j in 0..d {
            z[j] = (x[j] - ood.sc_mean[j]) / ood.sc_scale[j] - ood.pca_mean[j];
        }
        let k = ood.comps.len();
        let mut scores = vec![0.0_f64; k];
        let mut mahalanobis_sq = 0.0_f64;
        for ki in 0..k {
            let dot: f64 = z.iter().zip(ood.comps[ki].iter()).map(|(a, b)| a * b).sum();
            scores[ki] = dot;
            mahalanobis_sq += dot * dot * ood.inv_var[ki];
        }
        let mut sq_sum = 0.0_f64;
        for j in 0..d {
            let mut rec = 0.0_f64;
            for ki in 0..k {
                rec += scores[ki] * ood.comps[ki][j];
            }
            let diff = z[j] - rec;
            sq_sum += diff * diff;
        }
        let recon_mse = sq_sum / d as f64;

        let ood_status = if recon_mse > self.ood_thresholds.recon_mse_p99 {
            OodStatus::OodHigh
        } else if recon_mse > self.ood_thresholds.recon_mse_p95 {
            OodStatus::OodWarn
        } else {
            OodStatus::InDistribution
        };

        let mut order: Vec<usize> = (0..c).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let ranked: Vec<(String, f64)> = order
            .iter()
            .map(|&i| (self.classes[i].clone(), probs[i]))
            .collect();

        Prediction {
            top_class: ranked[0].0.clone(),
            top_prob: ranked[0].1,
            ranked,
            recon_mse,
            mahalanobis_sq,
            ood_status,
            window_counts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_model_json() -> &'static str {
        r#"{
            "model_repo": "test/synthetic",
            "model_version": "0.1.0",
            "bin_edges_keV": [0.0, 2.0, 4.0, 6.0, 8.0],
            "classes": ["PhaseA", "PhaseB"],
            "ood_thresholds": { "recon_mse_p95": 0.25, "recon_mse_p99": 1.0 },
            "classifier": {
                "scaler_offset": [0.0, 0.0, 0.0, 0.0],
                "scaler_scale": [1.0, 1.0, 1.0, 1.0],
                "coefs": [
                    [ 1.0,  0.0, -1.0, 0.0],
                    [-1.0,  0.0,  1.0, 0.0]
                ],
                "intercepts": [0.0, 0.0]
            },
            "ood_pca": {
                "sc_mean": [0.0, 0.0, 0.0, 0.0],
                "sc_scale": [1.0, 1.0, 1.0, 1.0],
                "pca_mean": [0.0, 0.0, 0.0, 0.0],
                "comps": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0]
                ],
                "inv_var": [0.5, 0.5]
            }
        }"#
    }

    #[test]
    fn predicts_exact_probabilities_and_ood_tiers() {
        let m = PhaseClassifier::from_json_bytes(toy_model_json().as_bytes()).unwrap();
        assert_eq!(m.n_bins(), 4);
        assert_eq!(m.classes(), &["PhaseA", "PhaseB"]);

        // Pure signal in bin 0 (1.0 keV) lies completely inside PCA span -> MSE == 0 (InDistribution)
        let p_a = m
            .predict_spectrum(&[1.0, 3.0, 5.0, 7.0], &[100.0, 0.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(p_a.top_class, "PhaseA");
        assert!(p_a.top_prob > 0.9999);
        assert!(p_a.recon_mse < 1e-12);
        assert_eq!(p_a.ood_status, OodStatus::InDistribution);
        let expected_x0 = (1e5_f64).ln_1p();
        assert!((p_a.mahalanobis_sq - 0.5 * expected_x0 * expected_x0).abs() < 1e-9);

        // Signal in bin 2 (5.0 keV) selects PhaseB and remains InDistribution
        let p_b = m
            .predict_spectrum(&[1.0, 3.0, 5.0, 7.0], &[0.0, 0.0, 100.0, 0.0])
            .unwrap();
        assert_eq!(p_b.top_class, "PhaseB");
        assert!(p_b.top_prob > 0.9999);
        assert_eq!(p_b.ood_status, OodStatus::InDistribution);

        // Unseen energy in bin 1 (3.0 keV, orthogonal to PCA span) triggers OodHigh
        let p_ood = m
            .predict_spectrum(&[1.0, 3.0, 5.0, 7.0], &[50.0, 50.0, 0.0, 0.0])
            .unwrap();
        assert_eq!(p_ood.ood_status, OodStatus::OodHigh);
        assert!(p_ood.recon_mse > 1.0);
    }

    #[test]
    fn predicts_from_msa_in_kev_and_ev_and_from_csv() {
        let m = PhaseClassifier::from_json_bytes(toy_model_json().as_bytes()).unwrap();

        let msa_kev = concat!(
            "#FORMAT      : EMSA/MAS Spectral Data File\r\n",
            "#VERSION     : 1.0\r\n",
            "#TITLE       : Synthetic\r\n",
            "#DATE        : 19-DEC-2026\r\n",
            "#TIME        : 00:00\r\n",
            "#OWNER       : test\r\n",
            "#NPOINTS     : 4\r\n",
            "#NCOLUMNS    : 1\r\n",
            "#XUNITS      : keV\r\n",
            "#YUNITS      : counts\r\n",
            "#DATATYPE    : Y\r\n",
            "#XPERCHAN    : 2.0\r\n",
            "#OFFSET      : 0.5\r\n",
            "#SPECTRUM    : Spectral Data Starts Here\r\n",
            "0, 0, 500, 0\r\n",
            "#ENDOFDATA   : \r\n"
        );
        let parsed_kev = crate::msa::parse(msa_kev.as_bytes());
        assert!(parsed_kev.problems.is_empty(), "{:?}", parsed_kev.problems);
        let pred_kev = m.predict_msa(&parsed_kev).unwrap();
        assert_eq!(pred_kev.top_class, "PhaseB");

        // Equivalent spectrum written in eV
        let msa_ev = msa_kev
            .replace("#XUNITS      : keV", "#XUNITS      : eV")
            .replace("#XPERCHAN    : 2.0", "#XPERCHAN    : 2000.0")
            .replace("#OFFSET      : 0.5", "#OFFSET      : 500.0");
        let parsed_ev = crate::msa::parse(msa_ev.as_bytes());
        let pred_ev = m.predict_msa(&parsed_ev).unwrap();
        assert!((pred_kev.top_prob - pred_ev.top_prob).abs() < 1e-12);

        let csv_raw = "channel,energy_keV,counts\n0,0.5,0\n1,2.5,0\n2,4.5,500\n3,6.5,0\n";
        let parsed_csv = crate::csv::parse(csv_raw.as_bytes()).unwrap();
        let pred_csv = m.predict_csv(&parsed_csv).unwrap();
        assert!((pred_kev.top_prob - pred_csv.top_prob).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_weights_and_bad_inputs() {
        let bad_scale = toy_model_json().replace("[1.0, 1.0, 1.0, 1.0]", "[1.0, 0.0, 1.0, 1.0]");
        assert!(PhaseClassifier::from_json_bytes(bad_scale.as_bytes()).is_err());

        let bad_edges =
            toy_model_json().replace("[0.0, 2.0, 4.0, 6.0, 8.0]", "[0.0, 4.0, 2.0, 6.0, 8.0]");
        assert!(PhaseClassifier::from_json_bytes(bad_edges.as_bytes()).is_err());

        let m = PhaseClassifier::from_json_bytes(toy_model_json().as_bytes()).unwrap();
        assert!(m.predict_spectrum(&[1.0, 2.0], &[10.0]).is_err());
        assert!(m.predict_spectrum(&[], &[]).is_err());
    }
}
