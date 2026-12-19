// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust count-invariant Out-of-Distribution (OOD) detector (`v0.2`) using
//! Overdispersed-Poisson (Negative Binomial) KL-NMF deviance and automatic
//! unexplained X-ray peak energy attribution.
//!
//! Reads `ood_v02_weights.json` using only `serde` and `serde_json` — zero C++
//! dependencies, zero GPL code, and numerical parity with
//! `ood_detector_klnmf_nb_v0.2.onnx` across 5 orders of magnitude in counts
//! (`N = 200` single pixels to `N = 10^8` certified standards).

use std::path::Path;

use serde::Deserialize;

use crate::csv::SpectrumCsv;
use crate::msa::Msa;
use crate::phase_classifier::OodStatus;

/// Calibrated out-of-fold NB-deviance thresholds.
#[derive(Debug, Clone, Deserialize)]
pub struct OodNbThresholds {
    /// Universal 95th-percentile threshold across all count regimes (`OOD_WARN`).
    pub universal_warn_p95: f64,
    /// Universal 98th-percentile threshold across all count regimes (`OOD_HIGH`).
    pub universal_high_p98: f64,
    /// Fast-map (~625 cts/px) 99th-percentile threshold for single-pixel inclusion hunting.
    pub fast_map_1px_p99: f64,
}

/// Output of scoring one EDS spectrum with [`OodKlNmfNb`].
#[derive(Debug, Clone)]
pub struct OodNbResult {
    /// Mean of the top-`top_m` positive-excess Negative-Binomial deviance bins.
    pub ood_nb_top4: f64,
    /// Mean Negative-Binomial deviance across all energy bins.
    pub ood_nb_mean: f64,
    /// Center energy (keV) of the bin with maximum unexplained positive excess.
    pub peak_energy_kev: f64,
    /// Universal OOD status (`IN_DISTRIBUTION`, `OOD_WARN`, `OOD_HIGH`).
    pub ood_status: OodStatus,
    /// Whether `ood_nb_top4` exceeds the single-pixel fast-map `p99` threshold.
    pub above_fast_1px_p99: bool,
    /// Sum of non-negative counts falling inside the model's energy window.
    pub window_counts: f64,
}

/// Loaded Overdispersed-Poisson KL-NMF (`v0.2`) OOD detector.
#[derive(Debug, Clone, Deserialize)]
pub struct OodKlNmfNb {
    #[serde(default)]
    pub model: String,
    #[serde(rename = "bin_edges_keV")]
    bin_edges_kev: Vec<f64>,
    #[serde(rename = "bin_centers_keV")]
    bin_centers_kev: Vec<f64>,
    k_components: usize,
    phi: f64,
    q_floor: f64,
    n_iter: usize,
    top_m: usize,
    thresholds: OodNbThresholds,
    #[serde(rename = "basis_B")]
    basis_b: Vec<Vec<f64>>,
}

impl OodKlNmfNb {
    /// Reads and validates an `ood_v02_weights.json` bundle from disk.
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

    /// Parses and validates an `ood_v02_weights.json` bundle from bytes.
    pub fn from_json_bytes(raw: &[u8]) -> Result<Self, String> {
        let model: Self = serde_json::from_slice(raw).map_err(|e| format!("invalid JSON: {e}"))?;
        model.validate()?;
        Ok(model)
    }

    /// Number of physical energy bins (`264`).
    pub fn n_bins(&self) -> usize {
        self.bin_edges_kev.len().saturating_sub(1)
    }

    /// Overdispersion parameter `phi` calibrated out-of-fold.
    pub fn phi(&self) -> f64 {
        self.phi
    }

    /// Calibrated thresholds.
    pub fn thresholds(&self) -> &OodNbThresholds {
        &self.thresholds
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
        if self.bin_centers_kev.len() != d || !self.bin_centers_kev.iter().all(|v| v.is_finite()) {
            return Err(format!("bin_centers_keV must have {d} finite entries"));
        }
        if self.k_components == 0 || self.basis_b.len() != self.k_components {
            return Err("basis_B row count does not match k_components".into());
        }
        if !self
            .basis_b
            .iter()
            .all(|row| row.len() == d && row.iter().all(|&v| v.is_finite() && v >= 0.0))
        {
            return Err(format!(
                "every basis_B row must have {d} finite non-negative entries"
            ));
        }
        if !self.phi.is_finite() || self.phi <= 0.0 {
            return Err("phi must be finite and strictly positive".into());
        }
        if !self.q_floor.is_finite() || self.q_floor < 0.0 {
            return Err("q_floor must be finite and non-negative".into());
        }
        if self.n_iter == 0 || self.top_m == 0 || self.top_m > d {
            return Err("invalid n_iter or top_m".into());
        }
        if !self.thresholds.universal_warn_p95.is_finite()
            || !self.thresholds.universal_high_p98.is_finite()
            || self.thresholds.universal_high_p98 < self.thresholds.universal_warn_p95
        {
            return Err("invalid thresholds (require finite p95 <= p98)".into());
        }
        Ok(())
    }

    /// Rebins `(energy_kev, counts)` onto the model's fixed physical energy grid.
    pub fn bin_spectrum(&self, energy_kev: &[f64], counts: &[f64]) -> Result<Vec<f64>, String> {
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
        let d = self.n_bins();
        let mut binned = vec![0.0_f64; d];
        for (&e, &c) in energy_kev.iter().zip(counts.iter()) {
            if !e.is_finite() || !c.is_finite() || c <= 0.0 {
                continue;
            }
            let pos = edges.partition_point(|&edge| edge <= e);
            if pos >= 1 && pos <= d {
                binned[pos - 1] += c;
            }
        }
        Ok(binned)
    }

    /// Scores already-binned raw photon counts (`len == n_bins()`).
    pub fn score_binned(&self, binned_counts: &[f64]) -> Result<OodNbResult, String> {
        let d = self.n_bins();
        if binned_counts.len() != d {
            return Err(format!(
                "expected {d} binned counts, got {}",
                binned_counts.len()
            ));
        }
        let k = self.k_components;
        let y: Vec<f64> = binned_counts
            .iter()
            .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
            .collect();
        let window_counts: f64 = y.iter().sum();
        let tot = window_counts.max(1.0);
        let q: Vec<f64> = y.iter().map(|&v| v / tot).collect();

        // Multiplicative KL-NMF projection onto the non-negative physical mineral basis B
        let mut w = vec![1.0_f64 / k as f64; k];
        let mut wb = vec![0.0_f64; d];
        let mut rat = vec![0.0_f64; d];
        for _ in 0..self.n_iter {
            wb.fill(0.0);
            for (ki, &wk) in w.iter().enumerate() {
                let row = &self.basis_b[ki];
                for j in 0..d {
                    wb[j] += wk * row[j];
                }
            }
            for j in 0..d {
                rat[j] = q[j] / wb[j].max(1e-12);
            }
            let mut w_sum = 0.0_f64;
            for ki in 0..k {
                let row = &self.basis_b[ki];
                let mut grad = 0.0_f64;
                for j in 0..d {
                    grad += rat[j] * row[j];
                }
                w[ki] = (w[ki] * grad).max(1e-12);
                w_sum += w[ki];
            }
            for wk in &mut w {
                *wk /= w_sum;
            }
        }

        // Reconstruct normalized q_hat and expected counts mu_hat = tot * q_hat
        let mut q_hat = vec![self.q_floor; d];
        for (ki, &wk) in w.iter().enumerate() {
            let row = &self.basis_b[ki];
            for j in 0..d {
                q_hat[j] += wk * row[j];
            }
        }
        let q_sum: f64 = q_hat.iter().sum();
        let inv_phi = 1.0 / self.phi;

        let mut d_sum = 0.0_f64;
        let mut pos_d = vec![0.0_f64; d];
        let mut best_bin = 0usize;
        let mut best_pos = -1.0_f64;

        for j in 0..d {
            let mu = (tot * (q_hat[j] / q_sum)).max(1e-9);
            let yj = y[j];
            // Cancellation-free exact Negative-Binomial deviance
            let r = (1.0 + self.phi * mu) / (1.0 + self.phi * yj);
            let term1 = if yj > 0.0 {
                yj * ((yj.max(1e-12) / mu) * r).ln()
            } else {
                0.0
            };
            let term2 = inv_phi * r.ln();
            let dev = (2.0 * (term1 + term2)).max(0.0);
            d_sum += dev;
            let pd = if yj > mu { dev } else { 0.0 };
            pos_d[j] = pd;
            if pd > best_pos {
                best_pos = pd;
                best_bin = j;
            }
        }

        pos_d.sort_by(|a, b| b.total_cmp(a));
        let ood_nb_top4: f64 = pos_d.iter().take(self.top_m).sum::<f64>() / self.top_m as f64;
        let ood_nb_mean = d_sum / d as f64;
        let ood_status = if ood_nb_top4 > self.thresholds.universal_high_p98 {
            OodStatus::OodHigh
        } else if ood_nb_top4 > self.thresholds.universal_warn_p95 {
            OodStatus::OodWarn
        } else {
            OodStatus::InDistribution
        };

        Ok(OodNbResult {
            ood_nb_top4,
            ood_nb_mean,
            peak_energy_kev: self.bin_centers_kev[best_bin],
            ood_status,
            above_fast_1px_p99: ood_nb_top4 > self.thresholds.fast_map_1px_p99,
            window_counts,
        })
    }

    /// Scores an arbitrary `(energy_kev, counts)` spectrum.
    pub fn score_spectrum(
        &self,
        energy_kev: &[f64],
        counts: &[f64],
    ) -> Result<OodNbResult, String> {
        let binned = self.bin_spectrum(energy_kev, counts)?;
        self.score_binned(&binned)
    }

    /// Scores a parsed EMSA/MAS (`.msa`) spectrum.
    pub fn score_msa(&self, msa: &Msa) -> Result<OodNbResult, String> {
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
        self.score_spectrum(&energies, &msa.values)
    }

    /// Scores a parsed `channel,energy_keV,counts` spectrum CSV.
    pub fn score_csv(&self, csv: &SpectrumCsv) -> Result<OodNbResult, String> {
        let counts: Vec<f64> = csv.counts.iter().map(|&c| c as f64).collect();
        self.score_spectrum(&csv.energy_kev, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_ood_json() -> &'static str {
        r#"{
            "model": "test_ood_v0.2",
            "bin_edges_keV": [0.0, 2.0, 4.0, 6.0, 8.0],
            "bin_centers_keV": [1.0, 3.0, 5.0, 7.0],
            "k_components": 2,
            "phi": 0.01,
            "q_floor": 0.0002,
            "n_iter": 12,
            "top_m": 1,
            "thresholds": {
                "universal_warn_p95": 15.0,
                "universal_high_p98": 40.0,
                "fast_map_1px_p99": 12.0
            },
            "basis_B": [
                [0.98, 0.005, 0.01, 0.005],
                [0.01, 0.005, 0.98, 0.005]
            ]
        }"#
    }

    #[test]
    fn separates_in_dist_from_unseen_peak_across_count_regimes() {
        let m = OodKlNmfNb::from_json_bytes(toy_ood_json().as_bytes()).unwrap();
        assert_eq!(m.n_bins(), 4);

        // In-distribution mixture at BOTH low (600 cts) and high (600,000 cts) counts
        let r_lo = m.score_binned(&[300.0, 2.0, 296.0, 2.0]).unwrap();
        let r_hi = m
            .score_binned(&[300_000.0, 2_000.0, 296_000.0, 2_000.0])
            .unwrap();
        assert_eq!(r_lo.ood_status, OodStatus::InDistribution);
        assert_eq!(r_hi.ood_status, OodStatus::InDistribution);

        // Unseen strong X-ray peak in bin 3 (7.0 keV) triggers OodHigh & reports peak_energy_kev == 7.0!
        let r_ood = m.score_binned(&[300.0, 2.0, 100.0, 200.0]).unwrap();
        assert_eq!(r_ood.ood_status, OodStatus::OodHigh);
        assert!((r_ood.peak_energy_kev - 7.0).abs() < 1e-9);
        assert!(r_ood.above_fast_1px_p99);
    }

    #[test]
    fn rejects_invalid_v02_weights() {
        let bad_phi = toy_ood_json().replace("0.01", "-0.01");
        assert!(OodKlNmfNb::from_json_bytes(bad_phi.as_bytes()).is_err());

        let m = OodKlNmfNb::from_json_bytes(toy_ood_json().as_bytes()).unwrap();
        assert!(m.score_binned(&[1.0, 2.0]).is_err());
    }
}
