// SPDX-License-Identifier: Apache-2.0
//! Score an ISO 22029 `.msa` or `.csv` spectrum with the count-invariant `v0.2`
//! Overdispersed-Poisson KL-NMF OOD detector (`ood_v02_weights.json`).
//!
//! Usage:
//!   cargo run --example ood_nb_msa -- path/to/ood_v02_weights.json path/to/spectrum.msa

use std::env;
use std::path::Path;
use std::process;

use semeds_core::csv::SpectrumCsv;
use semeds_core::msa::Msa;
use semeds_core::ood_nb::OodKlNmfNb;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!(
            "Usage: {} <ood_v02_weights.json> <spectrum.msa|spectrum.csv>",
            args[0]
        );
        process::exit(2);
    }
    let model = OodKlNmfNb::read(Path::new(&args[1])).unwrap_or_else(|e| {
        eprintln!("error loading ood_v02_weights: {e}");
        process::exit(1);
    });
    let spec_path = Path::new(&args[2]);
    let ext = spec_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let res = match ext.as_str() {
        "msa" => {
            let msa = Msa::read(spec_path).unwrap_or_else(|e| {
                eprintln!("error reading .msa: {e}");
                process::exit(1);
            });
            model.score_msa(&msa)
        }
        "csv" => {
            let csv = SpectrumCsv::read(spec_path).unwrap_or_else(|e| {
                eprintln!("error reading .csv: {e}");
                process::exit(1);
            });
            model.score_csv(&csv)
        }
        _ => {
            eprintln!("unsupported extension '.{ext}' (expected .msa or .csv)");
            process::exit(2);
        }
    }
    .unwrap_or_else(|e| {
        eprintln!("inference error: {e}");
        process::exit(1);
    });

    println!(
        "ood={} nb_top4={:.4} nb_mean={:.4} peak_keV={:.3} fast1px_p99={} counts={:.0}",
        res.ood_status.as_str(),
        res.ood_nb_top4,
        res.ood_nb_mean,
        res.peak_energy_kev,
        res.above_fast_1px_p99,
        res.window_counts,
    );
}
