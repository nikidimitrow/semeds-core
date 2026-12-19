// SPDX-License-Identifier: Apache-2.0
//! Classify an exported ISO 22029 `.msa` or `.csv` spectrum with a JSON weight
//! bundle from `geo-microanalysis/sem-eds-phase-classifier-v0.1`.
//!
//! Usage:
//!   cargo run --example classify_msa -- path/to/weights.json path/to/spectrum.msa

use std::env;
use std::path::Path;
use std::process;

use semeds_core::csv::SpectrumCsv;
use semeds_core::msa::Msa;
use semeds_core::phase_classifier::PhaseClassifier;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!(
            "Usage: {} <weights.json> <spectrum.msa|spectrum.csv>",
            args[0]
        );
        process::exit(2);
    }
    let model = PhaseClassifier::read(Path::new(&args[1])).unwrap_or_else(|e| {
        eprintln!("error loading weights: {e}");
        process::exit(1);
    });
    let spec_path = Path::new(&args[2]);
    let ext = spec_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let pred = match ext.as_str() {
        "msa" => {
            let msa = Msa::read(spec_path).unwrap_or_else(|e| {
                eprintln!("error reading .msa: {e}");
                process::exit(1);
            });
            model.predict_msa(&msa)
        }
        "csv" => {
            let csv = SpectrumCsv::read(spec_path).unwrap_or_else(|e| {
                eprintln!("error reading .csv: {e}");
                process::exit(1);
            });
            model.predict_csv(&csv)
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
        "class={} prob={:.4} ood={} recon_mse={:.4} maha_sq={:.1} counts={:.0}",
        pred.top_class,
        pred.top_prob,
        pred.ood_status.as_str(),
        pred.recon_mse,
        pred.mahalanobis_sq,
        pred.window_counts,
    );
    for (cls, prob) in pred.ranked.iter().take(3) {
        println!("  {cls:28} {prob:.4}");
    }
}
