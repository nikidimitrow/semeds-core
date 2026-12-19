# semeds-core

Rust core of the GeoAI SEM-EDS pipeline: readers for **open-format** SEM-EDS
exports, plus replay checks that prove they are read correctly.
License: Apache-2.0 (see `LICENSE`). Not on crates.io (`publish = false`).

## License boundary

The proprietary JEOL Analysis Station files (`.asw`, `.SP3`, `.BMP`) are converted by a
separate, isolated exporter, [jeol-sp3-export](https://github.com/nikidimitrow/jeol-sp3-export)
(GPL-3.0-or-later, because it builds on rosettasciio). **The only interface between that exporter and this crate is
the set of files it writes.** This crate:

* reads only `.msa`, `.csv`, `.tif` and `metadata.json`;
* does not import, link, port or copy code from rosettasciio, from the exporter
  or from its rosettasciio patch;
* treats every other exporter output (`tree_*.json`, the patch) as opaque bytes,
  only hashed to check integrity.

## Layout

| Path | What |
|---|---|
| `src/msa.rs` | strict EMSA/MAS (ISO 22029) reader; collects every syntax violation |
| `src/csv.rs` | `channel,energy_keV,counts` reader (ASCII, no quoting, 3 fields) |
| `src/tiff.rs` | own baseline-TIFF IFD reader (uncompressed 8-bit greyscale, both byte orders) |
| `src/metadata.rs` | `metadata.json` model (serde; unknown fields ignored) |
| `src/session.rs` | an exported session folder; file names from metadata must stay inside it |
| `src/hash.rs` | SHA-256 helpers, int32-LE counts hash |
| `src/checks.rs` | `replay()`: the checks, returning a `Report` |
| `src/phase_classifier.rs` | pure-Rust inference for `geo-microanalysis/sem-eds-phase-classifier-v0.1` (`Msa` / `SpectrumCsv` → phase family + PCA-20 OOD score) |
| `src/ood_nb.rs` | pure-Rust count-invariant `v0.2` Overdispersed-Poisson KL-NMF OOD detector + unexplained X-ray peak energy (`peak_energy_kev`), parity with `ood_detector_klnmf_nb_v0.2.onnx` |
| `examples/classify_msa.rs` | CLI example: `cargo run --example classify_msa -- weights.json spectrum.msa` |
| `examples/ood_nb_msa.rs` | CLI example: `cargo run --example ood_nb_msa -- ood_v02_weights.json spectrum.msa` |
| `tests/synthetic.rs` | generator of a synthetic export and the replay tests on it |
| `tests/fixtures/` | the synthetic export, committed as a readable example of the format |
| `tests/session10.rs` | optional local regression test against a private JEOL session |
| `.github/workflows/ci.yml` | `cargo fmt`, `clippy -D warnings` and `cargo test` on Linux and Windows |

Dependencies: `serde`, `serde_json` (with `float_roundtrip`, so metadata floats
parse bit-exactly), `sha2`. Test-only: `tiff`, a second decoder for the pixel
cross-check. All are MIT/Apache-2.0.

## Tests

```
cargo test
```

**Synthetic export (runs everywhere, including CI).** `tests/synthetic.rs` builds a
small export in which every value is made up: a 64×48 8-bit TIFF with two "phases",
three 256-channel spectra as EMSA/MSA and CSV, `metadata.json`, and a
`REFERENCE_OUTPUTS.sha256` beside the export folder. All 36 replay checks pass on it.
Further tests check that one changed count fails the hashes and the CSV/MSA
comparison, that missing optional inputs give SKIP and never PASS, and that a file
name in `metadata.json` cannot point outside the export folder. The same bytes are
committed in `tests/fixtures/` (line endings are kept as-is, see `.gitattributes`).
After changing the generator, rewrite them with

```
SEMEDS_BLESS=1 cargo test --test synthetic synthetic_fixture_is_up_to_date
```

**Private session (local only).** `tests/session10.rs` replays a real JEOL session
whose data is not part of this repository and is not yet cleared for release. It
reads the exports from `../jeol_sp3_export/out` (override: `SEMEDS_SESSION10_DIR`)
and a Python reference report from `../replay_10/out/replay_report.txt` (override:
`SEMEDS_PY_REPORT`). When the variable is unset and the folder is missing, these
tests print `SKIP` and pass; when the variable is set, the folder must exist. They
check that all 54 checks pass, that the report matches the Python implementation of
the same checks line by line (apart from the name of the second TIFF decoder), and
that a tampered copy fails.

Reports are written to `target/tmp/`.

Unit tests cover the strict MSA rules, one rejected input per rule, the CSV and TIFF
readers on synthetic files, and the Python-compatible number formatting.

## Related

* [jeol-sp3-export](https://github.com/nikidimitrow/jeol-sp3-export): the exporter
  that writes the files this crate reads (Python, GPL-3.0-or-later).
* [sem-eds-phase-classifier-v0.2](https://huggingface.co/geo-microanalysis/sem-eds-phase-classifier-v0.2) & [v0.1](https://huggingface.co/geo-microanalysis/sem-eds-phase-classifier-v0.1) & [Interactive Demo](https://huggingface.co/spaces/geo-microanalysis/sem-eds-phase-demo):
  Apache-2.0 264-bin phase-family classifier + count-invariant `v0.2` Overdispersed-Poisson KL-NMF OOD detector (`src/ood_nb.rs`) and `v0.1` PCA-20 OOD (`src/phase_classifier.rs`).
* [JEOL SEM-EDS Open Microanalysis Stack](https://huggingface.co/collections/geo-microanalysis/jeol-sem-eds-open-microanalysis-stack-6b261089240dc30859478e39)
  on Hugging Face.
* [The JEOL `.SP3` format, a rosettasciio pitfall and a checklist](https://huggingface.co/datasets/nikidimitrow/jeol-sp3-synthetic),
  with a synthetic `.SP3` file and its generator (Hugging Face, Apache-2.0).
* [rosettasciio#501](https://github.com/hyperspy/rosettasciio/issues/501): the
  `_parsejeol` bug that the exporter works around, with the root cause and a fix.

## Toolchain

Developed with Rust 1.100.1, `stable-x86_64-pc-windows-gnu` (self-contained linker,
no Visual Studio needed). Edition 2024. CI uses the current stable toolchain on
Ubuntu and Windows.
