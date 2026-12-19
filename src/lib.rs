// SPDX-License-Identifier: Apache-2.0
//! `semeds-core`: readers for open-format SEM-EDS exports, and replay checks
//! that prove they are read correctly.
//!
//! # License boundary
//!
//! This crate reads only open files written by an external exporter: EMSA/MAS
//! spectra (`.msa`, ISO 22029), spectrum CSV, 8-bit greyscale TIFF and
//! `metadata.json`. It does not import, link, port or copy code from
//! rosettasciio or from the GPL-licensed JEOL exporter. Other files the exporter
//! writes are only hashed (as opaque bytes) to check their integrity; they are never parsed.
//!
//! # Modules
//!
//! * [`msa`]: strict EMSA/MAS reader
//! * [`csv`]: `channel,energy_keV,counts` reader
//! * [`tiff`]: minimal baseline-TIFF IFD reader (uncompressed 8-bit greyscale)
//! * [`metadata`]: `metadata.json` model
//! * [`session`]: one exported session folder
//! * [`hash`]: SHA-256 helpers
//! * [`checks`]: the replay checks, returning a [`checks::Report`]
//! * [`phase_classifier`]: pure-Rust geochemical phase-family classifier and PCA OOD detector (`v0.1`)
//! * [`ood_nb`]: count-invariant Overdispersed-Poisson KL-NMF OOD detector (`v0.2`)

pub mod checks;
pub mod csv;
pub mod hash;
pub mod metadata;
pub mod msa;
pub mod ood_nb;
pub mod phase_classifier;
pub mod session;
pub mod tiff;

mod pyfmt;

use std::fmt;
use std::path::{Path, PathBuf};

/// Errors from reading an exported session.
#[derive(Debug)]
pub enum Error {
    /// A file could not be read.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// `metadata.json` (or another JSON document) could not be parsed.
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    /// A file does not have the structure this crate reads.
    Format { path: PathBuf, message: String },
}

impl Error {
    pub(crate) fn format(path: &Path, message: impl Into<String>) -> Self {
        Error::Format {
            path: path.to_path_buf(),
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Json { path, source } => write!(f, "{}: invalid JSON: {source}", path.display()),
            Error::Format { path, message } => write!(f, "{}: {message}", path.display()),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Json { source, .. } => Some(source),
            Error::Format { .. } => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Reads a whole file, attaching the path to any error.
pub fn read_file(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })
}
