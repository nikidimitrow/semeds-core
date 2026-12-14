// SPDX-License-Identifier: Apache-2.0
//! One exported session folder: `metadata.json` plus the files it lists.

use crate::csv::SpectrumCsv;
use crate::metadata::{Metadata, Spectrum};
use crate::msa::Msa;
use crate::tiff::Tiff;
use std::path::{Component, Path, PathBuf};

/// An exported session folder.
#[derive(Debug, Clone)]
pub struct ExportedSession {
    pub dir: PathBuf,
    pub metadata: Metadata,
}

impl ExportedSession {
    /// Opens a folder holding `metadata.json`.
    pub fn open(dir: &Path) -> crate::Result<ExportedSession> {
        let dir = std::path::absolute(dir).map_err(|source| crate::Error::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let metadata = Metadata::read(&dir.join("metadata.json"))?;
        Ok(ExportedSession { dir, metadata })
    }

    /// Path of a file named in `metadata.json`. Only plain relative names inside
    /// the export folder are accepted (no root, drive, `..` or `.`), so metadata
    /// cannot point the reader at files elsewhere.
    pub fn path(&self, name: &str) -> crate::Result<PathBuf> {
        let p = Path::new(name);
        let plain = !name.is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)));
        if !plain {
            return Err(crate::Error::format(
                &self.dir.join("metadata.json"),
                format!("file name {name:?} is not inside the export folder"),
            ));
        }
        Ok(self.dir.join(p))
    }

    /// The exported image.
    pub fn image(&self) -> crate::Result<Tiff> {
        Tiff::read(&self.path(&self.metadata.image.export)?)
    }

    /// Spectrum records, keyed by source file name, in key order.
    pub fn spectra(&self) -> impl Iterator<Item = (&String, &Spectrum)> {
        self.metadata.spectra.iter()
    }

    pub fn read_msa(&self, sp: &Spectrum) -> crate::Result<Msa> {
        Msa::read(&self.path(&sp.exports.msa)?)
    }

    pub fn read_csv(&self, sp: &Spectrum) -> crate::Result<SpectrumCsv> {
        SpectrumCsv::read(&self.path(&sp.exports.csv)?)
    }
}
