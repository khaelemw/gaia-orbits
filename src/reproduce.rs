//! Phase 2: the five-parameter solution from the epoch astrometry, against
//! the archive's own in `gaia_source`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rustellar::orbit::{AstrometricParameter as P, AstrometricPeriodogram, Astrometry, Motion};

use crate::epoch::{DAYS_PER_YEAR, Points, TIME_ZERO_YEAR};

/// A source's five-parameter astrometry in `gaia_source`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Catalogue {
    /// The source.
    pub source_id: i64,
    /// The reference epoch, Julian years.
    pub ref_epoch: f64,
    /// Right ascension and declination, degrees.
    pub ra: f64,
    /// Declination, degrees.
    pub dec: f64,
    /// `[ra* offset, dec offset, parallax, pmra, pmdec]` (mas, mas/yr): the
    /// offsets are zero, the catalogue position being the reference.
    pub values: [f64; 5],
    /// Their standard errors.
    pub errors: [f64; 5],
}

/// The parameters in the order of [`Catalogue::values`].
pub const NAMES: [&str; 5] = ["ra", "dec", "parallax", "pmra", "pmdec"];

/// The sources in a sample file from `sample.py`.
///
/// # Errors
///
/// When the file cannot be read or lacks a column.
pub fn read_catalogue(path: &Path) -> Result<Vec<Catalogue>> {
    let mut reader = csv::Reader::from_path(path).with_context(|| format!("reading {}", path.display()))?;
    let header: HashMap<String, usize> = reader
        .headers()?
        .iter()
        .enumerate()
        .map(|(i, h)| (h.to_owned(), i))
        .collect();
    let names = [
        "source_id", "ref_epoch", "ra", "dec", "ra_error", "dec_error", "parallax",
        "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
    ];
    for name in names {
        if !header.contains_key(name) {
            bail!("{} has no column {name}", path.display());
        }
    }
    let mut out = Vec::new();
    for record in reader.records() {
        let r = record?;
        let num = |name: &str| r[header[name]].parse::<f64>().unwrap_or(f64::NAN);
        out.push(Catalogue {
            source_id: r[header["source_id"]].parse()?,
            ref_epoch: num("ref_epoch"),
            ra: num("ra"),
            dec: num("dec"),
            values: [0.0, 0.0, num("parallax"), num("pmra"), num("pmdec")],
            errors: [
                num("ra_error"),
                num("dec_error"),
                num("parallax_error"),
                num("pmra_error"),
                num("pmdec_error"),
            ],
        });
    }
    Ok(out)
}

/// A five-parameter fit to the epoch astrometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solution {
    /// As [`Catalogue::values`].
    pub values: [f64; 5],
    /// Their standard errors, from the measurement errors alone.
    pub errors: [f64; 5],
    /// `chi^2` of the fit.
    pub chi_squared: f64,
    /// The number of measurements.
    pub points: usize,
}

impl Solution {
    /// `chi^2` per degree of freedom.
    #[must_use]
    pub fn reduced_chi_squared(&self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let dof = self.points.saturating_sub(5).max(1) as f64;
        self.chi_squared / dof
    }
}

/// The five-parameter fit of `points` (about the catalogue position) with
/// the offsets and proper motion at `ref_epoch` (Julian years).
///
/// # Errors
///
/// From the fit: too few points or a degenerate design.
pub fn solve(points: &Points, ref_epoch: f64) -> Result<Solution> {
    let (pf_ra, pf_dec): (Vec<f64>, Vec<f64>) = points
        .parallax_factor
        .iter()
        .zip(&points.scan_angle)
        .map(|(f, a)| {
            let (s, c) = a.sin_cos();
            (f * s, f * c)
        })
        .unzip();
    let data = Astrometry::along_scan(points.time.clone(), &points.w, &points.error, &points.scan_angle)?
        .with_parallax_factors(pf_ra, pf_dec)?;
    let fit = AstrometricPeriodogram::new(data)?
        .with_motion(Motion::Linear)?
        .with_reference_time((ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR)?
        .fit_background()?;
    let params = [P::RaOffset, P::DecOffset, P::Parallax, P::RaProperMotion, P::DecProperMotion];
    let scale = [1.0, 1.0, 1.0, DAYS_PER_YEAR, DAYS_PER_YEAR];
    let mut values = [0.0; 5];
    let mut errors = [0.0; 5];
    for k in 0..5 {
        values[k] = fit.value(params[k])? * scale[k];
        errors[k] = fit.standard_error(params[k])? * scale[k];
    }
    Ok(Solution {
        values,
        errors,
        chi_squared: fit.chi_squared(),
        points: fit.points(),
    })
}
