//! Gaia DR4 epoch astrometry as the fetch scripts write it: one CSV row per
//! CCD observation, with the transit's columns repeated on each.
//!
//! `centroid_pos_al` is the along-scan coordinate in the local plane about
//! the transit's reference position (`ra0`, `dec0`), in mas; `scan_pos_angle`
//! is the scan direction's position angle in degrees, so the coordinate is
//! `w = dra* sin(psi) + ddec cos(psi)` for an offset `(dra*, ddec)` from the
//! reference; `obs_time_tcb` is in ns since J2010.0.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;

use anyhow::{Context, Result, bail};

/// Milliarcseconds per radian.
pub const MAS_PER_RAD: f64 = 180.0 / PI * 3.6e6;
/// Nanoseconds per day.
pub const NS_PER_DAY: f64 = 86_400e9;
/// Days per Julian year.
pub const DAYS_PER_YEAR: f64 = 365.25;
/// The epoch of `obs_time_tcb`'s zero, in Julian years.
pub const TIME_ZERO_YEAR: f64 = 2010.0;

/// One CCD observation used by the astrometric solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ccd {
    /// The transit it belongs to.
    pub transit_id: i64,
    /// The transit's reference right ascension, degrees.
    pub ra0: f64,
    /// The transit's reference declination, degrees.
    pub dec0: f64,
    /// Days since J2010.0 (TCB).
    pub time: f64,
    /// The along-scan coordinate about (`ra0`, `dec0`), mas.
    pub w: f64,
    /// Its standard error, mas.
    pub error: f64,
    /// The scan direction's position angle, radians.
    pub scan_angle: f64,
    /// The along-scan parallax factor.
    pub parallax_factor: f64,
    /// The source's excess noise in the archive's solution, mas (0 if not given).
    pub excess_noise: f64,
    /// The CCD strip: 0 for the sky mapper, 1 to 9 for the astrometric field
    /// (`None` if the file does not say).
    pub strip: Option<u8>,
    /// `ccd_proc_flags` (`None` if not given).
    pub proc_flags: Option<i64>,
    /// Whether the archive's astrometric solution (AGIS) used it.
    pub used_by_agis: bool,
    /// The transit's barycentric correction, TCB at the barycentre minus
    /// TCB at Gaia, days (`obs_time_bary_corr`; 0 if not given).
    pub bary_corr: f64,
}

const REQUIRED: [&str; 9] = [
    "transit_id",
    "ra0",
    "dec0",
    "obs_time_tcb",
    "centroid_pos_al",
    "centroid_pos_error_al",
    "scan_pos_angle",
    "parallax_factor_al",
    "used_by_agis_al",
];

fn flag(s: &str) -> bool {
    matches!(s, "1" | "true" | "True" | "TRUE")
}

/// The CCD observations of one source, in file order. Rows with a missing
/// value are skipped.
///
/// # Errors
///
/// When the file cannot be read or lacks a required column.
pub fn read(path: &Path) -> Result<Vec<Ccd>> {
    let mut reader = csv::Reader::from_path(path).with_context(|| format!("reading {}", path.display()))?;
    let header: HashMap<String, usize> = reader
        .headers()?
        .iter()
        .enumerate()
        .map(|(i, h)| (h.to_owned(), i))
        .collect();
    for name in REQUIRED {
        if !header.contains_key(name) {
            bail!("{} has no column {name}", path.display());
        }
    }
    let col = |name: &str| header[name];
    let excess = header.get("agis_source_excess_noise").copied();
    let strip = header.get("ccd").copied();
    let proc_flags = header.get("ccd_proc_flags").copied();
    let bary = header.get("obs_time_bary_corr").copied();
    let mut ccds = Vec::new();
    for record in reader.records() {
        let r = record?;
        let num = |name: &str| r[col(name)].parse::<f64>().ok().filter(|v| v.is_finite());
        let (Some(ra0), Some(dec0), Some(w), Some(error), Some(angle), Some(pf)) = (
            num("ra0"),
            num("dec0"),
            num("centroid_pos_al"),
            num("centroid_pos_error_al"),
            num("scan_pos_angle"),
            num("parallax_factor_al"),
        ) else {
            continue;
        };
        let (Ok(transit_id), Ok(ns)) = (
            r[col("transit_id")].parse::<i64>(),
            r[col("obs_time_tcb")].parse::<i64>(),
        ) else {
            continue;
        };
        if error <= 0.0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let time = ns as f64 / NS_PER_DAY;
        ccds.push(Ccd {
            transit_id,
            ra0,
            dec0,
            time,
            w,
            error,
            scan_angle: angle.to_radians(),
            parallax_factor: pf,
            excess_noise: excess
                .and_then(|i| r[i].parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            strip: strip.and_then(|i| r[i].parse().ok()),
            proc_flags: proc_flags.and_then(|i| r[i].parse().ok()),
            used_by_agis: flag(&r[col("used_by_agis_al")]),
            bary_corr: bary
                .and_then(|i| r[i].parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(0.0, |ns| ns / NS_PER_DAY),
        });
    }
    Ok(ccds)
}

/// The gnomonic coordinates of (`ra`, `dec`) about (`ra_ref`, `dec_ref`), all
/// in degrees, as (`xi`, `eta`) in mas.
#[must_use]
pub fn tangent_plane(ra: f64, dec: f64, ra_ref: f64, dec_ref: f64) -> (f64, f64) {
    let (sd, cd) = dec.to_radians().sin_cos();
    let (sd0, cd0) = dec_ref.to_radians().sin_cos();
    let da = (ra - ra_ref).to_radians();
    let (sa, ca) = da.sin_cos();
    let half = (0.5 * da).sin();
    // cos(dec0) sin(dec) - sin(dec0) cos(dec) cos(da), without the cancellation.
    let eta_num = (dec - dec_ref).to_radians().sin() + 2.0 * sd0 * cd * half * half;
    let cos_c = sd0.mul_add(sd, cd0 * cd * ca);
    (cd * sa / cos_c * MAS_PER_RAD, eta_num / cos_c * MAS_PER_RAD)
}

/// How to turn CCD observations into the measurements fitted.
///
/// By default, every CCD the archive's astrometric solution used, one
/// measurement each.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Options {
    /// The DR4 exoplanet pipeline's selection (Sahlmann et al. 2026,
    /// Sect. 2.2.1): astrometric-field CCDs (no sky mapper) with
    /// `ccd_proc_flags` 0 or 8192, whatever AGIS used; transits with fewer
    /// than five of them dropped, and in each other transit the CCDs more
    /// than `3 sigma_MAD` from its median dropped. The pipeline's further cut
    /// of data before 2014 November 29 is left out, as the paper advises.
    /// With `per_transit`, as the pipeline fits.
    pub dr4: bool,
    /// The DR4 pipeline's cut of every CCD before 2014 November 29, for a
    /// like-for-like comparison with its solutions.
    pub dr4_date_cut: bool,
    /// Every CCD given, selected already (as by [`nss_selection`]).
    pub preselected: bool,
    /// One measurement per transit (the weighted mean of its CCDs) instead
    /// of one per CCD.
    pub per_transit: bool,
    /// Add the archive's excess noise to each CCD's error in quadrature.
    pub excess_noise: bool,
    /// Barycentric times, `obs_time_tcb + obs_time_bary_corr` (the DR4
    /// documentation, Sect. 11.2.4.2, and the epoch-astrometry data model),
    /// instead of the times at Gaia.
    pub barycentric: bool,
    /// Remove the perspective acceleration from each CCD before binning, as
    /// the DR4 pipelines do (documentation Sect. 11.1.3.3; Sahlmann et al.
    /// 2026, Sect. 2.2.2).
    pub perspective: Option<Perspective>,
}

/// What the perspective-acceleration correction needs: the radial velocity
/// the archive solution assumed and the astrometry it is applied with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Perspective {
    /// Radial velocity, km/s (`rv_used_in_astrometry`).
    pub radial_velocity: f64,
    /// Parallax, mas.
    pub parallax: f64,
    /// Proper motion in right ascension (times cos dec), mas/yr.
    pub pmra: f64,
    /// Proper motion in declination, mas/yr.
    pub pmdec: f64,
}

/// The astronomical unit in km/s yr.
const AU_KM_S_YR: f64 = 4.740_470_446;

/// The DR4 reference epoch, J2017.5, days since J2010.0.
pub const DR4_EPOCH_DAY: f64 = 7.5 * DAYS_PER_YEAR;

impl Perspective {
    /// The first-order perspective acceleration on the along-scan
    /// coordinate at `time` (days since J2010.0) for scan angle `angle` and
    /// parallax factor `factor`: `-mu_r tau (plx f_w + tau mu_w)`, `tau` in
    /// years from J2017.5 and the radial proper motion `mu_r = v_r plx / A`
    /// (documentation eq. 11.2). Reproduces the published chi^2 of every DR4
    /// orbit with a radial velocity (`scripts/reproduce_nss.py`).
    #[must_use]
    pub fn along_scan(&self, time: f64, angle: f64, factor: f64) -> f64 {
        let mu_r = self.radial_velocity * self.parallax / AU_KM_S_YR / MAS_PER_RAD;
        let tau = (time - DR4_EPOCH_DAY) / DAYS_PER_YEAR;
        let (s, c) = angle.sin_cos();
        -mu_r * tau * tau.mul_add(self.pmra.mul_add(s, self.pmdec * c), self.parallax * factor)
    }
}

/// Along-scan measurements about one reference position.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Points {
    /// Days since J2010.0.
    pub time: Vec<f64>,
    /// Along-scan coordinate about the reference, mas.
    pub w: Vec<f64>,
    /// Standard errors, mas.
    pub error: Vec<f64>,
    /// Scan position angles, radians.
    pub scan_angle: Vec<f64>,
    /// Along-scan parallax factors.
    pub parallax_factor: Vec<f64>,
}

impl Points {
    /// The number of measurements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.time.len()
    }

    /// No measurements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.time.is_empty()
    }

    fn push(&mut self, time: f64, w: f64, error: f64, scan_angle: f64, parallax_factor: f64) {
        self.time.push(time);
        self.w.push(w);
        self.error.push(error);
        self.scan_angle.push(scan_angle);
        self.parallax_factor.push(parallax_factor);
    }
}

/// The measurements about (`ra_ref`, `dec_ref`) (degrees): each CCD's `w` is
/// moved from its transit's reference position to the common one.
#[must_use]
pub fn points(ccds: &[Ccd], ra_ref: f64, dec_ref: f64, options: Options) -> Points {
    let mut selected: Vec<Ccd> = if options.preselected {
        ccds.to_vec()
    } else if options.dr4 {
        dr4_selection(ccds)
    } else {
        ccds.iter().filter(|c| c.used_by_agis).copied().collect()
    };
    if options.dr4_date_cut {
        selected.retain(|c| c.time >= DR4_FIRST_DAY);
    }
    if options.barycentric {
        for c in &mut selected {
            c.time += c.bary_corr;
        }
    }
    let ccds = &selected[..];
    let moved = |c: &Ccd| {
        let (xi, eta) = tangent_plane(c.ra0, c.dec0, ra_ref, dec_ref);
        let (s, co) = c.scan_angle.sin_cos();
        let error = if options.excess_noise {
            c.error.hypot(c.excess_noise)
        } else {
            c.error
        };
        let perspective = options
            .perspective
            .map_or(0.0, |p| p.along_scan(c.time, c.scan_angle, c.parallax_factor));
        (c.w + xi.mul_add(s, eta * co) - perspective, error)
    };
    let mut out = Points::default();
    if !options.per_transit {
        for c in ccds {
            let (w, error) = moved(c);
            out.push(c.time, w, error, c.scan_angle, c.parallax_factor);
        }
        return out;
    }
    let mut order: Vec<i64> = Vec::new();
    let mut groups: HashMap<i64, Vec<&Ccd>> = HashMap::new();
    for c in ccds {
        groups
            .entry(c.transit_id)
            .or_insert_with(|| {
                order.push(c.transit_id);
                Vec::new()
            })
            .push(c);
    }
    for id in order {
        let group = &groups[&id];
        // The DR4 binning (documentation Sect. 11.1.3.1): weights 1/sigma^2,
        // the weighted mean position and time, error W^-1/2, and the scan
        // angle atan2 of the weighted sines and cosines.
        let (mut sw, mut st, mut sx, mut ss, mut sc, mut sp) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for c in group {
            let (w, error) = moved(c);
            let weight = 1.0 / (error * error);
            let (sin, cos) = c.scan_angle.sin_cos();
            sw += weight;
            st += weight * (c.time - group[0].time);
            sx += weight * w;
            ss += weight * sin;
            sc += weight * cos;
            sp += weight * c.parallax_factor;
        }
        out.push(group[0].time + st / sw, sx / sw, sw.sqrt().recip(), ss.atan2(sc), sp / sw);
    }
    out
}

/// The median of `v` (not empty).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// 2014 November 29 0h, days since J2010.0 (JD 2456990.5 - 2455197.5).
pub const DR4_FIRST_DAY: f64 = 1793.0;

/// Fewest CCDs a transit keeps in the DR4 selection.
const DR4_MIN_CCDS: usize = 5;

/// The CCDs the DR4 exoplanet pipeline keeps (see [`Options::dr4`]), in
/// file order.
#[must_use]
pub fn dr4_selection(ccds: &[Ccd]) -> Vec<Ccd> {
    let valid = |c: &Ccd| c.strip.is_some_and(|s| s > 0) && matches!(c.proc_flags, Some(0 | 8192));
    let mut groups: HashMap<i64, Vec<f64>> = HashMap::new();
    for c in ccds.iter().filter(|c| valid(c)) {
        groups.entry(c.transit_id).or_default().push(c.w);
    }
    // Each transit's median and sigma_MAD = 1.4826 MAD.
    let limits: HashMap<i64, (f64, f64)> = groups
        .into_iter()
        .filter(|(_, w)| w.len() >= DR4_MIN_CCDS)
        .map(|(id, mut w)| {
            let m = median(&mut w);
            let mut dev: Vec<f64> = w.iter().map(|x| (x - m).abs()).collect();
            (id, (m, 3.0 * 1.4826 * median(&mut dev)))
        })
        .collect();
    ccds.iter()
        .filter(|c| valid(c) && limits.get(&c.transit_id).is_some_and(|&(m, limit)| (c.w - m).abs() <= limit))
        .copied()
        .collect()
}

/// One NSS solution's along-scan CCD usage: per transit, whether each CCD
/// (the sky mapper, then AF1 to AF9) was used (DR4 `EPOCH_FLAGS_NSS`).
pub type CcdUsage = HashMap<i64, [bool; 10]>;

/// The CCD usage of one solution in a flags file written by
/// `scripts/fetch_nss_flags_bulk.py`: the solution of type `solution_type`,
/// or else the first Orbital or OrbitalAlternative one. `None` if there is no
/// such solution or it has no along-scan flags.
///
/// A source's solutions are told apart by their type: DR4's `solution_id`
/// names the processing run and is the same for all of them.
///
/// # Errors
///
/// When the file cannot be read or a flag is malformed.
pub fn read_nss_flags(path: &Path, solution_type: Option<&str>) -> Result<Option<CcdUsage>> {
    let mut reader = csv::Reader::from_path(path).with_context(|| format!("reading {}", path.display()))?;
    let rows: Vec<csv::StringRecord> = reader.records().collect::<Result<_, _>>()?;
    let chosen = match solution_type {
        Some(kind) => Some(kind.to_owned()),
        None => rows.iter().find(|r| matches!(&r[1], "Orbital" | "OrbitalAlternative")).map(|r| r[1].to_owned()),
    };
    let Some(chosen) = chosen else { return Ok(None) };
    let mut usage = CcdUsage::new();
    for r in rows.iter().filter(|r| r[1] == chosen) {
        let transit: i64 = r[2].parse()?;
        let text = &r[4];
        if text.is_empty() {
            continue;
        }
        if text.len() != 10 || !text.bytes().all(|b| b == b'0' || b == b'1') {
            bail!("{}: malformed al_ccd_used {text}", path.display());
        }
        let used = r[3] == *"1";
        let mut flags = [false; 10];
        for (k, b) in text.bytes().enumerate() {
            flags[k] = used && b == b'1';
        }
        if usage.insert(transit, flags).is_some() {
            bail!("{}: transit {transit} twice in the {chosen} solution", path.display());
        }
    }
    Ok(if usage.is_empty() { None } else { Some(usage) })
}

/// The CCDs an NSS solution used, in file order.
#[must_use]
pub fn nss_selection(ccds: &[Ccd], usage: &CcdUsage) -> Vec<Ccd> {
    ccds.iter()
        .filter(|c| {
            c.strip.is_some_and(|s| usage.get(&c.transit_id).is_some_and(|f| f.get(usize::from(s)).copied().unwrap_or(false)))
        })
        .copied()
        .collect()
}
