mod epoch;
mod orbit;
mod output;
mod reproduce;

use crate::epoch::{Ccd, DAYS_PER_YEAR, TIME_ZERO_YEAR, tangent_plane};

const MAS_PER_DEG: f64 = 3.6e6;

/// A star's true astrometry about a catalogue position.
#[derive(Clone, Copy)]
pub struct Truth {
    pub ra: f64,
    pub dec: f64,
    /// [ra* offset, dec offset (mas), parallax (mas), pmra, pmdec (mas/yr)].
    pub values: [f64; 5],
    pub ref_epoch: f64,
}

/// A small deterministic generator, so the tests need no crates.
pub struct Lcg(u64);

impl Lcg {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        u
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// CCD observations of `truth`: `transits` transits of 9 CCDs over five
/// years, each transit's reference position offset from the catalogue one
/// by `reference_offset` mas in each coordinate times a random factor,
/// Gaussian noise of `noise` mas (0 for exact data).
pub fn simulate(truth: Truth, transits: usize, reference_offset: f64, noise: f64, seed: u64) -> Vec<Ccd> {
    let mut rng = Lcg(seed);
    let mut out = Vec::new();
    let cos_dec = truth.dec.to_radians().cos();
    for t in 0..transits {
        #[allow(clippy::cast_precision_loss)]
        let start = 1700.0 + 1800.0 * (t as f64 + 0.3 * rng.uniform()) / transits as f64;
        let angle = (rng.uniform() * 360.0 - 180.0).to_radians();
        let pf = (std::f64::consts::TAU * start / DAYS_PER_YEAR).sin() * 0.9;
        // The transit's reference position, offset from the catalogue one (small angles).
        let (dx, dy) = (reference_offset * (2.0 * rng.uniform() - 1.0), reference_offset * (2.0 * rng.uniform() - 1.0));
        let ra0 = truth.ra + dx / MAS_PER_DEG / cos_dec;
        let dec0 = truth.dec + dy / MAS_PER_DEG;
        // The reference's exact offset, not the small-angle one it was placed by.
        let (dx, dy) = tangent_plane(ra0, dec0, truth.ra, truth.dec);
        let [x0, y0, plx, pmx, pmy] = truth.values;
        for k in 0..9 {
            #[allow(clippy::cast_precision_loss)]
            let time = start + 5.0e-5 * k as f64;
            let tau = (time - (truth.ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR) / DAYS_PER_YEAR;
            let (x, y) = (x0 + pmx * tau, y0 + pmy * tau);
            let psi = angle + 1e-6 * f64::from(k);
            let (s, c) = psi.sin_cos();
            // The star about the transit's reference: subtract the reference's own offset.
            let w = (x - dx) * s + (y - dy) * c + plx * pf + noise * rng.normal();
            out.push(Ccd {
                #[allow(clippy::cast_possible_wrap)]
                transit_id: t as i64,
                ra0,
                dec0,
                time,
                w,
                error: noise.max(0.1),
                scan_angle: psi,
                parallax_factor: pf,
                excess_noise: 0.0,
                strip: u8::try_from(k + 1).ok(),
                proc_flags: Some(0),
                used_by_agis: true,
                bary_corr: 0.0,
            });
        }
    }
    out
}
