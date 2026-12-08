//! Phase 3: one Keplerian orbit from the epoch astrometry, after the DR4
//! exoplanet pipeline (Sahlmann et al. 2026, Sect. 3.3). Each model is
//! fitted with an astrometric jitter added in quadrature to the errors,
//! fitted by maximum likelihood (rustellar-orbit's `fit_with_jitter`). The
//! single-star fit's jitter is held in the periodograms: a circular one, whose
//! highest peak's false-alarm probability (Baluev 2008, the normalised
//! power) says whether there is a signal at all, and one over period,
//! eccentricity and time of periastron (linear in the Thiele-Innes constants
//! and the background) for the start. Nelder-Mead then refines the three
//! nonlinear parameters on `-2 ln L` with the jitter and the linear
//! parameters profiled; errors come from that surface's curvature and Monte
//! Carlo through the linear fit. Single star, acceleration, jerk and
//! Keplerian models are compared by BIC with the jitter counted.

use std::num::NonZeroUsize;

use anyhow::{Result, anyhow};
use rustellar::orbit::{
    AstrometricFit, AstrometricOrbit, AstrometricParameter as P, AstrometricPeriodogram, Astrometry,
    JitterEstimate, Motion, Noise,
};

use crate::epoch::{DAYS_PER_YEAR, Points, TIME_ZERO_YEAR};

/// The search's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Search {
    /// The shortest and longest trial periods, days.
    pub periods: (f64, f64),
    /// Trial periods per inverse time span.
    pub oversampling: f64,
    /// Eccentricities tried at each period.
    pub eccentricities: Vec<f64>,
    /// Times of periastron tried per eccentric trial.
    pub phases: usize,
    /// Monte Carlo draws for the errors.
    pub draws: usize,
    /// Whether the periodogram scores each transit once.
    pub grouped: bool,
    /// Whether every fit has a jitter (as the DR4 pipeline), or takes the
    /// errors as given.
    pub jitter: bool,
    /// Trial frequencies of the circular periodogram, even from the longest
    /// period's to the shortest's (as the DR4 pipeline's 50,000); `None` for
    /// the same periods as the eccentric one.
    pub circular_steps: Option<usize>,
    /// Highest distinct peaks of the eccentric periodogram the refinement
    /// starts from (and the circular one's best).
    pub starts: usize,
    /// Highest distinct trials of the eccentric periodogram, peaks or not,
    /// the single-orbit refinement also starts from.
    pub trial_starts: usize,
    /// Refine locally, as the DR4 exoplanet pipeline (Sahlmann et al. 2026,
    /// Sect. 3.3: "a local maximum-likelihood fit with starting values
    /// determined from those estimates"): a damped Newton ascent from the
    /// circular periodogram's highest peak, to the nearest maximum. Otherwise
    /// a multi-start search for the highest maximum.
    pub local: bool,
    /// The motion under the Keplerian orbits: linear, or with an
    /// acceleration or a jerk as the DR4 exoplanet pipeline's
    /// OrbitalAlternativeAcceleration and OrbitalAlternativeJerk models
    /// (Sahlmann et al. 2026, eqs. 2-3; their constant offsets span the same
    /// columns, so the fit and `ln L` are the same).
    pub motion: Motion,
}

/// An orbit's period (days), eccentricity and time of periastron (data
/// frame).
pub type Shape = (f64, f64, f64);

/// Where a local ascent of `ln L` from the orbits `(P, e, t_p)` ends: the
/// same likelihood as the refinement (jitter and linear parameters
/// profiled), the same damped Newton steps, so orbits at a maximum stay put
/// and ones that are not move to the nearest maximum.
#[derive(Debug, Clone, PartialEq)]
pub struct Ascent {
    /// `ln L` at the start.
    pub start: f64,
    /// `ln L` where the ascent ends.
    pub end: f64,
    /// The orbits there, in the order given.
    pub orbits: Vec<Shape>,
}

/// The fit of one or two orbits on `search`'s background, all their
/// Thiele-Innes constants linear: with two, the first joins the background
/// (rustellar's known orbits) and the second is the trial.
fn model_fit(search: &AstrometricPeriodogram, jitter: bool, orbits: &[Shape]) -> Option<AstrometricFit> {
    match orbits {
        [(p, e, tp)] => orbit_fit(search, jitter, *p, *e, *tp),
        [first, (p, e, tp)] => orbit_fit(&search.clone().with_known_orbits(&[*first]).ok()?, jitter, *p, *e, *tp),
        _ => None,
    }
}

/// The local ascent of `ln L` on `points` from one or two `orbits` (see
/// [`Ascent`]) on the background `motion`, periods held within `periods`
/// (days).
///
/// # Errors
///
/// From the fit, or for other than one or two orbits.
pub fn ascent_from(
    points: &Points,
    ref_epoch: f64,
    jitter: bool,
    motion: Motion,
    orbits: &[Shape],
    periods: (f64, f64),
) -> Result<Ascent> {
    let search = search_of(astrometry(points)?, ref_epoch, motion)?;
    let settings = Search { periods, ..Search::default() };
    let bounds = Bounds::of(&settings, (ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR);
    let start = log_likelihood_at(points, ref_epoch, jitter, motion, orbits)?;
    let end: Vec<Shape> = match orbits {
        [(p, e, tp)] => {
            let f = |u: [f64; 3]| objective(&search, jitter, &bounds, u);
            let u = local_minimum(&f, bounds.encode(*p, *e, *tp), |v| bounds.steps(v, 1e-4, 1e-3, 1e-3));
            vec![bounds.decode(u)]
        }
        [a, b] => {
            let f = |u: [f64; 6]| objective_two(&search, jitter, &bounds, u);
            let u = local_minimum_n(&f, encode_two(&bounds, *a, *b), |v| steps_two(&bounds, v, 1e-4, 1e-3, 1e-3));
            let (a, b) = decode_two(&bounds, u);
            vec![a, b]
        }
        _ => return Err(anyhow!("{} orbits: one or two", orbits.len())),
    };
    let fit = model_fit(&search, jitter, &end).ok_or_else(|| anyhow!("no fit at the ascent's end"))?;
    Ok(Ascent { start, end: fit.log_likelihood(), orbits: end })
}

/// `ln L` of one or two orbits `(P, e, t_p)` (days; `t_p` in the data's
/// frame) on the background `motion` on `points`, the jitter (if `jitter`)
/// and the linear parameters at their best: how well another solution's
/// orbits fit the same data.
///
/// # Errors
///
/// From the fit, or for other than one or two orbits.
pub fn log_likelihood_at(points: &Points, ref_epoch: f64, jitter: bool, motion: Motion, orbits: &[Shape]) -> Result<f64> {
    let search = search_of(astrometry(points)?, ref_epoch, motion)?;
    model_fit(&search, jitter, orbits)
        .map(|f| f.log_likelihood())
        .ok_or_else(|| anyhow!("no fit at {orbits:?}"))
}

/// The indices of the `count` highest local maxima of `power` over
/// `periods` (sorted either way), each more than 5% in period from a higher
/// one kept.
#[must_use]
pub fn peaks_of(power: &[f64], periods: &[f64], count: usize) -> Vec<usize> {
    let n = power.len();
    let maxima: Vec<usize> = (0..n)
        .filter(|&k| (k == 0 || power[k] >= power[k - 1]) && (k + 1 == n || power[k] >= power[k + 1]))
        .collect();
    highest_distinct(maxima, power, periods, count)
}

/// The indices of the `count` highest trials of `power` over `periods`,
/// local maxima or not, each more than 5% in period from a higher one kept:
/// starts along a broad peak or plateau, where the likelihood's maximum
/// need not be at the periodogram's.
#[must_use]
pub fn trials_of(power: &[f64], periods: &[f64], count: usize) -> Vec<usize> {
    highest_distinct((0..power.len()).collect(), power, periods, count)
}

fn highest_distinct(mut candidates: Vec<usize>, power: &[f64], periods: &[f64], count: usize) -> Vec<usize> {
    candidates.sort_by(|&a, &b| power[b].total_cmp(&power[a]));
    let mut kept: Vec<usize> = Vec::new();
    for k in candidates {
        if kept.len() == count {
            break;
        }
        if kept.iter().all(|&j| (periods[k] / periods[j]).ln().abs() > 0.05_f64.ln_1p()) {
            kept.push(k);
        }
    }
    kept
}

/// Groups of measurements separated by at least four days: the DR4
/// pipeline's visibility periods (Sahlmann et al. 2026, Sect. 3.5), of which
/// a model needs its parameters' number plus two.
#[must_use]
pub fn visibility_periods(time: &[f64]) -> usize {
    let mut t = time.to_vec();
    t.sort_by(f64::total_cmp);
    if t.is_empty() {
        return 0;
    }
    1 + t.windows(2).filter(|w| w[1] - w[0] >= 4.0).count()
}

/// CCDs closer than this (days) are one transit.
pub const TRANSIT_GAP: f64 = 0.01;

impl Default for Search {
    fn default() -> Self {
        Self {
            periods: (10.0, 20_000.0),
            oversampling: 5.0,
            eccentricities: vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
            phases: 16,
            draws: 2000,
            grouped: true,
            jitter: true,
            circular_steps: None,
            starts: 3,
            trial_starts: 10,
            local: false,
            motion: Motion::Linear,
        }
    }
}

/// A value and its standard error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Value {
    /// The best fit.
    pub value: f64,
    /// The standard error from the measurement errors as given.
    pub error: f64,
}

/// The fitted orbit, in Gaia's units: days, mas, degrees, mas/yr.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Period, days.
    pub period: Value,
    /// Eccentricity.
    pub eccentricity: Value,
    /// Time of periastron, days since J2010.0.
    pub periastron: Value,
    /// Photocentre semi-major axis, mas.
    pub semi_major_axis: Value,
    /// Inclination, degrees.
    pub inclination: Value,
    /// Argument of periastron, degrees.
    pub argument_of_periastron: Value,
    /// Longitude of the ascending node, degrees, in `[0, 180)`.
    pub ascending_node: Value,
    /// Parallax, mas.
    pub parallax: Value,
    /// Proper motion in right ascension, mas/yr.
    pub pmra: Value,
    /// Proper motion in declination, mas/yr.
    pub pmdec: Value,
    /// The orbit fit's jitter, mas (0 without one).
    pub jitter: Value,
    /// The jitter of the background alone (the single star's, or with the
    /// acceleration or jerk the orbits are fitted on), mas, held in the
    /// periodograms.
    pub jitter_single: f64,
    /// `chi^2` of the orbit, with its jitter.
    pub chi_squared: f64,
    /// `chi^2` of the background alone, with its jitter.
    pub chi_squared_background: f64,
    /// `ln L` of the fits with their own jitters: single star, acceleration,
    /// jerk, Keplerian orbits (one, or two from [`solve_two`]).
    pub log_likelihood: [f64; 4],
    /// Free parameters of the Keplerian model, the jitter not counted: 12
    /// for one orbit on a linear motion, 2 more with an acceleration, 4 with
    /// a jerk, 7 more for a second orbit (DR4: 13, 15, 17, 20 with the
    /// jitter).
    pub keplerian_parameters: usize,
    /// A two-orbit solution's second orbit ([`solve_two`]): period (days),
    /// eccentricity, time of periastron (days since J2010.0), semi-major axis
    /// (mas), inclination, argument of periastron and ascending node
    /// (degrees); no errors. Then the first orbit's errors are NaN too.
    pub second: Option<[f64; 7]>,
    /// For a two-orbit solution, `ln L` of the best single orbit it started
    /// from; else NaN.
    pub log_likelihood_one_orbit: f64,
    /// The circular periodogram's highest peak: its period, days, and its
    /// false-alarm probability.
    pub circular_period: f64,
    /// The false-alarm probability of the circular periodogram's highest
    /// peak (Baluev 2008, the normalised power).
    pub false_alarm_probability: f64,
    /// Whether the `chi^2` surface is flat in some direction at the best fit:
    /// then the errors are undefined (NaN).
    pub flat: bool,
    /// Measurements.
    pub points: usize,
    /// The periodogram's best period, before refinement.
    pub periodogram_period: f64,
    /// Trials in the periodogram.
    pub trials: usize,
    /// Seconds in each stage: periodogram, refinement, curvature, Monte Carlo.
    pub timings: [f64; 4],
}

/// Free parameters of each model in `log_likelihood`, the jitter not
/// counted: 5, 7 (an acceleration), 9 (a jerk), 12 (an orbit: the 5, four
/// Thiele-Innes constants, P, e and the mean anomaly).
pub const PARAMETERS: [usize; 4] = [5, 7, 9, 12];

impl Solution {
    /// BIC = -2 ln L + k ln n (Schwarz 1978) of each model in
    /// `log_likelihood`, with the jitter counted in `k` where it was fitted
    /// (DR4 pipeline, Sahlmann et al. 2026, Table 1: 6, 8, 10, and 13, 15,
    /// 17 or 20 for the Keplerian models).
    #[must_use]
    pub fn bic(&self, jitter: bool) -> [f64; 4] {
        #[allow(clippy::cast_precision_loss)]
        let ln_n = (self.points as f64).ln();
        std::array::from_fn(|k| {
            let model = if k == 3 { self.keplerian_parameters } else { PARAMETERS[k] };
            #[allow(clippy::cast_precision_loss)]
            let free = (model + usize::from(jitter)) as f64;
            free.mul_add(ln_n, -2.0 * self.log_likelihood[k])
        })
    }

    /// `chi^2` per degree of freedom (16 parameters).
    #[must_use]
    pub fn reduced_chi_squared(&self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let dof = self.points.saturating_sub(16).max(1) as f64;
        self.chi_squared / dof
    }
}

pub fn periodogram(points: &Points, ref_epoch: f64) -> Result<AstrometricPeriodogram> {
    periodogram_with(points, ref_epoch, Motion::Linear)
}

/// The measurements, with their along-scan parallax factors.
///
/// # Errors
///
/// For invalid measurements.
pub fn astrometry(points: &Points) -> Result<Astrometry> {
    Ok(Astrometry::along_scan(points.time.clone(), &points.w, &points.error, &points.scan_angle)?
        .with_along_scan_parallax_factors(points.parallax_factor.clone())?)
}

/// The periodogram with another background motion.
pub fn periodogram_with(points: &Points, ref_epoch: f64, motion: Motion) -> Result<AstrometricPeriodogram> {
    search_of(astrometry(points)?, ref_epoch, motion)
}

fn search_of(data: Astrometry, ref_epoch: f64, motion: Motion) -> Result<AstrometricPeriodogram> {
    Ok(AstrometricPeriodogram::new(data)?
        .with_motion(motion)?
        .with_reference_time((ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR)?)
}

const ML: JitterEstimate = JitterEstimate::MaximumLikelihood;

/// The nonlinear parameters as the refinement sees them, after the DR4
/// exoplanet pipeline (Sahlmann et al. 2026, Sect. 3.1.3): the period, the
/// eccentricity and the mean anomaly at the reference epoch, which unlike
/// the time of periastron does not slide with the period for long orbits.
/// `ln P` is held to the searched range and `e` to `[0, 1)`, each by a
/// logistic, so the refinement cannot leave the region the periodogram
/// covered or the physical one.
#[derive(Debug, Clone, Copy)]
struct Bounds {
    ln_period: (f64, f64),
    /// The reference epoch, days in the data's time frame.
    epoch: f64,
}

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(x: f64) -> f64 {
    (x / (1.0 - x)).ln()
}

impl Bounds {
    fn of(settings: &Search, epoch: f64) -> Self {
        Self { ln_period: (settings.periods.0.ln(), settings.periods.1.ln()), epoch }
    }

    /// `(P, e, t_periastron)` of `u = (logit of ln P in its range, logit e,
    /// mean anomaly at the epoch)`.
    fn decode(&self, u: [f64; 3]) -> (f64, f64, f64) {
        let (lo, hi) = self.ln_period;
        let period = (lo + (hi - lo) * logistic(u[0])).exp();
        // The logistic rounds to exactly 1 for u[1] beyond about 37; e stays below 1.
        let e = logistic(u[1]).min(1.0 - f64::EPSILON);
        (period, e, self.epoch - u[2] * period / std::f64::consts::TAU)
    }

    fn encode(&self, period: f64, e: f64, tp: f64) -> [f64; 3] {
        let (lo, hi) = self.ln_period;
        let x = ((period.ln() - lo) / (hi - lo)).clamp(1e-6, 1.0 - 1e-6);
        let mean = std::f64::consts::TAU * (self.epoch - tp) / period;
        [logit(x), logit(e.clamp(1e-4, 1.0 - 1e-4)), mean]
    }

    /// `d ln P / d u[0]` at `u`, to turn steps in `ln P` into steps in `u[0]`.
    fn ln_period_rate(&self, u: [f64; 3]) -> f64 {
        let s = logistic(u[0]);
        (self.ln_period.1 - self.ln_period.0) * s * (1.0 - s)
    }

    /// Steps of `dln_p` in `ln P`, `de` in `logit e` and `dm` in mean
    /// anomaly, as steps in `u`.
    fn steps(&self, u: [f64; 3], dln_p: f64, de: f64, dm: f64) -> [f64; 3] {
        [(dln_p / self.ln_period_rate(u).max(1e-12)).min(1.0), de, dm]
    }
}

/// The orbit fit at `(P, e, t_p)`: with its jitter fitted, or with the
/// errors as given.
fn orbit_fit(search: &AstrometricPeriodogram, jitter: bool, p: f64, e: f64, tp: f64) -> Option<AstrometricFit> {
    if jitter { search.fit_with_jitter(p, e, tp, ML) } else { search.fit(p, e, tp) }.ok()
}

/// `-2 ln L` at `u`, the jitter (if fitted) and linear parameters profiled.
fn objective(search: &AstrometricPeriodogram, jitter: bool, bounds: &Bounds, u: [f64; 3]) -> f64 {
    let (p, e, tp) = bounds.decode(u);
    orbit_fit(search, jitter, p, e, tp).map_or(f64::INFINITY, |f| -2.0 * f.log_likelihood())
}

/// Two orbits' `u`, each as [`Bounds::encode`].
fn encode_two(bounds: &Bounds, a: Shape, b: Shape) -> [f64; 6] {
    let (ua, ub) = (bounds.encode(a.0, a.1, a.2), bounds.encode(b.0, b.1, b.2));
    [ua[0], ua[1], ua[2], ub[0], ub[1], ub[2]]
}

fn decode_two(bounds: &Bounds, u: [f64; 6]) -> (Shape, Shape) {
    (bounds.decode([u[0], u[1], u[2]]), bounds.decode([u[3], u[4], u[5]]))
}

fn steps_two(bounds: &Bounds, u: [f64; 6], dln_p: f64, de: f64, dm: f64) -> [f64; 6] {
    let (a, b) = (bounds.steps([u[0], u[1], u[2]], dln_p, de, dm), bounds.steps([u[3], u[4], u[5]], dln_p, de, dm));
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}

/// `-2 ln L` of two orbits at `u`, the jitter (if fitted) and every linear
/// parameter (both orbits' Thiele-Innes constants among them) profiled.
fn objective_two(search: &AstrometricPeriodogram, jitter: bool, bounds: &Bounds, u: [f64; 6]) -> f64 {
    let (a, b) = decode_two(bounds, u);
    model_fit(search, jitter, &[a, b]).map_or(f64::INFINITY, |f| -2.0 * f.log_likelihood())
}

/// The background-only fit: with its jitter fitted, or with the errors as
/// given.
fn background_fit(search: &AstrometricPeriodogram, jitter: bool) -> Result<AstrometricFit> {
    Ok(if jitter { search.fit_background_with_jitter(ML) } else { search.fit_background() }?)
}

/// Nelder-Mead from `start` with initial steps `step`.
fn nelder_mead(f: impl Fn([f64; 3]) -> f64, start: [f64; 3], step: [f64; 3], iterations: usize) -> [f64; 3] {
    let mut simplex: Vec<([f64; 3], f64)> = (0..4)
        .map(|k| {
            let mut x = start;
            if k > 0 {
                x[k - 1] += step[k - 1];
            }
            (x, f(x))
        })
        .collect();
    let combine = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
        [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
    };
    for _ in 0..iterations {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        if (simplex[3].1 - simplex[0].1).abs() <= 1e-10 * (1.0 + simplex[0].1.abs()) {
            break;
        }
        let mut centroid = [0.0; 3];
        for (x, _) in &simplex[..3] {
            for k in 0..3 {
                centroid[k] += x[k] / 3.0;
            }
        }
        let worst = simplex[3];
        let reflected = combine(centroid, worst.0, -1.0);
        let fr = f(reflected);
        if fr < simplex[0].1 {
            let expanded = combine(centroid, worst.0, -2.0);
            let fe = f(expanded);
            simplex[3] = if fe < fr { (expanded, fe) } else { (reflected, fr) };
        } else if fr < simplex[2].1 {
            simplex[3] = (reflected, fr);
        } else {
            let contracted = combine(centroid, worst.0, 0.5);
            let fc = f(contracted);
            if fc < worst.1 {
                simplex[3] = (contracted, fc);
            } else {
                let best = simplex[0].0;
                for s in &mut simplex[1..] {
                    s.0 = combine(best, s.0, 0.5);
                    s.1 = f(s.0);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    simplex[0].0
}

/// The gradient and Hessian of `f` at `u` by central differences of steps `h`.
fn derivatives(f: &impl Fn([f64; 3]) -> f64, u: [f64; 3], h: [f64; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let f0 = f(u);
    let mut g = [0.0; 3];
    let mut hess = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let at = |si: f64, sj: f64| {
                let mut x = u;
                x[i] += si * h[i];
                x[j] += sj * h[j];
                f(x)
            };
            if i == j {
                let (up, down) = (at(0.5, 0.5), at(-0.5, -0.5));
                g[i] = (up - down) / h[i];
                hess[i][i] = (up - 2.0 * f0 + down) / (0.25 * h[i] * h[i]);
            } else {
                hess[i][j] = (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h[i] * h[j]);
                hess[j][i] = hess[i][j];
            }
        }
    }
    (g, hess)
}

/// A local minimum of `f` from `start`: Levenberg-Marquardt damped Newton
/// steps on numerical derivatives, each accepted only if it lowers `f`, so
/// the descent ends at the nearest minimum.
fn local_minimum(f: &impl Fn([f64; 3]) -> f64, start: [f64; 3], h: impl Fn([f64; 3]) -> [f64; 3]) -> [f64; 3] {
    let mut u = start;
    let mut fu = f(u);
    let mut lambda = 1e-3;
    for _ in 0..500 {
        let (g, hess) = derivatives(f, u, h(u));
        let mut improved = false;
        while lambda < 1e12 {
            let mut m = hess;
            for k in 0..3 {
                m[k][k] += lambda * hess[k][k].abs().max(1e-12);
            }
            let Some(inv) = invert3(m) else {
                lambda *= 10.0;
                continue;
            };
            let step: [f64; 3] = std::array::from_fn(|i| -(0..3).map(|j| inv[i][j] * g[j]).sum::<f64>());
            let v = [u[0] + step[0], u[1] + step[1], u[2] + step[2]];
            let fv = f(v);
            if fv < fu {
                let gain = fu - fv;
                u = v;
                fu = fv;
                lambda = (lambda * 0.3).max(1e-9);
                improved = gain > 1e-10;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    u
}

/// Nelder-Mead in `N` dimensions (Nelder & Mead 1965, the standard
/// coefficients: reflection 1, expansion 2, contraction 1/2, shrink 1/2),
/// as [`nelder_mead`] for any dimension.
fn nelder_mead_n<const N: usize>(f: &impl Fn([f64; N]) -> f64, start: [f64; N], step: [f64; N], iterations: usize) -> [f64; N] {
    let mut simplex: Vec<([f64; N], f64)> = (0..=N)
        .map(|k| {
            let mut x = start;
            if k > 0 {
                x[k - 1] += step[k - 1];
            }
            (x, f(x))
        })
        .collect();
    let combine = |a: [f64; N], b: [f64; N], t: f64| -> [f64; N] { std::array::from_fn(|k| a[k] + t * (b[k] - a[k])) };
    for _ in 0..iterations {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        if (simplex[N].1 - simplex[0].1).abs() <= 1e-10 * (1.0 + simplex[0].1.abs()) {
            break;
        }
        let mut centroid = [0.0; N];
        for (x, _) in &simplex[..N] {
            for k in 0..N {
                #[allow(clippy::cast_precision_loss)]
                let share = x[k] / N as f64;
                centroid[k] += share;
            }
        }
        let worst = simplex[N];
        let reflected = combine(centroid, worst.0, -1.0);
        let fr = f(reflected);
        if fr < simplex[0].1 {
            let expanded = combine(centroid, worst.0, -2.0);
            let fe = f(expanded);
            simplex[N] = if fe < fr { (expanded, fe) } else { (reflected, fr) };
        } else if fr < simplex[N - 1].1 {
            simplex[N] = (reflected, fr);
        } else {
            let contracted = combine(centroid, worst.0, 0.5);
            let fc = f(contracted);
            if fc < worst.1 {
                simplex[N] = (contracted, fc);
            } else {
                let best = simplex[0].0;
                for s in &mut simplex[1..] {
                    s.0 = combine(best, s.0, 0.5);
                    s.1 = f(s.0);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    simplex[0].0
}

/// [`derivatives`] in `N` dimensions.
fn derivatives_n<const N: usize>(f: &impl Fn([f64; N]) -> f64, u: [f64; N], h: [f64; N]) -> ([f64; N], [[f64; N]; N]) {
    let f0 = f(u);
    let mut g = [0.0; N];
    let mut hess = [[0.0; N]; N];
    for i in 0..N {
        for j in i..N {
            let at = |si: f64, sj: f64| {
                let mut x = u;
                x[i] += si * h[i];
                x[j] += sj * h[j];
                f(x)
            };
            if i == j {
                let (up, down) = (at(0.5, 0.5), at(-0.5, -0.5));
                g[i] = (up - down) / h[i];
                hess[i][i] = (up - 2.0 * f0 + down) / (0.25 * h[i] * h[i]);
            } else {
                hess[i][j] = (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h[i] * h[j]);
                hess[j][i] = hess[i][j];
            }
        }
    }
    (g, hess)
}

/// [`local_minimum`] in `N` dimensions; each damped step solves `M s = -g`
/// by Cholesky, the damping raised until `M` is positive definite (so every
/// step is a descent direction).
fn local_minimum_n<const N: usize>(f: &impl Fn([f64; N]) -> f64, start: [f64; N], h: impl Fn([f64; N]) -> [f64; N]) -> [f64; N] {
    let mut u = start;
    let mut fu = f(u);
    let mut lambda = 1e-3;
    for _ in 0..500 {
        let (g, hess) = derivatives_n(f, u, h(u));
        let mut improved = false;
        while lambda < 1e12 {
            let mut m: Vec<f64> = hess.iter().flatten().copied().collect();
            for k in 0..N {
                m[k * N + k] += lambda * hess[k][k].abs().max(1e-12);
            }
            let Some(l) = cholesky(&m, N) else {
                lambda *= 10.0;
                continue;
            };
            // L L^T s = -g: forward, then back substitution.
            let mut z = [0.0; N];
            for i in 0..N {
                z[i] = (-g[i] - (0..i).map(|k| l[i * N + k] * z[k]).sum::<f64>()) / l[i * N + i];
            }
            let mut step = [0.0; N];
            for i in (0..N).rev() {
                step[i] = (z[i] - (i + 1..N).map(|k| l[k * N + i] * step[k]).sum::<f64>()) / l[i * N + i];
            }
            let v: [f64; N] = std::array::from_fn(|k| u[k] + step[k]);
            let fv = f(v);
            if fv < fu {
                let gain = fu - fv;
                u = v;
                fu = fv;
                lambda = (lambda * 0.3).max(1e-9);
                improved = gain > 1e-10;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    u
}

/// The covariance of `u` from the curvature of the profile `-2 ln L`: `2 H^-1`.
fn curvature(f: &impl Fn([f64; 3]) -> f64, u: [f64; 3], h: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    let f0 = f(u);
    let mut hess = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let at = |si: f64, sj: f64| {
                let mut x = u;
                x[i] += si * h[i];
                x[j] += sj * h[j];
                f(x)
            };
            hess[i][j] = if i == j {
                (at(0.5, 0.5) - 2.0 * f0 + at(-0.5, -0.5)) / (h[i] * h[i])
            } else {
                (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h[i] * h[j])
            };
            hess[j][i] = hess[i][j];
        }
    }
    invert3(hess).map(|inv| inv.map(|row| row.map(|v| 2.0 * v)))
}

fn invert3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    if !(det.is_finite() && det > 0.0) {
        return None;
    }
    let mut inv = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            inv[j][i] = c(i, j) / det;
        }
    }
    Some(inv)
}

/// Lower Cholesky factor of a symmetric positive-definite matrix, row-major.
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// One orbit to simulate: period (days), eccentricity, time of periastron
/// (days in the data's frame, since J2010.0) and Thiele-Innes constants
/// (A, B, F, G), mas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruthOrbit {
    pub period: f64,
    pub eccentricity: f64,
    pub periastron: f64,
    pub thiele_innes: [f64; 4],
}

/// Orbits and astrometry to simulate, for injection and recovery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truth {
    /// Period, days.
    pub period: f64,
    /// Eccentricity.
    pub eccentricity: f64,
    /// Time of periastron, days in the data's frame (since J2010.0).
    pub periastron: f64,
    /// Thiele-Innes constants (A, B, F, G), mas.
    pub thiele_innes: [f64; 4],
    /// Parallax, mas.
    pub parallax: f64,
    /// Proper motion (alpha*, delta), mas/yr.
    pub proper_motion: (f64, f64),
    /// Acceleration (alpha*, delta), mas/yr^2, as `g tau^2 / 2` from the
    /// reference epoch; zero for none.
    pub acceleration: (f64, f64),
    /// Jerk (alpha*, delta), mas/yr^3, as `j tau^3 / 6`; zero for none.
    pub jerk: (f64, f64),
    /// A second orbit, if any.
    pub second: Option<TruthOrbit>,
    /// Jitter added to the errors in quadrature, mas.
    pub jitter: f64,
}

impl Truth {
    /// The first orbit's photocentre semi-major axis (mas), inclination,
    /// argument of periastron and ascending node (degrees).
    ///
    /// # Errors
    ///
    /// From the conversion (a degenerate orbit).
    pub fn campbell(&self) -> Result<[f64; 4]> {
        let orbit = AstrometricOrbit::from_thiele_innes(self.period, self.eccentricity, self.periastron, self.thiele_innes)?;
        Ok([
            orbit.semi_major_axis(),
            orbit.inclination().to_degrees(),
            orbit.argument_of_periastron().to_degrees(),
            orbit.ascending_node().to_degrees(),
        ])
    }

    /// The orbits' `(P, e, t_p)`, the first then any second.
    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        let mut out = vec![(self.period, self.eccentricity, self.periastron)];
        out.extend(self.second.map(|o| (o.period, o.eccentricity, o.periastron)));
        out
    }

    /// The same astrometry with no orbit (every Thiele-Innes constant 0):
    /// noise alone about the motion, for the false-positive rate.
    #[must_use]
    pub fn without_orbits(&self) -> Self {
        Self {
            thiele_innes: [0.0; 4],
            second: self.second.map(|o| TruthOrbit { thiele_innes: [0.0; 4], ..o }),
            ..*self
        }
    }
}

/// `(X, Y) = (cos E - e, sqrt(1 - e^2) sin E)` at `t`, by Newton's method
/// on Kepler's equation, apart from rustellar's solver.
fn elliptic_xy(t: f64, period: f64, e: f64, periastron: f64) -> (f64, f64) {
    let m = (std::f64::consts::TAU * (t - periastron) / period).rem_euclid(std::f64::consts::TAU);
    let mut ecc = if e > 0.8 { std::f64::consts::PI } else { m };
    for _ in 0..100 {
        let step = (ecc - e * ecc.sin() - m) / (1.0 - e * ecc.cos());
        ecc -= step;
        if step.abs() < 1e-15 {
            break;
        }
    }
    (ecc.cos() - e, (1.0 - e * e).sqrt() * ecc.sin())
}

/// `points` with each `w` replaced by the along-scan position of `truth`
/// (offsets zero about the reference, motion from `ref_epoch`, Julian years)
/// plus Gaussian noise of variance `error^2 + jitter^2`: the same times, scan
/// angles, parallax factors and errors. The orbits are computed here, apart
/// from rustellar's, by Newton's method on Kepler's equation:
/// `d alpha* = B X + G Y`, `d delta = A X + F Y`, `X = cos E - e`,
/// `Y = sqrt(1 - e^2) sin E`.
#[must_use]
pub fn simulate(points: &Points, ref_epoch: f64, truth: &Truth, seed: u64) -> Points {
    let mut rng = Normal(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
    let epoch = (ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR;
    let first = TruthOrbit {
        period: truth.period,
        eccentricity: truth.eccentricity,
        periastron: truth.periastron,
        thiele_innes: truth.thiele_innes,
    };
    let mut out = points.clone();
    for i in 0..points.len() {
        let t = points.time[i];
        let (sin, cos) = points.scan_angle[i].sin_cos();
        let dt = (t - epoch) / DAYS_PER_YEAR;
        let (half, sixth) = (0.5 * dt * dt, dt * dt * dt / 6.0);
        let mut model = truth.parallax * points.parallax_factor[i]
            + (truth.proper_motion.0 * sin + truth.proper_motion.1 * cos) * dt
            + (truth.acceleration.0 * sin + truth.acceleration.1 * cos) * half
            + (truth.jerk.0 * sin + truth.jerk.1 * cos) * sixth;
        for o in std::iter::once(first).chain(truth.second) {
            let [a, b, f, g] = o.thiele_innes;
            let (x, y) = elliptic_xy(t, o.period, o.eccentricity, o.periastron);
            model += sin * (b * x + g * y) + cos * (a * x + f * y);
        }
        out.w[i] = model + points.error[i].hypot(truth.jitter) * rng.next();
    }
    out
}

/// A small deterministic normal generator for the Monte Carlo.
struct Normal(u64);

impl Normal {
    fn next(&mut self) -> f64 {
        let mut uniform = || {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
            u.max(1e-300)
        };
        let (u, v) = (uniform(), uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

const LINEAR: [P; 9] = [
    P::RaOffset,
    P::DecOffset,
    P::RaProperMotion,
    P::DecProperMotion,
    P::Parallax,
    P::A,
    P::B,
    P::F,
    P::G,
];

/// Campbell elements and background of one linear draw: `[a, i, w, W, plx, pmra, pmdec]`.
fn elements(period: f64, e: f64, tp: f64, linear: &[f64; 9]) -> Option<[f64; 7]> {
    let orbit = AstrometricOrbit::from_thiele_innes(period, e, tp, [linear[5], linear[6], linear[7], linear[8]]).ok()?;
    Some([
        orbit.semi_major_axis(),
        orbit.inclination().to_degrees(),
        orbit.argument_of_periastron().to_degrees(),
        orbit.ascending_node().to_degrees(),
        linear[4],
        linear[2] * DAYS_PER_YEAR,
        linear[3] * DAYS_PER_YEAR,
    ])
}

fn linear_values(fit: &AstrometricFit) -> Result<[f64; 9]> {
    let mut v = [0.0; 9];
    for (k, p) in LINEAR.iter().enumerate() {
        v[k] = fit.value(*p)?;
    }
    Ok(v)
}

/// Free parameters of `orbits` Keplerian orbits on `motion`, the jitter not
/// counted: the five astrometric parameters, two per extra degree of the
/// motion, and seven per orbit (four Thiele-Innes constants, P, e, the
/// mean anomaly).
#[must_use]
pub fn keplerian_parameters(motion: Motion, orbits: usize) -> usize {
    let extra = match motion {
        Motion::Accelerated => 2,
        Motion::Jerk => 4,
        _ => 0,
    };
    5 + extra + 7 * orbits
}

/// The best orbit of `points` (about the catalogue position, offsets and
/// proper motion at `ref_epoch`, Julian years).
///
/// # Errors
///
/// From the fit: too few points or a degenerate design.
pub fn solve(points: &Points, ref_epoch: f64, settings: &Search, threads: NonZeroUsize) -> Result<Solution> {
    let jitter = settings.jitter;
    let data = astrometry(points)?;
    // The single star, acceleration and jerk, each with its own jitter.
    let base = search_of(data.clone(), ref_epoch, Motion::Linear)?;
    let single = background_fit(&base, jitter)?;
    let accelerated = background_fit(&search_of(data.clone(), ref_epoch, Motion::Accelerated)?, jitter)?;
    let jerk = background_fit(&search_of(data.clone(), ref_epoch, Motion::Jerk)?, jitter)?;
    // The orbits' background: the single star's, or with the acceleration or
    // jerk; the periodograms hold its jitter.
    let (base, background) = match settings.motion {
        Motion::Linear => (base, &single),
        Motion::Accelerated => (search_of(data.clone(), ref_epoch, Motion::Accelerated)?, &accelerated),
        Motion::Jerk => (search_of(data.clone(), ref_epoch, Motion::Jerk)?, &jerk),
        other => return Err(anyhow!("motion {other:?} not supported")),
    };
    let fixed = search_of(data.with_jitter(background.jitter())?, ref_epoch, settings.motion)?;
    // A transit's CCDs are seconds apart, transits at least 0.07 d: the
    // periodograms score each transit once (rustellar's grouped scan); the
    // refinement and the errors use every CCD exactly.
    let grouped = |s: AstrometricPeriodogram| -> Result<AstrometricPeriodogram> {
        Ok(if settings.grouped { s.with_groups(TRANSIT_GAP)? } else { s })
    };
    let periods = fixed.periods(settings.periods.0, settings.periods.1, settings.oversampling)?;
    let clock = std::time::Instant::now();
    let circular = grouped(fixed.clone())?;
    let circular_periods: Vec<f64> = match settings.circular_steps {
        Some(steps) if steps >= 2 => {
            let (lo, hi) = (1.0 / settings.periods.1, 1.0 / settings.periods.0);
            #[allow(clippy::cast_precision_loss)]
            let step = (hi - lo) / (steps - 1) as f64;
            #[allow(clippy::cast_precision_loss)]
            (0..steps).rev().map(|k| 1.0 / (k as f64).mul_add(step, lo)).collect()
        }
        _ => periods.clone(),
    };
    let peaks = circular.run(&circular_periods, threads)?;
    let circular_best = peaks.best();
    let false_alarm_probability = circular.false_alarm_probability(
        peaks.delta_chi_squared()[circular_best],
        1.0 / settings.periods.0,
        Noise::Scaled,
    )?;
    let search = grouped(fixed.with_eccentricities(settings.eccentricities.clone(), settings.phases)?)?;
    let result = search.run(&periods, threads)?;
    let t_periodogram = clock.elapsed().as_secs_f64();
    let per_period: usize = settings.eccentricities.iter().map(|&e| if e == 0.0 { 1 } else { settings.phases }).sum();
    let trials = periods.len() * per_period + circular_periods.len();
    let best = result.best();
    let p0 = periods[best];

    // Multi-start: the refinement from each of the eccentric periodogram's
    // highest distinct peaks (local maxima over period, more than 5% apart)
    // and from its highest distinct trials (peaks or not: beyond the time
    // span the likelihood is a near-flat ridge in period, its maximum off
    // the periodogram's peaks), and from the circular one's, each also from
    // near-circular, keeping the highest likelihood.
    let clock = std::time::Instant::now();
    let bounds = Bounds::of(settings, (ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR);
    let f = |u: [f64; 3]| objective(&base, jitter, &bounds, u);
    let power = result.delta_chi_squared();
    let mut indices = peaks_of(power, &periods, settings.starts);
    for k in trials_of(power, &periods, settings.trial_starts) {
        if !indices.contains(&k) {
            indices.push(k);
        }
    }
    let mut starts: Vec<(f64, f64, f64)> = indices
        .into_iter()
        .map(|k| (periods[k], result.eccentricities()[k], result.times_of_periastron()[k]))
        .collect();
    starts.push((
        circular_periods[circular_best],
        peaks.eccentricities()[circular_best],
        peaks.times_of_periastron()[circular_best],
    ));
    let mut u = bounds.encode(starts[0].0, starts[0].1, starts[0].2);
    if settings.local {
        // The start: the circular periodogram's highest peak, with the
        // eccentricity and periastron of the eccentric periodogram's best
        // trial within 2% of its period (the pipeline instead takes them
        // from a Fourier decomposition at the peak).
        let pc = circular_periods[circular_best];
        let near = (0..periods.len())
            .filter(|&k| (periods[k] / pc - 1.0).abs() < 0.02)
            .max_by(|&a, &b| result.delta_chi_squared()[a].total_cmp(&result.delta_chi_squared()[b]));
        let (p, e, tp) = near.map_or(starts[starts.len() - 1], |k| {
            (pc, result.eccentricities()[k], result.times_of_periastron()[k])
        });
        u = local_minimum(&f, bounds.encode(p, e, tp), |v| bounds.steps(v, 1e-4, 1e-3, 1e-3));
    } else {
        // Each start also near-circular, as DR4's starting values
        // (Sahlmann et al. 2026, Sect. 3.3).
        let near_circular: Vec<Shape> = starts.iter().map(|&(p, _, tp)| (p, CIRCULAR_START, tp)).collect();
        let mut best_value = f64::INFINITY;
        for &(p, e, tp) in starts.iter().chain(&near_circular) {
            let mut v = bounds.encode(p, e, tp);
            for _ in 0..3 {
                v = nelder_mead(f, v, bounds.steps(v, 0.05, 0.5, 0.3), 2000);
            }
            let value = f(v);
            if value < best_value {
                best_value = value;
                u = v;
            }
        }
    }
    let (period, e, tp) = bounds.decode(u);
    let fit = orbit_fit(&base, jitter, period, e, tp).ok_or_else(|| anyhow!("no orbit fit at the best trial"))?;
    let t_refine = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();

    // Errors: the nonlinear parameters from the curvature, then the linear
    // ones drawn from their covariance at each draw. Where the surface is not
    // curved upwards (a flat direction, as at a bound) the errors are left
    // undefined and the solution flagged, as the DR4 pipeline sets such
    // variances to infinity and flags them (Sahlmann et al. 2026, Sect. 4.4).
    let lu = curvature(&f, u, bounds.steps(u, 1e-3, 1e-2, std::f64::consts::TAU * 1e-3)).and_then(|cov_u| {
        let flat: Vec<f64> = cov_u.iter().flatten().copied().collect();
        cholesky(&flat, 3)
    });
    let t_curvature = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let mut rng = Normal(12_345);
    let best_elements = elements(period, e, tp, &linear_values(&fit)?).ok_or_else(|| anyhow!("no orbit"))?;
    // Every draw's normals first, in order, so the draws can be fitted on
    // any number of threads with the same result.
    let draws_wanted = if lu.is_some() { settings.draws } else { 0 };
    let normals: Vec<[f64; 12]> = (0..draws_wanted)
        .map(|_| std::array::from_fn(|_| rng.next()))
        .collect();
    // Why draws fail, counted: [the orbit fit, its covariance, the orbit's
    // elements].
    let failures: [std::sync::atomic::AtomicUsize; 3] = Default::default();
    let first_error = std::sync::Mutex::new(None::<String>);
    let fail = |k: usize| {
        failures[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };
    let one = |z: &[f64; 12]| -> Option<[f64; 10]> {
        let lu = lu.as_ref()?;
        let mut ud = u;
        for i in 0..3 {
            for j in 0..=i {
                ud[i] += lu[i * 3 + j] * z[j];
            }
        }
        let (pd, ed, td) = bounds.decode(ud);
        let fitted = if jitter { base.fit_with_jitter(pd, ed, td, ML) } else { base.fit(pd, ed, td) };
        let fd = match fitted {
            Ok(fd) => fd,
            Err(err) => {
                fail(0);
                let mut first = first_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                first.get_or_insert_with(|| format!("{err} at P {pd}, e {ed}, tp {td}"));
                return None;
            }
        };
        let mean = linear_values(&fd).ok()?;
        let mut cov = [0.0; 81];
        for (i, pi) in LINEAR.iter().enumerate() {
            for (j, pj) in LINEAR.iter().enumerate() {
                cov[i * 9 + j] = fd.covariance(*pi, *pj).ok()?;
            }
        }
        let Some(l) = cholesky(&cov, 9) else {
            fail(1);
            return None;
        };
        let mut x = mean;
        for i in 0..9 {
            for j in 0..=i {
                x[i] += l[i * 9 + j] * z[3 + j];
            }
        }
        let Some(mut el) = elements(pd, ed, td, &x) else {
            fail(2);
            return None;
        };
        // Angles unwrapped about the best fit's.
        for k in [2, 3] {
            let period_deg = if k == 3 { 180.0 } else { 360.0 };
            let d = (el[k] - best_elements[k] + 0.5 * period_deg).rem_euclid(period_deg) - 0.5 * period_deg;
            el[k] = best_elements[k] + d;
        }
        Some([pd, ed, td, el[0], el[1], el[2], el[3], el[4], el[5], el[6]])
    };
    let mut slots: Vec<Option<[f64; 10]>> = vec![None; normals.len()];
    let per = normals.len().div_ceil(threads.get()).max(1);
    std::thread::scope(|scope| {
        for (out, z) in slots.chunks_mut(per).zip(normals.chunks(per)) {
            let one = &one;
            scope.spawn(move || {
                for (o, z) in out.iter_mut().zip(z) {
                    *o = one(z);
                }
            });
        }
    });
    let failed = slots.iter().filter(|d| d.is_none()).count();
    if failed > 0 {
        let [a, b, c] = failures.each_ref().map(|f| f.load(std::sync::atomic::Ordering::Relaxed));
        eprintln!(
            "  {failed} of {} Monte Carlo draws failed (orbit fit {a}, covariance {b}, elements {c}){}",
            slots.len(),
            first_error
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .map_or(String::new(), |e| format!("; first: {e}"))
        );
    }
    let draws: Vec<[f64; 10]> = slots.into_iter().flatten().collect();
    let t_monte_carlo = clock.elapsed().as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    // Each error is half the central 68.27% interval of the draws (their
    // 15.87th to 84.13th percentiles), the standard deviation for a normal
    // spread but not swayed by the few draws that fall near e = 1, where the
    // elements diverge.
    let half_interval = |k: usize| {
        let mut v: Vec<f64> = draws.iter().map(|d| d[k]).collect();
        if v.len() < 2 {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        let at = |q: f64| {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let x = q * (v.len() - 1) as f64;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (i, frac) = (x.floor() as usize, x - x.floor());
            v[i] + frac * (v[(i + 1).min(v.len() - 1)] - v[i])
        };
        0.5 * (at(0.841_344_746) - at(0.158_655_254))
    };
    let v = |value: f64, k: usize| Value { value, error: half_interval(k) };
    Ok(Solution {
        period: v(period, 0),
        eccentricity: v(e, 1),
        periastron: v(tp, 2),
        semi_major_axis: v(best_elements[0], 3),
        inclination: v(best_elements[1], 4),
        argument_of_periastron: v(best_elements[2], 5),
        ascending_node: v(best_elements[3], 6),
        parallax: v(best_elements[4], 7),
        pmra: v(best_elements[5], 8),
        pmdec: v(best_elements[6], 9),
        jitter: Value { value: fit.jitter(), error: fit.jitter_standard_error().unwrap_or(f64::NAN) },
        jitter_single: background.jitter(),
        chi_squared: fit.chi_squared(),
        chi_squared_background: background.chi_squared(),
        log_likelihood: [
            single.log_likelihood(),
            accelerated.log_likelihood(),
            jerk.log_likelihood(),
            fit.log_likelihood(),
        ],
        keplerian_parameters: keplerian_parameters(settings.motion, 1),
        second: None,
        log_likelihood_one_orbit: f64::NAN,
        circular_period: circular_periods[circular_best],
        false_alarm_probability,
        flat: lu.is_none(),
        points: fit.points(),
        periodogram_period: p0,
        trials,
        timings: [t_periodogram, t_refine, t_curvature, t_monte_carlo],
    })
}

/// The eccentricity of a near-circular start: inside (0, 1) for the logit.
const CIRCULAR_START: f64 = 0.01;

/// Two Keplerian orbits on `settings.motion`, as the DR4 exoplanet
/// pipeline's OrbitalAlternativeMultiple model (Sahlmann et al. 2026,
/// Table 1: two orbits on the five-parameter motion, 20 parameters with the
/// jitter). Each orbit is linear in its own Thiele-Innes constants (Wright &
/// Howard 2009), so both orbits' constants and the background are one
/// least-squares solve at given periods, eccentricities and times of
/// periastron (rustellar's known orbits).
///
/// The search, as DR4 reaches the two-Keplerian model (Sahlmann et al.
/// 2026, Sect. 3.5, Fig. 9): the best single orbit ([`solve`]) on the
/// linear, accelerated and jerk motions; for each, a periodogram for a
/// second orbit on `settings.motion` with the first one's constants fitted
/// at every trial and its jitter held, and a joint refinement of both
/// orbits' six nonlinear parameters (Nelder-Mead, then damped Newton) from
/// each of its highest distinct peaks, from the scan's eccentricities and
/// from near-circular ones (DR4's starting values, Sect. 3.3); then once
/// more for each orbit of the best pair with the other held, so neither
/// orbit depends on which was found first. The
/// highest likelihood is kept, its orbits in increasing period. The
/// periodograms are the same grid and grouping as [`solve`]'s. No errors
/// are computed (NaN).
///
/// # Errors
///
/// From the fits: too few points or a degenerate design.
pub fn solve_two(points: &Points, ref_epoch: f64, settings: &Search, threads: NonZeroUsize) -> Result<Solution> {
    let clock = std::time::Instant::now();
    let jitter = settings.jitter;
    let one = solve(points, ref_epoch, &Search { draws: 0, ..settings.clone() }, threads)?;
    let data = astrometry(points)?;
    let base = search_of(data.clone(), ref_epoch, settings.motion)?;
    let bounds = Bounds::of(settings, (ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR);
    let periods = base.periods(settings.periods.0, settings.periods.1, settings.oversampling)?;
    let f = |u: [f64; 6]| objective_two(&base, jitter, &bounds, u);
    // The first orbit as DR4 reaches the two-Keplerian model (Sahlmann et
    // al. 2026, Sect. 3.5, Fig. 9): the single Keplerian on the linear,
    // accelerated and jerk motions, the second orbit's periodogram always on
    // the linear motion. The other motions' orbits only seed the scan.
    let mut firsts = vec![(one.period.value, one.eccentricity.value, one.periastron.value)];
    for motion in [Motion::Linear, Motion::Accelerated, Motion::Jerk] {
        if motion == settings.motion {
            continue;
        }
        if let Ok(o) = solve(points, ref_epoch, &Search { draws: 0, motion, ..settings.clone() }, threads) {
            firsts.push((o.period.value, o.eccentricity.value, o.periastron.value));
        }
    }
    let mut best: Option<([f64; 6], f64)> = None;
    let mut trials = 0;
    for pass in 0..2 {
        let held: Vec<Shape> = match (pass, best) {
            (0, _) => firsts.clone(),
            (_, Some((u, _))) => {
                let (a, b) = decode_two(&bounds, u);
                vec![a, b]
            }
            _ => break,
        };
        for h in held {
            let at = model_fit(&base, jitter, &[h]).ok_or_else(|| anyhow!("no fit at {h:?}"))?;
            let scan = search_of(data.clone().with_jitter(at.jitter())?, ref_epoch, settings.motion)?
                .with_known_orbits(&[h])?
                .with_eccentricities(settings.eccentricities.clone(), settings.phases)?;
            let scan = if settings.grouped { scan.with_groups(TRANSIT_GAP)? } else { scan };
            let result = scan.run(&periods, threads)?;
            trials += periods.len();
            for k in peaks_of(result.delta_chi_squared(), &periods, settings.starts) {
                let other = (periods[k], result.eccentricities()[k], result.times_of_periastron()[k]);
                // From the scan's orbits, and from near-circular ones as
                // DR4's starting values (Sahlmann et al. 2026, Sect. 3.3).
                let near_circular = |o: Shape| (o.0, CIRCULAR_START, o.2);
                for (a, b) in [(h, other), (near_circular(h), near_circular(other))] {
                    let mut v = encode_two(&bounds, a, b);
                    for _ in 0..3 {
                        v = nelder_mead_n(&f, v, steps_two(&bounds, v, 0.05, 0.5, 0.3), 4000);
                    }
                    v = local_minimum_n(&f, v, |w| steps_two(&bounds, w, 1e-4, 1e-3, 1e-3));
                    let value = f(v);
                    if value.is_finite() && best.is_none_or(|(_, b)| value < b) {
                        best = Some((v, value));
                    }
                }
            }
        }
    }
    let (u, _) = best.ok_or_else(|| anyhow!("no two-orbit fit"))?;
    let (a, b) = decode_two(&bounds, u);
    let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
    let fit = model_fit(&base, jitter, &[a, b]).ok_or_else(|| anyhow!("no two-orbit fit at the best"))?;
    let (oa, ob) = (fit.known_orbits()[0], *fit.orbit().ok_or_else(|| anyhow!("no orbit"))?);
    let campbell = |o: &AstrometricOrbit| {
        [
            o.semi_major_axis(),
            o.inclination().to_degrees(),
            o.argument_of_periastron().to_degrees(),
            o.ascending_node().to_degrees(),
        ]
    };
    let (ca, cb) = (campbell(&oa), campbell(&ob));
    let v = |value: f64| Value { value, error: f64::NAN };
    Ok(Solution {
        period: v(a.0),
        eccentricity: v(a.1),
        periastron: v(a.2),
        semi_major_axis: v(ca[0]),
        inclination: v(ca[1]),
        argument_of_periastron: v(ca[2]),
        ascending_node: v(ca[3]),
        parallax: v(fit.value(P::Parallax)?),
        pmra: v(fit.value(P::RaProperMotion)? * DAYS_PER_YEAR),
        pmdec: v(fit.value(P::DecProperMotion)? * DAYS_PER_YEAR),
        jitter: Value { value: fit.jitter(), error: fit.jitter_standard_error().unwrap_or(f64::NAN) },
        jitter_single: one.jitter_single,
        chi_squared: fit.chi_squared(),
        chi_squared_background: one.chi_squared_background,
        log_likelihood: [one.log_likelihood[0], one.log_likelihood[1], one.log_likelihood[2], fit.log_likelihood()],
        keplerian_parameters: keplerian_parameters(settings.motion, 2),
        second: Some([b.0, b.1, b.2, cb[0], cb[1], cb[2], cb[3]]),
        log_likelihood_one_orbit: one.log_likelihood[3],
        circular_period: one.circular_period,
        false_alarm_probability: one.false_alarm_probability,
        flat: false,
        points: fit.points(),
        periodogram_period: one.periodogram_period,
        trials: one.trials + trials,
        timings: [one.timings[0], clock.elapsed().as_secs_f64(), 0.0, 0.0],
    })
}
