use std::num::NonZeroUsize;

use rustellar::orbit::AstrometricOrbit;

use super::Lcg;
use crate::epoch::{DAYS_PER_YEAR, Points, TIME_ZERO_YEAR};
use crate::orbit::{Search, solve};

/// Along-scan points of a star with an orbit: one per transit over five years.
fn simulate(orbit: &AstrometricOrbit, background: [f64; 5], noise: f64, seed: u64) -> Points {
    let mut rng = Lcg(seed);
    let mut p = Points::default();
    let reference = (2017.5 - TIME_ZERO_YEAR) * DAYS_PER_YEAR;
    for k in 0..300 {
        let t = 1700.0 + 1850.0 * (f64::from(k) + 0.5 * rng.uniform()) / 300.0;
        let psi = (rng.uniform() * 360.0 - 180.0).to_radians();
        let pf = (std::f64::consts::TAU * t / DAYS_PER_YEAR).sin() * 0.9;
        let tau = (t - reference) / DAYS_PER_YEAR;
        let (ox, oy) = orbit.offset(t);
        let [x0, y0, plx, pmx, pmy] = background;
        let (s, c) = psi.sin_cos();
        let w = (x0 + pmx * tau + ox) * s + (y0 + pmy * tau + oy) * c + plx * pf + noise * rng.normal();
        p.time.push(t);
        p.w.push(w);
        p.error.push(noise);
        p.scan_angle.push(psi);
        p.parallax_factor.push(pf);
    }
    p
}

#[test]
fn recovers_an_eccentric_orbit() {
    let truth = AstrometricOrbit::from_campbell(
        620.0,
        0.45,
        2900.0,
        1.2,
        120f64.to_radians(),
        220f64.to_radians(),
        70f64.to_radians(),
    )
    .unwrap();
    let points = simulate(&truth, [0.3, -0.2, 4.0, -10.0, 6.0], 0.1, 7);
    let settings = Search { draws: 300, ..Search::default() };
    let s = solve(&points, 2017.5, &settings, NonZeroUsize::new(4).unwrap()).unwrap();
    let close = |name: &str, got: f64, err: f64, want: f64| {
        assert!((got - want).abs() < 4.0 * err, "{name}: {got} +- {err}, truth {want}");
    };
    close("period", s.period.value, s.period.error, 620.0);
    close("e", s.eccentricity.value, s.eccentricity.error, 0.45);
    close("a", s.semi_major_axis.value, s.semi_major_axis.error, 1.2);
    close("i", s.inclination.value, s.inclination.error, 120.0);
    close("w", s.argument_of_periastron.value, s.argument_of_periastron.error, 220.0);
    close("W", s.ascending_node.value, s.ascending_node.error, 70.0);
    close("parallax", s.parallax.value, s.parallax.error, 4.0);
    close("pmra", s.pmra.value, s.pmra.error, -10.0);
    assert!(s.reduced_chi_squared() < 1.3, "{}", s.reduced_chi_squared());
}

#[test]
fn an_orbit_is_significant_and_preferred() {
    let truth = AstrometricOrbit::from_campbell(
        620.0,
        0.45,
        2900.0,
        1.2,
        120f64.to_radians(),
        220f64.to_radians(),
        70f64.to_radians(),
    )
    .unwrap();
    let points = simulate(&truth, [0.3, -0.2, 4.0, -10.0, 6.0], 0.1, 11);
    let settings = Search { draws: 100, ..Search::default() };
    let s = solve(&points, 2017.5, &settings, NonZeroUsize::new(4).unwrap()).unwrap();
    assert!(s.false_alarm_probability < 1e-10, "{}", s.false_alarm_probability);
    let bic = s.bic(true);
    assert!(bic[3] < bic[0] && bic[3] < bic[1] && bic[3] < bic[2], "{bic:?}");
    // The errors cover the noise: the jitter is small.
    assert!(s.jitter.value < 0.05, "{:?}", s.jitter);
}

#[test]
fn noise_beyond_the_errors_is_jitter_not_an_orbit() {
    // No orbit; noise 0.3 against errors of 0.1 taken as given.
    let none = AstrometricOrbit::from_campbell(500.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0).unwrap();
    let mut points = simulate(&none, [0.3, -0.2, 4.0, -10.0, 6.0], 0.3, 5);
    points.error.iter_mut().for_each(|e| *e = 0.1);
    let settings = Search { draws: 100, ..Search::default() };
    let s = solve(&points, 2017.5, &settings, NonZeroUsize::new(4).unwrap()).unwrap();
    // The jitter is about sqrt(0.3^2 - 0.1^2) = 0.28.
    assert!((s.jitter_single - 0.283).abs() < 0.04, "{}", s.jitter_single);
    assert!(s.false_alarm_probability > 0.01, "{}", s.false_alarm_probability);
    let bic = s.bic(true);
    assert!(bic[0] < bic[3], "{bic:?}");
    // With the errors as given BIC takes the same data for an orbit (the
    // normalised power's FAP does not depend on the errors' scale).
    let given = solve(&points, 2017.5, &Search { jitter: false, ..settings }, NonZeroUsize::new(4).unwrap()).unwrap();
    let bic = given.bic(false);
    assert!(bic[3] < bic[0], "{bic:?}");
}

#[test]
fn peaks_are_distinct_local_maxima() {
    use crate::orbit::peaks_of;
    let periods: Vec<f64> = (0..10).map(|k| 100.0 * 1.02f64.powi(k)).collect();
    // Periods 2% apart. Local maxima at 2, 6 and 9 (an edge); 3 and 5 are
    // slopes, not maxima.
    let power = [1.0, 2.0, 9.0, 8.0, 1.0, 6.0, 7.0, 2.0, 3.0, 5.0];
    assert_eq!(peaks_of(&power, &periods, 3), vec![2, 6, 9]);
    assert_eq!(peaks_of(&power, &periods, 1), vec![2]);
}

#[test]
fn trials_are_distinct_highest_trials() {
    use crate::orbit::trials_of;
    use crate::orbit::peaks_of;
    // Periods 3% apart: a trial is kept only more than 5% (two steps) from
    // every higher one kept. Trial 4 is on the slope of the peak at 2: kept
    // as a trial, not a peak.
    let periods: Vec<f64> = (0..10).map(|k| 100.0 * 1.03f64.powi(k)).collect();
    let power = [1.0, 2.0, 9.0, 8.5, 8.0, 7.5, 1.0, 1.0, 3.0, 2.0];
    assert_eq!(trials_of(&power, &periods, 4), vec![2, 4, 8, 0]);
    assert_eq!(trials_of(&power, &periods, 2), vec![2, 4]);
    assert_eq!(peaks_of(&power, &periods, 4), vec![2, 8]);
}

/// Along-scan points of a star with several orbits and an acceleration
/// (mas/yr^2), as [`simulate`].
fn simulate_many(orbits: &[AstrometricOrbit], acceleration: [f64; 2], noise: f64, seed: u64) -> Points {
    let mut rng = Lcg(seed);
    let mut p = Points::default();
    let reference = (2017.5 - TIME_ZERO_YEAR) * DAYS_PER_YEAR;
    for k in 0..300 {
        let t = 1700.0 + 1850.0 * (f64::from(k) + 0.5 * rng.uniform()) / 300.0;
        let psi = (rng.uniform() * 360.0 - 180.0).to_radians();
        let pf = (std::f64::consts::TAU * t / DAYS_PER_YEAR).sin() * 0.9;
        let tau = (t - reference) / DAYS_PER_YEAR;
        let (mut ox, mut oy) = (0.3 - 10.0 * tau + 0.5 * acceleration[0] * tau * tau, -0.2 + 6.0 * tau + 0.5 * acceleration[1] * tau * tau);
        for o in orbits {
            let (x, y) = o.offset(t);
            ox += x;
            oy += y;
        }
        let (s, c) = psi.sin_cos();
        p.time.push(t);
        p.w.push(ox * s + oy * c + 4.0 * pf + noise * rng.normal());
        p.error.push(noise);
        p.scan_angle.push(psi);
        p.parallax_factor.push(pf);
    }
    p
}

fn orbit(p: f64, e: f64, tp: f64, a: f64, i: f64, w: f64, node: f64) -> AstrometricOrbit {
    AstrometricOrbit::from_campbell(p, e, tp, a, i.to_radians(), w.to_radians(), node.to_radians()).unwrap()
}

/// The models' free parameters with the jitter are DR4's (Sahlmann et al.
/// 2026, Table 1): 13, 15, 17 and 20.
#[test]
fn keplerian_parameters_are_dr4s() {
    use crate::orbit::keplerian_parameters;
    use crate::output::model_of;
    let with_jitter = |kind: &str| {
        let (motion, count) = model_of(kind);
        keplerian_parameters(motion, count) + 1
    };
    assert_eq!(with_jitter("OrbitalAlternative"), 13);
    assert_eq!(with_jitter("OrbitalAlternativeAcceleration"), 15);
    assert_eq!(with_jitter("OrbitalAlternativeJerk"), 17);
    assert_eq!(with_jitter("OrbitalAlternativeMultiple"), 20);
}

/// An orbit on an accelerated motion: the search on that motion finds it,
/// its `ln L` is above the same search's on a linear motion, and the
/// acceleration-only fit is below both.
#[test]
fn recovers_an_orbit_on_an_acceleration() {
    use rustellar::orbit::Motion;
    let truth = orbit(620.0, 0.45, 2900.0, 1.2, 120.0, 220.0, 70.0);
    let points = simulate_many(&[truth], [1.5, -0.8], 0.1, 13);
    let settings = Search { draws: 0, motion: Motion::Accelerated, ..Search::default() };
    let s = solve(&points, 2017.5, &settings, NonZeroUsize::new(4).unwrap()).unwrap();
    assert!((s.period.value / 620.0 - 1.0).abs() < 0.01, "{}", s.period.value);
    assert!((s.eccentricity.value - 0.45).abs() < 0.05, "{}", s.eccentricity.value);
    assert_eq!(s.keplerian_parameters, 14);
    let linear = solve(&points, 2017.5, &Search { motion: Motion::Linear, ..settings }, NonZeroUsize::new(4).unwrap()).unwrap();
    assert!(s.log_likelihood[3] > linear.log_likelihood[3] + 10.0, "{} {}", s.log_likelihood[3], linear.log_likelihood[3]);
    assert!(s.log_likelihood[1] < s.log_likelihood[3]);
}

/// Two orbits: the two-orbit search finds both periods and beats the best
/// single orbit by far; the local ascent from its maximum stays there, and
/// `log_likelihood_at` gives the same `ln L`.
#[test]
fn recovers_two_orbits() {
    use crate::orbit::{ascent_from, log_likelihood_at, solve_two};
    use rustellar::orbit::Motion;
    let long = orbit(620.0, 0.45, 2900.0, 1.2, 120.0, 220.0, 70.0);
    let short = orbit(95.0, 0.2, 2950.0, 0.5, 60.0, 40.0, 150.0);
    let points = simulate_many(&[long, short], [0.0, 0.0], 0.1, 17);
    let settings = Search { draws: 0, ..Search::default() };
    let s = solve_two(&points, 2017.5, &settings, NonZeroUsize::new(4).unwrap()).unwrap();
    let second = s.second.unwrap();
    // In increasing period.
    assert!((s.period.value / 95.0 - 1.0).abs() < 0.01, "{}", s.period.value);
    assert!((second[0] / 620.0 - 1.0).abs() < 0.01, "{}", second[0]);
    assert!((s.semi_major_axis.value - 0.5).abs() < 0.1, "{}", s.semi_major_axis.value);
    assert!((second[3] - 1.2).abs() < 0.1, "{}", second[3]);
    assert_eq!(s.keplerian_parameters, 19);
    assert!(s.log_likelihood[3] > s.log_likelihood_one_orbit + 50.0);
    assert!(s.reduced_chi_squared() < 1.3, "{}", s.reduced_chi_squared());
    let orbits = [(s.period.value, s.eccentricity.value, s.periastron.value), (second[0], second[1], second[2])];
    let at = log_likelihood_at(&points, 2017.5, true, Motion::Linear, &orbits).unwrap();
    assert!((at - s.log_likelihood[3]).abs() < 1e-9 * at.abs(), "{at} {}", s.log_likelihood[3]);
    let ascent = ascent_from(&points, 2017.5, true, Motion::Linear, &orbits, settings.periods).unwrap();
    assert!((ascent.start - at).abs() < 1e-9 * at.abs());
    assert!(ascent.end - ascent.start < 1e-3, "{} {}", ascent.start, ascent.end);
}
