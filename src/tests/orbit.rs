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
