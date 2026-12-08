use super::{Truth, simulate};
use crate::epoch::{Options, points};
use crate::reproduce::solve;

const TRUTH: Truth = Truth {
    ra: 5.2,
    dec: 52.3,
    values: [0.4, -0.9, 1.2, 8.05, 3.65],
    ref_epoch: 2017.5,
};

#[test]
fn exact_data_recovers_the_astrometry() {
    for per_transit in [false, true] {
        let ccds = simulate(TRUTH, 60, 30.0, 0.0, 4);
        let p = points(&ccds, TRUTH.ra, TRUTH.dec, Options { per_transit, ..Options::default() });
        let s = solve(&p, TRUTH.ref_epoch).unwrap();
        for k in 0..5 {
            assert!((s.values[k] - TRUTH.values[k]).abs() < 1e-7, "{per_transit} {k}: {}", s.values[k]);
        }
        assert!(s.chi_squared < 1e-10);
    }
}

#[test]
fn noisy_data_pulls_are_standard() {
    // Pulls of the fit against the truth, over many noise draws.
    let mut sum = [0.0; 5];
    let mut sum2 = [0.0; 5];
    let draws = 200;
    for seed in 0..draws {
        let ccds = simulate(TRUTH, 50, 10.0, 0.3, 100 + seed);
        let s = solve(&points(&ccds, TRUTH.ra, TRUTH.dec, Options::default()), TRUTH.ref_epoch).unwrap();
        for k in 0..5 {
            let pull = (s.values[k] - TRUTH.values[k]) / s.errors[k];
            sum[k] += pull;
            sum2[k] += pull * pull;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let n = draws as f64;
    for k in 0..5 {
        let (mean, var) = (sum[k] / n, sum2[k] / n - (sum[k] / n).powi(2));
        assert!(mean.abs() < 0.25, "{k}: mean {mean}");
        assert!((var.sqrt() - 1.0).abs() < 0.15, "{k}: sd {}", var.sqrt());
    }
}
