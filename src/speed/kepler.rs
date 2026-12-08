//! A lean Kepler solver: only `cos E - e` and `sin E`, with one `sin_cos`
//! call and the rest of the steps as rotations by series.

/// `sin d, cos d` by series, for `|d| <= 0.05` (error below 1e-18).
#[inline]
fn small_sin_cos(d: f64) -> (f64, f64) {
    let d2 = d * d;
    let s = d * (1.0 - d2 / 6.0 * (1.0 - d2 / 20.0 * (1.0 - d2 / 42.0)));
    let c = 1.0 - d2 / 2.0 * (1.0 - d2 / 12.0 * (1.0 - d2 / 30.0 * (1.0 - d2 / 56.0)));
    (s, c)
}

/// `(cos E, sin E)` for mean anomaly `m` in `[-pi, pi]` and eccentricity `e`
/// in `[0, 1)`: Danby's starter, then Halley's steps until a step is below
/// `3e-6` (its successor would be below about 1e-16).
#[inline]
#[must_use]
pub fn cos_sin(m: f64, e: f64) -> (f64, f64) {
    if e == 0.0 {
        let (s, c) = m.sin_cos();
        return (c, s);
    }
    let sign = if m < 0.0 { -1.0 } else { 1.0 };
    let m = m.abs();
    let mut big = 0.85f64.mul_add(e, m).min(std::f64::consts::PI);
    let (mut s, mut c) = big.sin_cos();
    for _ in 0..32 {
        let f = big - e * s - m;
        let f1 = 1.0 - e * c;
        let f2 = e * s;
        let d = -f / (f1 - 0.5 * f * f2 / f1);
        big += d;
        if d.abs() < 0.05 {
            let (sd, cd) = small_sin_cos(d);
            (s, c) = (s.mul_add(cd, c * sd), c.mul_add(cd, -(s * sd)));
        } else {
            (s, c) = big.sin_cos();
        }
        if d.abs() < 3e-6 {
            break;
        }
    }
    (c, sign * s)
}
