//! The per-transit normal equations four transits at a time (AVX2 lanes),
//! with a branch-free Kepler solver: a fixed number of Halley steps.

use std::f64::consts::{PI, TAU};

use wide::f64x4;

use super::{FIELDS, FIELDS1, Normal, P, Problem, table::Table};

/// The per-transit sums by field, padded with zero transits to a multiple
/// of four lanes.
pub struct Lanes {
    pub chunks: usize,
    pub time: Vec<f64x4>,
    /// `fields[f][chunk]`.
    pub fields: Vec<Vec<f64x4>>,
    /// The first-order sums, the same way.
    pub fields1: Vec<Vec<f64x4>>,
}

impl Lanes {
    #[must_use]
    pub fn new(prob: &Problem) -> Self {
        let t = prob.transits();
        let chunks = t.div_ceil(4);
        let pad = |k: usize, f: &dyn Fn(usize) -> f64| -> f64x4 {
            let mut a = [0.0; 4];
            for (l, v) in a.iter_mut().enumerate() {
                let i = 4 * k + l;
                *v = if i < t { f(i) } else { 0.0 };
            }
            f64x4::from(a)
        };
        let time = (0..chunks).map(|k| pad(k, &|i| prob.group_time[i])).collect();
        let fields = (0..FIELDS)
            .map(|f| (0..chunks).map(|k| pad(k, &|i| prob.sums[i][f])).collect())
            .collect();
        let fields1 = (0..FIELDS1)
            .map(|f| (0..chunks).map(|k| pad(k, &|i| prob.sums1[i][f])).collect())
            .collect();
        Self { chunks, time, fields, fields1 }
    }
}

/// `(cos E, sin E)` lane by lane, for `m` in `[-pi, pi]`: Danby's starter,
/// `exact` Halley steps with `sin_cos`, then `series` steps as rotations.
#[inline]
#[must_use]
pub fn cos_sin(m: f64x4, e: f64, exact: usize, series: usize) -> (f64x4, f64x4) {
    let zero = f64x4::splat(0.0);
    let sign = m.simd_lt(zero).select(f64x4::splat(-1.0), f64x4::splat(1.0));
    let m = m.abs();
    let ev = f64x4::splat(e);
    let mut big = (m + f64x4::splat(0.85 * e)).min(f64x4::splat(PI));
    let (mut s, mut c) = big.sin_cos();
    let half = f64x4::splat(0.5);
    let one = f64x4::splat(1.0);
    let step = |big: f64x4, s: f64x4, c: f64x4| {
        let f = big - ev * s - m;
        let f1 = one - ev * c;
        let f2 = ev * s;
        -f / (f1 - half * f * f2 / f1)
    };
    for _ in 0..exact {
        big += step(big, s, c);
        (s, c) = big.sin_cos();
    }
    for _ in 0..series {
        let d = step(big, s, c);
        big += d;
        let d2 = d * d;
        let sd = d * (one - d2 / 6.0 * (one - d2 / 20.0 * (one - d2 / 42.0)));
        let cd = one - d2 / 2.0 * (one - d2 / 12.0 * (one - d2 / 30.0 * (one - d2 / 56.0)));
        (s, c) = (s * cd + c * sd, c * cd - s * sd);
    }
    (c, sign * s)
}

/// The mean anomaly lane by lane, in `[-pi, pi]`.
#[inline]
fn mean_anomaly(t: f64x4, period: f64, periastron: f64) -> f64x4 {
    let p = f64x4::splat(period);
    let d = t - f64x4::splat(periastron);
    let rest = d - (d / p).round() * p;
    f64x4::splat(TAU) * (rest / p)
}

/// How a trial's orbit is computed lane by lane.
pub enum Solver<'a> {
    /// Halley's steps: `exact` with `sin_cos`, then `series` as rotations.
    Halley(usize, usize),
    /// A table for the trial's eccentricity.
    Table(&'a Table),
}

/// The normal equations of one trial over all transits.
#[must_use]
pub fn normal(lanes: &Lanes, e: f64, period: f64, periastron: f64, solver: &Solver) -> Normal {
    let root = ((1.0 - e) * (1.0 + e)).sqrt();
    let zero = f64x4::splat(0.0);
    let mut g = [zero; 10];
    let mut b = [zero; 4];
    let mut qc = [[zero; 4]; P];
    let f = &lanes.fields;
    for k in 0..lanes.chunks {
        let m = mean_anomaly(lanes.time[k], period, periastron);
        let (x, y) = match solver {
            Solver::Halley(exact, series) => {
                let (c, s) = cos_sin(m, e, *exact, *series);
                (c - f64x4::splat(e), f64x4::splat(root) * s)
            }
            Solver::Table(t) => {
                let m = m.to_array();
                let o = [t.orbit(m[0]), t.orbit(m[1]), t.orbit(m[2]), t.orbit(m[3])];
                (f64x4::from([o[0].0, o[1].0, o[2].0, o[3].0]), f64x4::from([o[0].1, o[1].1, o[2].1, o[3].1]))
            }
        };
        let (xx, xy, yy) = (x * x, x * y, y * y);
        let (uu, uv, vv) = (f[0][k], f[1][k], f[2][k]);
        g[0] = xx.mul_add(vv, g[0]);
        g[1] = xx.mul_add(uv, g[1]);
        g[2] = xy.mul_add(vv, g[2]);
        g[3] = xy.mul_add(uv, g[3]);
        g[4] = xx.mul_add(uu, g[4]);
        g[5] = xy.mul_add(uv, g[5]);
        g[6] = xy.mul_add(uu, g[6]);
        g[7] = yy.mul_add(vv, g[7]);
        g[8] = yy.mul_add(uv, g[8]);
        g[9] = yy.mul_add(uu, g[9]);
        let (ur, vr) = (f[3][k], f[4][k]);
        b[0] = x.mul_add(vr, b[0]);
        b[1] = x.mul_add(ur, b[1]);
        b[2] = y.mul_add(vr, b[2]);
        b[3] = y.mul_add(ur, b[3]);
        for (j, row) in qc.iter_mut().enumerate() {
            let (qu, qv) = (f[5 + j][k], f[5 + P + j][k]);
            row[0] = x.mul_add(qv, row[0]);
            row[1] = x.mul_add(qu, row[1]);
            row[2] = y.mul_add(qv, row[2]);
            row[3] = y.mul_add(qu, row[3]);
        }
    }
    let sum = |v: f64x4| v.to_array().iter().sum::<f64>();
    let mut out = Normal::default();
    for i in 0..10 {
        out.g[i] = sum(g[i]);
    }
    for i in 0..4 {
        out.b[i] = sum(b[i]);
    }
    for j in 0..P {
        for i in 0..4 {
            out.qc[j][i] = sum(qc[j][i]);
        }
    }
    out
}

/// The normal equations of one trial to first order in each row's time
/// offset from its transit's time, the orbit from a table.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn normal1(lanes: &Lanes, solver: &Solver, e: f64, period: f64, periastron: f64) -> Normal {
    let root = ((1.0 - e) * (1.0 + e)).sqrt();
    let zero = f64x4::splat(0.0);
    let rate = std::f64::consts::TAU / period;
    let mut g = [zero; 10];
    let mut b = [zero; 4];
    let mut qc = [[zero; 4]; P];
    let (f, f1) = (&lanes.fields, &lanes.fields1);
    for k in 0..lanes.chunks {
        let mv = mean_anomaly(lanes.time[k], period, periastron);
        let (x, y, xd, yd) = match solver {
            Solver::Table(table) => {
                let m = mv.to_array();
                let o = [table.orbit_rate(m[0]), table.orbit_rate(m[1]), table.orbit_rate(m[2]), table.orbit_rate(m[3])];
                (
                    f64x4::from([o[0].0, o[1].0, o[2].0, o[3].0]),
                    f64x4::from([o[0].1, o[1].1, o[2].1, o[3].1]),
                    f64x4::from([o[0].2, o[1].2, o[2].2, o[3].2]) * rate,
                    f64x4::from([o[0].3, o[1].3, o[2].3, o[3].3]) * rate,
                )
            }
            Solver::Halley(exact, series) => {
                let (c, s) = cos_sin(mv, e, *exact, *series);
                let de = f64x4::splat(rate) / (f64x4::splat(1.0) - f64x4::splat(e) * c);
                let r = f64x4::splat(root);
                (c - f64x4::splat(e), r * s, -s * de, r * c * de)
            }
        };
        let w = |i: usize| (f[i][k], f1[i][k], f1[3 + i][k]);
        let (uu, uv, vv) = (w(0), w(1), w(2));
        let pair = |a: f64x4, ad: f64x4, c: f64x4, cd: f64x4| (a * c, a.mul_add(cd, ad * c), ad * cd);
        let (xx, xy, yy) = (pair(x, xd, x, xd), pair(x, xd, y, yd), pair(y, yd, y, yd));
        let dot = |p: (f64x4, f64x4, f64x4), w: (f64x4, f64x4, f64x4)| p.0.mul_add(w.0, p.1.mul_add(w.1, p.2 * w.2));
        g[0] += dot(xx, vv);
        g[1] += dot(xx, uv);
        g[2] += dot(xy, vv);
        g[3] += dot(xy, uv);
        g[4] += dot(xx, uu);
        g[5] += dot(xy, uv);
        g[6] += dot(xy, uu);
        g[7] += dot(yy, vv);
        g[8] += dot(yy, uv);
        g[9] += dot(yy, uu);
        let (ur, vr, ur1, vr1) = (f[3][k], f[4][k], f1[6][k], f1[7][k]);
        b[0] += x.mul_add(vr, xd * vr1);
        b[1] += x.mul_add(ur, xd * ur1);
        b[2] += y.mul_add(vr, yd * vr1);
        b[3] += y.mul_add(ur, yd * ur1);
        for (j, row) in qc.iter_mut().enumerate() {
            let (qu, qv, qu1, qv1) = (f[5 + j][k], f[5 + P + j][k], f1[8 + j][k], f1[8 + P + j][k]);
            row[0] += x.mul_add(qv, xd * qv1);
            row[1] += x.mul_add(qu, xd * qu1);
            row[2] += y.mul_add(qv, yd * qv1);
            row[3] += y.mul_add(qu, yd * qu1);
        }
    }
    let sum = |v: f64x4| v.to_array().iter().sum::<f64>();
    let mut out = Normal::default();
    for i in 0..10 {
        out.g[i] = sum(g[i]);
    }
    for i in 0..4 {
        out.b[i] = sum(b[i]);
    }
    for j in 0..P {
        for i in 0..4 {
            out.qc[j][i] = sum(qc[j][i]);
        }
    }
    out
}
