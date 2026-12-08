//! Speed experiments for the astrometric periodogram: the same scan by
//! several methods, each timed and checked against an exact one.
//!
//! The scan is rustellar-orbit's: at each period, eccentricity and time of
//! periastron the four Thiele-Innes constants and the five-parameter
//! background are fitted, and the trial scores the fall in `chi^2`.

pub mod bench;
pub mod kepler;
pub mod phases;
pub mod simd;
pub mod table;

use std::f64::consts::TAU;

use crate::epoch::{DAYS_PER_YEAR, Points, TIME_ZERO_YEAR};

/// Background parameters: two offsets, two proper motions, parallax.
pub const P: usize = 5;

/// Pivots below this fraction of the column's own norm count as zero, as
/// in rustellar-orbit.
const DEGENERATE: f64 = 1e-12;

/// Per-transit sums: `uu, uv, vv, ur, vr`, then `u q_k`, `v q_k`.
pub const FIELDS: usize = 5 + 2 * P;

/// The whitened problem, in time order, with the background's orthonormal
/// basis and residual.
pub struct Problem {
    pub m: usize,
    pub time: Vec<f64>,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    /// Orthonormal basis of the background's span, column-major `m x P`.
    pub q: Vec<f64>,
    /// The data less its background fit.
    pub resid: Vec<f64>,
    pub chi2_null: f64,
    pub reference: f64,
    /// Row ranges of each transit (rows closer than `GAP` in time).
    pub groups: Vec<(usize, usize)>,
    /// Each transit's mean time.
    pub group_time: Vec<f64>,
    /// Each transit's sums.
    pub sums: Vec<[f64; FIELDS]>,
    /// Each transit's sums with the rows' time offsets `dt` from its time:
    /// `uu, uv, vv` times `dt` and `dt^2`, `ur, vr` times `dt`, then
    /// `u q_k dt`, `v q_k dt`.
    pub sums1: Vec<[f64; FIELDS1]>,
}

/// Fields of the first-order sums.
pub const FIELDS1: usize = 8 + 2 * P;

/// Rows closer than this (days) are one transit: Gaia's CCDs in a transit
/// are about 5e-5 d apart, transits at least 0.07 d.
const GAP: f64 = 0.01;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x -= Q Q' x`, twice (the second pass removes the first's rounding).
pub fn project_out(q: &[f64], m: usize, x: &mut [f64]) {
    for _ in 0..2 {
        for k in 0..P {
            let col = &q[k * m..(k + 1) * m];
            let t = dot(col, x);
            for (xi, &c) in x.iter_mut().zip(col) {
                *xi -= t * c;
            }
        }
    }
}

/// The orthonormal `Q` of a Householder QR of `a` (`m x p`, column-major).
fn orthonormal(mut a: Vec<f64>, m: usize, p: usize) -> Vec<f64> {
    let mut reflectors = Vec::with_capacity(p);
    for k in 0..p {
        let v: Vec<f64> = a[k * m + k..(k + 1) * m].to_vec();
        let length = dot(&v, &v).sqrt();
        let alpha = if v[0] > 0.0 { -length } else { length };
        let mut v = v;
        v[0] -= alpha;
        let beta = 2.0 / dot(&v, &v);
        for j in k..p {
            let col = &mut a[j * m + k..(j + 1) * m];
            let t = beta * dot(&v, col);
            for (c, &vi) in col.iter_mut().zip(&v) {
                *c -= t * vi;
            }
        }
        reflectors.push((v, beta));
    }
    let mut q = vec![0.0; m * p];
    for j in 0..p {
        q[j * m + j] = 1.0;
    }
    for k in (0..p).rev() {
        let (v, beta) = &reflectors[k];
        for j in 0..p {
            let col = &mut q[j * m + k..(j + 1) * m];
            let t = beta * dot(v, col);
            for (c, &vi) in col.iter_mut().zip(v) {
                *c -= t * vi;
            }
        }
    }
    q
}

impl Problem {
    /// The problem for `points` with the background's reference epoch
    /// `ref_epoch` (years), as `gaia-orbits orbit` sets it up.
    #[must_use]
    pub fn new(points: &Points, ref_epoch: f64) -> Self {
        let mut order: Vec<usize> = (0..points.time.len()).collect();
        order.sort_by(|&a, &b| points.time[a].total_cmp(&points.time[b]));
        let m = order.len();
        let reference = (ref_epoch - TIME_ZERO_YEAR) * DAYS_PER_YEAR;
        let mut time = Vec::with_capacity(m);
        let (mut u, mut v, mut y) = (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));
        let mut a = vec![0.0; m * P];
        for (r, &i) in order.iter().enumerate() {
            let (s, c) = points.scan_angle[i].sin_cos();
            let e = points.error[i];
            let (ur, vr) = (s / e, c / e);
            let tau = points.time[i] - reference;
            time.push(points.time[i]);
            u.push(ur);
            v.push(vr);
            y.push(points.w[i] / e);
            a[r] = ur;
            a[m + r] = vr;
            a[2 * m + r] = ur * tau;
            a[3 * m + r] = vr * tau;
            // Parallax factors (f sin psi, f cos psi) along the scan.
            a[4 * m + r] = ur.mul_add(points.parallax_factor[i] * s, vr * points.parallax_factor[i] * c);
        }
        let q = orthonormal(a, m, P);
        let mut resid = y;
        project_out(&q, m, &mut resid);
        let chi2_null = dot(&resid, &resid);
        let mut groups = Vec::new();
        let mut start = 0;
        for r in 1..=m {
            if r == m || time[r] - time[r - 1] > GAP {
                groups.push((start, r));
                start = r;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        // Each transit's time weighted by its rows' weights `u^2 + v^2`
        // (1 / sigma^2), which removes the first-order error of evaluating
        // the orbit once per transit from the sums of squares; or the plain
        // mean with `GAIA_ORBITS_PLAIN_TIME` set.
        let plain = std::env::var_os("GAIA_ORBITS_PLAIN_TIME").is_some();
        let group_time = groups
            .iter()
            .map(|&(a, b)| {
                if plain {
                    time[a..b].iter().sum::<f64>() / (b - a) as f64
                } else {
                    let w = |r: usize| u[r].mul_add(u[r], v[r] * v[r]);
                    (a..b).map(|r| w(r) * time[r]).sum::<f64>() / (a..b).map(w).sum::<f64>()
                }
            })
            .collect();
        let sums = groups
            .iter()
            .map(|&(a, b)| {
                let mut s = [0.0; FIELDS];
                for r in a..b {
                    let (ur, vr, rr) = (u[r], v[r], resid[r]);
                    s[0] += ur * ur;
                    s[1] += ur * vr;
                    s[2] += vr * vr;
                    s[3] += ur * rr;
                    s[4] += vr * rr;
                    for k in 0..P {
                        s[5 + k] += ur * q[k * m + r];
                        s[5 + P + k] += vr * q[k * m + r];
                    }
                }
                s
            })
            .collect();
        let sums1 = groups
            .iter()
            .zip(&group_time)
            .map(|(&(a, b), &tg)| {
                let mut s = [0.0; FIELDS1];
                for r in a..b {
                    let dt: f64 = time[r] - tg;
                    let (ur, vr, rr) = (u[r], v[r], resid[r]);
                    s[0] += ur * ur * dt;
                    s[1] += ur * vr * dt;
                    s[2] += vr * vr * dt;
                    s[3] += ur * ur * dt * dt;
                    s[4] += ur * vr * dt * dt;
                    s[5] += vr * vr * dt * dt;
                    s[6] += ur * rr * dt;
                    s[7] += vr * rr * dt;
                    for k in 0..P {
                        s[8 + k] += ur * q[k * m + r] * dt;
                        s[8 + P + k] += vr * q[k * m + r] * dt;
                    }
                }
                s
            })
            .collect();
        Self { m, time, u, v, q, resid, chi2_null, reference, groups, group_time, sums, sums1 }
    }

    /// Transits.
    #[must_use]
    pub fn transits(&self) -> usize {
        self.groups.len()
    }
}

/// The scan's trials: periods, eccentricities and phases (one at `e = 0`).
#[derive(Clone)]
pub struct Grid {
    pub periods: Vec<f64>,
    pub eccentricities: Vec<f64>,
    /// Phases per eccentricity.
    pub phases: Vec<usize>,
}

impl Grid {
    /// `phases` at every eccentricity above zero, one at zero.
    #[must_use]
    pub fn uniform(periods: Vec<f64>, eccentricities: Vec<f64>, phases: usize) -> Self {
        let phases = eccentricities.iter().map(|&e| if e == 0.0 { 1 } else { phases }).collect();
        Self { periods, eccentricities, phases }
    }

    /// Trials per period.
    #[must_use]
    pub fn per_period(&self) -> usize {
        self.phases.iter().sum()
    }

    /// Trials.
    #[must_use]
    pub fn trials(&self) -> usize {
        self.periods.len() * self.per_period()
    }

    /// The time of periastron of phase `j` of `n` at `period`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn periastron(period: f64, j: usize, n: usize, reference: f64) -> f64 {
        period * (j as f64 / n as f64) + reference
    }
}

/// The mean anomaly at `t`, in `[-pi, pi]`, as rustellar-orbit reduces it.
#[must_use]
pub fn mean_anomaly(t: f64, period: f64, periastron: f64) -> f64 {
    let d = t - periastron;
    let rest = (-(d / period).round()).mul_add(period, d);
    TAU * (rest / period)
}

/// Scratch for the exact fall.
pub struct Scratch {
    columns: Vec<f64>,
    r: Vec<f64>,
}

impl Scratch {
    #[must_use]
    pub fn new(m: usize) -> Self {
        Self { columns: vec![0.0; 4 * m], r: vec![0.0; m] }
    }
}

/// The exact fall in `chi^2` for the orbit `(x, y)` per row: the four
/// columns projected off the background, then a Householder QR of them
/// applied to the residual, as rustellar-orbit's trial.
pub fn exact_fall(prob: &Problem, x: &[f64], y: &[f64], s: &mut Scratch) -> f64 {
    let m = prob.m;
    for r in 0..m {
        let (u, v) = (prob.u[r], prob.v[r]);
        s.columns[r] = v * x[r];
        s.columns[m + r] = u * x[r];
        s.columns[2 * m + r] = v * y[r];
        s.columns[3 * m + r] = u * y[r];
    }
    let mut norms = [0.0; 4];
    for (k, norm) in norms.iter_mut().enumerate() {
        let col = &mut s.columns[k * m..(k + 1) * m];
        *norm = dot(col, col).sqrt();
        project_out(&prob.q, m, col);
    }
    s.r.copy_from_slice(&prob.resid);
    let mut row = 0;
    let mut fall = 0.0;
    for k in 0..4 {
        let (head, rest) = s.columns.split_at_mut((k + 1) * m);
        let v = &mut head[k * m + row..];
        let length = dot(v, v).sqrt();
        if length <= DEGENERATE * norms[k] || row == m {
            continue;
        }
        let alpha = if v[0] > 0.0 { -length } else { length };
        v[0] -= alpha;
        let beta = 2.0 / dot(v, v);
        let v = &*v;
        for j in k + 1..4 {
            let col = &mut rest[(j - k - 1) * m + row..(j - k) * m];
            let t = beta * dot(v, col);
            for (c, &vi) in col.iter_mut().zip(v) {
                *c -= t * vi;
            }
        }
        let tail = &mut s.r[row..];
        let t = beta * dot(v, tail);
        for (c, &vi) in tail.iter_mut().zip(v) {
            *c -= t * vi;
        }
        fall += tail[0] * tail[0];
        row += 1;
    }
    fall
}

/// Normal-equation sums for one trial, accumulated over transits.
#[derive(Clone, Copy, Default)]
pub struct Normal {
    /// `C'C`: AA, AB, AF, AG, BB, BF, BG, FF, FG, GG.
    pub g: [f64; 10],
    /// `C'r`.
    pub b: [f64; 4],
    /// `Q'C`, row by row.
    pub qc: [[f64; 4]; P],
}

impl Normal {
    /// Adds transit `s` with orbit `(x, y)`.
    #[inline]
    pub fn add(&mut self, s: &[f64; FIELDS], x: f64, y: f64) {
        let (xx, xy, yy) = (x * x, x * y, y * y);
        let (uu, uv, vv) = (s[0], s[1], s[2]);
        let g = &mut self.g;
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
        self.b[0] = x.mul_add(s[4], self.b[0]);
        self.b[1] = x.mul_add(s[3], self.b[1]);
        self.b[2] = y.mul_add(s[4], self.b[2]);
        self.b[3] = y.mul_add(s[3], self.b[3]);
        for k in 0..P {
            let (qu, qv) = (s[5 + k], s[5 + P + k]);
            let row = &mut self.qc[k];
            row[0] = x.mul_add(qv, row[0]);
            row[1] = x.mul_add(qu, row[1]);
            row[2] = y.mul_add(qv, row[2]);
            row[3] = y.mul_add(qu, row[3]);
        }
    }

    /// Adds transit `s`, `s1` with orbit `(x, y)` and its time derivative
    /// `(xd, yd)`: the orbit to first order in each row's time offset.
    #[inline]
    #[allow(clippy::many_single_char_names)]
    pub fn add1(&mut self, s: &[f64; FIELDS], s1: &[f64; FIELDS1], x: f64, y: f64, xd: f64, yd: f64) {
        let w = |k: usize| (s[k], s1[k], s1[3 + k]);
        let (uu, uv, vv) = (w(0), w(1), w(2));
        let pair = |f: f64, fd: f64, g: f64, gd: f64| (f * g, f.mul_add(gd, fd * g), fd * gd);
        let (xx, xy, yy) = (pair(x, xd, x, xd), pair(x, xd, y, yd), pair(y, yd, y, yd));
        let dot = |p: (f64, f64, f64), w: (f64, f64, f64)| p.0.mul_add(w.0, p.1.mul_add(w.1, p.2 * w.2));
        let g = &mut self.g;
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
        self.b[0] += x.mul_add(s[4], xd * s1[7]);
        self.b[1] += x.mul_add(s[3], xd * s1[6]);
        self.b[2] += y.mul_add(s[4], yd * s1[7]);
        self.b[3] += y.mul_add(s[3], yd * s1[6]);
        for k in 0..P {
            let (qu, qv, qu1, qv1) = (s[5 + k], s[5 + P + k], s1[8 + k], s1[8 + P + k]);
            let row = &mut self.qc[k];
            row[0] += x.mul_add(qv, xd * qv1);
            row[1] += x.mul_add(qu, xd * qu1);
            row[2] += y.mul_add(qv, yd * qv1);
            row[3] += y.mul_add(qu, yd * qu1);
        }
    }

    /// The fall `b' G^-1 b` with `G = C'C - (Q'C)'(Q'C)`, or `None` where a
    /// Cholesky pivot falls below `guard` times its diagonal (the columns
    /// nearly in the background's span: score it exactly instead).
    #[must_use]
    pub fn fall(&self, guard: f64) -> Option<f64> {
        const IDX: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];
        let mut a = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..=i {
                let mut v = self.g[IDX[i][j]];
                for row in &self.qc {
                    v -= row[i] * row[j];
                }
                a[i][j] = v;
            }
        }
        let diag = [a[0][0], a[1][1], a[2][2], a[3][3]];
        // Cholesky, then forward substitution of b.
        let mut l = [[0.0; 4]; 4];
        let mut z = [0.0; 4];
        let mut fall = 0.0;
        for i in 0..4 {
            for j in 0..=i {
                let mut v = a[i][j];
                for k in 0..j {
                    v -= l[i][k] * l[j][k];
                }
                if i == j {
                    if !(v > guard * diag[i]) {
                        return None;
                    }
                    l[i][i] = v.sqrt();
                } else {
                    l[i][j] = v / l[j][j];
                }
            }
            let mut w = self.b[i];
            for k in 0..i {
                w -= l[i][k] * z[k];
            }
            z[i] = w / l[i][i];
            fall += z[i] * z[i];
        }
        Some(fall)
    }
}
