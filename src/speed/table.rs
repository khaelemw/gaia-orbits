//! The orbit `(cos E - e, sqrt(1 - e^2) sin E)` tabulated against the mean
//! anomaly for one eccentricity, by cubic Hermite interpolation with exact
//! derivatives at the nodes.

use std::f64::consts::{PI, TAU};

/// An orbit table for one eccentricity.
pub struct Table {
    /// Per node: x, y, dx/dM, dy/dM, times the node spacing for the slopes.
    nodes: Vec<[f64; 4]>,
    scale: f64,
}

impl Table {
    /// `n` intervals over `[-pi, pi]`.
    #[must_use]
    pub fn new(e: f64, n: usize) -> Self {
        let root = ((1.0 - e) * (1.0 + e)).sqrt();
        #[allow(clippy::cast_precision_loss)]
        let h = TAU / n as f64;
        let nodes = (0..=n)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let m = (k as f64).mul_add(h, -PI);
                let (c, s) = super::kepler::cos_sin(m, e);
                let de = 1.0 / (1.0 - e * c);
                [c - e, root * s, -s * de * h, root * c * de * h]
            })
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let scale = n as f64 / TAU;
        Self { nodes, scale }
    }

    /// `(x, y)` at mean anomaly `m` in `[-pi, pi]`.
    #[inline]
    #[must_use]
    pub fn orbit(&self, m: f64) -> (f64, f64) {
        let t = (m + PI) * self.scale;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = (t as usize).min(self.nodes.len() - 2);
        #[allow(clippy::cast_precision_loss)]
        let f = t - k as f64;
        let (a, b) = (&self.nodes[k], &self.nodes[k + 1]);
        let f2 = f * f;
        let f3 = f2 * f;
        let h00 = 2.0 * f3 - 3.0 * f2 + 1.0;
        let h10 = f3 - 2.0 * f2 + f;
        let h01 = -2.0 * f3 + 3.0 * f2;
        let h11 = f3 - f2;
        (
            h00 * a[0] + h10 * a[2] + h01 * b[0] + h11 * b[2],
            h00 * a[1] + h10 * a[3] + h01 * b[1] + h11 * b[3],
        )
    }

    /// `(x, y, dx/dM, dy/dM)` at mean anomaly `m` in `[-pi, pi]`.
    #[inline]
    #[must_use]
    pub fn orbit_rate(&self, m: f64) -> (f64, f64, f64, f64) {
        let t = (m + PI) * self.scale;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = (t as usize).min(self.nodes.len() - 2);
        #[allow(clippy::cast_precision_loss)]
        let f = t - k as f64;
        let (a, b) = (&self.nodes[k], &self.nodes[k + 1]);
        let f2 = f * f;
        let f3 = f2 * f;
        let h00 = 2.0 * f3 - 3.0 * f2 + 1.0;
        let h10 = f3 - 2.0 * f2 + f;
        let h01 = -2.0 * f3 + 3.0 * f2;
        let h11 = f3 - f2;
        // Derivatives of the basis in f, then per unit M.
        let d00 = 6.0 * f2 - 6.0 * f;
        let d10 = 3.0 * f2 - 4.0 * f + 1.0;
        let d01 = -d00;
        let d11 = 3.0 * f2 - 2.0 * f;
        let s = self.scale;
        (
            h00 * a[0] + h10 * a[2] + h01 * b[0] + h11 * b[2],
            h00 * a[1] + h10 * a[3] + h01 * b[1] + h11 * b[3],
            s * (d00 * a[0] + d10 * a[2] + d01 * b[0] + d11 * b[2]),
            s * (d00 * a[1] + d10 * a[3] + d01 * b[1] + d11 * b[3]),
        )
    }
}
