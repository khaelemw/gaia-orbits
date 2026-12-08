//! `gaia-orbits speed`: the scan by each method on real sources, timed,
//! and compared trial by trial with the exact scan.

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use rustellar::orbit::{Anomalies, Kepler};

use super::{Grid, Normal, Problem, Scratch, exact_fall, kepler, mean_anomaly, simd, table::Table};
use crate::epoch::{self, Options};
use crate::orbit::{Search, periodogram};

pub const REF_EPOCH: f64 = 2017.5;

/// Agreement of a scan with the reference, trial by trial and per period.
pub struct Agreement {
    /// Largest `|fall - reference|`, in `chi^2`.
    pub max_abs: f64,
    /// Largest `|fall - reference| / max(reference, 1)`.
    pub max_rel: f64,
    /// Periods whose best trial differs.
    pub moved: usize,
    /// Largest loss in a period's best fall from taking the scan's best
    /// trial there (scored by the reference).
    pub max_loss: f64,
    /// Whether the overall best trial is the same.
    pub same_best: bool,
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[must_use]
pub fn compare(reference: &[f64], scan: &[f64], per_period: usize) -> Agreement {
    let mut a = Agreement { max_abs: 0.0, max_rel: 0.0, moved: 0, max_loss: 0.0, same_best: argmax(reference) == argmax(scan) };
    for (r, s) in reference.iter().zip(scan) {
        let d = (r - s).abs();
        a.max_abs = a.max_abs.max(d);
        a.max_rel = a.max_rel.max(d / r.max(1.0));
    }
    for (r, s) in reference.chunks(per_period).zip(scan.chunks(per_period)) {
        let (i, j) = (argmax(r), argmax(s));
        if i != j {
            a.moved += 1;
            a.max_loss = a.max_loss.max(r[i] - r[j]);
        }
    }
    a
}

impl std::fmt::Display for Agreement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "max |d fall| {:.2e} (rel {:.2e}); periods with another best trial {}, worst loss {:.2e}; same overall best {}",
            self.max_abs, self.max_rel, self.moved, self.max_loss, self.same_best
        )
    }
}

/// `(cos E - e, sqrt(1 - e^2) sin E)` from rustellar's solver.
fn orbit_rs(k: &Kepler, root: f64, m: f64) -> (f64, f64) {
    let a = k.anomalies(m);
    (a.cos_eccentric() - k.eccentricity(), root * a.sin_eccentric())
}

/// Each trial of `grid`, in order, by `f(period, e index, phase j, phases)`.
fn each(grid: &Grid, mut f: impl FnMut(f64, usize, usize, usize) -> f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(grid.trials());
    for &p in &grid.periods {
        for (ei, &n) in grid.phases.iter().enumerate() {
            for j in 0..n {
                out.push(f(p, ei, j, n));
            }
        }
    }
    out
}

/// Seconds per call of `f` (the least of three when under 3 s), and its
/// result.
fn timed<T>(mut f: impl FnMut() -> T) -> (f64, T) {
    let t = Instant::now();
    let v = f();
    let mut best = t.elapsed().as_secs_f64();
    if best < 3.0 {
        for _ in 0..2 {
            let t = Instant::now();
            black_box(f());
            best = best.min(t.elapsed().as_secs_f64());
        }
    }
    (best, v)
}

/// Kepler accuracy: the largest errors in `(x, y)` of each solver against
/// rustellar's over a dense grid of mean anomalies per eccentricity.
pub fn kepler_accuracy(eccs: &[f64]) {
    const N: usize = 200_001;
    println!("Kepler accuracy against rustellar-orbit's solver ({N} mean anomalies per e):");
    let mut worst = [0.0f64; 8];
    let labels = ["lean scalar", "simd 2+1", "simd 2+2", "simd 3+1", "simd 4+0", "table 1024", "table 4096", "table 16384"];
    let configs = [(2, 1), (2, 2), (3, 1), (4, 0)];
    let tables = [1024, 4096, 16384];
    for &e in eccs {
        let k = Kepler::new(e).expect("e");
        let root = ((1.0 - e) * (1.0 + e)).sqrt();
        let ts: Vec<Table> = tables.iter().map(|&n| Table::new(e, n)).collect();
        for i in 0..N {
            #[allow(clippy::cast_precision_loss)]
            let m = std::f64::consts::PI * (2.0 * i as f64 / (N - 1) as f64 - 1.0);
            let (x0, y0) = orbit_rs(&k, root, m);
            let err = |x: f64, y: f64| (x - x0).abs().max((y - y0).abs());
            let (c, s) = kepler::cos_sin(m, e);
            worst[0] = worst[0].max(err(c - e, root * s));
            for (n, &(a, b)) in configs.iter().enumerate() {
                let (c, s) = simd::cos_sin(wide::f64x4::splat(m), e, a, b);
                let (c, s) = (c.to_array()[0], s.to_array()[0]);
                worst[1 + n] = worst[1 + n].max(err(c - e, root * s));
            }
            for (n, t) in ts.iter().enumerate() {
                let (x, y) = t.orbit(m);
                worst[5 + n] = worst[5 + n].max(err(x, y));
            }
        }
    }
    for (l, w) in labels.iter().zip(worst) {
        println!("  {l:12} max error {w:.2e}");
    }
}

/// The experiments on one source.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn source(path: &Path, guard: f64, simd_steps: (usize, usize), table_nodes: usize) -> Result<()> {
    let ccds = epoch::read(path)?;
    let first = ccds.first().ok_or_else(|| anyhow::anyhow!("no observations"))?;
    let points = epoch::points(&ccds, first.ra0, first.dec0, Options::default());
    let settings = Search::default();
    let search = periodogram(&points, REF_EPOCH)?.with_eccentricities(settings.eccentricities.clone(), settings.phases)?;
    let periods = search.periods(settings.periods.0, settings.periods.1, settings.oversampling)?;
    let one = NonZeroUsize::MIN;
    let prob = Problem::new(&points, REF_EPOCH);
    let grid = Grid::uniform(periods.clone(), settings.eccentricities.clone(), settings.phases);
    let trials = grid.trials() as f64;
    println!(
        "{}: {} points, {} transits, {} periods, {} trials; chi2 null {:.6} (rustellar {:.6})",
        path.file_stem().unwrap_or_default().to_string_lossy(),
        prob.m,
        prob.transits(),
        periods.len(),
        grid.trials(),
        prob.chi2_null,
        search.chi_squared_null()?
    );
    let line = |name: &str, secs: f64| {
        println!("  {name:34} {secs:8.3} s  {:8.0} ns/trial", secs * 1e9 / trials);
    };

    // The current crate, one thread.
    let (secs, res) = timed(|| search.run(&periods, one));
    let res = res?;
    line("rustellar run (reference)", secs);

    let keplers: Vec<Kepler> = grid.eccentricities.iter().map(|&e| Kepler::new(e).expect("e")).collect();
    let roots: Vec<f64> = grid.eccentricities.iter().map(|&e| ((1.0 - e) * (1.0 + e)).sqrt()).collect();
    let m = prob.m;

    // Exact, per CCD: the reference trial by trial.
    let mut scratch = Scratch::new(m);
    let (mut xs, mut ys) = (vec![0.0; m], vec![0.0; m]);
    let (secs, exact) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            for r in 0..m {
                (xs[r], ys[r]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.time[r], p, tp));
            }
            exact_fall(&prob, &xs, &ys, &mut scratch)
        })
    });
    line("exact replica, per CCD", secs);
    // Against the crate's per-period best.
    let pp = grid.per_period();
    let mut worst = 0.0f64;
    let mut same = 0;
    for (i, chunk) in exact.chunks(pp).enumerate() {
        let best = chunk.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let r = res.delta_chi_squared()[i];
        worst = worst.max((best - r).abs() / r.max(1.0));
        let k = argmax(chunk);
        let (mut ei, mut rest) = (0, k);
        while rest >= grid.phases[ei] {
            rest -= grid.phases[ei];
            ei += 1;
        }
        let tp = Grid::periastron(grid.periods[i], rest, grid.phases[ei], prob.reference);
        if grid.eccentricities[ei] == res.eccentricities()[i] && (tp - res.times_of_periastron()[i]).abs() < 1e-9 {
            same += 1;
        }
    }
    println!("    replica against rustellar: per-period best fall rel diff {worst:.2e}; same best trial at {same} of {} periods", periods.len());

    // The crate's grouped scan.
    let grouped = search.clone().with_groups(0.01)?;
    let (secs, gres) = timed(|| grouped.run(&periods, one));
    let gres = gres?;
    line("rustellar run, with_groups(0.01)", secs);
    let (mut worst, mut moved) = (0.0f64, 0);
    for (i, chunk) in exact.chunks(pp).enumerate() {
        let best = chunk.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let g = gres.delta_chi_squared()[i];
        worst = worst.max((best - g).abs() / best.max(1.0));
        if gres.eccentricities()[i] != res.eccentricities()[i] || (gres.times_of_periastron()[i] - res.times_of_periastron()[i]).abs() > 1e-9 {
            moved += 1;
        }
    }
    println!(
        "    vs exact: per-period best fall rel {worst:.2e}; periods with another best trial {moved}; same overall best {}",
        gres.best() == res.best()
    );

    // Kepler alone, per CCD.
    let (secs, _) = timed(|| {
        let mut acc = 0.0;
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            for r in 0..m {
                let (x, y) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.time[r], p, tp));
                acc += x + y;
            }
            black_box(acc)
        })
    });
    line("  of which Kepler (rustellar), per CCD", secs);
    let (secs, _) = timed(|| {
        let mut acc = 0.0;
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let e = grid.eccentricities[ei];
            for r in 0..m {
                let (c, s) = kepler::cos_sin(mean_anomaly(prob.time[r], p, tp), e);
                acc += c + s;
            }
            black_box(acc)
        })
    });
    line("  Kepler (lean), per CCD", secs);

    // Exact with the orbit at each transit's mean time: the approximation alone.
    let t_count = prob.transits();
    let expand = |xt: &[f64], yt: &[f64], xs: &mut [f64], ys: &mut [f64]| {
        for (g, &(a, b)) in prob.groups.iter().enumerate() {
            xs[a..b].fill(xt[g]);
            ys[a..b].fill(yt[g]);
        }
    };
    let (mut xt, mut yt) = (vec![0.0; t_count], vec![0.0; t_count]);
    let (secs, exact_t) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            for g in 0..t_count {
                (xt[g], yt[g]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
            }
            expand(&xt, &yt, &mut xs, &mut ys);
            exact_fall(&prob, &xs, &ys, &mut scratch)
        })
    });
    line("exact, orbit per transit", secs);
    println!("    transit approximation: {}", compare(&exact, &exact_t, pp));

    // Normal equations per transit, rustellar Kepler; guarded trials exact.
    let mut fallbacks = 0usize;
    let (secs, gram) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let mut nq = Normal::default();
            for g in 0..t_count {
                (xt[g], yt[g]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
                nq.add(&prob.sums[g], xt[g], yt[g]);
            }
            nq.fall(guard).unwrap_or_else(|| {
                fallbacks += 1;
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line("normal eq. per transit (1)", secs);
    println!("    numerics alone (vs exact per transit): {}", compare(&exact_t, &gram, pp));
    println!("    in all (vs exact per CCD):            {}", compare(&exact, &gram, pp));
    println!("    guarded trials scored exactly: {fallbacks} ({:.3}%)", 100.0 * fallbacks as f64 / trials);
    // Unguarded, to see what the guard catches.
    let raw = each(&grid, |p, ei, j, n| {
        let tp = Grid::periastron(p, j, n, prob.reference);
        let mut nq = Normal::default();
        for g in 0..t_count {
            let (x, y) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
            nq.add(&prob.sums[g], x, y);
        }
        nq.fall(0.0).unwrap_or(f64::NAN)
    });
    let bad = raw.iter().filter(|v| v.is_nan()).count();
    let raw_fixed: Vec<f64> = raw.iter().zip(&exact_t).map(|(r, e)| if r.is_nan() { *e } else { *r }).collect();
    println!("    unguarded: {bad} non-positive pivots; {}", compare(&exact_t, &raw_fixed, pp));

    // (1) + lean Kepler.
    let mut fb = 0usize;
    let (secs, lean) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let e = grid.eccentricities[ei];
            let mut nq = Normal::default();
            for g in 0..t_count {
                let (c, s) = kepler::cos_sin(mean_anomaly(prob.group_time[g], p, tp), e);
                (xt[g], yt[g]) = (c - e, roots[ei] * s);
                nq.add(&prob.sums[g], xt[g], yt[g]);
            }
            nq.fall(guard).unwrap_or_else(|| {
                fb += 1;
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line("(1) + lean Kepler (2)", secs);
    println!("    vs exact per CCD: {}", compare(&exact, &lean, pp));

    // (1) to first order in each row's time offset, lean Kepler.
    let (secs, first_order) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let e = grid.eccentricities[ei];
            let rate = std::f64::consts::TAU / p;
            let mut nq = Normal::default();
            for g in 0..t_count {
                let (c, s) = kepler::cos_sin(mean_anomaly(prob.group_time[g], p, tp), e);
                let de = rate / (1.0 - e * c);
                nq.add1(&prob.sums[g], &prob.sums1[g], c - e, roots[ei] * s, -s * de, roots[ei] * c * de);
            }
            nq.fall(guard).unwrap_or(f64::NAN)
        })
    });
    line("(1) first order + lean Kepler", secs);
    let bad = first_order.iter().filter(|v| v.is_nan()).count();
    let fixed: Vec<f64> = first_order.iter().zip(&exact).map(|(a, b)| if a.is_nan() { *b } else { *a }).collect();
    println!("    vs exact per CCD: {} ({bad} guarded)", compare(&exact, &fixed, pp));

    // (1) + rustellar's batched solver (table starter) over all phases at once.
    let mut ms = Vec::new();
    let mut out: Vec<Anomalies> = Vec::new();
    let (secs, batched) = timed(|| {
        let mut falls = Vec::with_capacity(grid.trials());
        for &p in &grid.periods {
            for (ei, &n) in grid.phases.iter().enumerate() {
                ms.clear();
                for j in 0..n {
                    let tp = Grid::periastron(p, j, n, prob.reference);
                    ms.extend(prob.group_time.iter().map(|&t| mean_anomaly(t, p, tp)));
                }
                out.resize(ms.len(), Anomalies::default());
                keplers[ei].anomalies_into(&ms, &mut out, one);
                let e = grid.eccentricities[ei];
                for j in 0..n {
                    let mut nq = Normal::default();
                    for g in 0..t_count {
                        let a = out[j * t_count + g];
                        (xt[g], yt[g]) = (a.cos_eccentric() - e, roots[ei] * a.sin_eccentric());
                        nq.add(&prob.sums[g], xt[g], yt[g]);
                    }
                    falls.push(nq.fall(guard).unwrap_or_else(|| {
                        expand(&xt, &yt, &mut xs, &mut ys);
                        exact_fall(&prob, &xs, &ys, &mut scratch)
                    }));
                }
            }
        }
        falls
    });
    line("(1) + batched rustellar Kepler", secs);
    println!("    vs exact per CCD: {}", compare(&exact, &batched, pp));

    // (1) + tabulated orbit.
    let tables: Vec<Table> = grid.eccentricities.iter().map(|&e| Table::new(e, table_nodes)).collect();
    let (secs, tabbed) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let mut nq = Normal::default();
            for g in 0..t_count {
                (xt[g], yt[g]) = tables[ei].orbit(mean_anomaly(prob.group_time[g], p, tp));
                nq.add(&prob.sums[g], xt[g], yt[g]);
            }
            nq.fall(guard).unwrap_or_else(|| {
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line(&format!("(1) + table of {table_nodes}"), secs);
    println!("    vs exact per CCD: {}", compare(&exact, &tabbed, pp));

    // (1) + SIMD lanes (3).
    let lanes = simd::Lanes::new(&prob);
    let (secs, simded) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let e = grid.eccentricities[ei];
            simd::normal(&lanes, e, p, tp, &simd::Solver::Halley(simd_steps.0, simd_steps.1)).fall(guard).unwrap_or_else(|| {
                for g in 0..t_count {
                    (xt[g], yt[g]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
                }
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line(&format!("(1) + SIMD x4, {}+{} steps (3)", simd_steps.0, simd_steps.1), secs);
    println!("    vs exact per CCD: {}", compare(&exact, &simded, pp));

    // (1) + SIMD sums + table.
    let (secs, both) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let e = grid.eccentricities[ei];
            simd::normal(&lanes, e, p, tp, &simd::Solver::Table(&tables[ei])).fall(guard).unwrap_or_else(|| {
                for g in 0..t_count {
                    (xt[g], yt[g]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
                }
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line(&format!("(1) + SIMD sums + table of {table_nodes}"), secs);
    println!("    vs exact per CCD: {}", compare(&exact, &both, pp));
    // (1) first order + SIMD sums + table: the full candidate.
    let (secs, cand) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            simd::normal1(&lanes, &simd::Solver::Table(&tables[ei]), grid.eccentricities[ei], p, tp).fall(guard).unwrap_or_else(|| {
                for g in 0..t_count {
                    (xt[g], yt[g]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
                }
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line(&format!("(1) first order + SIMD + table {table_nodes}"), secs);
    println!("    vs exact per CCD: {}", compare(&exact, &cand, pp));
    let (secs, cand2) = timed(|| {
        each(&grid, |p, ei, j, n| {
            let tp = Grid::periastron(p, j, n, prob.reference);
            let solver = simd::Solver::Halley(simd_steps.0, simd_steps.1);
            simd::normal1(&lanes, &solver, grid.eccentricities[ei], p, tp).fall(guard).unwrap_or_else(|| {
                for g in 0..t_count {
                    (xt[g], yt[g]) = orbit_rs(&keplers[ei], roots[ei], mean_anomaly(prob.group_time[g], p, tp));
                }
                expand(&xt, &yt, &mut xs, &mut ys);
                exact_fall(&prob, &xs, &ys, &mut scratch)
            })
        })
    });
    line("(1) first order + SIMD Halley", secs);
    println!("    vs exact per CCD: {}", compare(&exact, &cand2, pp));
    let rel = |v: &[f64]| {
        let mut w = (0.0f64, 0.0);
        for (k, (a, b)) in exact.iter().zip(v).enumerate() {
            let d = (a - b).abs() / a.max(1.0);
            if d > w.0 {
                w = (d, grid.periods[k / pp]);
            }
        }
        w
    };
    let (d, p) = rel(&exact_t);
    println!("    transit approximation's worst trial: rel {d:.2e} at P {p:.2} d");
    Ok(())
}
