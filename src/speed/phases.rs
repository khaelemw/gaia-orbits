//! Proposal 4 and the circular-first search, by injection: orbits added to
//! real scan histories (the single stars' epoch astrometry), recovered by
//! the full grid and by cheaper ones.

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::Result;
use rustellar::orbit::AstrometricOrbit;

use super::{Grid, Problem, Scratch, exact_fall, mean_anomaly, simd, table::Table};
use crate::epoch::{self, Options, Points};
use crate::orbit::{Search, periodogram};

const REF_EPOCH: f64 = 2017.5;

/// A small deterministic generator.
struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        u
    }
}
const GUARD: f64 = 1e-8;
const NODES: usize = 16_384;

/// Falls of every trial of `grid` by the fast scan (SIMD sums, tables).
#[must_use]
pub fn scan(prob: &Problem, grid: &Grid, tables: &[Table]) -> Vec<f64> {
    let lanes = simd::Lanes::new(prob);
    let mut scratch = Scratch::new(prob.m);
    let t_count = prob.transits();
    let (mut xs, mut ys) = (vec![0.0; prob.m], vec![0.0; prob.m]);
    let mut out = Vec::with_capacity(grid.trials());
    for &p in &grid.periods {
        for (ei, &n) in grid.phases.iter().enumerate() {
            let e = grid.eccentricities[ei];
            for j in 0..n {
                let tp = Grid::periastron(p, j, n, prob.reference);
                let _ = e;
                let fall = simd::normal1(&lanes, &simd::Solver::Halley(2, 2), e, p, tp).fall(GUARD);
                out.push(fall.unwrap_or_else(|| {
                    for (g, &(a, b)) in prob.groups.iter().enumerate() {
                        let (x, y) = tables[ei].orbit(mean_anomaly(prob.group_time[g], p, tp));
                        xs[a..b].fill(x);
                        ys[a..b].fill(y);
                    }
                    let _ = t_count;
                    exact_fall(prob, &xs, &ys, &mut scratch)
                }));
            }
        }
    }
    out
}

/// The best fall per period.
fn per_period(falls: &[f64], grid: &Grid) -> Vec<f64> {
    falls.chunks(grid.per_period()).map(|c| c.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect()
}

fn argmax(v: &[f64]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

/// Phases at each eccentricity: `full` above `knee`, in proportion below.
fn schedule(eccs: &[f64], full: usize, knee: f64) -> Vec<usize> {
    eccs.iter()
        .map(|&e| {
            if e == 0.0 {
                1
            } else {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
                let n = ((full as f64) * (e / knee)).ceil() as usize;
                n.clamp(1, full)
            }
        })
        .collect()
}

/// An orbit along the scan added to `points`.
fn inject(points: &Points, orbit: &AstrometricOrbit, scale: f64) -> Points {
    let mut p = points.clone();
    for i in 0..p.time.len() {
        let (ra, dec) = orbit.offset(p.time[i]);
        let (s, c) = p.scan_angle[i].sin_cos();
        p.w[i] += scale * ra.mul_add(s, dec * c);
    }
    p
}

/// One method's record over the injections.
#[derive(Default, Clone)]
struct Tally {
    name: String,
    trials: usize,
    seconds: f64,
    recovered: usize,
    /// Injections the full grid recovered and this one did not, and the reverse.
    lost: usize,
    gained: usize,
    /// Largest fall in the best peak lost against the full grid.
    worst_loss: f64,
    /// Largest relative such loss.
    worst_rel: f64,
}

/// The injection test over every source in `dir`, `per_source` orbits each.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn run(dir: &Path, per_source: usize, threads: usize) -> Result<()> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    files.sort();
    let settings = Search::default();
    let eccs = settings.eccentricities.clone();
    let tables: Vec<Table> = eccs.iter().map(|&e| Table::new(e, NODES)).collect();
    let schedules: Vec<(String, Vec<usize>)> = vec![
        ("full 16".into(), schedule(&eccs, 16, 1e-9)),
        ("16 e/0.5".into(), schedule(&eccs, 16, 0.5)),
        ("16 e/0.9".into(), schedule(&eccs, 16, 0.9)),
        ("8 everywhere".into(), schedule(&eccs, 8, 1e-9)),
    ];
    let names: Vec<String> = schedules.iter().map(|s| s.0.clone()).chain(["circular first, 5 peaks x 7".to_owned()]).collect();
    let tallies = Mutex::new(names.iter().map(|n| Tally { name: n.clone(), ..Tally::default() }).collect::<Vec<_>>());
    let rows = Mutex::new(Vec::new());
    let next = Mutex::new(0usize);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let k = {
                        let mut n = next.lock().expect("lock");
                        let k = *n;
                        *n += 1;
                        k
                    };
                    if k >= files.len() {
                        break;
                    }
                    let Ok(ccds) = epoch::read(&files[k]) else { continue };
                    let Some(first) = ccds.first() else { continue };
                    let base = epoch::points(&ccds, first.ra0, first.dec0, Options::default());
                    let Ok(search) = periodogram(&base, REF_EPOCH) else { continue };
                    let Ok(periods) = search.periods(settings.periods.0, settings.periods.1, settings.oversampling) else { continue };
                    let span = base.time.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                        - base.time.iter().copied().fold(f64::INFINITY, f64::min);
                    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15 ^ (k as u64).wrapping_mul(0x1000_0000_01b3));
                    for _ in 0..per_source {
                        // Period log-uniform 20 to 3000 d, e uniform 0 to 0.9,
                        // isotropic orientation, a scaled to a target fall
                        // log-uniform 30 to 300.
                        let period = (20f64.ln() + rng.uniform() * (3000f64 / 20.0).ln()).exp();
                        let emax: f64 = std::env::var("GAIA_ORBITS_EMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.9);
                        let e = emax * rng.uniform();
                        let tp = 2900.0 + period * rng.uniform();
                        let inc = (2.0 * rng.uniform() - 1.0).acos();
                        let w = std::f64::consts::TAU * rng.uniform();
                        let node = std::f64::consts::PI * rng.uniform();
                        let Ok(orbit) = AstrometricOrbit::from_campbell(period, e, tp, 1.0, inc, w, node) else { continue };
                        let signal: f64 = (0..base.time.len())
                            .map(|i| {
                                let (ra, dec) = orbit.offset(base.time[i]);
                                let (s, c) = base.scan_angle[i].sin_cos();
                                (ra.mul_add(s, dec * c) / base.error[i]).powi(2)
                            })
                            .sum();
                        let target = (30f64.ln() + rng.uniform() * 10f64.ln()).exp();
                        let points = inject(&base, &orbit, (target / signal).sqrt());
                        let prob = Problem::new(&points, REF_EPOCH);
                        let hit = |p: f64| (1.0 / p - 1.0 / period).abs() < 1.0 / span;
                        let mut full_best = (0.0, false);
                        let mut out = Vec::new();
                        for (si, (_, phases)) in schedules.iter().enumerate() {
                            let grid = Grid { periods: periods.clone(), eccentricities: eccs.clone(), phases: phases.clone() };
                            let t = Instant::now();
                            let best = per_period(&scan(&prob, &grid, &tables), &grid);
                            let secs = t.elapsed().as_secs_f64();
                            let b = argmax(&best);
                            let found = hit(periods[b]);
                            if si == 0 {
                                full_best = (best[b], found);
                            }
                            out.push((grid.trials(), secs, best[b], found));
                        }
                        // Circular first: e = 0 everywhere, then the full grid
                        // within 3 periods of its 5 highest local peaks.
                        let t = Instant::now();
                        let circ = Grid { periods: periods.clone(), eccentricities: vec![0.0], phases: vec![1] };
                        let c = per_period(&scan(&prob, &circ, &tables), &circ);
                        let mut peaks: Vec<usize> = (0..c.len())
                            .filter(|&i| (i == 0 || c[i] >= c[i - 1]) && (i + 1 == c.len() || c[i] >= c[i + 1]))
                            .collect();
                        peaks.sort_by(|&a, &b| c[b].total_cmp(&c[a]));
                        let mut chosen: Vec<f64> = Vec::new();
                        for &i in peaks.iter().take(5) {
                            for d in i.saturating_sub(3)..=(i + 3).min(c.len() - 1) {
                                if !chosen.contains(&periods[d]) {
                                    chosen.push(periods[d]);
                                }
                            }
                        }
                        let fine = Grid { periods: chosen.clone(), eccentricities: eccs.clone(), phases: schedules[0].1.clone() };
                        let fb = per_period(&scan(&prob, &fine, &tables), &fine);
                        let secs = t.elapsed().as_secs_f64();
                        let b = argmax(&fb);
                        out.push((circ.trials() + fine.trials(), secs, fb[b], hit(chosen[b])));
                        for (si, &(_, _, _, found)) in out.iter().enumerate() {
                            if full_best.1 && !found {
                                eprintln!("lost by {}: P {period:.1} d, e {e:.3}, target fall {target:.0}", names[si]);
                            }
                        }
                        let mut tl = tallies.lock().expect("lock");
                        for (t, &(trials, secs, best, found)) in tl.iter_mut().zip(&out) {
                            t.trials += trials;
                            t.seconds += secs;
                            t.recovered += usize::from(found);
                            t.lost += usize::from(full_best.1 && !found);
                            t.gained += usize::from(!full_best.1 && found);
                            let loss = full_best.0 - best;
                            t.worst_loss = t.worst_loss.max(loss);
                            t.worst_rel = t.worst_rel.max(loss / full_best.0);
                        }
                        rows.lock().expect("lock").push((period, e, target, full_best.1));
                    }
                }
            });
        }
    });
    let rows = rows.into_inner().expect("lock");
    let n = rows.len();
    let emax: f64 = std::env::var("GAIA_ORBITS_EMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0.9);
    println!("{n} injections into {} sources (P 20-3000 d, e 0-{emax}, target fall 30-300)", files.len());
    for t in tallies.into_inner().expect("lock") {
        println!(
            "  {:30} trials/inj {:7.0}  {:6.3} s/inj  recovered {:4} ({:.1}%)  lost vs full {:3}  gained {:3}  worst peak loss {:.3} ({:.2}%)",
            t.name,
            t.trials as f64 / n as f64,
            t.seconds / n as f64,
            t.recovered,
            100.0 * t.recovered as f64 / n as f64,
            t.lost,
            t.gained,
            t.worst_loss,
            100.0 * t.worst_rel
        );
    }
    // Recovery by the full grid against eccentricity.
    for (lo, hi) in [(0.0, 0.3), (0.3, 0.6), (0.6, 0.9)] {
        let sel: Vec<_> = rows.iter().filter(|r| r.1 >= lo && r.1 < hi).collect();
        let found = sel.iter().filter(|r| r.3).count();
        println!("  full grid, e {lo:.1}-{hi:.1}: {found} of {}", sel.len());
    }
    Ok(())
}
