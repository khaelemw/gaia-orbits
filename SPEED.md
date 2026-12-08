# Speed experiments (2026-12-07)

Every proposal for a faster orbit search was built and measured here
(`src/speed/`, `gpu/`). Machine: Ryzen 7 5700G (8 cores, 16 threads,
AVX2), RTX 3060 Ti. Grid as in `gaia-orbits orbit`: P 10 to 20,000 d,
oversampling 5, 11 eccentricities x 16 phases, about 150,000 trials.

Accuracy is checked trial by trial against an exact scan: per CCD, QR,
the replica of rustellar-orbit's scan. The replica agrees with
`AstrometricPeriodogram::run` to 1e-12 relative, with the same best trial
at every period on all 8 sources. "Rel" is the largest
`|fall - exact| / max(exact, 1)` over all trials. "Moved" counts periods
whose best trial changes. Timings are one core, best of three.

```
cargo run --release -- kepler-accuracy
cargo run --release -- speed EPOCH_CSV... --simd 2 2 --table 4096
cargo run --release -- phases data/epoch/singles 6 16      # GAIA_ORBITS_EMAX=0.95
cargo run --release -- throughput EPOCH_CSV 16 16
cargo run --release -- scan-throughput EPOCH_CSV 160 16
cd gpu && cargo run --release -- EPOCH_CSV...
```

## Where the time goes now

Gaia BH3 has 558 CCD points in 63 transits. The current scan takes 10.0 s
(67 us a trial). The Kepler solves alone, per CCD, take 6.6 s of that
(66%). The projection and QR take the rest.

## The scan: per-transit normal equations (1), Kepler (2), SIMD (3)

The orbit is evaluated once per transit at its 1/sigma^2-weighted mean
time, optionally to first order in each CCD's time offset. The fall is
then `b' G^-1 b` from per-transit sums. A Cholesky pivot below 1e-8 of its
diagonal sends the trial back to the exact QR; that never happened on any
source. Times in seconds; current is the rustellar-orbit scan.

| Source (points / transits) | Current | (1) | (1) first order | (1) + SIMD Halley | (1) + SIMD + table 4096 | (1) first order + SIMD + table 4096 |
|---|---|---|---|---|---|---|
| Gaia BH3 (558 / 63) | 10.0 | 1.07 | 1.01 | 0.30 | 0.12 | 0.22 |
| Gaia-4 (824 / 93) | 14.8 | 1.58 | 1.44 | 0.43 | 0.26 (table 16384) | not run |
| HD 114762 (558 / 63) | 10.0 | 1.05 | not run | 0.30 | 0.18 (table 16384) | not run |
| 5 singles (1,498 to 1,663 / 170 to 190) | 27.7 to 30.7 | 2.9 to 3.2 | 2.6 (one) | 0.80 to 0.88 | 0.36 to 0.46 (table 16384) | not run |

Accuracy against the exact scan:

| Method | Rel (worst source) | Moved periods | Same overall best |
|---|---|---|---|
| Orbit at each transit's plain mean time | 2.6e-4 (BH3) | 0 | all |
| At the 1/sigma^2-weighted time (zeroth order) | 2.1e-3 (singles); 1.4e-5 (BH3) | 1 period on 3 of 5 singles, loss 1.2e-4 chi^2 or less | all 8 |
| First order in each CCD's time offset | 3.4e-6 | 0 | all 8 tested |
| Numerics of the normal equations alone | 4e-8 | 0 | all |

The worst trials are always at P 10 to 12 d, where the orbit moves most
within a transit.

Kepler solvers against rustellar-orbit's (largest error in
`(cos E - e, sqrt(1 - e^2) sin E)` over 200,001 mean anomalies at each
grid eccentricity):

| Solver | Max error |
|---|---|
| Lean scalar (Danby start, Halley, rotations) | 7.8e-16 |
| SIMD, 2 Halley steps with sin_cos then 2 rotations | 8.9e-16 |
| SIMD, 2 + 1 | 9.3e-7 |
| Table, cubic Hermite, 1024 / 4096 / 16384 nodes | 2.8e-5 / 1.7e-7 / 6.9e-10 |

Per BH3 scan with (1): rustellar's solver one call at a time 1.07 s; lean
scalar 0.80 s; rustellar's batched `anomalies_into` (table starter)
0.45 s; SIMD Halley 0.30 s; scalar table 0.20 to 0.24 s; SIMD sums with
the table 0.12 to 0.16 s. The tables' timings vary 2 to 3x between runs
(5.6 MB of tables at 16384 nodes, 1.4 MB at 4096, against cache); SIMD
Halley varies under 3%.

## Throughput across sources and the Monte Carlo

| Configuration | Seconds per BH3 source |
|---|---|
| Current, one source at a time on 16 threads | 0.97 |
| Current, 16 sources at once, 1 thread each | 0.87 |
| Fast scan alone (first order, SIMD Halley), 1 / 8 / 16 threads | 0.362 / 0.052 / 0.032 |

Monte Carlo draws on 16 threads: 0.33 s to 0.07 s for BH3, with
bit-identical results on all three pre-release sources. The normals are
drawn first, in order; this is now in `orbit::solve`.

## Fewer trials (4), and a circular pass first

1,800 orbits were injected into the 300 single stars' real scan histories
(6 each). P is log-uniform from 20 to 3,000 d, e uniform from 0 to 0.95,
and the target fall log-uniform from 30 to 300. A recovery is the best
period within one frequency resolution of the truth. All counts are
against the full grid (1,111 recovered).

| Grid | Trials | Lost / gained | Worst loss in peak fall |
|---|---|---|---|
| 16 phases everywhere (current) | 151,367 | none | none |
| Phases in proportion to e up to 0.5 | 123,162 (-19%) | 0 / 0 | 1.0% |
| Phases in proportion to e up to 0.9 | 94,957 (-37%) | 3 / 0 (e 0.30 to 0.48) | 1.2% |
| 8 phases everywhere | 76,154 (-50%) | 18 / 21 | 20% |
| Circular pass, then full grid at 5 peaks x 7 periods | 6,528 (-96%) | 5 / 12 (all lost had e 0.53 to 0.84) | 28% |

A run of 900 injections with e up to 0.9 gave the same ranking.

## GPU (5)

One thread per trial with the per-transit sums in shared memory. The sums
are always f64; only the Kepler solve changes precision. Times include
transfers, best of five. "x 1 core" compares with the CPU first-order
SIMD scan on one core. 16 CPU threads give 11x one core.

| Kernel | BH3 | Single (174 transits) | x 1 core | Rel (worst) | Moved |
|---|---|---|---|---|---|
| f64 Kepler | 45 ms | 116 ms | 8 | as CPU zeroth order | as CPU |
| f64 Kepler, first order | 49 ms | 137 ms | 7 | 3.4e-6 | 0 |
| f32 Kepler | 5.4 ms | 14 ms | 66 to 71 | 3.6e-3 | 1 (single) |
| f32 Kepler, first order | 12 ms | 33 ms | 29 to 30 | 4.1e-3 | 0 |

The 3060 Ti's f64 rate is 1/32 of its f32 rate, so the f64 kernels lose
to the 16 CPU threads. The f32 kernels are 2.7 to 6x the whole CPU, at
about 1,000x the error of the CPU first-order scan.

## Decisions

1. **Adopt:** per-transit normal equations, first order, with the Cholesky
   guard sending trials back to QR. 10.0 s becomes 1.0 s with no other
   change, and falls stay within 3.4e-6 of exact with the same best trial
   at every period on every source tested. It goes into rustellar-orbit
   as a general option: measurements grouped close in time, not
   Gaia-named. The fit and likelihood keep QR.
2. **Adopt:** SIMD Halley 2 + 2 for the scan's Kepler solves (exact to
   9e-16, stable timing). Keep the 4096-node table as a measured option
   (1.6x faster again on BH3, but cache-sensitive).
3. **Adopt:** parallel Monte Carlo (done here, bit-identical).
4. **Adopt as an option, not the default:** phases in proportion to e up
   to 0.5 (-19% trials, nothing lost in 1,800 injections). The circular
   pass first is for an all-sky first pass only: 23x fewer trials and
   the same overall recovery, but it lost 5 eccentric orbits (e > 0.5).
5. **Not now:** GPU. It only wins in f32 (6x the CPU at about 1e-3
   relative error in the falls), which needs the CPU to re-score the top
   peaks exactly. Worth it only for the all-sky stretch.
6. **Little gain:** sources in parallel instead of threads within a source
   (0.97 to 0.87 s for the current code).

Budget with 1 to 3: BH3's whole fit goes from about 13 s on one core to
about 0.8 s (scan 0.36, refinement 0.1, Monte Carlo 0.33). On 16 threads
it goes from 0.97 s to about 0.2 s (scan 0.03, refinement 0.08, Monte
Carlo 0.07), so refinement becomes the largest stage. The 8,200 DR4 candidates: about 30 minutes on this machine
(currently 2.2 hours). All-sky G < 16 (39 million, scan only): about 15
to 45 days on 16 threads, or about 3 to 8 days on the GPU in f32.

## Ported (rustellar PR 48, `with_groups`)

The crate's version needs no dependency and no `unsafe`. It uses
per-transit normal equations to first order, a Kepler solver in
vectorisable blocks with each lane checked against its residual, and the
QR guard. On the 8 sources above, one thread, against the exact `run`:
40 to 42x faster natively, 27x on a generic x86-64 build, per-period best
falls within 1.6e-6 and no period's best trial moved.

`gaia-orbits orbit` now uses it (`--exact-scan` for the old scan). Seconds
per stage on the three pre-release sources (BH3, Gaia-4, HD 114762):

| Threads | Scan | Periodogram | Refine | Curvature | Monte Carlo | Total |
|---|---|---|---|---|---|---|
| 1 | exact | 10.03 / 14.35 / 9.66 | 0.08 / 0.06 / 0.05 | 0.004 / 0.003 / 0.002 | 0.26 / 0.35 / 0.24 | 10.38 / 14.77 / 9.95 |
| 1 | grouped | 0.27 / 0.38 / 0.26 | 0.08 / 0.07 / 0.05 | 0.004 / 0.004 / 0.002 | 0.28 / 0.37 / 0.24 | 0.64 / 0.82 / 0.55 |
| 16 | exact | 0.89 / 1.31 / 0.84 | 0.08 / 0.07 / 0.05 | 0.003 / 0.003 / 0.002 | 0.07 / 0.06 / 0.03 | 1.05 / 1.44 / 0.91 |
| 16 | grouped | 0.04 / 0.05 / 0.03 | 0.09 / 0.07 / 0.05 | 0.003 / 0.004 / 0.003 | 0.07 / 0.06 / 0.03 | 0.19 / 0.18 / 0.12 |

The fitted orbits and errors are bit-identical to the earlier results in
all four configurations. Totals include reading the file.
