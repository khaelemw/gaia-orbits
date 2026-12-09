# gaia-orbits

Reproducing and refitting Gaia DR4's orbital solutions from the public epoch
astrometry, built on the [rustellar](https://github.com/khaelemw/rustellar)
crates (`rustellar-orbit` for the astrometric periodogram and Keplerian
fits).

For the sources of `gaiadr4.gaia_exoplanet_candidates` this code

1. recomputes the published statistics (`obj_func_value`, `bic`, `gof`) of
   every orbit in `nss_two_body_orbit` and `nss_multiple_orbits` from its
   published parameters, on exactly the epoch data each solution used;
2. finds which objective each DR4 pipeline's solutions are stationary
   points of;
3. searches each solution's own data blind with that pipeline's objective
   and model (one orbit; an orbit on an acceleration or a jerk; or two
   orbits, fitted jointly with rustellar-orbit's known orbits) and compares
   the maximum with DR4's (same data, same likelihood), with a local ascent
   from each DR4 solution;
4. checks the likelihoods with an independent numpy implementation and the
   maxima with [kepmodel](https://gitlab.unige.ch/delisle/kepmodel);
5. calibrates the search and its errors by injecting DR4 orbits into their
   own transits;
6. compares the dark-companion masses from DR4's orbits and ours.

## Reproducing the results

Requirements: Rust (edition 2024; built with rustc 1.99.1), Python 3.12
with `requirements.txt`, and a separate environment with
`requirements-kepmodel.txt` at `data/competitors/venv-kepmodel` for the
kepmodel cross-check. Run Python with `-I`.

Inputs, under `data/` (not in git):

| File | Source | Script |
|---|---|---|
| `data/reference/dr4_exoplanet_candidates.csv`, `..._faint.csv` (G >= 16) | `gaiadr4.gaia_exoplanet_candidates` | `scripts/fetch_reference.py` |
| `data/reference/dr4_candidates_nss_full.csv` | `gaiadr4.nss_two_body_orbit` | `scripts/nss_orbits.py --candidates` |
| `data/reference/dr4_candidates_nss_supp.csv`, `..._multiple_orbits{,_supp}.csv` | the `_supp` and `nss_multiple_orbits` tables | `scripts/nss_orbits.py --candidates --table NAME` |
| `data/reference/dr4_multiple_orbits_rv.csv` | `gaia_source.radial_velocity` for multiple-orbit sources | `scripts/fetch_reference.py` (after `nss_orbits.py`) |
| `data/reference/dr4_candidates_nss_masses.csv` | `gaiadr4.nss_masses{,_supp}` | `scripts/fetch_masses.py` |
| `data/epoch/candidates/` | epoch astrometry, G < 16 (the golden sample) | `fetch/` or `scripts/fetch_golden.py` |
| `data/epoch/candidates_faint/` | epoch astrometry, DataLink | `scripts/fetch_epoch_astrometry.py` |
| `data/epoch/nss_flags/` | `NssEpochFlags` (ESA bulk download) | `scripts/fetch_nss_flags_bulk.py` |

Then

```
bash scripts/run_headline.sh data/results/final
bash scripts/run_cross_check.sh data/results/final
python -I scripts/paper_numbers.py data/results/final
python -I scripts/plot_headline.py data/results/final/reproduce.csv data/results/final/figure \
  OrbitalAlternative=data/results/final/compare_oa_sources.csv \
  Orbital=data/results/final/compare_orb_sources.csv \
  OrbitalPoorlyConstrained=data/results/final/compare_opc_sources.csv
```

`run_headline.sh` writes every table behind the results and a
`MANIFEST.txt` with the code versions and the SHA-256 of every input and
output; `run_cross_check.sh` writes `MANIFEST_kepmodel.txt`; `paper_numbers.py`
collects every number quoted in the research note into `paper_numbers.md`,
each beside the file it comes from. The search and
the Monte Carlo use fixed seeds (each injection's from its source and seed
alone), so a rerun gives identical files.

### Checks of the search

The search refines from the periodogram's highest distinct peaks and, since
beyond the data's time span the likelihood is a near-flat ridge in period
with its maximum often off those peaks, from its highest distinct trials
(`Search::trial_starts`). `run_headline.sh` ends with
`scripts/search_checks.sh`, which reruns the search with other starts on the
same data and simulation seeds and writes `OUT_DIR/checks/search_checks.md`
and its manifest:

- convergence: a seeded sample of each model's sources with 20 and 40
  trial starts, which should find no higher maximum than the default;
- peaks only (`--trial-starts 0`): every DR4 solution refitted and compared
  with DR4, beside the default search's comparison;
- peaks only on the simulations: the binary models' injections, counting
  searches that end below the true orbit's ln L, beside the default's.

### Stopping and resuming

The full run takes many hours. Stop it at any point (Ctrl-C, closing the
window, shutting down) and run the same command again to carry on:

- each step marks itself done in `OUT_DIR/.done` and is skipped on a
  rerun;
- `orbit`, `at-solutions` and `inject` append to an output that exists,
  skipping the sources (and seeds) already in it and cutting off a row
  stopped mid-write, so they carry on from the last completed source and
  give the same rows as an uninterrupted run;
- a stopped Python step is redone from its start (minutes, not hours).

Sleep or hibernation pause the run with no action needed. To start again,
remove `OUT_DIR`; after changing the code, use a new `OUT_DIR`.

## The data, as read here

- `epoch_astrometry`: one row per source and transit, per-CCD arrays (SM,
  AF1 to AF9) of `obs_time_tcb` (ns since J2010.0), `centroid_pos_al`
  (mas, along scan, in the local plane about `ra0`, `dec0`),
  `centroid_pos_error_al`, `scan_pos_angle` (deg), `parallax_factor_al`,
  `obs_time_bary_corr`. The along-scan model is
  `w = dra* sin(psi) + ddec cos(psi)` with `psi = scan_pos_angle`.
- Per solution, the epoch flags give the transits and CCDs it used. One
  measurement per transit: the weighted mean of the used CCDs (weights
  `1/sigma^2`, error `W^-1/2`), the scan angle from the weighted mean of
  its sine and cosine; time `obs_time_tcb + obs_time_bary_corr`, counted
  from J2017.5; the first-order perspective acceleration removed with the
  solution's `rv_used_in_astrometry`. `nss_multiple_orbits` gives no
  radial velocity; for its solutions the source's `nss_two_body_orbit` one
  is used, else `gaia_source.radial_velocity` (`--rv-from`), which
  reproduces their published statistics.
- The binary pipeline (`Orbital`, `OrbitalPoorlyConstrained`) multiplies
  errors by `tuwe` where `tuwe_uncertainty_rescaled`, and its solutions are
  stationary for weights `1/(sigma^2 + s^2)` with its published jitter `s`;
  the exoplanet pipeline (`OrbitalAlternative*`) fits `s` by maximum
  likelihood (`scripts/stationarity.py`).

## Layout

- `src/`: the Rust code (`epoch.rs` reads and bins the epoch data,
  `orbit.rs` the search, ascent, Monte Carlo and injection, `output.rs`
  resumable outputs, `main.rs` the commands); tests in `src/tests/`.
- `scripts/`: the numpy reproduction and verification, comparisons,
  masses, checks of the search, kepmodel cross-check, figure and the data
  fetchers.
- `fetch/`: a page-level reader of the golden-sample Parquet files.
- `gpu/`, `src/speed/`, `SPEED.md`: speed experiments for the periodogram.
- `comparison/`: orbitize! on the DR4 pre-release, for timing.

## Licence, citation, AI use

Licensed under either of MIT or Apache-2.0, at your option. To cite, use
`CITATION.cff`. The code was written with an AI coding assistant (Claude,
Anthropic); every result is regenerated by the scripts above.

Gaia data: ESA/Gaia/DPAC, Gaia Data Release 4. This project is not
affiliated with ESA or DPAC.
