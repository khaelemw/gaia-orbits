"""orbitize! 4.0.0 on Gaia BH3's DR4 pre-release epoch astrometry, astrometry only.

Usage (in a venv with orbitize==4.0.0):
  python -u comparison/orbitize_bh3.py PRERELEASE_XML OUT_CSV [STEPS] [THREADS]

Set up as orbitize!'s own DR4 tutorial (Gaia_DR4_EAS.ipynb) does: DR4LogProb
with a fitted jitter, fit_secondary_mass, the Standard basis, parallel-
tempered MCMC (10 temperatures, 128 walkers). orbitize! has no periodogram,
so the walkers start near the DR4 solution (as the tutorial starts them from
an RV fit): this favours orbitize! over a blind search. The masses are free
(primary 0.76 +- 0.05 Msun prior); the photocentre semi-major axis is
derived as sma * m1 / (m0 + m1) * plx.
"""
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from orbitize import basis, gaia, priors, read_input, sampler, system

SOURCE = 4318465066420528000
REF_EPOCH_MJD = 57936.375  # J2017.5
# DR4 nss_two_body_orbit (AstroSpectroSB1), only to start the walkers.
DR4 = dict(period_d=4142.85, e=0.7260, inc=110.52, aop=78.05, pan=136.21, tp=241.44, plx=1.660)


def main():
    xml, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(1)

    data = read_input.from_dl2(xml, SOURCE)
    print(f"{len(data)} CCD measurements", flush=True)
    dr4 = gaia.DR4LogProb(SOURCE, data, ref_epoch_mjd=REF_EPOCH_MJD,
                          jitter_prior=priors.LogUniformPrior(1e-4, 10))

    # No relative astrometry or RVs: an empty data table.
    empty = Path(tempfile.mkdtemp()) / "empty.csv"
    empty.write_text("epoch,object,raoff,raoff_err,decoff,decoff_err\n")
    table = read_input.read_file(str(empty))

    sys_ = system.System(1, table, 0.76, DR4["plx"], mass_err=0.05, plx_err=1.0,
                         fit_secondary_mass=True, gaia=dr4, tau_ref_epoch=REF_EPOCH_MJD)
    idx = sys_.param_idx
    for name, prior in {
        "sma1": priors.LogUniformPrior(1, 100),
        "ecc1": priors.UniformPrior(0, 0.99),
        "inc1": priors.SinPrior(),
        "aop1": priors.UniformPrior(0, 2 * np.pi),
        "pan1": priors.UniformPrior(0, 2 * np.pi),
        "tau1": priors.UniformPrior(0, 1),
        "m1": priors.LogUniformPrior(1e-3, 100),
        "alpha0": priors.UniformPrior(-100, 100),
        "delta0": priors.UniformPrior(-100, 100),
        "pm_ra": priors.UniformPrior(-2000, 2000),
        "pm_dec": priors.UniformPrior(-2000, 2000),
    }.items():
        sys_.sys_priors[idx[name]] = prior

    mcmc = sampler.MCMC(sys_, num_temps=10, num_walkers=128, num_threads=threads)
    # Start near DR4: period and masses give sma (Kepler's third law, m0 + m1 ~ 33.5 Msun).
    period_yr = DR4["period_d"] / 365.25
    m0, m1 = 0.76, 32.7
    sma = ((m0 + m1) * period_yr**2) ** (1 / 3)
    tau = basis.tp_to_tau(REF_EPOCH_MJD + DR4["tp"], REF_EPOCH_MJD, period_yr)
    centers = {"sma1": sma, "ecc1": DR4["e"], "inc1": np.deg2rad(DR4["inc"]), "aop1": np.deg2rad(DR4["aop"]),
               "pan1": np.deg2rad(DR4["pan"]), "tau1": tau, "plx": DR4["plx"], "m1": m1, "m0": m0,
               "alpha0": 0.0, "delta0": 0.0, "pm_ra": -28.4, "pm_dec": -155.1, "dr4_jitter": 0.1}
    spreads = {"sma1": 0.2, "ecc1": 0.01, "inc1": 0.01, "aop1": 0.01, "pan1": 0.01, "tau1": 0.01, "plx": 0.01,
               "m1": 1.0, "m0": 0.02, "alpha0": 0.5, "delta0": 0.5, "pm_ra": 0.5, "pm_dec": 0.5, "dr4_jitter": 0.02}
    for name, col in mcmc.sampled_param_idx.items():
        if name in centers:
            mcmc.curr_pos[..., col] = rng.normal(centers[name], spreads[name], size=mcmc.curr_pos.shape[:-1])
    mcmc.curr_pos[..., mcmc.sampled_param_idx["dr4_jitter"]] = np.abs(mcmc.curr_pos[..., mcmc.sampled_param_idx["dr4_jitter"]])
    mcmc.check_prior_support()

    start = perf_counter()
    mcmc.run_sampler(mcmc.num_walkers * steps, burn_steps=steps // 5)
    seconds = perf_counter() - start
    post = mcmc.results.post
    p = mcmc.results.param_idx
    per_d = post[:, p["per1"]] * 365.25 if "per1" in p else None
    if per_d is None:
        tot = post[:, p["m0"]] + post[:, p["m1"]]
        per_d = np.sqrt(post[:, p["sma1"]] ** 3 / tot) * 365.25
    a0 = post[:, p["sma1"]] * post[:, p["m1"]] / (post[:, p["m0"]] + post[:, p["m1"]]) * post[:, p["plx"]]
    cols = {
        "period": per_d,
        "eccentricity": post[:, p["ecc1"]],
        "semi_major_axis": a0,
        "inclination": np.rad2deg(post[:, p["inc1"]]),
        "arg_periastron": np.rad2deg(post[:, p["aop1"]]) % 360,
        "pos_ascending_node": np.rad2deg(post[:, p["pan1"]]) % 360,
        "parallax": post[:, p["plx"]],
        "pmra": post[:, p["pm_ra"]],
        "pmdec": post[:, p["pm_dec"]],
    }
    with open(out, "w") as fh:
        fh.write("parameter,median,std,p16,p84\n")
        for k, v in cols.items():
            q16, q50, q84 = np.percentile(v, [16, 50, 84])
            fh.write(f"{k},{q50!r},{np.std(v)!r},{q16!r},{q84!r}\n")
            print(f"{k:>20} {q50:12.5g} +{q84 - q50:.3g} -{q50 - q16:.3g}")
    print(f"{len(post)} samples; {seconds:.0f} s on {threads} thread(s)", flush=True)
    with open(out, "a") as fh:
        fh.write(f"seconds,{seconds!r},,,\n")


if __name__ == "__main__":
    main()
