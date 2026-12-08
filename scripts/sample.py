"""Samples of Gaia DR4 sources, with the archive's own solutions to compare.

Usage:
  python -I -u scripts/sample.py singles N OUT_CSV [--ids LO HI]   # single stars
  python -I -u scripts/sample.py orbits N OUT_CSV [--ids LO HI] [--types T1,T2]

--ids keeps the sample to a source_id window, such as a golden-sample row
group (fetch_golden.py --window), so the epoch data costs one read. Both keep
to G < 16 (--max-g), the golden sample's limit. --types is a comma-separated list of `solution_type`s, by default `Orbital`
(others with astrometric orbits: OrbitalPoorlyConstrained, AstroSpectroSB1,
OrbitalAlternative, AstroSpectroSB2, VIMO). DR4 gives most orbits as Campbell
elements (semi_major_axis, inclination, arg_periastron, pos_ascending_node);
only OrbitalAlternative has Thiele-Innes constants, so both sets are kept.

Without --ids, both are random (by `random_index`) among sources that pass the cuts (the
singles come from the first 300,000 by `random_index`, the orbits from the
first 50 million, which keeps the queries small enough for the archive; it
refuses with a 500 when they sort or anti-join the whole table), and
written with every column the comparisons need. Queries run as
asynchronous jobs, which the archive queues instead of refusing when busy.
Set GAIA_CREDENTIALS to a file holding your archive user name and password
(two lines) to run signed in, with a signed-in user's quotas.
"""
import argparse
import os
import sys

from astroquery.gaia import Gaia


def sign_in():
    """Sign in if GAIA_CREDENTIALS names a file of two lines, user then password."""
    path = os.environ.get("GAIA_CREDENTIALS")
    if path:
        Gaia.login(credentials_file=path)
        print("signed in to the Gaia archive", flush=True)

ASTROMETRY = (
    "g.source_id, g.ref_epoch, g.ra, g.ra_error, g.dec, g.dec_error, "
    "g.parallax, g.parallax_error, g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, "
    "g.ra_dec_corr, g.ra_parallax_corr, g.ra_pmra_corr, g.ra_pmdec_corr, "
    "g.dec_parallax_corr, g.dec_pmra_corr, g.dec_pmdec_corr, "
    "g.parallax_pmra_corr, g.parallax_pmdec_corr, g.pmra_pmdec_corr, "
    "g.astrometric_params, g.astrometric_n_good_obs_al, g.astrometric_excess_noise, "
    "g.ruwe, g.phot_g_mean_mag, g.bp_rp"
)

SINGLES = f"""
SELECT TOP {{n}} {ASTROMETRY}
FROM gaiadr4.gaia_source AS g
LEFT JOIN gaiadr4.nss_two_body_orbit AS o ON o.source_id = g.source_id
LEFT JOIN gaiadr4.nss_acceleration_astro AS a ON a.source_id = g.source_id
WHERE {{where}}
  AND g.ruwe < 1.1
  AND g.phot_g_mean_mag BETWEEN 10 AND {{max_g}}
  AND g.parallax_over_error > 10
  AND o.source_id IS NULL AND a.source_id IS NULL
"""

ORBITS = """
SELECT TOP {n} o.source_id, o.solution_type, o.significance, o.gof,
  o.astrometric_n_good_obs_al, o.ra, o.dec, o.parallax, o.parallax_error,
  o.pmra, o.pmra_error, o.pmdec, o.pmdec_error,
  o.period, o.period_error, o.t_periastron, o.t_periastron_error,
  o.eccentricity, o.eccentricity_error,
  o.a_thiele_innes, o.a_thiele_innes_error, o.b_thiele_innes, o.b_thiele_innes_error,
  o.f_thiele_innes, o.f_thiele_innes_error, o.g_thiele_innes, o.g_thiele_innes_error,
  o.semi_major_axis, o.inclination, o.arg_periastron, o.pos_ascending_node,
  o.astrometric_jitter, g.ref_epoch, g.phot_g_mean_mag, g.bp_rp, g.ruwe
FROM gaiadr4.nss_two_body_orbit AS o
JOIN gaiadr4.gaia_source AS g ON g.source_id = o.source_id
WHERE o.semi_major_axis IS NOT NULL AND o.solution_type IN ({types})
  AND {where} AND g.phot_g_mean_mag < {max_g}
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["singles", "orbits"])
    p.add_argument("n", type=int)
    p.add_argument("out")
    p.add_argument("--ids", type=int, nargs=2, metavar=("LO", "HI"))
    p.add_argument("--types", default="Orbital")
    p.add_argument("--max-g", type=float, default=16.0)
    a = p.parse_args()
    kind, out = a.kind, a.out
    sign_in()
    types = ", ".join(f"'{t.strip()}'" for t in a.types.split(",") if t.strip().isidentifier())
    if a.ids:
        where = f"g.source_id BETWEEN {a.ids[0]} AND {a.ids[1]}"
    else:
        where = "g.random_index < " + ("300000" if kind == "singles" else "50000000")
    query = {"singles": SINGLES, "orbits": ORBITS}[kind].format(n=a.n, types=types, where=where, max_g=a.max_g)
    table = Gaia.launch_job_async(query).get_results()
    table.write(out, format="csv", overwrite=True)
    print(f"{len(table)} sources to {out}")
    if kind == "orbits":
        types, counts = __import__("numpy").unique(table["solution_type"], return_counts=True)
        for t, c in zip(types, counts):
            print(f"  {t}: {c}")


if __name__ == "__main__":
    main()
