"""Our orbits against DR4's nss_two_body_orbit.

Usage:
  python -I -u scripts/compare_orbits.py OURS_CSV NSS_CSV [SOLUTION_TYPES]

For each source, the DR4 solution of the first listed type it has
(default: Orbital, AstroSpectroSB1, OrbitalAlternative). Differences are in
units of the two errors in quadrature, ours scaled by sqrt(reduced chi^2)
(the column "scaled") and as given ("formal"). Angles are compared modulo
360 (180 for the node); near face-on orbits only w + W is defined, so that
sum is shown as well. t_periastron is compared modulo the period, with
DR4's taken relative to J2016.0 and to J2017.5, to see which convention the
table uses.
"""
import csv
import math
import sys

ours_path, nss_path = sys.argv[1], sys.argv[2]
order = (sys.argv[3] if len(sys.argv) > 3 else "Orbital,AstroSpectroSB1,OrbitalAlternative").split(",")
ours = list(csv.DictReader(open(ours_path)))
nss = {}
for r in csv.DictReader(open(nss_path)):
    nss.setdefault(r["source_id"], []).append(r)

DAYS = 365.25
params = [
    ("period", "period", None),
    ("eccentricity", "eccentricity", None),
    ("semi_major_axis", "semi_major_axis", None),
    ("inclination", "inclination", None),
    ("arg_periastron", "arg_periastron", 360.0),
    ("pos_ascending_node", "pos_ascending_node", 180.0),
    ("parallax", "parallax", None),
    ("pmra", "pmra", None),
    ("pmdec", "pmdec", None),
]


def f(x):
    return float(x) if x not in ("", None) else math.nan


for o in ours:
    sols = nss.get(o["source_id"], [])
    ref = next((s for t in order for s in sols if s["solution_type"] == t), None)
    if ref is None:
        print(o["source_id"], "no DR4 orbit")
        continue
    scale = math.sqrt(max(f(o["reduced_chi2"]), 1.0))
    print(f"\n{o['source_id']} against DR4 {ref['solution_type']} (our reduced chi2 {f(o['reduced_chi2']):.2f}, {f(o['seconds']):.1f} s)")
    print(f"{'':>20} {'ours':>22} {'DR4':>22} {'formal':>7} {'scaled':>7}")
    for mine, theirs, wrap in params:
        a, ea = f(o[mine]), f(o[mine + "_error"])
        b, eb = f(ref[theirs]), f(ref.get(theirs + "_error"))
        d = a - b
        if wrap:
            d = (d + 0.5 * wrap) % wrap - 0.5 * wrap
        formal = d / math.hypot(ea, eb) if not math.isnan(eb) else math.nan
        scaled = d / math.hypot(ea * scale, eb) if not math.isnan(eb) else math.nan
        print(f"{mine:>20} {a:>13.5g} ± {ea:<7.2g} {b:>13.5g} ± {eb:<7.2g} {formal:>7.2f} {scaled:>7.2f}")
    s_ours = (f(o["arg_periastron"]) + f(o["pos_ascending_node"])) % 360
    s_dr4 = (f(ref["arg_periastron"]) + f(ref["pos_ascending_node"])) % 360
    print(f"{'w + W':>20} {s_ours:>13.5g} {'':9} {s_dr4:>13.5g}   difference {((s_ours - s_dr4 + 180) % 360 - 180):.2f} deg")
    p = f(o["period"])
    tp = f(o["t_periastron"])
    for label, epoch in [("J2016.0", 2016.0), ("J2017.5", 2017.5)]:
        mine = tp - (epoch - 2010.0) * DAYS
        d = (mine - f(ref["t_periastron"]) + 0.5 * p) % p - 0.5 * p
        print(f"{'t_periastron ' + label:>20} {mine % p:>13.5g} ± {f(o['t_periastron_error']):<7.2g} {f(ref['t_periastron']):>13.5g} ± {f(ref['t_periastron_error']):<7.2g} difference {d:.2f} d")
