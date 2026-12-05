"""Reproduce the legacy grid and test stellar gravity at fixed and varied parameters."""
import argparse
import csv
import itertools
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from chen_constraint import reference_parameters
from model_feedback import run_feedback, stellar_gravity

ROOT = Path(__file__).resolve().parent
TARGET = 10**46.08


def evaluate(case):
    fraction, scale, alpha, supply, eff, dt = case
    pars = reference_parameters()
    pars.update(stellar_retention=fraction, stellar_scale_pc=scale, alpha=alpha,
                mdot_ext_msun_yr=supply, epsilon_ff_max=eff, dt_myr=dt)
    model = run_feedback(**pars, return_profile=True)
    profile = model.pop("profile")
    radii = [p["radius_pc"] for p in profile]
    formed = [p["stars_formed_here_msun"] for p in profile]
    orbit, escape = stellar_gravity(formed, radii, fraction, scale)
    assert math.isclose(sum(formed), model["m_star_formed"], rel_tol=1e-10)
    assert abs(model["mass_closure_fraction"]) < 1e-8
    assert all(0 <= m <= e * (1+1e-12) for m, e in zip(orbit, escape))
    ratio = model["l_bol_final_erg_s"] / TARGET
    return dict(fraction=fraction, scale_pc=scale, dt_myr=dt,
                lbol_over_target=ratio, pass_all=bool(model["joint_ok"] and 0.8 <= ratio <= 1.2),
                stellar_force_mass_inner_msun=orbit[0], **model)


def thresholds():
    from scipy.optimize import brentq
    rows = []
    for dt in (.05,.025):
        for mode, interval in [("local_fraction",(.01,.10)),("plummer_pc",(2.,4.))]:
            def model_at(value):
                fraction, scale = (value,0.) if mode == "local_fraction" else (1.,value)
                return evaluate((fraction,scale,4.5,15.,.0005,dt))
            root = brentq(lambda v:model_at(v)["lbol_over_target"]-.8,*interval,xtol=1e-5)
            check = model_at(root)
            assert check["joint_ok"] and abs(check["lbol_over_target"]-.8) < 1.e-4
            rows.append(dict(boundary=mode,dt_myr=dt,value=root,lbol_over_target=check["lbol_over_target"],
                             m_bh_final=check["m_bh_final"],lambda_edd_final=check["lambda_edd_final"]))
    with (ROOT/"stellar_gravity_thresholds.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)

def main():
    # Recover both the force and the exterior constant potential of an isolated shell.
    assert stellar_gravity([0, 8, 0], [1, 2, 4], 1, 0) == ([0, 4, 8], [4, 8, 8])
    cases = set()
    for (fraction, scale), alpha, rate in itertools.product(
            [(0, 0), (0.1, 0), (0.5, 0), (1, 0), (1, 3), (1, 10), (1, 30)],
            [3, 3.5, 4, 4.5, 5], [10, 15, 20]):
        cases.add((fraction, scale, alpha, rate, 0.0005, 0.1))
    for fraction, scale in [(0, 0), (0.01, 0), (0.03, 0), (0.1, 0), (0.3, 0),
                            (0.5, 0), (1, 0), (1, 3), (1, 10), (1, 30)]:
        for dt in [0.1, 0.05, 0.025]:
            cases.add((fraction, scale, 4.5, 15, 0.0005, dt))
    for eff, alpha, rate in itertools.product([0.0001, 0.00025], [4, 4.5, 5], [10, 15, 20]):
        cases.add((1, 0, alpha, rate, eff, 0.05))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(evaluate, sorted(cases)))
    with (ROOT / "model_feedback_lbol_scan.csv").open() as f:
        archived = {(float(r["alpha"]), float(r["mdot_ext_msun_yr"])): r for r in csv.DictReader(f)}
    for r in rows:
        if r["fraction"] == 0 and r["dt_myr"] == 0.1:
            ref = archived[r["alpha"], r["mdot_ext_msun_yr"]]
            for key in ["m_bh_final", "l_bol_final_erg_s", "m_star_formed", "m_wind_lost"]:
                assert math.isclose(r[key], float(ref[key]), rel_tol=1e-9)
    with (ROOT / "stellar_gravity_grid.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("cases", len(rows), "passing", sum(r["pass_all"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds-only",action="store_true")
    if not parser.parse_args().thresholds_only:
        main()
    thresholds()
