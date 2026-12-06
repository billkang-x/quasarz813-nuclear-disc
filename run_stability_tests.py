"""Paired stellar geometry, stability, radial resolution and supply-history tests."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from chen_constraint import reference_parameters
from model_feedback import run_feedback

ROOT = Path(__file__).resolve().parent
L_OBS = 10**46.08


def calculate(case):
    n, dt, history, law, scale = case
    params = reference_parameters()
    params.update(n_ring=n, dt_myr=dt, stellar_retention=1, stellar_scale_pc=scale,
                  q_law=law, supply_history=history, return_profile=True)
    track = n == 30 and dt == .025 and history == "constant"
    run = run_feedback(**params, return_history=track)
    if abs(run["mass_closure_fraction"]) > 1e-8:
        raise ArithmeticError(f"mass budget failed for {case}")
    summary = dict(n_ring=n, dt_myr=dt, history=history, law=law, scale_pc=scale,
                   mass=run["m_bh_final"], luminosity_ratio=run["l_bol_final_erg_s"]/L_OBS,
                   lambda_edd=run["lambda_edd_final"], stars=run["m_star_formed"],
                   wind=run["m_wind_lost"], gas=run["m_gas_final"],
                   high_q_fraction=run["stars_above_qcrit_msun"]/run["m_star_formed"],
                   closure=run["mass_closure_fraction"])
    profile = []
    for row in run["profile"]:
        if row["mass_msun"] <= 1:
            continue
        profile.append(dict(n_ring=n, dt_myr=dt, history=history, law=law, scale_pc=scale,
                            r_pc=row["radius_pc"], q=row["q"],
                            flux=row["mass_msun"]/row["t_transport_myr"]/1e6))
    times = [dict(law=law, scale_pc=scale, **x) for x in run.get("history", [])]
    return summary, profile, times


def export(name, rows):
    with (ROOT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    cases = set(product((30,60,120,240), (.025,), ("constant",),
                        ("baseline","smooth","hard"), (0,10)))
    cases.update(product((30,), (.05,.025), ("constant","rising"),
                         ("baseline","smooth","hard"), (0,10)))
    cases.update(product((120,), (.0125,), ("constant",),
                         ("baseline","smooth","hard"), (0,10)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(calculate, sorted(cases)))
    export("stability_tests.csv", [row for row, _, _ in results])
    export("stability_profiles.csv", [item for _, profile, _ in results for item in profile])
    export("stability_history.csv", [item for _, _, times in results for item in times])


if __name__ == "__main__":
    main()
