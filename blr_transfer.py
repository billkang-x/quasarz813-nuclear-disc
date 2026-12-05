"""Photon budget and foreground transfer for the J1504+6252 growth solution."""
import csv
import itertools
import math
from pathlib import Path

import numpy as np

from chen_constraint import reference_parameters
from model_feedback import run_feedback
from model_baseline import C, G, MSUN_G

ROOT = Path(__file__).resolve().parent
EV = 1.602176634e-12
H = 6.62607015e-27
K = 1.380649e-16
SIGMA_SB = 5.670374419e-5
E_BETA = H * C / (4861.33e-8)
Y_BETA = 0.12
R0 = 3.1
Q_DUST = 0.70  # tau(H-alpha)/tau(H-beta)
SIGMA_BETA = 5.0e-22  # fiducial dust optical depth per H, cm^2
SIGMA_2KEV = 3.0e-23  # illustrative effective cross section per H, cm^2


def disc_continuum(mass, luminosity, efficiency, color_factor, bins=480):
    """Return nu L_nu(E/eV) for both faces of the growth model's thin disk."""
    gm = G * mass * MSUN_G
    mdot = luminosity / (efficiency * C**2)
    rin = gm / (2 * efficiency * C**2)
    edges = np.linspace(0, np.log(1.0e5), bins + 1)
    radius = rin * np.exp(0.5 * (edges[1:] + edges[:-1]))
    area_weight = radius**2 * np.diff(edges)
    flux = 3 * gm * mdot / (8 * np.pi * radius**3) * (1 - np.sqrt(rin / radius))
    teff = (flux / SIGMA_SB)**0.25

    def nu_lnu(energy_ev):
        nu = np.atleast_1d(energy_ev) * EV / H
        x = H * nu[:, None] / (K * teff[None, :] * color_factor)
        occupation = np.exp(-x) / (-np.expm1(-x))
        return (8 * np.pi**2 * H / (C**2 * color_factor**4)
                * nu**4 * (occupation @ area_weight))

    return nu_lnu


def disc_spectrum(mass, luminosity, efficiency, color_factor, bins=480):
    nu_lnu = disc_continuum(mass, luminosity, efficiency, color_factor, bins)

    def band(low, high):
        log_edges = np.linspace(np.log(low), np.log(high), bins + 1)
        energy = np.exp(0.5 * (log_edges[1:] + log_edges[:-1]))
        power = nu_lnu(energy) * np.diff(log_edges)
        return power.sum(), (power / (energy * EV)).sum()

    ion_power, qh = band(13.6, 2000)
    total, _ = band(1e-4, 2000)
    optical, uv = nu_lnu(H * C / (np.array([5100., 3000.]) * 1e-8 * EV))
    return dict(qh_s=qh, ion_fraction=ion_power / luminosity,
                mean_ev=ion_power / (qh * EV), bolometric_check=total / luminosity,
                log_l5100=np.log10(optical), log_l3000=np.log10(uv))


def transfer(mean_clouds, tau_per_cloud):
    """Poisson average over projected emitting area or an ensemble of epochs."""
    return math.exp(mean_clouds * math.expm1(-tau_per_cloud))


def dust_tmax(decrement, intrinsic_ratio=R0, q=Q_DUST):
    return min(1.0, (intrinsic_ratio / decrement)**(1.0 / (1.0 - q)))


def write_rows(filename, rows):
    with (ROOT / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (ROOT / "observational_constraints.csv").open(encoding="utf-8") as handle:
        obs = {row["name"]: row["value"] for row in csv.DictReader(handle)}
    line = 10**float(obs["log_l_hbeta_blr"])
    pars = reference_parameters()
    model = run_feedback(**pars)
    lbol = model["l_bol_final_erg_s"]
    mass = model["m_bh_final"]
    eta = model["epsilon"]
    spectra = []
    for fcol in [1.0, 1.7, 2.4]:
        sed = disc_spectrum(mass, lbol, eta, fcol)
        assert abs(sed["bolometric_check"] - 1) < 0.001
        spectra.append(dict(model="disc", color_factor=fcol, **sed))
    for fion, mean in [(0.3, 30.), (0.5, 25.), (1., 13.6)]:
        spectra.append(dict(model="energy_ceiling" if fion == 1 else "parametric",
                            color_factor="", qh_s=fion*lbol/(mean*EV),
                            ion_fraction=fion, mean_ev=mean, bolometric_check="",
                            log_l5100="", log_l3000=""))
    for sed in spectra:
        product = line / (Y_BETA * E_BETA * sed["qh_s"])
        sed.update(cover_times_tbeta=product,
                   max_decrement_dust=R0*product**(Q_DUST-1) if product <= 1 else "",
                   lbol_erg_s=lbol, m_bh_msun=mass, beta_yield=Y_BETA)
        for band in (3000, 5100):
            inferred_cos = ""
            if sed["model"] == "disc":
                log_lobs = float(obs[f"log_lambda_l_lambda_{band}"])
                inferred_cos = 10**(log_lobs - sed[f"log_l{band}"]) / 2
            sed[f"cos_i_from_{band}"] = inferred_cos
    write_rows("blr_photon_budget.csv", spectra)

    bounds = []
    for sed, q, ratio0, target in itertools.product(
        spectra, [0.6, 0.7, 0.8], [3.1, 3.5, 5.0], [7., 8.]
    ):
        ceiling = dust_tmax(target, ratio0, q)
        p = sed["cover_times_tbeta"]
        bounds.append(dict(model=sed["model"], color_factor=sed["color_factor"],
                           ion_fraction=sed["ion_fraction"], mean_ev=sed["mean_ev"],
                           q_dust=q, ratio0=ratio0, target_decrement=target,
                           tbeta_ceiling=ceiling, minimum_yield=Y_BETA*p/ceiling,
                           maximum_decrement_at_reference_yield=ratio0*p**(q-1),
                           minimum_intrinsic_ratio_at_reference_yield=target*p**(1-q),
                           feasible_at_reference_yield=p <= ceiling))
    write_rows("blr_balmer_bounds.csv", bounds)

    rows = []
    for sed in spectra[:3]:
        for n_blr, n_x, column, dust, delta_ox in itertools.product(
            [0., 0.3, 1., 3.], [0., 1., 3.], [1e22, 3e22, 1e23],
            [0., 0.01, 0.1, 1.], [0., -0.1, -0.2]
        ):
            tau_beta = SIGMA_BETA * dust * column
            tb = transfer(n_blr, tau_beta)
            ta = transfer(n_blr, Q_DUST * tau_beta)
            tx = transfer(n_x, SIGMA_2KEV * column)
            cover = sed["cover_times_tbeta"] / tb
            ratio = R0 * ta / tb
            assert tb <= dust_tmax(ratio) + 1e-12
            rows.append(dict(color_factor=sed["color_factor"], mean_clouds_blr=n_blr,
                             mean_clouds_x=n_x, nh_per_cloud_cm2=column, dust_scale=dust,
                             tbeta=tb, halpha_hbeta=ratio, required_cover=cover,
                             hbeta_feasible=cover <= 1., delta_alphaox_intrinsic=delta_ox,
                             t_rest_2kev=tx, log10_l2_intrinsic_over_expected=delta_ox/0.3838,
                             log10_l2_transmitted_over_expected=delta_ox/0.3838+math.log10(tx)))
    write_rows("blr_cloud_transfer.csv", rows)
    print(mass, lbol, model["m_star_formed"], model["m_wind_lost"], model["mass_closure_fraction"])
    print("Intrinsic case-B photon floor", line / (Y_BETA * E_BETA))
    print("Dust-only transmission ceilings for D=7,8", [dust_tmax(d) for d in (7,8)])
    for sed in spectra:
        print(sed)


if __name__ == "__main__":
    main()
