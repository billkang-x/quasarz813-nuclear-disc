"""Independent global-torque closure for the z>8 nuclear-disc test.

The existing model converts an alpha-like stress into a local viscous time.
This file keeps the same ring bookkeeping, star-formation closure, wind
closure, and Eddington cap, but obtains the inward mass flux from a
dimensionless non-axisymmetric torque:

    Mdot_torque = f_torque * mu_d**2 * M_d(<r) * Omega

where mu_d is the enclosed disc-to-total mass ratio.  The result is a
transport stress test rather than a calibrated radiation-hydrodynamic model.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import model_baseline as base
from model_feedback import (
    N_RING, P_STAR_PER_MASS_KMS, ring_geometry,
    stellar_gravity,
)

ROOT = Path(__file__).resolve().parent
TARGET = 10**46.08


def _stable_linear_update(mass, source, sink_rate, dt):
    """Update a linear reservoir without cancellation at nearly zero sink."""
    if sink_rate <= 0.0:
        new_mass = mass + source * dt
        integral = 0.5 * (mass + new_mass) * dt
        return max(new_mass, 0.0), max(integral, 0.0)

    x = sink_rate * dt
    slope = source - sink_rate * mass
    if x < 1.0e-4:
        new_mass = mass + slope * dt - 0.5 * sink_rate * slope * dt**2
        new_mass += (sink_rate * sink_rate * slope) * dt**3 / 6.0
        integral = mass * dt + 0.5 * slope * dt**2
        integral -= sink_rate * slope * dt**3 / 6.0
        integral += sink_rate * sink_rate * slope * dt**4 / 24.0
        return max(new_mass, 0.0), max(integral, 0.0)

    one_minus_decay = -math.expm1(-x)
    decay = 1.0 - one_minus_decay
    new_mass = mass * decay + source * dt * (one_minus_decay / x)
    integral = mass * dt * (one_minus_decay / x)
    integral += source * dt * dt * ((x - one_minus_decay) / (x * x))
    return max(new_mass, 0.0), max(integral, 0.0)


def torque_closure(mass, mbh, sigma_floor_km_s=31.0, q_target=1.0,
                   epsilon_ff_max=0.0005, sigma_sf_km_s=100.0,
                   momentum_boost=0.03, eta_max=3.0, torque_efficiency=1.0,
                   stellar_field=None):
    """Return Q, free-fall, wind, and global-torque fluxes at each ring."""
    _, radii, _, areas = ring_geometry()
    cumulative = 0.0
    values = []
    for i, (mi, radius_pc, area) in enumerate(zip(mass, radii, areas)):
        radius = radius_pc * base.PC
        cumulative += max(mi, 0.0)
        gas_enclosed = 0.5 * cumulative
        orbit_star = stellar_field[0][i] if stellar_field else 0.0
        escape_star = stellar_field[1][i] if stellar_field else 0.0
        orbit_mass = max(mbh + gas_enclosed + orbit_star, 1.0)
        total_mass = max(orbit_mass, mbh + gas_enclosed + escape_star)
        omega = math.sqrt(base.G * orbit_mass * base.MSUN_G / radius**3)
        surface_density = max(mi, 0.0) * base.MSUN_G / area
        sigma_q = q_target * math.pi * base.G * surface_density / max(omega, 1e-40)
        sigma = max(sigma_floor_km_s * 1e5, sigma_q)
        h = sigma / max(omega, 1e-40)
        rho = surface_density / max(2.0 * h, 1e-40)
        ff_denominator = 32.0 * base.G * rho
        t_ff = (math.sqrt(3.0 * math.pi / ff_denominator)
                / base.SEC_YR / 1e6 if ff_denominator > 0 else 1e30)
        q_actual = sigma * omega / max(math.pi * base.G * surface_density, 1e-100)
        v_escape = math.sqrt(2.0 * base.G * total_mass * base.MSUN_G / radius) / 1e5
        epsilon_ff = epsilon_ff_max / (1.0 + (sigma / (sigma_sf_km_s * 1e5))**2)
        eta_wind = min(eta_max, momentum_boost * P_STAR_PER_MASS_KMS
                       / max(v_escape, 1e-9))
        disc_fraction = min(1.0, max(0.0, gas_enclosed / total_mass))
        mdot_torque = (torque_efficiency * disc_fraction**2 * gas_enclosed
                       * omega * base.SEC_YR * 1e6)
        mdot_cgs = mdot_torque * base.MSUN_G / (base.SEC_YR * 1e6)
        alpha_equiv = (mdot_cgs * base.G
                       / max(3.0 * sigma**3, 1e-100))
        values.append(dict(
            radius_pc=radius_pc, sigma_km_s=sigma / 1e5, q=q_actual,
            t_ff_myr=t_ff, epsilon_ff=epsilon_ff, eta_wind=eta_wind,
            v_escape_km_s=v_escape, mdot_torque_msun_myr=mdot_torque,
            alpha_equiv=alpha_equiv, disc_fraction=disc_fraction,
        ))
    return values


def run_global_torque(
    m_seed=2.0e5, z_seed=20.0, epsilon=0.10, sigma_floor_km_s=31.0,
    q_target=1.0, mdot_ext_msun_yr=15.0, epsilon_ff_max=0.0005,
    sigma_sf_km_s=100.0, momentum_boost=0.03, eta_max=3.0,
    m_gas_initial=1.0e8, supply_radius_pc=10.0, dt_myr=0.05,
    torque_efficiency=1.0, stellar_retention=1.0, stellar_scale_pc=10.0,
    return_profile=False,
):
    if not 0 <= stellar_retention <= 1 or stellar_scale_pc < 0:
        raise ValueError("invalid stellar distribution")
    duration = base.cosmic_age_myr(base.ZOBS) - base.cosmic_age_myr(z_seed)
    mass = [0.0] * N_RING
    stars = [0.0] * N_RING
    _, radii, _, _ = ring_geometry()
    supply_index = min(range(N_RING), key=lambda i: abs(radii[i] - supply_radius_pc))
    mass[supply_index] = m_gas_initial
    mbh = m_seed
    mstar = mwind = macc = pwind = 0.0
    t = 0.0
    steps = 0
    mdot_ext = mdot_ext_msun_yr * 1e6

    def field():
        if stellar_retention:
            return stellar_gravity(stars, radii, stellar_retention, stellar_scale_pc)
        return None

    while t < duration - 1e-12:
        local = torque_closure(
            mass, mbh, sigma_floor_km_s, q_target, epsilon_ff_max,
            sigma_sf_km_s, momentum_boost, eta_max, torque_efficiency, field(),
        )
        dt = min(dt_myr, duration - t)
        incoming = 0.0
        new_mass = [0.0] * N_RING
        transfers = [0.0] * N_RING
        stars_step = winds_step = momentum_step = 0.0
        for i in range(N_RING - 1, -1, -1):
            state = local[i]
            k_star = state["epsilon_ff"] / max(state["t_ff_myr"], 1e-30)
            k_wind = state["eta_wind"] * k_star
            torque_rate = state["mdot_torque_msun_myr"]
            k_transport = torque_rate / max(mass[i], 1.0e-30)
            source = incoming + (mdot_ext if i == supply_index else 0.0)
            if i > 0:
                k_total = k_star + k_wind + k_transport
                mnew, integral = _stable_linear_update(mass[i], source, k_total, dt)
                transferred_mass = k_transport * integral
                transferred_rate = transferred_mass / max(dt, 1e-30)
            else:
                k_local = k_star + k_wind
                # The innermost ring is the absorbing boundary.  Apply its
                # local star and wind sinks first, then cap the remaining
                # material at the Eddington rate.
                potential_bh, integral = _stable_linear_update(
                    mass[i], source, k_local, dt,
                )
                edd_rate = base.mdot_edd_msun_myr(max(mbh, 1.0), epsilon)
                transferred_mass = min(edd_rate * dt, potential_bh)
                mnew = max(potential_bh - transferred_mass, 0.0)
                transferred_rate = 0.0
            formed = k_star * integral
            wind = k_wind * integral
            new_mass[i] = max(mnew, 0.0)
            transfers[i] = transferred_mass
            stars[i] += formed
            stars_step += formed
            winds_step += wind
            momentum_step += wind * state["v_escape_km_s"]
            if i > 0:
                incoming = transferred_rate
        mass = new_mass
        mstar += stars_step
        mwind += winds_step
        pwind += momentum_step
        macc += transfers[0]
        mbh += (1-epsilon) * transfers[0]
        t += dt
        steps += 1

    local = torque_closure(
        mass, mbh, sigma_floor_km_s, q_target, epsilon_ff_max, sigma_sf_km_s,
        momentum_boost, eta_max, torque_efficiency, field(),
    )
    inner = local[0]
    potential = inner["mdot_torque_msun_myr"]
    mdot_bh = min(potential, base.mdot_edd_msun_myr(mbh, epsilon))
    lbol = epsilon * mdot_bh * base.MSUN_G / base.SEC_YR / 1e6 * base.C**2
    lam = lbol / (1.26e38 * mbh)
    supplied = m_seed + m_gas_initial + mdot_ext * duration
    final = mbh + sum(mass) + mstar + mwind + epsilon * macc
    closure = (supplied-final)/supplied
    result = dict(
        model="global_torque", torque_efficiency=torque_efficiency,
        m_seed=m_seed, z_seed=z_seed, duration_myr=duration, epsilon=epsilon,
        sigma_floor_km_s=sigma_floor_km_s, q_target=q_target,
        mdot_ext_msun_yr=mdot_ext_msun_yr, epsilon_ff_max=epsilon_ff_max,
        sigma_sf_km_s=sigma_sf_km_s, momentum_boost=momentum_boost,
        eta_max=eta_max, m_gas_initial=m_gas_initial,
        supply_radius_pc=supply_radius_pc, n_ring=N_RING, dt_myr=dt_myr,
        stellar_retention=stellar_retention, stellar_scale_pc=stellar_scale_pc,
        m_bh_final=mbh, lambda_edd_final=lam, l_bol_final_erg_s=lbol,
        mdot_bh_final_msun_yr=mdot_bh/1e6, m_gas_final=sum(mass),
        m_star_formed=mstar, m_wind_lost=mwind, m_accreted_gas=macc,
        wind_momentum_msun_km_s=pwind, sigma_min_km_s=min(x["sigma_km_s"] for x in local),
        sigma_max_km_s=max(x["sigma_km_s"] for x in local),
        q_min=min(x["q"] for x in local if x["q"] < 1e90),
        q_max=max(x["q"] for x in local if x["q"] < 1e90),
        alpha_equiv_min=min(x["alpha_equiv"] for x in local),
        alpha_equiv_max=max(x["alpha_equiv"] for x in local),
        disc_fraction_max=max(x["disc_fraction"] for x in local),
        mass_closure_fraction=closure, n_steps=steps,
        target_mass_ok=float(base.MLOW <= mbh <= base.MHIGH),
        target_lambda_ok=float(base.LLOW <= lam <= base.LHIGH),
        joint_ok=float(base.MLOW <= mbh <= base.MHIGH and base.LLOW <= lam <= base.LHIGH),
    )
    if return_profile:
        result["profile"] = [dict(**state, mass_msun=mi, stars_formed_here_msun=st)
                             for state, mi, st in zip(local, mass, stars)]
    return result


def main():
    pars = dict(mdot_ext_msun_yr=15.0, epsilon_ff_max=0.0005,
                supply_radius_pc=10.0, momentum_boost=0.03, eta_max=3.0,
                stellar_retention=1.0, stellar_scale_pc=10.0, dt_myr=0.05)
    result = run_global_torque(**pars)
    with (ROOT/"global_torque_fiducial.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result)); writer.writeheader(); writer.writerow(result)
    print("fiducial", result["m_bh_final"], result["lambda_edd_final"],
          result["l_bol_final_erg_s"]/TARGET, result["joint_ok"], result["mass_closure_fraction"])


if __name__ == "__main__":
    main()
