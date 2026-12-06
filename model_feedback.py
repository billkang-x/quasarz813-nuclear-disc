"""Stage-2 self-regulated radial nuclear-disc model.

This version replaces fixed turbulent speed, fixed star-formation efficiency, and
fixed wind loading with explicit local closures:
  * sigma is the larger of a floor and the value needed for Q >= q_target.
  * epsilon_ff is suppressed by turbulent support.
  * the stellar wind loading follows momentum injection divided by local escape
    speed.

The finite-volume update is semi-implicit in each ring. It treats transport,
star formation, and wind loss as linear sinks during one time step, so the
calculation remains stable when the innermost transport time is short.
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import model_baseline as base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "model_feedback_results.csv"
SUMMARY = ROOT / "model_feedback_summary.md"

G = base.G
MSUN_G = base.MSUN_G
SEC_YR = base.SEC_YR
PC = base.PC
C = base.C
N_RING = 30
R_IN_PC = 0.1
R_OUT_PC = 100.0
P_STAR_PER_MASS_KMS = 3000.0


def ring_geometry(n_ring=N_RING, r_in_pc=R_IN_PC, r_out_pc=R_OUT_PC):
    edges = [r_in_pc * (r_out_pc / r_in_pc) ** (i / n_ring)
             for i in range(n_ring + 1)]
    centers = [math.sqrt(edges[i] * edges[i + 1]) for i in range(n_ring)]
    widths = [edges[i + 1] - edges[i] for i in range(n_ring)]
    areas = [2.0 * math.pi * r * dr * PC**2
             for r, dr in zip(centers, widths)]
    return edges, centers, widths, areas


@lru_cache(maxsize=8)
def _closure_geometry(n):
    return ring_geometry(n)


def stellar_gravity(stars, radii, fraction, scale_pc):
    """Spherical monopole. Return effective stellar masses for r dPhi/dr and -Phi."""
    if scale_pc > 0:
        total = sum(stars) * fraction
        distance = [math.hypot(r, scale_pc) for r in radii]
        return ([total * (r / d)**3 for r, d in zip(radii, distance)],
                [total * r / d for r, d in zip(radii, distance)])
    # Half of the local shell contributes to the force. Its entire potential
    # contributes to escape, as do all shells exterior to the evaluation radius.
    orbit, escape = [], [0.0] * len(radii)
    interior = 0.0
    for formed in stars:
        orbit.append(interior + 0.5 * fraction * formed)
        interior += fraction * formed
    exterior_potential = 0.0
    for i in reversed(range(len(radii))):
        shell = fraction * stars[i]
        escape[i] = orbit[i] + 0.5 * shell + radii[i] * exterior_potential
        exterior_potential += shell / radii[i]
    return orbit, escape


def local_closure(mass, mbh, sigma_floor_km_s, q_target, alpha,
                  epsilon_ff_max, sigma_sf_km_s, momentum_boost,
                  eta_max, stellar_field=None):
    """Return local timescales and state-dependent closure quantities."""
    edges, radii, widths, areas = _closure_geometry(len(mass))
    cumulative = 0.0
    values = []
    for i, (mi, radius_pc, area) in enumerate(zip(mass, radii, areas)):
        radius = radius_pc * PC
        cumulative += max(mi, 0.0)
        enclosed = max(mbh + 0.5 * cumulative, 1.0)
        orbit_mass = enclosed + (stellar_field[0][i] if stellar_field else 0.0)
        escape_mass = enclosed + (stellar_field[1][i] if stellar_field else 0.0)
        omega = math.sqrt(G * orbit_mass * MSUN_G / radius**3)
        surface_density = max(mi, 0.0) * MSUN_G / area
        sigma_q = q_target * math.pi * G * surface_density / max(omega, 1e-40)
        sigma = max(sigma_floor_km_s * 1e5, sigma_q)
        sigma = min(sigma, 1000.0 * 1e5)
        h = sigma / max(omega, 1e-40)
        rho = surface_density / max(2.0 * h, 1e-40)
        t_ff = (math.sqrt(3.0 * math.pi / (32.0 * G * rho)) / SEC_YR / 1e6
                if rho > 0.0 else 1.0e30)
        t_transport = 2.0 * radius**2 * omega / (3.0 * alpha * sigma**2)
        t_transport /= SEC_YR * 1e6
        q_actual = sigma * omega / max(math.pi * G * surface_density, 1e-100)
        v_escape = math.sqrt(2.0 * G * escape_mass * MSUN_G / radius) / 1e5
        epsilon_ff = epsilon_ff_max / (1.0 + (sigma / (sigma_sf_km_s * 1e5))**2)
        eta_wind = min(eta_max, momentum_boost * P_STAR_PER_MASS_KMS / max(v_escape, 1e-9))
        values.append(dict(
            radius_pc=radius_pc, sigma_km_s=sigma / 1e5, q=q_actual,
            t_ff_myr=t_ff, t_transport_myr=t_transport,
            epsilon_ff=epsilon_ff, eta_wind=eta_wind,
            v_escape_km_s=v_escape,
        ))
    return values


def _apply_stability_law(states, law, threshold):
    if law == "baseline":
        return
    for state in states:
        if law == "smooth":
            state["epsilon_ff"] /= 1.0 + (state["q"]/threshold)**2
        elif state["q"] > threshold:
            state["epsilon_ff"] = 0.0


def _linear_update(mass, source, sink_rate, dt):
    """Exact update for dm/dt = source - sink_rate*m with constant coefficients."""
    if sink_rate <= 0.0:
        new_mass = mass + source * dt
        integral = 0.5 * (mass + new_mass) * dt
        return max(new_mass, 0.0), integral
    equilibrium = source / sink_rate
    decay = math.exp(-sink_rate * dt)
    new_mass = equilibrium + (mass - equilibrium) * decay
    integral = (mass - new_mass + source * dt) / sink_rate
    return max(new_mass, 0.0), max(integral, 0.0)


def _raw_linear_update(mass, source, sink_rate, dt):
    """Exact update without clipping, used when the BH sink is capped."""
    if sink_rate <= 0.0:
        new_mass = mass + source * dt
        integral = 0.5 * (mass + new_mass) * dt
        return new_mass, integral
    equilibrium = source / sink_rate
    decay = math.exp(-sink_rate * dt)
    new_mass = equilibrium + (mass - equilibrium) * decay
    integral = (mass - new_mass + source * dt) / sink_rate
    return new_mass, integral


def run_feedback(
    m_seed=2.0e5,
    z_seed=20.0,
    epsilon=0.10,
    alpha=0.30,
    sigma_floor_km_s=31.0,
    q_target=1.0,
    mdot_ext_msun_yr=30.0,
    epsilon_ff_max=0.02,
    sigma_sf_km_s=100.0,
    momentum_boost=0.10,
    eta_max=30.0,
    m_gas_initial=1.0e8,
    supply_radius_pc=R_OUT_PC,
    return_profile=False,
    dt_myr=0.05,
    stellar_retention=0.0,
    stellar_scale_pc=0.0,
    n_ring=N_RING, q_law="baseline", q_crit=2.0, supply_history="constant", return_history=False,
):
    if not 0 <= stellar_retention <= 1 or stellar_scale_pc < 0:
        raise ValueError("invalid stellar retention or Plummer scale")
    duration = base.cosmic_age_myr(base.ZOBS) - base.cosmic_age_myr(z_seed)
    if n_ring < N_RING or n_ring % N_RING:
        raise ValueError("use an integer refinement of the reference grid")
    if q_law not in ("baseline", "smooth", "hard") or q_crit <= 0:
        raise ValueError("invalid stability law")
    if supply_history not in ("constant", "rising"):
        raise ValueError("invalid supply history")
    # Preserve the reference annulus and distribute its gas uniformly in log r.
    _, reference_r, reference_dr, _ = ring_geometry()
    supply_index = min(range(N_RING), key=lambda i: abs(reference_r[i]-supply_radius_pc))
    _, radii, _, _ = ring_geometry(n_ring)
    refinement = n_ring // N_RING
    weights = [float(i // refinement == supply_index) / refinement for i in range(n_ring)]
    mass = [w * m_gas_initial for w in weights]
    stars = [0.0] * n_ring
    high_q_stars = 0.0
    history = []
    next_sample = 5.0
    # Hold the continuum flux coefficient alpha * dr/r at its reference value.
    width_ratio = 2.0 * math.sinh(math.log(R_OUT_PC/R_IN_PC)/(2*n_ring))
    ring_alpha = alpha * (reference_dr[0]/reference_r[0]) / width_ratio
    mbh = m_seed
    mstar = 0.0
    mwind = 0.0
    macc = 0.0
    pwind = 0.0
    t = 0.0
    mdot_ext = mdot_ext_msun_yr * 1.0e6
    steps = 0
    def current_field():
        if stellar_retention:
            return stellar_gravity(stars, radii, stellar_retention, stellar_scale_pc)
        return None

    while t < duration - 1e-12:
        local = local_closure(
            mass, mbh, sigma_floor_km_s, q_target, ring_alpha,
            epsilon_ff_max, sigma_sf_km_s, momentum_boost, eta_max, current_field(),
        )
        _apply_stability_law(local, q_law, q_crit)
        dt = min(dt_myr, duration - t)
        step_supply = mdot_ext
        if supply_history == "rising":
            step_supply *= 2.0 * (t + dt/2) / duration
        incoming = 0.0
        new_mass = [0.0] * n_ring
        transfers = [0.0] * n_ring
        stars_step = 0.0
        winds_step = 0.0
        momentum_step = 0.0

        for i in range(n_ring - 1, -1, -1):
            state = local[i]
            k_star = state["epsilon_ff"] / max(state["t_ff_myr"], 1e-30)
            k_wind = state["eta_wind"] * k_star
            k_transport = 1.0 / max(state["t_transport_myr"], 1e-30)
            source = incoming + step_supply * weights[i]

            if i > 0:
                k_total = k_star + k_wind + k_transport
                mnew, integral = _linear_update(mass[i], source, k_total, dt)
                transferred_mass = k_transport * integral
                transferred_rate = transferred_mass / max(dt, 1e-30)
                formed = k_star * integral
                wind = k_wind * integral
            else:
                # First calculate the uncapped solution. If transport would
                # exceed the Eddington gas rate, solve with a constant capped
                # black-hole sink and retain the excess in ring zero.
                k_local = k_star + k_wind
                k_all = k_local + k_transport
                m_all, integral_all = _linear_update(mass[i], source, k_all, dt)
                potential_bh = k_transport * integral_all
                edd_rate = base.mdot_edd_msun_myr(max(mbh, 1.0), epsilon)
                bh_rate = min(potential_bh / max(dt, 1e-30), edd_rate)
                if potential_bh <= edd_rate * dt:
                    mnew = m_all
                    integral = integral_all
                    transferred_mass = potential_bh
                    formed = k_star * integral
                    wind = k_wind * integral
                else:
                    source_eff = source - edd_rate
                    raw_mass, raw_integral = _raw_linear_update(
                        mass[i], source_eff, k_local, dt
                    )
                    if raw_mass >= 0.0:
                        bh_rate = edd_rate
                        mnew = raw_mass
                        integral = raw_integral
                    else:
                        decay = math.exp(-k_local * dt)
                        required_rate = source + k_local * mass[i] * decay / max(1.0 - decay, 1e-30)
                        bh_rate = min(edd_rate, max(required_rate, 0.0))
                        raw_mass, raw_integral = _raw_linear_update(
                            mass[i], source - bh_rate, k_local, dt
                        )
                        mnew = max(raw_mass, 0.0)
                        integral = max(raw_integral, 0.0)
                    formed = k_star * integral
                    wind = k_wind * integral
                    transferred_mass = bh_rate * dt

            new_mass[i] = mnew
            transfers[i] = transferred_mass
            stars_step += formed
            stars[i] += formed
            if state["q"] > q_crit:
                high_q_stars += formed
            winds_step += wind
            momentum_step += wind * state["v_escape_km_s"] * 1.0e0
            if i > 0:
                incoming = transferred_rate

        mass = new_mass
        mstar += stars_step
        mwind += winds_step
        pwind += momentum_step
        macc += transfers[0]
        mbh += (1.0 - epsilon) * transfers[0]
        t += dt
        steps += 1
        if return_history and (t >= next_sample-1e-8 or t >= duration-1e-10):
            history.append(dict(time_myr=t, bh_mass=mbh, stars=mstar,
                                high_q_stars=high_q_stars))
            next_sample += 5.0

    local = local_closure(
        mass, mbh, sigma_floor_km_s, q_target, ring_alpha,
        epsilon_ff_max, sigma_sf_km_s, momentum_boost, eta_max, current_field(),
    )
    _apply_stability_law(local, q_law, q_crit)
    inner = local[0]
    occupied = [state for state, mi in zip(local, mass) if mi > 1.0]
    diagnostic_local = occupied or local
    potential_final = mass[0] / max(inner["t_transport_myr"], 1e-30)
    mdot_bh_final = min(potential_final, base.mdot_edd_msun_myr(mbh, epsilon))
    lbol = epsilon * mdot_bh_final * MSUN_G / SEC_YR / 1.0e6 * C**2
    lambda_edd = lbol / (1.26e38 * mbh)
    initial = m_seed + m_gas_initial
    final = mbh + sum(mass) + mstar + mwind + epsilon * macc
    supplied = initial + mdot_ext * duration
    closure = (supplied - final) / supplied
    result = dict(
        m_seed=m_seed, z_seed=z_seed, z_obs=base.ZOBS, duration_myr=duration,
        epsilon=epsilon, alpha=alpha, sigma_floor_km_s=sigma_floor_km_s,
        q_target=q_target, mdot_ext_msun_yr=mdot_ext_msun_yr,
        epsilon_ff_max=epsilon_ff_max, sigma_sf_km_s=sigma_sf_km_s,
        momentum_boost=momentum_boost, eta_max=eta_max,
        m_gas_initial=m_gas_initial, supply_radius_pc=supply_radius_pc, n_ring=n_ring,
        m_bh_final=mbh, lambda_edd_final=lambda_edd,
        l_bol_final_erg_s=lbol, mdot_bh_final_msun_yr=mdot_bh_final/1e6,
        m_gas_final=sum(mass), m_star_formed=mstar, m_wind_lost=mwind,
        m_accreted_gas=macc, wind_momentum_msun_km_s=pwind,
        sigma_min_km_s=min(x["sigma_km_s"] for x in local),
        sigma_max_km_s=max(x["sigma_km_s"] for x in local),
        q_min=min(x["q"] for x in diagnostic_local), q_max=max(x["q"] for x in diagnostic_local),
        epsilon_ff_min=min(x["epsilon_ff"] for x in local),
        epsilon_ff_max_final=max(x["epsilon_ff"] for x in local),
        eta_wind_min=min(x["eta_wind"] for x in local),
        eta_wind_max=max(x["eta_wind"] for x in local),
        t_transport_inner_myr=inner["t_transport_myr"],
        mass_closure_fraction=closure, n_steps=steps,
        target_mass_ok=float(base.MLOW <= mbh <= base.MHIGH),
        target_lambda_ok=float(base.LLOW <= lambda_edd <= base.LHIGH),
        joint_ok=float(base.MLOW <= mbh <= base.MHIGH and base.LLOW <= lambda_edd <= base.LHIGH),
    )
    if return_history:
        result["history"] = history
    if return_profile:
        result["stars_above_qcrit_msun"] = high_q_stars
        result["profile"] = [
            dict(
                radius_pc=state["radius_pc"],
                mass_msun=mi,
                stars_formed_here_msun=formed_here,
                sigma_km_s=state["sigma_km_s"],
                q=state["q"],
                t_ff_myr=state["t_ff_myr"],
                t_transport_myr=state["t_transport_myr"],
                epsilon_ff=state["epsilon_ff"],
                eta_wind=state["eta_wind"],
                v_escape_km_s=state["v_escape_km_s"],
            )
            for state, mi, formed_here in zip(local, mass, stars)
        ]
    return result


def main():
    result = run_feedback()
    with RESULTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    lines = [
        "# 阶段 2 自调节径向核盘基线结果",
        "",
        "脚本：model_feedback.py",
        "",
        "## 闭合关系",
        "",
        "- sigma 由 Q>=q_target 与速度弥散下限共同决定。",
        "- epsilon_ff=epsilon_ff_max/[1+(sigma/sigma_sf)^2]。",
        "- eta_w=min(eta_max, momentum_boost*3000 km s^-1/v_escape)。",
        "- 每个环采用半隐式质量更新，避免高输运参数导致显式积分步长趋于零。",
        "",
        "## 结果",
        "",
        f"- 最终黑洞质量：{result['m_bh_final']:.6g} M_sun。",
        f"- 最终 Eddington 比：{result['lambda_edd_final']:.6g}。",
        f"- 最终 bolometric luminosity：{result['l_bol_final_erg_s']:.6g} erg s^-1。",
        f"- 黑洞最终瞬时吸积率：{result['mdot_bh_final_msun_yr']:.6g} M_sun yr^-1。",
        f"- 恒星形成累计质量：{result['m_star_formed']:.6g} M_sun。",
        f"- 外流累计质量：{result['m_wind_lost']:.6g} M_sun。",
        f"- 最终核盘气体：{result['m_gas_final']:.6g} M_sun。",
        f"- sigma 范围：{result['sigma_min_km_s']:.6g}--{result['sigma_max_km_s']:.6g} km s^-1。",
        f"- Q 范围：{result['q_min']:.6g}--{result['q_max']:.6g}。",
        f"- epsilon_ff 最终范围：{result['epsilon_ff_min']:.6g}--{result['epsilon_ff_max_final']:.6g}。",
        f"- eta_w 最终范围：{result['eta_wind_min']:.6g}--{result['eta_wind_max']:.6g}。",
        f"- 质量闭合相对误差：{result['mass_closure_fraction']:.3e}。",
        f"- 半隐式步数：{result['n_steps']}。",
        f"- 同时落入目标质量和 Eddington 比区间：{bool(result['joint_ok'])}。",
        "",
        "## 解释",
        "",
        "这一步仍然是核盘闭合关系的探索模型。Q 自调节、恒星形成抑制和动量驱动外流都需要在辐射流体或高分辨率核盘模拟中标定。下一步应把代表性解与 H_beta 光度、BLR 几何和有限驻留约束连接起来。",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS}")
    print(f"wrote {SUMMARY}")
    print(f"feedback M_BH={result['m_bh_final']:.6g}, lambda={result['lambda_edd_final']:.6g}")
    print(f"stellar={result['m_star_formed']:.6g}, wind={result['m_wind_lost']:.6g}, closure={result['mass_closure_fraction']:.3e}")
    print(f"sigma={result['sigma_min_km_s']:.3g}--{result['sigma_max_km_s']:.3g}, eps_ff={result['epsilon_ff_min']:.3g}--{result['epsilon_ff_max_final']:.3g}")
    print(f"joint={bool(result['joint_ok'])}")


if __name__ == "__main__":
    main()
