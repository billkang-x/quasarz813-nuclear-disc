"""Zero-dimensional mass budget baseline for the z>8 quasar model."""
from __future__ import annotations
import csv
import itertools
import math
from pathlib import Path

H0 = 67.4
OM = 0.315
OL = 1.0 - OM
MPC_KM = 3.0856775814913673e19
SEC_YR = 365.25 * 24.0 * 3600.0
MSUN_G = 1.98847e33
C = 2.99792458e10
G = 6.67430e-8
PC = 3.0856775814913673e18
ROOT = Path(__file__).resolve().parent
ZOBS = 8.129
MLOW, MHIGH = 10.0**8.33, 10.0**8.89
LLOW, LHIGH = 0.12, 0.44
MTARGET = 10.0**8.56

def cosmic_age_myr(z):
    h0 = H0 / MPC_KM
    pref = 2.0 / (3.0 * h0 * math.sqrt(OL))
    x = math.sqrt(OL / OM) / (1.0 + z)**1.5
    return pref * math.asinh(x) / SEC_YR / 1.0e6

def mdot_edd_msun_myr(mbh, eps):
    ledd = 1.26e38 * mbh
    return ledd / (eps * C*C) / MSUN_G * SEC_YR * 1.0e6

def mdot_transport_msun_myr(alpha, sigma_kms):
    rate = 3.0 * alpha * (sigma_kms * 1.0e5)**3 / G
    return rate / MSUN_G * SEC_YR * 1.0e6

def t_transport_myr(radius_pc, alpha, sigma_kms, mbh):
    r = radius_pc * PC
    sigma = sigma_kms * 1.0e5
    omega = math.sqrt(G * mbh * MSUN_G / r**3)
    return 2.0 * r*r * omega / (3.0 * alpha * sigma*sigma) / SEC_YR / 1.0e6

def run_model(m_seed=2.0e5, z_seed=20.0, epsilon=0.10, alpha=0.10,
              sigma_km_s=31.0, radius_pc=10.0, mdot_ext_msun_yr=10.0,
              epsilon_ff=1.3e-3, eta_w=1.0, m_gas_initial=1.0e8,
              dt_myr=0.05):
    duration = cosmic_age_myr(ZOBS) - cosmic_age_myr(z_seed)
    mdot_ext = mdot_ext_msun_yr * 1.0e6
    mbh, gas, stars, wind, acc = m_seed, m_gas_initial, 0.0, 0.0, 0.0
    transport = mdot_transport_msun_myr(alpha, sigma_km_s)
    n = max(1, math.ceil(duration / dt_myr))
    dt = duration / n
    tff = 0.034

    def deriv(s):
        b, g, st, w, ac = s
        tacc = t_transport_myr(radius_pc, alpha, sigma_km_s, max(b, 1.0))
        supply_cap = g / max(tacc, 1e-12)
        bh_rate = max(0.0, min(mdot_edd_msun_myr(max(b, 1.0), epsilon), transport, supply_cap))
        star_rate = epsilon_ff * max(g, 0.0) / tff
        wind_rate = eta_w * star_rate
        return ((1.0 - epsilon) * bh_rate,
                mdot_ext - bh_rate - star_rate - wind_rate,
                star_rate, wind_rate, bh_rate)

    s = (mbh, gas, stars, wind, acc)
    for _ in range(n):
        k1 = deriv(s)
        k2 = deriv(tuple(s[i] + 0.5 * dt * k1[i] for i in range(5)))
        k3 = deriv(tuple(s[i] + 0.5 * dt * k2[i] for i in range(5)))
        k4 = deriv(tuple(s[i] + dt * k3[i] for i in range(5)))
        s = tuple(s[i] + dt * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) / 6.0 for i in range(5))
        s = (s[0], max(s[1], 0.0), s[2], s[3], s[4])
    mbh, gas, stars, wind, acc = s
    mdot_acc = deriv((mbh, gas, stars, wind, acc))[4]
    lbol = epsilon * mdot_acc * MSUN_G / SEC_YR / 1.0e6 * C*C
    lam = lbol / (1.26e38 * mbh)
    initial = m_seed + m_gas_initial
    final = mbh + gas + stars + wind + epsilon * acc
    closure = (initial + mdot_ext * duration - final) / (initial + mdot_ext * duration)
    return dict(z_seed=z_seed, duration_myr=duration, m_seed=m_seed, epsilon=epsilon,
                alpha=alpha, sigma_km_s=sigma_km_s, radius_pc=radius_pc,
                mdot_ext_msun_yr=mdot_ext_msun_yr, epsilon_ff=epsilon_ff,
                eta_w=eta_w, m_gas_initial=m_gas_initial,
                mdot_transport_msun_yr=transport/1.0e6,
                m_bh_final=mbh, lambda_edd_final=lam, l_bol_final_erg_s=lbol,
                m_gas_final=gas, m_star_formed=stars, m_wind_lost=wind,
                m_accreted_gas=acc, mdot_bh_final_msun_yr=mdot_acc / 1.0e6,
                mass_closure_fraction=closure,
                joint_ok=float(MLOW <= mbh <= MHIGH and LLOW <= lam <= LHIGH))

def grid():
    vals = dict(alpha=[0.03, 0.10, 0.30], sigma_km_s=[20., 31., 45., 60.],
                mdot_ext_msun_yr=[3., 5., 10., 20., 50.],
                epsilon_ff=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                eta_w=[0., 1., 3., 10.])
    keys = list(vals)
    return [dict(zip(keys, x)) for x in itertools.product(*(vals[k] for k in keys))]

def main():
    rows = [run_model()] + [run_model(**p) for p in grid()]
    out = ROOT / "model_baseline_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    feasible = [r for r in rows[1:] if r["joint_ok"] > 0.5]
    feasible.sort(key=lambda r: abs(math.log10(r["m_bh_final"]/MTARGET)) +
                  abs(math.log10(max(r["lambda_edd_final"], 1e-30)/0.26)))
    base = rows[0]
    lines = ["# 阶段 1 基准模型结果", "", "脚本：model_baseline.py", "",
             "## 基准结果", "",
             f"- 从 z=20 到 z={ZOBS} 的时间：{base['duration_myr']:.3f} Myr",
             f"- 黑洞质量：{base['m_bh_final']:.6g} M_sun",
             f"- Eddington 比：{base['lambda_edd_final']:.6g}",
             f"- bolometric luminosity：{base['l_bol_final_erg_s']:.6g} erg s^-1",
             f"- 恒星形成累计质量：{base['m_star_formed']:.6g} M_sun",
             f"- 外流累计质量：{base['m_wind_lost']:.6g} M_sun",
             f"- 最终气体储库：{base['m_gas_final']:.6g} M_sun",
             f"- 质量闭合相对误差：{base['mass_closure_fraction']:.3e}",
             "", "## 参数扫描", "",
             f"- 网格模型数：{len(rows)-1}",
             f"- 同时落入质量和 Eddington 比区间的模型数：{len(feasible)}", ""]
    if feasible:
        lines += ["| alpha | sigma | mdot_ext | epsilon_ff | eta_w | M_BH | lambda | M_star | M_wind |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in feasible[:10]:
            lines.append(f"| {r['alpha']:.3g} | {r['sigma_km_s']:.3g} | {r['mdot_ext_msun_yr']:.3g} | "
                         f"{r['epsilon_ff']:.3g} | {r['eta_w']:.3g} | {r['m_bh_final']:.4g} | "
                         f"{r['lambda_edd_final']:.4g} | {r['m_star_formed']:.4g} | {r['m_wind_lost']:.4g} |")
    else:
        lines += ["本轮网格没有同时满足两个观测区间的模型。"]
    lines += ["", "## 解释", "",
              "该计算只检验零维质量守恒。epsilon_ff、eta_w、t_ff 和输运率是闭合假设。下一步需要径向核盘，计算输运途中恒星形成和外流损失，再加入宽 H_beta 光度与视线可见性约束。"]
    (ROOT / "model_baseline_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)
    print("wrote", ROOT / "model_baseline_summary.md")
    print(f"baseline M_BH={base['m_bh_final']:.6g}, lambda={base['lambda_edd_final']:.6g}")
    print(f"jointly feasible={len(feasible)}/{len(rows)-1}")

if __name__ == "__main__":
    main()
