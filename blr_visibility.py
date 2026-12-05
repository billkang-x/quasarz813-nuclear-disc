"""Toy BLR and polar-wind visibility check for the fiducial stage-2 solution."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import model_baseline as base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "blr_visibility_results.csv"
SUMMARY = ROOT / "blr_visibility_summary.md"

M_BH = 3.610775e8
L_BOL = 7.78519e45
L5100 = 10.0 ** 45.30
L_HBETA = 10.0 ** 43.52
FWHM = 3160.0
# A line-width virial factor near unity is appropriate for an FWHM-based
# radius comparison. The single-epoch mass calibration absorbs its own
# empirical geometry factor, so this is only a consistency check.
F_VIR = 1.0
WIND_TOTAL = 9.29900e8
DURATION_MYR = 445.3932254
M_DOT_WIND = WIND_TOTAL / (DURATION_MYR * 1.0e6)
MU = 1.4
M_P = 1.67262192369e-24
SIGMA_T = 6.6524587321e-25
PC = base.PC


def lightday_to_cm(days: float) -> float:
    return days * 86400.0 * 2.99792458e10


def main():
    radius_vir_cm = base.G * M_BH * base.MSUN_G / (F_VIR * (FWHM * 1.0e5) ** 2)
    radius_vir_pc = radius_vir_cm / PC
    radius_rl_ld = 10.0 ** (1.527 + 0.533 * math.log10(L5100 / 1.0e44))
    radius_rl_pc = lightday_to_cm(radius_rl_ld) / PC
    radius_sub_pc = 0.4 * math.sqrt(L_BOL / 1.0e46)
    line_ratio = L_HBETA / L5100
    mdot_edd = base.mdot_edd_msun_myr(M_BH, 0.1) / 1.0e6

    rows = []
    for v_wind in [300.0, 1000.0, 3000.0]:
        for polar_fraction in [0.01, 0.03, 0.10]:
            r_wind_pc = 10.0
            mdot_polar_g_s = M_DOT_WIND * polar_fraction * base.MSUN_G / base.SEC_YR
            column = mdot_polar_g_s / (4.0 * math.pi * r_wind_pc * PC * (v_wind * 1.0e5) * MU * M_P)
            rows.append(dict(
                wind_speed_km_s=v_wind,
                polar_mass_fraction=polar_fraction,
                mdot_wind_avg_msun_yr=M_DOT_WIND,
                n_h_cm2=column,
                tau_thomson=column * SIGMA_T,
                broad_line_clear=column < 1.0e22,
            ))

    with RESULTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# BLR 和极向外流可见性第一版检查",
        "",
        "这里采用阶段 2 的代表性核盘解，并把 BLR 几何与外流遮蔽分开作为一个透明的数量级估算。",
        "",
        "## BLR 约束",
        "",
        f"- 黑洞质量：{M_BH:.6g} M_sun。",
        f"- 5100 Å 连续谱光度：{L5100:.6g} erg s^-1。",
        f"- H_beta 宽线光度：{L_HBETA:.6g} erg s^-1。",
        f"- L_Hbeta/(lambda L_lambda,5100)：{line_ratio:.6g}。",
        f"- 由 FWHM 和 f_vir={F_VIR:g} 得到的 BLR 半径：{radius_vir_pc:.4g} pc。",
        f"- Bentz 型 R-L 关系给出的半径：{radius_rl_pc:.4g} pc。",
        f"- 尘埃升华半径的数量级：{radius_sub_pc:.4g} pc。",
        f"- 末期 Eddington 吸积率基准：{mdot_edd:.4g} M_sun yr^-1。",
        "",
        "两个独立 BLR 半径估计处在同一数量级，且 BLR 位于尘埃升华半径内。这允许宽线区本身保持无尘，同时仍需检查更外层风是否遮挡视线。",
        "",
        "## 极向视线的风柱密度",
        "",
        f"阶段 2 代表性解的时间平均外流率约为 {M_DOT_WIND:.4g} M_sun yr^-1。假设外流从 10 pc 发射，并把只有一部分质量进入极向通道的比例记为 f_polar。结果见 `blr_visibility_results.csv`。",
        "",
        "| v_wind (km s^-1) | f_polar | N_H (cm^-2) | tau_T | N_H<1e22 |",
        "|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['wind_speed_km_s']:.0f} | {row['polar_mass_fraction']:.2g} | "
            f"{row['n_h_cm2']:.4e} | {row['tau_thomson']:.4e} | "
            f"{bool(row['broad_line_clear'])} |"
        )
    lines.extend([
        "",
        "这个估算显示，宽线可见性要求极向质量通量只占总风的一小部分，或者风速达到数百至数千 km s^-1。盘面方向的柱密度可以很高，而极向视线仍然保持低柱密度，因此宽线和外流可以共存，但这需要一个具有开口角的风几何。",
        "",
        "## 当前模型含义",
        "",
        "质量预算模型已经给出恒星形成、外流和黑洞增长同时发生的解。BLR 检查增加了一个独立条件，外流的极向分量必须保持低于约 1e22 cm^-2，或者形成足够宽的无尘极向通道。下一步需要在径向模型中输出风的速度、覆盖因子和柱密度随时间的演化，并用吸积盘光谱计算 H_beta 的光致电离响应。",
    ])
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS}")
    print(f"wrote {SUMMARY}")


if __name__ == "__main__":
    main()
