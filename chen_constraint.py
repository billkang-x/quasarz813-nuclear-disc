"""Map the Chen et al. (2026) LLRD constraints onto the fiducial disc."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import model_baseline as base
from model_feedback import local_closure, ring_geometry, run_feedback

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "chen_constraint_results.csv"
SUMMARY = ROOT / "chen_constraint_summary.md"
MU = 1.4
M_P = 1.67262192369e-24
NH_LOW = 1.0e22
NH_HIGH = 1.0e23
NH_DENSE_LOW = 1.0e9
NH_DENSE_HIGH = 1.0e11


def reference_parameters():
    return dict(
        supply_radius_pc=10.0,
        mdot_ext_msun_yr=15.0,
        alpha=4.5,
        sigma_floor_km_s=31.0,
        epsilon_ff_max=0.0005,
        momentum_boost=0.03,
        eta_max=3.0,
        dt_myr=0.05,
    )


def main():
    parameters = reference_parameters()
    result = run_feedback(**parameters, return_profile=True)
    _, radii, widths, areas = ring_geometry()
    local = local_closure(
        [row["mass_msun"] for row in result["profile"]],
        result["m_bh_final"], parameters["sigma_floor_km_s"], 1.0,
        parameters["alpha"], parameters["epsilon_ff_max"], 100.0,
        parameters["momentum_boost"], parameters["eta_max"],
    )
    rows = []
    for row, state, radius_pc, width_pc, area in zip(result["profile"], local, radii, widths, areas):
        sigma_surface = row["mass_msun"] * base.MSUN_G / area
        n_h = 0.0
        if state["t_ff_myr"] < 1.0e20:
            t_ff_s = state["t_ff_myr"] * 1.0e6 * base.SEC_YR
            rho = 3.0 * math.pi / (32.0 * base.G * t_ff_s**2)
            n_h = rho / (MU * M_P)
        n_column = sigma_surface / (2.0 * MU * M_P)
        rows.append(dict(
            radius_pc=radius_pc,
            width_pc=width_pc,
            mass_msun=row["mass_msun"],
            sigma_km_s=row["sigma_km_s"],
            n_h_cm3=n_h,
            n_column_cm2=n_column,
            los_fraction_to_1e22=NH_LOW / n_column if n_column > 0.0 else 0.0,
            los_fraction_to_1e23=NH_HIGH / n_column if n_column > 0.0 else 0.0,
            chen_density_match=NH_DENSE_LOW <= n_h <= NH_DENSE_HIGH,
            chen_column_match=NH_LOW <= n_column <= NH_HIGH,
            chen_joint_match=(NH_DENSE_LOW <= n_h <= NH_DENSE_HIGH and NH_LOW <= n_column <= NH_HIGH),
        ))

    with RESULTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    matched = [row for row in rows if row["chen_joint_match"]]
    lines = [
        "# Chen et al. (2026) 对核盘模型的约束映射",
        "",
        "Chen et al. 的局部 LRD 类比样本显示，X 弱宽线系统更倾向于中等遮蔽，典型范围为 N_H 约 10^22--10^23 cm^-2 和 n_H 约 10^9--10^11 cm^-3，同时保留宽线。该结论适合作为 LRD 类核区的先验或预测检验，不应直接当作 J1504+6252 的已测 X 射线约束。",
        "",
        "## 采用的模型解",
        "",
        f"- M_BH={result['m_bh_final']:.6g} M_sun。",
        f"- lambda_Edd={result['lambda_edd_final']:.6g}。",
        f"- L_bol={result['l_bol_final_erg_s']:.6g} erg s^-1。",
        f"- alpha_eff={parameters['alpha']:.3g}，外部供给率={parameters['mdot_ext_msun_yr']:.3g} M_sun yr^-1，沉积半径={parameters['supply_radius_pc']:.3g} pc。",
        "",
        "## 径向诊断",
        "",
        f"- 同时落入 Chen et al. 密度和柱密度范围的环数：{len(matched)}。",
        "- 每个环的数值见 `chen_constraint_results.csv`。",
    ]
    if matched:
        lines.append("- 命中的半径范围：" + ", ".join(f"{row['radius_pc']:.3g} pc" for row in matched) + "。")
    else:
        lines.append("- 当前闭合模型没有环同时落入这两个范围。")
    lines.extend([
        "",
        "## 对模型的直接限制",
        "",
        "1. 当前模型在约 0.14--0.9 pc 的环中已经产生 n_H 约 10^9--10^11 cm^-3，但对应的盘面垂直柱密度约为 10^25--10^26 cm^-2。密度条件可满足，柱密度条件却过高。",
        "2. 引用的 N_H 除以模型中对应环的垂直半柱约为 3×10^-5 至 1.3×10^-3。此比值只比较气柱尺度。覆盖概率、视角分布和云的个数仍待求。",
        "3. 较低光度对照解的稀薄极向风估算给出约 10^17--10^19 cm^-2。团块、盘表面或另一处吸收体均可作为中等视线柱的来源。",
        "4. 宽 Hβ 对观测方向上的消光敏感。把 N_H 转成消光还依赖尘气比、电离状态以及光源和吸收体的相对位置。",
        "5. Chen et al. 给出的 Delta alpha_ox 约为 -0.1 到 -0.2，应作为当前模型的 X 射线预测窗口。模型目前没有计算 EUV/X 射线冠层，因此这项约束尚未进入质量方程。",
        "6. Chen et al. 的样本是 z 约 0.3 的 LRD 类比源，统计样本只有六个对象。它可以限制模型的几何和遮蔽方向，不能单独证明 z=8.129 的 J1504+6252 一定处于 X 弱状态。",
        "",
        "## 结论",
        "",
        "六个低红移类比源为视线柱和电离条件提供比较情景。以盘的质量分布可以估算垂直气柱，几何判别还需要宽线光子预算和视线传输。后续检验见 blr_transfer_report.md。",
    ])
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS}")
    print(f"wrote {SUMMARY}")
    print(f"Chen joint radial matches={len(matched)}")


if __name__ == "__main__":
    main()
