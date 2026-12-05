"""Run the independent global-torque transport test and make comparison files."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

import chen_constraint
import model_feedback
import model_global_torque


ROOT = Path(__file__).resolve().parent
EFFICIENCIES = [
    1.0e-4, 1.5e-4, 2.0e-4, 3.0e-4, 5.0e-4, 7.0e-4,
    1.0e-3, 1.5e-3, 2.0e-3, 3.0e-3, 5.0e-3, 1.0e-2,
    3.0e-2, 1.0e-1, 1.0,
]


def common_parameters():
    p = chen_constraint.reference_parameters()
    return dict(
        m_seed=2.0e5,
        z_seed=20.0,
        epsilon=0.10,
        sigma_floor_km_s=p["sigma_floor_km_s"],
        q_target=1.0,
        mdot_ext_msun_yr=p["mdot_ext_msun_yr"],
        epsilon_ff_max=p["epsilon_ff_max"],
        sigma_sf_km_s=100.0,
        momentum_boost=p["momentum_boost"],
        eta_max=p["eta_max"],
        m_gas_initial=1.0e8,
        supply_radius_pc=p["supply_radius_pc"],
        dt_myr=0.05,
    )


def run_grid():
    pars = common_parameters()
    rows = []
    for retention, scale in [(0.0, 0.0), (1.0, 10.0)]:
        for efficiency in EFFICIENCIES:
            result = model_global_torque.run_global_torque(
                **pars,
                torque_efficiency=efficiency,
                stellar_retention=retention,
                stellar_scale_pc=scale,
            )
            result["closure_label"] = "global_torque"
            result["stellar_case"] = "local" if retention == 0 else "plummer_10pc"
            rows.append(result)

    baseline_kwargs = dict(
        m_seed=pars["m_seed"], z_seed=pars["z_seed"], epsilon=pars["epsilon"],
        alpha=4.5, sigma_floor_km_s=pars["sigma_floor_km_s"], q_target=1.0,
        mdot_ext_msun_yr=pars["mdot_ext_msun_yr"],
        epsilon_ff_max=pars["epsilon_ff_max"],
        sigma_sf_km_s=pars["sigma_sf_km_s"],
        momentum_boost=pars["momentum_boost"], eta_max=pars["eta_max"],
        m_gas_initial=pars["m_gas_initial"],
        supply_radius_pc=pars["supply_radius_pc"], dt_myr=pars["dt_myr"],
    )
    for retention, scale in [(0.0, 0.0), (1.0, 10.0)]:
        result = model_feedback.run_feedback(
            **baseline_kwargs, stellar_retention=retention,
            stellar_scale_pc=scale,
        )
        result["torque_efficiency"] = "baseline_alpha"
        result["closure_label"] = "alpha_local"
        result["stellar_case"] = "local" if retention == 0 else "plummer_10pc"
        rows.append(result)

    fields = list(rows[0])
    with (ROOT / "global_torque_grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_plot(rows):
    torque_rows = [row for row in rows if row["closure_label"] == "global_torque"]
    baseline_rows = [row for row in rows if row["closure_label"] == "alpha_local"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    colors = {"local": "#2a6fbb", "plummer_10pc": "#d95f02"}
    for case in colors:
        data = [row for row in torque_rows if row["stellar_case"] == case]
        x = [float(row["torque_efficiency"]) for row in data]
        axes[0].plot(x, [row["m_bh_final"] for row in data], "o-", label=case, color=colors[case])
        axes[1].plot(x, [row["lambda_edd_final"] for row in data], "o-", label=case, color=colors[case])
        axes[2].plot(x, [row["alpha_equiv_max"] for row in data], "o-", label=case, color=colors[case])
    axes[0].axhspan(model_global_torque.base.MLOW, model_global_torque.base.MHIGH,
                    color="#cccccc", alpha=0.5, label="mass target")
    axes[1].axhspan(model_global_torque.base.LLOW, model_global_torque.base.LHIGH,
                    color="#cccccc", alpha=0.5, label="lambda target")
    for baseline in baseline_rows:
        color = colors[baseline["stellar_case"]]
        axes[0].axhline(baseline["m_bh_final"], color=color, linestyle="--", alpha=0.6)
        axes[1].axhline(baseline["lambda_edd_final"], color=color, linestyle="--", alpha=0.6)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("global torque efficiency")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel(r"$M_{BH}$ [M$_\odot$]")
    axes[1].set_ylabel(r"$\lambda_{Edd}$")
    axes[2].set_ylabel(r"max effective $\alpha$")
    axes[0].legend(fontsize=8)
    fig.savefig(ROOT / "global_torque_comparison.png", dpi=180)
    plt.close(fig)


def write_summary(rows):
    torque_rows = [row for row in rows if row["closure_label"] == "global_torque"]
    joint = [row for row in torque_rows if row["joint_ok"]]
    mass_only = [row for row in torque_rows if row["target_mass_ok"]]
    fiducial = [row for row in torque_rows
                if row["stellar_case"] == "plummer_10pc"
                and float(row["torque_efficiency"]) == 1.0][0]
    baseline = [row for row in rows if row["closure_label"] == "alpha_local"
                and row["stellar_case"] == "plummer_10pc"][0]
    lines = [
        "# 独立核盘输运检验",
        "",
        "本检验把原模型中的局部 alpha 型输运替换为全局非轴对称力矩通量",
        r"$\dot M_{\rm torque}=f_{\rm torque}\,\mu_d^2 M_d(<r)\Omega$。",
        "恒星形成、外流、Q 闭合和内边界 Eddington 上限沿用原模型，便于只比较输运处方。",
        "",
        "## 结果",
        "",
        f"- 30 个全局力矩网格点中，达到质量区间的有 {len(mass_only)} 个，质量与 Eddington 比同时达标的有 {len(joint)} 个。",
        f"- 10 pc Plummer 恒星势、$f_{{\\rm torque}}=1$ 的结果为 $M_{{BH}}={fiducial['m_bh_final']:.3e},M_\\odot$，$\\lambda_{{Edd}}={fiducial['lambda_edd_final']:.3f}$。",
        f"- 同一参数下原局部 alpha 处方为 $M_{{BH}}={baseline['m_bh_final']:.3e},M_\\odot$，$\\lambda_{{Edd}}={baseline['lambda_edd_final']:.3f}$。",
        f"- 全局力矩基准点的最大等效 alpha 为 {fiducial['alpha_equiv_max']:.3e}，说明该通量在内圈已超过局部 alpha 小于等于 1 的常规应力范围。",
        "- 只要燃料能够持续到达内边界，当前实现会把黑洞限制在 Eddington 率，因而最终 lambda 接近 1。这个结果直接暴露出模型需要额外的占空比、辐射反馈或内盘吞噬率限制，才能解释观测的 0.12 到 0.44。",
        "",
        "## 解释",
        "",
        "全局力矩处方能够快速把物质从 10 pc 送入内边界，质量增长因此比局部 alpha 处方更快。它没有与质量增长要求冲突，却在光度上过于激进。独立检验的作用是把论文的核心结论收紧为输运与内盘吞噬必须同时受限。",
        "",
        "该计算是参数化输运压力测试。它没有求解三维气体动力学、辐射转移或磁场应力，因此不应被表述为对真实盘流的唯一预测。",
        "",
        "## 文件",
        "",
        "- `model_global_torque.py` 实现全局力矩闭合和质量守恒演化。",
        "- `run_global_torque_grid.py` 生成扫描表和图。",
        "- `global_torque_grid.csv` 保存全部扫描结果。",
        "- `global_torque_comparison.png` 对比黑洞质量、Eddington 比和等效 alpha。",
        "",
    ]
    (ROOT / "global_torque_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    grid = run_grid()
    make_plot(grid)
    write_summary(grid)
    print("wrote", len(grid), "rows")
