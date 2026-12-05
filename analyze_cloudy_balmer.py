"""Joint broad-line constraints for the sampled BLR slabs and a foreground screen."""
import argparse
import csv
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from blr_transfer import E_BETA, ROOT
from run_blr_cloudy import OBS_BETA, WORK, continuum_input, run_slab, sources

GAMMA, GAMMA_ERR = 0.388, 0.070


def joint_limits(row, dex=0.):
    """Use the same H-beta transmission and covering for all three lines."""
    p = row["covering_times_tbeta"] * 10**dex
    if p > 1:
        return {}
    a, g = row["intrinsic_ab"], row["intrinsic_gb"]
    lo = max(p, ((GAMMA - GAMMA_ERR) / g)**(1 / .15))
    hi = min(1., ((GAMMA + GAMMA_ERR) / g)**(1 / .15))
    center_t = (GAMMA / g)**(1 / .15)
    return dict(min_ab=a, max_ab=a*p**(-.30), min_gb=g*p**.15, max_gb=g,
                matches_gamma_band=lo <= hi, matches_gamma_center=p <= center_t <= 1,
                ab_min_given_gamma=a*hi**(-.30) if lo <= hi else None,
                ab_max_given_gamma=a*lo**(-.30) if lo <= hi else None)


def read_finished(fixed_iterations=None):
    slopes = {name: (continuum_input(sed)[0], qh, mass)
              for name, (sed, qh, mass) in sources().items()}
    rows = []
    runs = WORK/"runs" if fixed_iterations is None else WORK/"checks"/f"iterate{fixed_iterations}"
    for out in sorted(runs.glob("*/slab.out")):
        match = re.fullmatch(r"(original|extended)_n(\d+)_u(-?\d+)_N(\d+)", out.parent.name)
        if not match or "Cloudy exited OK" not in out.read_text(errors="replace"):
            continue
        name, n, u, col = match.groups()
        # Verify the cached run matches this deck before interpreting its lines.
        row = run_slab((name, int(n), int(u), int(col), *slopes[name], False), fixed_iterations)
        if row["hb_feasible"]:
            p = row["covering_times_tbeta"]
            recovered = p * row["qh_s"] * row["ybeta_per_incident"] * E_BETA
            assert math.isclose(recovered, OBS_BETA, rel_tol=1.e-10)
        rows.append(row)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mixtures(nodes, dex, n_transmissions):
    """Extremize line luminosities over disjoint angular sectors of the same source."""
    # All luminosities are divided by the target observed H-beta luminosity.
    # A column represents the yield from a unit covering and one foreground screen.
    t = np.geomspace(.0001, 1., n_transmissions)
    p = np.array([r["covering_times_tbeta"]*10**dex for r in nodes])[:,None]
    b = (t/p).ravel()
    a = (np.array([r["intrinsic_ab"] for r in nodes])[:,None]*t**.70/p).ravel()
    g = (np.array([r["intrinsic_gb"] for r in nodes])[:,None]*t**1.15/p).ravel()
    cover = np.ones_like(b)
    results = []
    for target, vec, sign, with_gamma in [
            ("min_gb",g,1,False), ("max_gb",g,-1,False),
            ("min_ab",a,1,False), ("max_ab",a,-1,False),
            ("min_ab_given_gamma",a,1,True), ("max_ab_given_gamma",a,-1,True)]:
        ub, rhs = [cover], [1.]
        if with_gamma:
            ub.extend([g,-g])
            rhs.extend([GAMMA+GAMMA_ERR,-(GAMMA-GAMMA_ERR)])
        solution = linprog(sign*vec, A_eq=[b], b_eq=[1.], A_ub=ub, b_ub=rhs,
                           bounds=(0,None), method="highs")
        if solution.status == 2:
            continue
        if not solution.success:
            raise RuntimeError(solution.message)
        w = solution.x
        assert abs(w@b-1.) < 1e-7 and sum(w) <= 1.0000001
        results.append(dict(source=nodes[0]["source"], delta_log_Lbeta=dex, extremum=target,
                            value=w@vec, ab=w@a, gb=w@g, total_covering=sum(w)))
    return results


def summarize(rows):
    for name in ("extended", "original"):
        nodes = [r for r in rows if r["source"] == name]
        limits = [joint_limits(r) for r in nodes]
        allowed = [l for l in limits if l]
        if not allowed:
            print(name, "no H-beta-feasible rows in", len(nodes))
            continue
        print(name, "finished", len(nodes), "Hbeta", len(allowed),
              "Hgamma 1sigma", sum(l["matches_gamma_band"] for l in allowed),
              "Hgamma center", sum(l["matches_gamma_center"] for l in allowed))
        for k in ("min_ab","max_ab","min_gb","max_gb","ab_min_given_gamma","ab_max_given_gamma"):
            vals = [l[k] for l in allowed if l[k] is not None]
            if vals:
                print(k, f"{min(vals):.4f}", f"{max(vals):.4f}")


def make_plot(rows):
    os.environ.setdefault("MPLCONFIGDIR",str(WORK/"build"/"mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    colors = {9:"#14669a",10:"#aa542b",11:"#387047"}
    ax.axhspan(GAMMA-GAMMA_ERR, GAMMA+GAMMA_ERR, color="#dde4ec", alpha=.8)
    ax.axhline(GAMMA, color="#596a7f", ls=":", lw=1.3)
    ax.axvline(3.35, color="#666666", ls="--", lw=1.)
    ax.axhline(.434, color="#666666", ls="--", lw=1.)
    for r in rows:
        if r["source"] != "extended" or not r["hb_feasible"]:
            continue
        t = np.geomspace(1., r["covering_times_tbeta"], 100)
        a, g = r["intrinsic_ab"]*t**(-.30), r["intrinsic_gb"]*t**.15
        color = colors[r["log_nH"]]
        ax.plot(a,g,c=color,lw=1.3,alpha=.8)
        ax.plot(a[0],g[0],marker="o",ms=3,c=color)
    handles = [Line2D([],[],color=c,label=fr"$\log n_{{\rm H}}={n}$") for n,c in colors.items()]
    handles.append(Line2D([],[],color="#666666",ls="--",label="Case B limits"))
    pair = {r["log_U"]:r for r in rows if r["source"]=="extended" and r["log_nH"]==9
            and r["log_NH_requested"]==23 and r["log_U"] in (-1,-2)}
    low,high = pair[-1],pair[-2]
    weight = (7.5-low["intrinsic_ab"])/(high["intrinsic_ab"]-low["intrinsic_ab"])
    if 0 <= weight <= 1 and (1-weight)*low["covering_times_tbeta"]+weight*high["covering_times_tbeta"] <= 1:
        gamma = (1-weight)*low["intrinsic_gb"]+weight*high["intrinsic_gb"]
        point, = ax.plot(7.5,gamma,marker="*",color="#111111",ls="none",ms=12,label="Two-component example")
        handles.append(point)
    ax.legend(handles=handles,frameon=False,ncol=2,fontsize=9)
    ax.set(xlabel=r"Broad H$\alpha$/H$\beta$", ylabel=r"Broad H$\gamma$/H$\beta$")
    fig.savefig(ROOT/"balmer_cloudy_joint.png",dpi=220)
    plt.close(fig)


def report_results(rows, mixed, controls, default):
    def get_limits(nodes):
        return [l for r in nodes if (l := joint_limits(r))]

    def span(vals):
        return f"{min(vals):.3f}–{max(vals):.3f}"

    def compatible_halpha(limits):
        return [v for l in limits if l["matches_gamma_band"]
                for v in (l["ab_min_given_gamma"],l["ab_max_given_gamma"])]

    heading = "## 光致电离计算结果"
    text = [heading,"",
            "下表固定实测 Hβ 中心光度。每个源的 27 个点共用一条入射谱。每行线比给出所试节点和均匀前景的外包范围，区间内部可能有空隙。Hγ 筛选取参考拟合的一个条件标准差。网格计数不代表发生概率。","",
            "| 入射谱 | 满足 Hβ 的点数 | 同时允许参考 Hγ 区间 | Hα/Hβ | Hγ/Hβ | 再要求 Hγ 后的 Hα/Hβ |",
            "|---|---:|---:|---:|---:|---:|"]
    for name,label in (("original","历史对照"),("extended","包含恒星引力，10 pc")):
        nodes = [r for r in rows if r["source"]==name]
        limits = get_limits(nodes)
        a = span([v for l in limits for v in (l["min_ab"],l["max_ab"])])
        g = span([v for l in limits for v in (l["min_gb"],l["max_gb"])])
        text.append(f"| {label} | {len(limits)}/27 | {sum(l['matches_gamma_band'] for l in limits)} "
                    f"| {a} | {g} | {span(compatible_halpha(limits))} |")
    text.extend(["","### 同一条包含恒星引力的增长轨迹上的四个复算点","",
                 "下表的氢密度均为每立方厘米十亿个氢核，并采用固定八次迭代。透过率从满足 Hβ 所需的最小值到 1 变化。Hα/Hβ 最大值和 Hγ/Hβ 最小值对应同一透过率。最后两次的变化以日志中精确至 0.001 dex 的绝对通量计算，打印值相同时记作小于 0.24%。",
                 "","| log U | log 设定柱密度 | 截获份额 × Hβ 透过率 | Hα/Hβ | Hγ/Hβ | 第七至八次最大单线通量变化 |",
                 "|---:|---:|---:|---:|---:|---:|"])
    for r in controls:
        l = joint_limits(r)
        a = span([l["min_ab"],l["max_ab"]]) if l else "Hβ 光子不足"
        g = span([l["min_gb"],l["max_gb"]]) if l else "—"
        delta = f"{100*r['max_last_balmer_flux_change']:.2f}%" if r['max_last_balmer_flux_change'] else "<0.24%"
        text.append(f"| {r['log_U']} | {r['log_NH_requested']} | {r['covering_times_tbeta']:.3f} | "
                    f"{a} | {g} | {delta} |")
    clouds = {r["log_U"]:r for r in controls if r["log_NH_requested"]==23}
    low,high = clouds[-1],clouds[-2]
    target = 7.5
    weight = (target-low["intrinsic_ab"])/(high["intrinsic_ab"]-low["intrinsic_ab"])
    if 0 <= weight <= 1:
        c1 = (1.-weight)*low["covering_times_tbeta"]
        c2 = weight*high["covering_times_tbeta"]
        gamma = (1.-weight)*low["intrinsic_gb"]+weight*high["intrinsic_gb"]
        if c1+c2 <= 1:
            text.extend(["",f"一个可直接代回光子预算的例子采用两种云，并取前景透过率为 1。两种云均取氢密度 "
                         f"$10^9$ cm$^{{-3}}$、计算终点的柱密度约 $10^{{23}}$ cm$^{{-2}}$，其中 $U=0.1$ 和 $0.01$ "
                         f"的两组云分别截获源电离光子的 {c1:.3f} 和 {c2:.3f}。按 Hβ 光度加权，后一组占 {weight:.3f}。"
                         f"两者共同给出观测的宽 Hβ 绝对光度、Hα/Hβ = 7.50、Hγ/Hβ = {gamma:.3f}。"
                         "这里选择 7.50 来检验 Chen 类比源量级在目标上的可行性。"
                         "单独测量宽 Hγ 仍有覆盖率、电离参数和气柱之间的简并。",
                         "",f"以各向同性入射估算，以上两类云距离黑洞分别为 {low['radius_pc']:.2f} 和 {high['radius_pc']:.2f} pc。"
                         f"若分别要求每一类云单独解释 3160 km/s 的全部 Hβ 半高全宽，则黑洞质量对应的维里因子 "
                         f"$GM/(R\\,\\mathrm{{FWHM}}^2)$ 分别为 {low['virial_factor_for_3160_kms']:.2f} 和 "
                         f"{high['virial_factor_for_3160_kms']:.2f}。谱线例子只拟合积分光度，"
                         "叠加后的线宽依赖各区气体的速度分布和视角。"])
    text.extend(["","### 允许多种云同时发射","",
                 "令不同气体和前景透过率占据互不重叠的源立体角，覆盖份额非负且总和至多为 1。把各扇区三条线的光度相加，以实测 Hβ 定标。线性规划给出在上述离散气体条件下允许的极值。它也纳入单独覆盖整个源仍无法提供足够 Hβ 的云。每种云的前景 Hβ 透过率在 0.0001–1 上按对数取样。","",
                 "| 10 pc 增长解的 Hβ 光度偏移 | Hα/Hβ | Hγ/Hβ | 加入参考 Hγ 约束后的 Hα/Hβ |",
                 "|---|---:|---:|---:|"])
    for dex in (-.03,0.,.03):
        mm = {r["extremum"]:r["value"] for r in mixed if r["source"]=="extended" and r["delta_log_Lbeta"]==dex}
        text.append(f"| {dex:+.2f} dex | {mm['min_ab']:.3f}–{mm['max_ab']:.3f} | "
                    f"{mm['min_gb']:.3f}–{mm['max_gb']:.3f} | "
                    f"{mm['min_ab_given_gamma']:.3f}–{mm['max_ab_given_gamma']:.3f} |")
    mesh = max(r["transmission_mesh_relative_change"] for r in mixed)
    auto = [r["max_last_balmer_flux_change"] for r in default]
    temp_stops = sum("lowest Te" in r["stop"] for r in default)
    flagged = sum(bool(r["solver_flags"]) for r in default)
    text.extend(["",f"透过率从 161 点加密到 321 点，所有混合极值的相对变化最大为 {100*mesh:.3f}%。"
                 "Hβ 光度偏移逐项比较，Hγ/Hβ 固定沿用同一参考误差带，因此该表只表示敏感性。"
                 "不均匀发射角、云间相互遮挡与电离再处理不在这项叠加中。","",
                 f"54 次默认计算均正常退出。其中 {temp_stops} 个先达到 3000 K 温度界，"
                 f"{flagged} 个在末次迭代日志中带有警示，逐项内容保存在网格与原始日志中。"
                 f"最后两次迭代间，三条 Balmer 线中变化最大者的中位数为 {100*np.median(auto):.2f}%，"
                 f"全网格最大值为 {100*max(auto):.2f}%。四个节点使用八次迭代替代默认结果，原值与复算值均已保存。"
                 "全网格极值对线逃逸处理和迭代精度敏感，物理解释优先使用复算点。","",
                 "![10 pc 增长解的宽线联合预测](balmer_cloudy_joint.png)","",
                 "圆点表示无前景消光，每段曲线终止于覆盖份额 1。黑色星号表示文中的双区叠加例。阴影为本项目 Hγ 参考拟合的一个条件标准差，点线为参考中心，灰虚线为此前高密度 Case B 的 Hα 上界与 Hγ 下界。","",
                 "[光致电离网格](balmer_cloudy_grid.csv) · [同一前景下的联合线比](balmer_cloudy_joint.csv) · "
                 "[分区混合极值](balmer_cloudy_mixtures.csv) · [迭代复核](balmer_cloudy_iterations.csv) · "
                 "[恒星引力临界值](stellar_gravity_thresholds.csv)",""])
    path = ROOT/"stellar_gravity_balmer_tests.md"
    methods = path.read_text(encoding="utf-8").split(heading)[0].rstrip()
    path.write_text(methods+"\n\n"+"\n".join(text),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    default = read_finished()
    controls = read_finished(8)
    keys = ("source","log_nH","log_U","log_NH_requested")
    refined = {tuple(r[k] for k in keys):r for r in controls}
    rows = [refined.get(tuple(r[k] for k in keys),r) for r in default]
    summarize(rows)
    if args.progress:
        return
    if len(rows) != 54:
        raise RuntimeError(f"Expected 54 completed slabs, found {len(rows)}")
    if len(controls) != 4:
        raise RuntimeError(f"Expected four extended-iteration checks, found {len(controls)}")
    write_csv(ROOT/"balmer_cloudy_iterations.csv", [
        {**{k:r[k] for k in keys},"iterations":r["iterations"],
         **{k:r[k] for k in ("intrinsic_ab","intrinsic_gb","covering_times_tbeta","max_last_balmer_flux_change")}}
        for r in default+controls if tuple(r[k] for k in keys) in refined])
    write_csv(ROOT/"balmer_cloudy_grid.csv", rows)
    joint = []
    for r in rows:
        for dex in (-.03, 0., .03):
            joint.append({**{k:r[k] for k in ("source","log_nH","log_U","log_NH_requested")},
                          "delta_log_Lbeta":dex,
                          "hb_feasible":r["covering_times_tbeta"]*10**dex <= 1, **joint_limits(r,dex)})
    write_csv(ROOT/"balmer_cloudy_joint.csv", joint)
    mixed = []
    for name in ("extended","original"):
        nodes = [r for r in rows if r["source"]==name]
        for dex in (-.03,0.,.03):
            fine = mixtures(nodes,dex,321)
            coarse = {r["extremum"]:r["value"] for r in mixtures(nodes,dex,161)}
            for r in fine:
                r["transmission_mesh_relative_change"] = abs(r["value"]/coarse[r["extremum"]]-1.)
            mixed.extend(fine)
    write_csv(ROOT/"balmer_cloudy_mixtures.csv", mixed)
    make_plot(rows)
    report_results(rows,mixed,controls,default)


if __name__ == "__main__":
    main()
