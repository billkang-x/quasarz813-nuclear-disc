"""Rebuild the Letter figures from the paired calculations."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
FIGURES = HERE / "figures"
GEOMETRIES = [(0, "Birth rings", "#aa4727", "s"), (10, "Plummer, 10 pc", "#116779", "o")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": .7})


def read(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


def reference(rows, scale, history="constant"):
    return [r for r in rows if int(r["n_ring"]) == 30 and float(r["dt_myr"]) == .025
            and int(r["scale_pc"]) == scale and r["history"] == history]


def radial(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0,2.65), layout="constrained")
    for scale, label, color, mark in GEOMETRIES:
        prof = [r for r in reference(rows, scale) if r["law"] == "baseline"]
        radius = [float(r["r_pc"]) for r in prof]
        for ax, field in zip(axes, ("flux","q")):
            ax.plot(radius, [float(r[field]) for r in prof], marker=mark, ms=3.5,
                    color=color, label=label, lw=1.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([.12,.3,1,3,8], ["0.12","0.3","1","3","8"])
        ax.set_xlabel("Ring radius (pc)")
        ax.grid(axis="y", alpha=.18)
        ax.margins(x=.035)
    axes[0].legend(frameon=False)
    axes[0].set_ylabel(r"Inward flux ($M_\odot$ yr$^{-1}$)")
    axes[1].set_ylabel(r"Gas stability parameter $Q$")
    axes[1].set_yscale("log")
    axes[1].set_yticks([2,5,10,20,40], ["2","5","10","20","40"])
    axes[1].axhline(2, ls=":", color=".35", lw=1)
    fig.savefig(FIGURES/"q_radial.pdf")
    plt.close(fig)


def endpoints(rows):
    laws = ["baseline","smooth","hard"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0,2.85),layout="constrained")
    for ax,key,norm,label,band in zip(
            axes, ["mass","luminosity_ratio"], [1e8,1],
            [r"Final $M_{\rm BH}$ ($10^8\,M_\odot$)", r"Final $L_{\rm bol}/L_{\rm obs}$"],
            [(10**.33,10**.89),(.8,1.2)]):
        ax.axhspan(*band, color="#ebebeb", zorder=0)
        for scale, desc, color, mark in GEOMETRIES:
            offset = -.11 if scale == 0 else .11
            for history in ("constant","rising"):
                xs = np.arange(3) + offset + (-.032 if history=="constant" else .032)
                by_law = {r["law"]:r for r in reference(rows, scale, history)}
                ax.scatter(xs, [float(by_law[l][key])/norm for l in laws], s=28, marker=mark,
                           facecolors=color if history=="constant" else "white",
                           edgecolors=color, linewidths=1.2, zorder=3)
        ax.set_xticks(range(3), ["Baseline","Smooth","Cut-off"])
        ax.set(xlim=(-.45,2.45),ylabel=label)
        ax.grid(axis="y",alpha=.15)
    fig.savefig(FIGURES/"q_endpoints.pdf")
    plt.close(fig)


def growth_history(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), layout="constrained")
    for law, title, color, style in [("baseline","Baseline","#155e75","-"),
                                     ("smooth","Smooth","#b84d2b","--"),
                                     ("hard","Cut-off","#515862",":")]:
        groups = [[r for r in rows if r["law"]==law and int(r["scale_pc"])==a]
                  for a in (0,10)]
        birth, extended = groups
        t = np.array([float(r["time_myr"]) for r in birth])
        ratio = [float(p["bh_mass"])/float(b["bh_mass"]) for b,p in zip(birth,extended)]
        axes[0].plot(t, ratio, ls=style, lw=1.7, color=color, label=title)
    axes[0].set(xlim=(245,450), xlabel="Time since seeding (Myr)",
                ylabel=r"$M_{\rm BH,ext}/M_{\rm BH,birth}$")
    axes[0].legend(frameon=False)
    for scale, title, color, mark in GEOMETRIES:
        group = [r for r in rows if r["law"]=="baseline" and int(r["scale_pc"])==scale]
        axes[1].plot([float(r["time_myr"]) for r in group],
                     [100*float(r["high_q_stars"])/float(r["stars"]) for r in group],
                     label=title, color=color, marker=mark, markevery=10, ms=3, lw=1.4)
    axes[1].set(xlabel="Time since seeding (Myr)", ylabel=r"Stars formed at $Q>2$ (%)")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y",alpha=.18)
    fig.savefig(FIGURES/"q_history.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    radial(read("stability_profiles.csv"))
    endpoints(read("stability_tests.csv"))
    growth_history(read("stability_history.csv"))
