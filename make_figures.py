"""Rebuild the manuscript figures from the project solvers and archived grid."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
sys.path.insert(0, str(ROOT))
from chen_constraint import reference_parameters
from model_feedback import run_feedback
from model_global_torque import run_global_torque

BLUE, RED = "#126477", "#af4b2c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.labelsize": 9,
                     "axes.linewidth": .7, "xtick.direction": "out", "ytick.direction": "out"})

def export(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def figures():
    figures_dir = HERE / "figures"
    figures_dir.mkdir(exist_ok=True)
    pars = reference_parameters()
    torque_pars = {k:v for k,v in pars.items() if k != "alpha"}
    radii = [.3, .6, 1, 2, 3, 5, 10, 20, 30]
    rows, profiles = [], []
    for name, solver, params in [("Local transport", run_feedback, pars),
                                  ("Torque prescription", run_global_torque,
                                   dict(**torque_pars, torque_efficiency=.002))]:
        for a in [0]+radii:
            result = solver(**params, stellar_retention=1, stellar_scale_pc=a, return_profile=True)
            assert abs(result["mass_closure_fraction"]) < 1e-8
            rows.append(dict(model=name, stellar_geometry="birth" if a==0 else "Plummer",
                             a_pc=a, mass=result["m_bh_final"], L_over_obs=result["l_bol_final_erg_s"]/10**46.08,
                             gas_accreted=result["m_accreted_gas"]))
            if name=="Local transport" and a in (0,10):
                for x in result["profile"]:
                    if x["mass_msun"] < 1:
                        continue
                    t = x["t_transport_myr"]
                    profiles.append(dict(a_pc=a, r_pc=x["radius_pc"], flux=x["mass_msun"]/t/1e6,
                                         chi=t*x["epsilon_ff"]*(1+x["eta_wind"])/x["t_ff_myr"]))
    export("geometry_series.csv", rows)
    export("radial_profiles.csv", profiles)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.55), layout="constrained")
    for ax, name, color in zip(axes, ["Local transport","Torque prescription"], [BLUE,RED]):
        series=[r for r in rows if r["model"]==name]
        ax.plot(radii,[r["mass"]/1e8 for r in series[1:]],"o-",ms=4,color=color)
        ax.axhline(series[0]["mass"]/1e8,color="#555555",ls="--",lw=1.1)
        ax.set_xscale("log")
        ax.set_xticks([.3,1,3,10,30],["0.3","1","3","10","30"])
        ax.set(xlabel="Plummer scale  a  (pc)", ylabel=r"Final $M_{\rm BH}$  ($10^8\,M_\odot$)",title=name)
        ax.grid(axis="y",alpha=.18)
        ax.margins(x=.045,y=.09)
    fig.savefig(figures_dir/"geometry.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7),layout="constrained")
    for a,color,marker,label in [(0,RED,"s","Birth rings"),(10,BLUE,"o","Plummer, 10 pc")]:
        data=[r for r in profiles if r["a_pc"]==a]
        for ax,k in zip(axes,["flux","chi"]):
            ax.plot([r["r_pc"] for r in data],[r[k] for r in data],marker=marker,color=color,
                    ms=3,lw=1.4,label=label)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([.12,.3,1,3,8],["0.12","0.3","1","3","8"])
        ax.set_xlabel("Ring radius  (pc)")
        ax.grid(axis="y",alpha=.18)
        ax.margins(x=.035,y=.06)
    axes[0].set_ylabel(r"Inward flux  ($M_\odot$ yr$^{-1}$)")
    axes[1].set_ylabel(r"Loss rate / transfer rate  $\chi$")
    axes[0].legend(frameon=False,loc="upper left")
    fig.savefig(figures_dir/"radial.pdf")
    plt.close(fig)
    with (ROOT/"stellar_gravity_grid.csv").open() as f:
        grid=list(csv.DictReader(f))
    import matplotlib.patches as mpatches
    alphas=[3,3.5,4,4.5,5]
    rates=[10,15,20]
    cases=[("No stellar gravity",0,0),("Birth rings",1,0),("Plummer, 3 pc",1,3),
           ("Plummer, 10 pc",1,10),("Plummer, 30 pc",1,30)]
    fig,axes=plt.subplots(1,5,figsize=(7.05,2.45),sharey=True)
    fig.subplots_adjust(left=.085,right=.91,bottom=.25,top=.82,wspace=.20)
    cmap=plt.get_cmap("YlGnBu")
    for ax,(title,fraction,scale) in zip(axes,cases):
        subset=[r for r in grid if abs(float(r["dt_myr"])-.1)<1e-8
                and abs(float(r["fraction"])-fraction)<1e-8
                and abs(float(r["scale_pc"])-scale)<1e-8]
        values={(float(r["alpha"]),float(r["mdot_ext_msun_yr"])):r for r in subset}
        assert len(values)==15, f"Expected 15 grid points for {title}, found {len(values)}"
        z=np.array([[float(values[(a,rate)]["lbol_over_target"]) for rate in rates]
                    for a in alphas])
        image=ax.imshow(z,origin="lower",aspect="auto",cmap=cmap,vmin=.15,vmax=1.2)
        for iy,a in enumerate(alphas):
            for ix,rate in enumerate(rates):
                row=values[(a,rate)]
                color="white" if z[iy,ix]>.68 else "#17232b"
                ax.text(ix,iy,f"{z[iy,ix]:.2f}",ha="center",va="center",fontsize=5.8,color=color)
                if row["pass_all"].strip().lower()=="true":
                    ax.add_patch(mpatches.Rectangle((ix-.48,iy-.46),.96,.92,fill=False,
                                                    edgecolor=RED,linewidth=1.15))
        ax.set_title(title,fontsize=7.1,pad=5)
        ax.set_xticks(range(3),[str(x) for x in rates],fontsize=6.1)
        ax.set_yticks(range(5),[f"{x:g}" for x in alphas],fontsize=6.1)
        ax.set_xticks(np.arange(-.5,3,1),minor=True)
        ax.set_yticks(np.arange(-.5,5,1),minor=True)
        ax.grid(which="minor",color="white",linewidth=.75)
        ax.tick_params(which="minor",bottom=False,left=False)
        ax.tick_params(length=2,pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel(r"$\alpha_{\rm eff}$",fontsize=7)
    cax=fig.add_axes([.925,.29,.018,.48])
    cb=fig.colorbar(image,cax=cax)
    cb.set_label(r"$L_{\rm bol}/L_{\rm obs}$",fontsize=7,labelpad=3)
    cb.ax.tick_params(labelsize=6,length=2,pad=1)
    fig.text(.49,.145,r"Nuclear supply rate  ($M_\odot\,\mathrm{yr}^{-1}$)",ha="center",fontsize=7)
    legend=mpatches.Patch(facecolor="white",edgecolor=RED,linewidth=1.1,
                          label="Mass, luminosity and Eddington-ratio cuts passed")
    fig.legend(handles=[legend],loc="lower center",bbox_to_anchor=(.49,.015),
               frameon=False,fontsize=6.5,handlelength=1.2)
    fig.savefig(figures_dir/"supply.pdf",bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    figures()
