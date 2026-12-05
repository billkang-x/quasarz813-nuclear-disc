"""Run illuminated slabs with the same continuum used by the growth and photon budgets."""
import argparse
import csv
import hashlib
import itertools
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from blr_transfer import C, E_BETA, EV, H, ROOT, disc_continuum, disc_spectrum

WORK = ROOT / "photoionization"
RELEASE = Path(os.environ.get("CLOUDY_RELEASE_DIR", WORK / "c17.03"))
EXE = Path(os.environ.get("CLOUDY_EXE", WORK / "build" / "cloudy_c17.exe"))
OBS_BETA = 10**43.52


def sources():
    with (ROOT / "stellar_gravity_grid.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for name, frac, scale in [("original", 0, 0), ("extended", 1, 10)]:
        row, = [r for r in rows if (
            float(r["fraction"]), float(r["scale_pc"]), float(r["dt_myr"]),
            float(r["alpha"]), float(r["mdot_ext_msun_yr"]), float(r["epsilon_ff_max"])
        ) == (frac, scale, .05, 4.5, 15., .0005)]
        mass, lbol = float(row["m_bh_final"]), float(row["l_bol_final_erg_s"])
        sed = disc_continuum(mass, lbol, .10, 1)
        qh = disc_spectrum(mass, lbol, .10, 1)["qh_s"]
        result[name] = (sed, qh, mass)
    return result


def continuum_input(sed):
    # INTERPOLATE accepts energies in Rydbergs and log10 relative F_nu.
    # Add endpoints outside the disk band to avoid artificial power-law tails.
    e = np.unique(np.r_[np.geomspace(0.0001, 1800, 160), 13.6])
    nufnu = sed(e)
    fnu = nufnu / e
    flux = np.log10(np.maximum(fnu/fnu.max(), 1e-30))
    pairs = [(1e-9, -15.)] + list(zip(e / 13.605693, flux)) + [(7.5e6, -30.)]
    commands = []
    for i in range(0, len(pairs), 4):
        prefix = "interpolate" if i == 0 else "continue"
        commands.append(prefix + " " + " ".join(f"({x:.9g} {y:.8f})" for x,y in pairs[i:i+4]))
    # Validate photon integration of the tabulated shape before Cloudy's normalization.
    above = e >= 13.6
    qtab = np.trapezoid(nufnu[above]/(e[above]*EV), np.log(e[above]))
    return commands, qtab


def run_slab(job, fixed_iterations=None):
    name, logn, logu, logcol, commands, qh, mass, redo = job
    results_dir = WORK / "runs" if fixed_iterations is None else WORK / "checks" / f"iterate{fixed_iterations}"
    path = results_dir / f"{name}_n{logn}_u{logu}_N{logcol}"
    path.mkdir(parents=True, exist_ok=True)
    phi = C * 10.**(logn+logu)
    deck = "\n".join([
        "title J1504 thin disk illuminating a constant density BLR slab",
        *commands, f"phi(H) {math.log10(phi):.9f}", f"hden {logn}",
        f"stop column density {logcol}", "stop temperature 3000 K",
        "iterate to convergence" if fixed_iterations is None else f"iterate {fixed_iterations}",
        "print line faint -3", "print line precision 4",
        'save last overview "slab.ovr"', 'save last line list emergent absolute "slab.lin" "balmer.dat"',
        "",
    ])
    inp = path / "slab.in"
    out = path / "slab.out"
    lines_file = path / "slab.lin"
    cached = (inp.exists() and inp.read_text() == deck and out.exists()
              and "Cloudy exited OK" in out.read_text(errors="replace") and lines_file.exists())
    if redo or not cached:
        inp.write_text(deck, encoding="ascii")
        (path / "balmer.dat").write_text("H  1 6562.81A\nH  1 4861.33A\nH  1 4340.46A\n", encoding="ascii")
        env = {**os.environ, "CLOUDY_DATA_PATH": str(RELEASE / "data")}
        with inp.open("rb") as fin, out.open("wb") as fout:
            proc = subprocess.run([str(EXE)], stdin=fin, stdout=fout, stderr=subprocess.STDOUT,
                                  cwd=path, env=env)
        if "Cloudy exited OK" not in out.read_text(errors="replace"):
            raise RuntimeError(f"{path.name}: see {out}")
    log = out.read_text(errors="replace")
    stop = re.findall(r"Calculation stopped because (.*)", log)
    end = next((s.strip() for s in reversed(log.splitlines()) if "Cloudy ends:" in s), "")
    if not end or "Cloudy exited OK" not in log or not lines_file.exists():
        raise ValueError(f"missing completion/lines in {path}")
    data = [s for s in lines_file.read_text().splitlines() if s.strip() and not s.startswith("#")]
    absolute = [float(v) for v in data[-1].split()[-3:]]
    ha,hb,hg = absolute  # SAVE LINE LIST ABSOLUTE writes linear energy flux
    if min(absolute) <= 0 or not all(math.isfinite(v) for v in absolute):
        raise ValueError(f"invalid Balmer flux in {path}")
    yb = hb / (phi * E_BETA)
    product = OBS_BETA / (qh * yb * E_BETA)
    radius_pc = math.sqrt(qh/(4*math.pi*phi))/3.085677581e18
    ovr = np.loadtxt(path/"slab.ovr", comments="#", ndmin=2)
    depth = ovr[-1,0]
    final_stop = stop[-1].strip() if stop else ""
    stop_reason = final_stop.split(". Iteration")[0]
    final_log = log[log.rfind("Calculation stopped because"):]
    flags = [s.strip() for s in final_log.splitlines() if s.lstrip().startswith(("W-", "C-", "B-"))]
    if not stop or not re.search(r"Iteration \d+ of \d+", final_stop):
        raise ValueError(f"missing last iteration in {path}")
    iterations = int(re.search(r"Iteration (\d+)", final_stop).group(1))
    if int(data[-1].split()[1]) != iterations:
        raise ValueError(f"inconsistent last iteration in {path}")
    lines_pattern = r"\bH  1\s+(6562|4861|4340)A\s+(-?\d+\.\d+)\s+(\d+\.\d+)"
    spectra = []
    for section in log.split("Emergent line intensities")[1:]:
        # Later iterations print another intrinsic section. Choose first occurrence.
        fluxes = {}
        for wave, flux_log, ratio in re.findall(lines_pattern, section):
            fluxes.setdefault(wave, (10**float(flux_log), float(ratio)))
        spectra.append(fluxes)
    if len(spectra) < 2 or any(len(comp) != 3 for comp in spectra[-2:]):
        raise ValueError(f"missing separately printed emergent line spectrum in {path}")
    old, new = spectra[-2:]
    printed = [new["6562"][1], new["4861"][0], new["4340"][1]]
    measured = [ha/hb, hb, hg/hb]
    if max(abs(v/w-1) for v,w in zip(printed,measured)) > .003:
        raise ValueError(f"line list does not reproduce last printed spectrum in {path}")
    changes = [abs(new[w][0]/old[w][0]-1) for w in new]
    return dict(source=name, cloudy_version="C17.03",
                input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                log_nH=logn, log_U=logu, log_NH_requested=logcol,
                log_NH_last_center=math.log10(depth)+logn, stop=stop_reason, iterations=iterations,
                final_stop=final_stop, solver_flags=" | ".join(dict.fromkeys(flags)),
                max_last_balmer_flux_change=max(changes),
                completion=end, qh_s=qh, phi_h_cm2_s=phi, radius_pc=radius_pc,
                virial_factor_for_3160_kms=4.30091e-3*mass/(radius_pc*3160**2),
                ha_flux=ha, hb_flux=hb, hg_flux=hg, ybeta_per_incident=yb,
                intrinsic_ab=ha/hb, intrinsic_gb=hg/hb, covering_times_tbeta=product,
                hb_feasible=bool(product<=1), max_foreground_ab=ha/hb*product**(-.30) if product<=1 else "",
                min_foreground_gb=hg/hb*product**.15 if product<=1 else "")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--checks", action="store_true", help="repeat four extended-source slabs for eight iterations")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = []
    for name,(sed,qh,mass) in sources().items():
        commands, qtab = continuum_input(sed)
        assert abs(qtab/qh-1)<0.015, (qtab,qh)
        for n,u,col in itertools.product([9,10,11], [-2,-1,0], [22,23,24]):
            if args.pilot and (name,n,u,col)!=("extended",10,-1,23):
                continue
            if args.checks and (name != "extended" or n != 9 or u not in (-2,-1) or col not in (22,23)):
                continue
            jobs.append((name,n,u,col,commands,qh,mass,args.redo))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_slab,jobs,itertools.repeat(8 if args.checks else None)))
    if args.checks:
        for row in rows:
            print(row["log_U"], row["log_NH_requested"], row["max_last_balmer_flux_change"])
        return
    if args.pilot:
        print(rows[0])
        return
    with (ROOT/"balmer_cloudy_grid.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    print("slabs",len(rows))


if __name__=="__main__":
    main()
