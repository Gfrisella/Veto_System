#!/usr/bin/env python3
"""Charged-kaon multiplicities in muon / electron DIS: the iron-chain generators against COMPASS and HERMES.

The MS7 K_L check (docs/v0_production.md, ISSUES D16) uses photoproduction data (Q^2 ~ 0). This script tests the
same generators in the DIS region (Q^2 > 1 GeV^2), where Pythia 6 and Pythia 8 disagree most, with the published
semi-inclusive K+ / K- multiplicities on isoscalar targets:

  COMPASS, 160 GeV mu on 6LiD, PLB 767 (2017) 133 and the addendum PLB 875 (2026) 140266 (default: addendum),
      dM/dz in (x, y, z) bins: 1 < Q^2 < 60, 0.004 < x < 0.4, 0.1 < y < 0.7, W > 5 GeV, 0.20 < z < 0.85.
  HERMES, 27.6 GeV e on D, PRD 87 (2013) 074029 (final multiplicities used in PRD 89 (2014) 097101),
      dM/dz vs z integrated over x: Q^2 > 1, W^2 > 10, 0.1 < y < 0.85, 0.023 < x < 0.6.
  Data: HEPData ins3096394, ins1483098, ins1208547 -> data/reference/dis_kaon_multiplicities/*.csv.

Generators: Pythia 6.4.28 on p / n (mu_library_iron.npz, the chain library) and Pythia 8.230 DIS on p / n
(mu_library_iron_p8dis.npz), library energies 161.9 GeV (COMPASS) and 25.9 + 29.8 GeV pooled (HERMES). Geant4: the
chain libraries have only ~0.3 % of events at Q^2 > 1 (23 COMPASS-like events of 2e4), so a dedicated sample of the
same model (G4MuonVDNuclearModel, FTFP_BERT) is used, Geant4 11.4.2 on Fe and He at 161.87 and 27.6 GeV, Q^2 > 0.8
kept (bin/g4dis_dis_sample.py -> g4_dis_sample_g4v114.npz). MC multiplicity = kaons in the bin / DIS events in the bin / dz, with the
same cuts on both, no detector. Data are corrected for diffractive vector mesons (VM); the COMPASS 2017 DVM factors give
a "VM included" variant (closer to what a generator makes).

    python3 bin/kaon_dis_multiplicity.py [--out results/kaon_dis_multiplicity]

Outputs: kaon_dis_multiplicity.json, compass_sum_vs_x.pdf/.png, hermes_vs_z.pdf/.png.
"""

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from veto import paths

M_N, M_MU, M_E = 0.938918, 0.105658, 0.000511
LIBDIR = paths.PROJECT_DIR / "data/interactions/dis"
REF = paths.PROJECT_DIR / "data/reference/dis_kaon_multiplicities"
GENERATORS = {   # label -> (file, part)
    "Geant4 11.4 (Fe)": ("g4_dis_sample_g4v114.npz", "g4_iron"),
    "Geant4 11.4 (He)": ("g4_dis_sample_g4v114.npz", "g4_helium"),
    "Pythia 6 (p, n)": ("mu_library_iron.npz", "p6"),
    "Pythia 8 DIS (p, n)": ("mu_library_iron_p8dis.npz", "p6"),
}
STYLE = {"Geant4 11.4 (Fe)": ("C0", "-"), "Geant4 11.4 (He)": ("C0", ":"),
         "Pythia 6 (p, n)": ("C3", "-"), "Pythia 8 DIS (p, n)": ("C1", "-")}
E_COMPASS, E_HERMES = [161.87], [25.9, 29.82]
HERMES_Z = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])


# ------------------------------------------------------------------ data
def csv_blocks(path):
    """HEPData csv -> list of (header, rows) blocks."""
    blocks = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        try:
            row = [float(v) for v in line.split(",")]
        except ValueError:
            blocks.append((line, []))
            continue
        blocks[-1][1].append(row)
    return [(h, np.array(r)) for h, r in blocks if r]


def compass_data():
    """{'add': {K+: rows, K-: rows}, '2017': ..., '2017_vm_incl': ...}; row = xlo xhi ylo yhi zlo zhi M stat sys."""
    out = {}
    b = csv_blocks(REF / "compass2026_addendum_K.csv")
    out["addendum 2026"] = {k: b[i][1][:, [1, 2, 4, 5, 7, 8, 9, 10, 12]] for i, k in enumerate(("K+", "K-"))}
    out["2017"], out["2017, VM included"] = {}, {}
    for k, f in (("K+", "compass2017_Kplus.csv"), ("K-", "compass2017_Kminus.csv")):
        b = csv_blocks(REF / f)
        m = b[0][1][:, [1, 2, 4, 5, 8, 9, 10, 11, 13]]
        out["2017"][k] = m
        vm = m.copy()
        corr = b[1][1][:, 10] / b[2][1][:, 10]          # DVM^K / DVM^DIS, applied to the raw multiplicity
        vm[:, 6:] /= corr[:, None]
        out["2017, VM included"][k] = vm
    return out


def hermes_data():
    """Deuteron dM/dz vs z: {K+: (M, stat, sys), K-: ...} in HERMES_Z bins."""
    out = {}
    for k, f in (("K+", "hermes2013_Kplus_vs_z.csv"), ("K-", "hermes2013_Kminus_vs_z.csv")):
        d = csv_blocks(REF / f)[1][1]                   # block 0 proton, block 1 deuteron
        out[k] = (d[:, 2], d[:, 3], d[:, 5])
    return out


# ------------------------------------------------------------------ generators
def load_events(fname, part, energies):
    """Per event: E, Q2, W, x, y, nu; per kaon: event index, pdg, z. Also K_L / K_S per event (isospin check)."""
    z = np.load(LIBDIR / fname)
    grid = z["E_grid"]
    ie_ok = sorted({int(np.argmin(np.abs(grid - e))) for e in energies})
    ie = z[f"{part}_ev_ie"].astype(int)
    n = z[f"{part}_ev_n"].astype(np.int64)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    sel = np.nonzero(np.isin(ie, ie_ok))[0]
    pdg_all, p_all = z[f"{part}_pdg"], z[f"{part}_p"]
    idx = np.concatenate([np.arange(start[i], start[i] + n[i]) for i in sel])
    ev = np.repeat(np.arange(len(sel)), n[sel])
    pdg = pdg_all[idx]
    p = p_all[idx].astype(np.float64)
    E = grid[ie[sel]]
    # scattered muon = first |pdg| 13 of the event
    mu = np.nonzero(np.abs(pdg) == 13)[0]
    first = np.full(len(sel), -1)
    first[ev[mu][::-1]] = mu[::-1]
    ok = first >= 0
    pm = p[first[ok]]
    P0 = np.sqrt(E[ok] ** 2 - M_MU ** 2)
    nu = np.full(len(sel), np.nan)
    Q2 = np.full(len(sel), np.nan)
    nu[ok] = E[ok] - pm[:, 3]
    Q2[ok] = 2 * (E[ok] * pm[:, 3] - P0 * pm[:, 2]) - 2 * M_MU ** 2
    W = np.sqrt(np.maximum(M_N ** 2 + 2 * M_N * nu - Q2, 0))
    x = Q2 / (2 * M_N * nu)
    y = nu / E
    k = np.isin(pdg, (321, -321))
    kz = p[k, 3] / nu[ev[k]]
    neutral = {c: np.bincount(ev[pdg == c], minlength=len(sel)) for c in (130, 310)}
    ngen = z[f"{part}_n_generated"][ie_ok].sum() if f"{part}_n_generated" in z.files else len(sel)
    return dict(n_gen=ngen, E=E, Q2=Q2, W=W, x=x, y=y, nu=nu, kev=ev[k], kpdg=pdg[k], kz=kz, n_ev=len(sel),
                kl=neutral[130], ks=neutral[310])


def mc_bin(ev, dis, x, y, zlo, zhi, sign):
    """MC dM/dz and its stat error in one (x, y, z) bin, DIS mask `dis` already applied."""
    m = dis & (ev["x"] >= x[0]) & (ev["x"] < x[1]) & (ev["y"] >= y[0]) & (ev["y"] < y[1])
    nd = m.sum()
    if nd == 0:
        return np.nan, np.nan, 0
    kk = m[ev["kev"]] & (ev["kpdg"] == sign) & (ev["kz"] >= zlo) & (ev["kz"] < zhi)
    nk = kk.sum()
    dz = zhi - zlo
    return nk / nd / dz, np.sqrt(nk) / nd / dz, nd


def compass_compare(ev, data):
    """z-integrated (over the published z bins) K+, K- per (x, y) bin for MC and data."""
    dis = (ev["Q2"] > 1) & (ev["Q2"] < 60) & (ev["W"] > 5) & (ev["y"] > 0.1) & (ev["y"] < 0.7) & \
          (ev["x"] > 0.004) & (ev["x"] < 0.4)
    res = {}
    for k, sign in (("K+", 321), ("K-", -321)):
        d = data[k]
        xy = np.unique(d[:, :4], axis=0)
        rows = []
        for b in xy:
            r = d[np.all(d[:, :4] == b, axis=1)]
            dz = r[:, 5] - r[:, 4]
            mc = np.array([mc_bin(ev, dis, b[:2], b[2:4], zl, zh, sign)[:2] for zl, zh in r[:, 4:6]])
            nd = mc_bin(ev, dis, b[:2], b[2:4], 0, 1, sign)[2]
            rows.append(dict(x=b[:2].tolist(), y=b[2:4].tolist(), z_range=[float(r[:, 4].min()), float(r[:, 5].max())],
                             n_z_bins=len(r), data=float((r[:, 6] * dz).sum()),
                             data_stat=float(np.sqrt(((r[:, 7] * dz) ** 2).sum())),
                             data_sys=float((r[:, 8] * dz).sum()),                       # fully correlated (upper)
                             mc=float(np.nansum(mc[:, 0] * dz)) if nd else np.nan,
                             mc_stat=float(np.sqrt(np.nansum((mc[:, 1] * dz) ** 2))) if nd else np.nan, mc_dis=int(nd)))
        res[k] = rows
    return res


def summarise_compass(res, min_dis=20):
    """y-averaged sum K+ + K- per x bin (equal y weights, same bins for data and MC) and the overall MC / data."""
    out = {"x": [], "data": [], "data_err": [], "mc": [], "mc_err": []}
    tot = {k: [0.0, 0.0, 0.0] for k in ("K+", "K-")}    # data, mc, mc_var
    xs = sorted({tuple(r["x"]) for r in res["K+"]})
    for xb in xs:
        d, de, m, me = [], [], [], []
        for rp in [r for r in res["K+"] if tuple(r["x"]) == xb]:
            rm = [r for r in res["K-"] if r["x"] == rp["x"] and r["y"] == rp["y"]]
            if not rm or rp["mc_dis"] < min_dis or rp["z_range"] != rm[0]["z_range"]:
                continue
            rm = rm[0]
            d.append(rp["data"] + rm["data"])
            de.append(np.hypot(np.hypot(rp["data_stat"], rm["data_stat"]), rp["data_sys"] + rm["data_sys"]))
            m.append(rp["mc"] + rm["mc"])
            me.append(np.hypot(rp["mc_stat"], rm["mc_stat"]))
            for k, r in (("K+", rp), ("K-", rm)):
                tot[k][0] += r["data"]
                tot[k][1] += r["mc"]
                tot[k][2] += r["mc_stat"] ** 2
        if d:
            out["x"].append(float(np.mean(xb)) if xb[1] < 0.3 else 0.25)
            out["data"].append(float(np.mean(d)))
            out["data_err"].append(float(np.sqrt(np.sum(np.square(de))) / len(de)))
            out["mc"].append(float(np.mean(m)))
            out["mc_err"].append(float(np.sqrt(np.sum(np.square(me))) / len(me)))
    ratio = {}
    for k in ("K+", "K-"):
        ratio[k] = [tot[k][1] / tot[k][0], np.sqrt(tot[k][2]) / tot[k][0]]
    s_d = tot["K+"][0] + tot["K-"][0]
    ratio["K+ + K-"] = [(tot["K+"][1] + tot["K-"][1]) / s_d, np.sqrt(tot["K+"][2] + tot["K-"][2]) / s_d]
    ratio["K+/K- (MC) / (data)"] = [(tot["K+"][1] / tot["K-"][1]) / (tot["K+"][0] / tot["K-"][0]), np.nan]
    return out, {k: [float(v[0]), float(v[1])] for k, v in ratio.items()}


def hermes_compare(ev):
    dis = (ev["Q2"] > 1) & (ev["W"] ** 2 > 10) & (ev["y"] > 0.1) & (ev["y"] < 0.85) & (ev["x"] > 0.023) & \
          (ev["x"] < 0.6)
    nd = dis.sum()
    out = {"n_dis": int(nd)}
    for k, sign in (("K+", 321), ("K-", -321)):
        kk = dis[ev["kev"]] & (ev["kpdg"] == sign)
        h = np.histogram(ev["kz"][kk], HERMES_Z)[0]
        dz = np.diff(HERMES_Z)
        out[k] = (h / nd / dz).tolist()
        out[k + "_err"] = (np.sqrt(np.maximum(h, 1)) / nd / dz).tolist()
    return out


def isospin_check(ev, wmin=5.0):
    """Per DIS event (Q2 > 1, W > wmin, all z): K+ + K-, K0 + K0bar (= 2 K_L, or K_L + K_S if K_S undecayed) and
    their ratio. The all-z numbers are what feeds the K_L count (no z cut)."""
    dis = (ev["Q2"] > 1) & (ev["W"] > wmin)
    nd = max(int(dis.sum()), 1)
    nk = int((np.isin(ev["kpdg"], (321, -321)) & dis[ev["kev"]]).sum())
    k0 = ev["kl"][dis].sum() + ev["ks"][dis].sum() if ev["ks"].sum() else 2 * ev["kl"][dis].sum()
    return {"n_dis": int(dis.sum()), "Kch_per_dis": nk / nd, "K0_per_dis": float(k0) / nd,
            "K0_over_Kch": float(k0) / max(nk, 1)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(paths.results_dir() / "kaon_dis_multiplicity"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cdata, hdata = compass_data(), hermes_data()
    R = {"compass": {}, "hermes": {}, "isospin_K0_over_Kch_Q2gt1_Wgt5": {}, "dis_fraction": {}}

    fig_c, axc = plt.subplots(1, 2, figsize=(11, 4.2))
    fig_h, axh = plt.subplots(1, 2, figsize=(11, 4.2))
    # data points
    first = True
    zc = 0.5 * (HERMES_Z[1:] + HERMES_Z[:-1])
    hsum = hdata["K+"][0] + hdata["K-"][0]
    hsum_err = np.hypot(np.hypot(hdata["K+"][1], hdata["K-"][1]), hdata["K+"][2] + hdata["K-"][2])
    mz = (zc > 0.2) & (zc < 0.8)
    R["hermes"]["data_int_0.2_0.8"] = {k: float((hdata[k][0] * np.diff(HERMES_Z))[mz].sum()) for k in ("K+", "K-")}

    for label, (f, part) in GENERATORS.items():
        col, ls = STYLE[label]
        print(f"[{label}] COMPASS ...", flush=True)
        ev = load_events(f, part, E_COMPASS)
        R["dis_fraction"][label + " @162 GeV, Q2>1 & W>5"] = float(((ev["Q2"] > 1) & (ev["W"] > 5)).sum() / ev["n_gen"])
        R["isospin_K0_over_Kch_Q2gt1_Wgt5"][label] = isospin_check(ev)
        R["compass"][label] = {}
        for dname, d in cdata.items():
            res = compass_compare(ev, d)
            s, ratio = summarise_compass(res)
            R["compass"][label][dname] = {"ratio_mc_over_data": ratio, "sum_vs_x": s,
                                          "n_dis": int(sum(r["mc_dis"] for r in res["K+"]))}
            if dname == "addendum 2026":
                if first:
                    axc[0].errorbar(s["x"], s["data"], s["data_err"], fmt="ko", label="COMPASS (addendum 2026)", zorder=5)
                    s17 = summarise_compass(compass_compare(ev, cdata["2017, VM included"]))[0]
                    axc[0].plot(s17["x"], s17["data"], "ks", mfc="none", label="COMPASS, VM included (2017)", zorder=5)
                    first = False
                axc[0].errorbar(s["x"], s["mc"], s["mc_err"], color=col, ls=ls, marker=".", label=label)
        print(f"[{label}] HERMES ...", flush=True)
        evh = load_events(f, part, E_HERMES)
        h = hermes_compare(evh)
        R["isospin_K0_over_Kch_Q2gt1_Wgt5"][label + " @27.6 GeV, W>3.16"] = isospin_check(evh, np.sqrt(10))
        R["hermes"][label] = h
        hs = np.array(h["K+"]) + np.array(h["K-"])
        R["hermes"][label]["int_0.2_0.8"] = {k: float((np.array(h[k]) * np.diff(HERMES_Z))[mz].sum())
                                              for k in ("K+", "K-")}
        hse = np.hypot(h["K+_err"], h["K-_err"])
        axh[0].errorbar(zc, hs, hse, color=col, ls=ls, marker=".", label=label)
        axh[1].plot(zc, hs / hsum, color=col, ls=ls, marker=".", label=label)
        for k in ("K+", "K-"):
            mc_i, d_i = R["hermes"][label]["int_0.2_0.8"][k], R["hermes"]["data_int_0.2_0.8"][k]
            R["hermes"][label][f"ratio_int_0.2_0.8_{k}"] = mc_i / d_i
        R["hermes"][label]["ratio_int_0.2_0.8_sum"] = sum(R["hermes"][label]["int_0.2_0.8"].values()) / \
            sum(R["hermes"]["data_int_0.2_0.8"].values())

    # COMPASS ratio panel: MC / data overall
    labels = list(GENERATORS)
    for j, dname in enumerate(cdata):
        vals = [R["compass"][g][dname]["ratio_mc_over_data"]["K+ + K-"] for g in labels]
        axc[1].errorbar(np.arange(len(labels)) + 0.15 * (j - 1), [v[0] for v in vals], [v[1] for v in vals],
                        fmt="os^"[j], label=f"vs COMPASS {dname}")
    axc[1].axhline(1, color="grey", lw=0.8)
    axc[1].set_xticks(range(len(labels)))
    axc[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axc[1].set_ylabel(r"MC / data, $\sum_{x,y,z}(M^{K^+}+M^{K^-})$")
    axc[1].legend(fontsize=8)
    axc[0].set_xscale("log")
    axc[0].set_xlabel("$x$")
    axc[0].set_ylabel(r"$M^{K^+}+M^{K^-}$ (z-integrated, y-averaged)")
    axc[0].set_title(r"$\mu$ 160 GeV, $Q^2>1$, $W>5$ GeV", fontsize=10)
    axc[0].legend(fontsize=7)
    fig_c.tight_layout()
    axh[0].errorbar(zc, hsum, hsum_err, fmt="ko", label="HERMES D (2013)", zorder=5)
    axh[0].set_yscale("log")
    axh[0].set_xlabel("$z$")
    axh[0].set_ylabel(r"$d(M^{K^+}+M^{K^-})/dz$")
    axh[0].set_title(r"$e$ 27.6 GeV (MC: $\mu$ 25.9 + 29.8 GeV), $Q^2>1$, $W^2>10$", fontsize=10)
    axh[0].legend(fontsize=7)
    axh[1].axhline(1, color="grey", lw=0.8)
    axh[1].set_xlabel("$z$")
    axh[1].set_ylabel("MC / data")
    fig_h.tight_layout()
    for fig, name in ((fig_c, "compass_sum_vs_x"), (fig_h, "hermes_vs_z")):
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=130)
    (out / "kaon_dis_multiplicity.json").write_text(json.dumps(R, indent=1, default=float))

    print("\nCOMPASS, MC / data (sum over published bins), K+ + K- | K+ | K-:")
    for g in labels:
        for dname in cdata:
            r = R["compass"][g][dname]["ratio_mc_over_data"]
            print(f"  {g:22s} vs {dname:18s}: {r['K+ + K-'][0]:.2f}+-{r['K+ + K-'][1]:.2f} | {r['K+'][0]:.2f} | "
                  f"{r['K-'][0]:.2f}   (DIS ev {R['compass'][g][dname]['n_dis']})")
    print("HERMES, MC / data, integral 0.2 < z < 0.8, K+ + K- | K+ | K-:")
    for g in labels:
        h = R["hermes"][g]
        print(f"  {g:22s}: {h['ratio_int_0.2_0.8_sum']:.2f} | {h['ratio_int_0.2_0.8_K+']:.2f} | "
              f"{h['ratio_int_0.2_0.8_K-']:.2f}   (DIS ev {h['n_dis']})")
    print("all-z per DIS event (Q2 > 1): K+ + K- | K0 + K0bar | ratio")
    for g, v in R["isospin_K0_over_Kch_Q2gt1_Wgt5"].items():
        print(f"  {g:40s}: {v['Kch_per_dis']:.3f} | {v['K0_per_dis']:.3f} | {v['K0_over_Kch']:.2f}  ({v['n_dis']} ev)")
    print("DIS fraction:", {g: round(v, 4) for g, v in R["dis_fraction"].items()})


if __name__ == "__main__":
    main()
