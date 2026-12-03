#!/usr/bin/env python3
"""ISSUES D6 / 2 % libraries (2 Dec 2026): compare the GENIE neutrino libraries before switching the default
(old nu_library_v2: 36 energies 1-500 GeV; new nu_library_2pct: 304 energies 1-400 GeV, 2 % steps).

1. cross sections per nucleon on the new grid (helium, iron, concrete), per flavour: new / old.
2. the same interactions (energies log-uniform 1-400 GeV, --n per flavour and material, along +z) sampled from each
   library, no rescaling: per energy bin V0 (K_L, K_S, Lambda, p > 1 GeV) and charged particles (p > 1 GeV, no lepton)
   per interaction, visible hadronic energy / E, and the energy mismatch E_lib / E - 1.

    python3 bin/d6_compare_nu_libraries.py --old <nu_library_v2.npz> --new <nu_library_2pct.npz> --out cmp.json
"""
import _bootstrap  # noqa: F401

import argparse
import json
import os

import numpy as np

os.environ["VETO_LIB_RESCALE"] = "0"
from fastveto.nudis import NuLibrary  # noqa: E402

V0 = (130, 310, 3122, -3122)
CHARGED = (211, 321, 2212, 3112, 3222, 3312, 3334)
LEPTONS = (11, 12, 13, 14, 15, 16)


def set_flavour(lib, fl):
    """Re-index an already loaded NuLibrary for another flavour (the arrays are loaded once)."""
    lib.flavour, lib.fi = fl, lib.nus.index(fl)
    z = np.load(lib.path)
    lib.sig = z["sigma"][lib.fi]
    sel = np.nonzero(lib.t["ev_nu"] == lib.fi)[0]
    key = lib.t["ev_tgt"][sel].astype(np.int64) * 1000 + lib.t["ev_ie"][sel]
    lib.order = sel[np.argsort(key, kind="stable")]
    ks, first, cnt = np.unique(np.sort(key), return_index=True, return_counts=True)
    lib.groups = {int(k): (f, c) for k, f, c in zip(ks, first, cnt)}


def observables(lib, material, E, seed):
    rng = np.random.default_rng(seed)
    n = len(E)
    o = lib.sample(material, E, np.tile([0.0, 0.0, 1.0], (n, 1)), np.zeros((n, 3)), np.full(n, lib.flavour), rng)
    pm = np.linalg.norm(o["p"][:, :3], axis=1)
    a = np.abs(o["pdg"])
    had = ~o["beam"] & ~np.isin(a, LEPTONS)
    nv0 = np.bincount(o["int"], np.isin(o["pdg"], V0) & (pm > 1), minlength=n)
    nch = np.bincount(o["int"], np.isin(a, CHARGED) & (pm > 1) & had, minlength=n)
    evis = np.bincount(o["int"], np.where(had & (a < 1000000000), o["p"][:, 3], 0.0), minlength=n)
    return nv0, nch, evis / E, o["E_lib"] / E - 1, o["component"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--materials", nargs="+", default=["helium", "iron", "concrete"])
    ap.add_argument("--flavours", nargs="+", type=int, default=[14, -14, 12, -12])
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    libs = {}
    for tag, p in (("old", a.old), ("new", a.new)):
        libs[tag] = NuLibrary(p, flavour=14); libs[tag].path = p
        print(f"{tag}: {p}  {len(libs[tag].E)} energies {libs[tag].E[0]:.1f}-{libs[tag].E[-1]:.1f} GeV", flush=True)
    Eg = libs["new"].E
    rng = np.random.default_rng(11)
    E = np.exp(rng.uniform(np.log(1.0), np.log(400.0), a.n))
    edges = np.array([1, 3, 10, 30, 100, 400.0])
    ib = np.clip(np.searchsorted(edges, E) - 1, 0, len(edges) - 2)
    res = {"sigma": [], "obs": []}
    for fl in a.flavours:
        for lib in libs.values():
            set_flavour(lib, fl)
        for mat in a.materials:
            so, sn = libs["old"].sigma(mat, Eg), libs["new"].sigma(mat, Eg)
            r = sn / so
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (Eg >= lo) & (Eg < hi)
                res["sigma"].append(dict(flavour=fl, material=mat, E_lo=lo, E_hi=hi, ratio_mean=float(r[m].mean()),
                                         ratio_min=float(r[m].min()), ratio_max=float(r[m].max())))
            print(f"nu {fl:+d} {mat:8s} sigma new/old on the new grid: mean {r.mean():.4f}, range {r.min():.4f}-{r.max():.4f}", flush=True)
            for tag, lib in libs.items():
                nv0, nch, fv, dE, comp = observables(lib, mat, E, 5)
                for b in range(len(edges) - 1):
                    m = ib == b; k = m.sum()
                    res["obs"].append(dict(lib=tag, flavour=fl, material=mat, E_lo=float(edges[b]), E_hi=float(edges[b + 1]), n=int(k),
                                           v0=float(nv0[m].mean()), v0_err=float(nv0[m].std() / np.sqrt(k)),
                                           nch=float(nch[m].mean()), nch_err=float(nch[m].std() / np.sqrt(k)),
                                           fvis=float(fv[m].mean()), nc_frac=float(comp[m].mean()),
                                           dE_rms=float(np.sqrt((dE[m] ** 2).mean()))))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    # summary table: new vs old, pull in sigma units
    print(f"\n{'flav':>4s} {'mat':8s} {'E bin':>9s} | {'V0 old':>8s} {'V0 new':>8s} {'pull':>5s} | {'nch old':>7s} {'nch new':>7s} {'pull':>5s} | "
          f"{'fvis o/n':>11s} | {'dE rms o/n':>11s}")
    ob = res["obs"]
    for o in [x for x in ob if x["lib"] == "old"]:
        nw = next(x for x in ob if x["lib"] == "new" and all(x[k] == o[k] for k in ("flavour", "material", "E_lo")))
        pv = (nw["v0"] - o["v0"]) / np.hypot(nw["v0_err"], o["v0_err"])
        pc = (nw["nch"] - o["nch"]) / np.hypot(nw["nch_err"], o["nch_err"])
        print(f"{o['flavour']:+4d} {o['material']:8s} {o['E_lo']:4.0f}-{o['E_hi']:<4.0f} | {o['v0']:8.4f} {nw['v0']:8.4f} {pv:+5.1f} | "
              f"{o['nch']:7.3f} {nw['nch']:7.3f} {pc:+5.1f} | {o['fvis']:.3f}/{nw['fvis']:.3f} | {o['dE_rms']:.3f}/{nw['dE_rms']:.3f}")


if __name__ == "__main__":
    main()
