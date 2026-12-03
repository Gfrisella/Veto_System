#!/usr/bin/env python3
"""Muon DIS in the vessel helium, one event per parent muon at its exact energy, written as FairShip muonDis ROOT files
(user, 2026-12-01): input for FairShip's MuDISGenerator (tree "DIS": InMuon = mother line, DISParticles, SoftParticles).

Parents: Nov-4 vessel-DIS parent store (types 0-3, 31.9 M rows, weight per spill), state at stored z = 30.6 m.
Generator per muon: our crossover split (fastveto.dis, as in bin/dis_library.py) evaluated at the exact energy:
  P(Pythia) = sigma_P6,kept(E) / (sigma_P6,kept + sigma_G4,kept), from the library tables (E grid, linear in log E);
  Pythia 6 (TPythia6, FairShip makeMuonDIS settings: MSEL 2, PARP(2)=2, FIXT gamma/mu+-, p+ or n0 by sigma_p/sigma_n
  x Z/A of He) re-initialised per muon, events generated until nu >= nu_x(E);
  Geant4 11.4.2 muonNuclear on G4_He (cpp/g4dis, FairShip pixi 26.10 build cpp/build_pixi) until nu < nu_x(E).
  (user 2026-12-01: split tables from the 2 % library mu_library_2pct.npz; Geant4 11.4 for the events)
Stable as in FairShip makeMuonDIS (decayed by the transport): pi+-, K+-, K_L, K_S, Lambda, Sigma+-, Xi0-, Omega-.
Geant4 products: pi0, eta, Sigma0 decayed (fastveto.decay); nuclear fragments (|pdg| >= 1e9) dropped.

Steps per chunk of rows (run separately because of the two environments):
    python3 bin/he_dis_fairship.py tables                                     # once: split tables from the library
    bin/g4pixi.sh python3 bin/he_dis_fairship.py g4 --chunk K [--n N] [--stride S] --out DIR
    bin/fairship_env.sh python bin/he_dis_fairship.py p6 --chunk K --out DIR   # Pythia + writes DIR/muonDis_K.root

ROOT layout (FairShip makeMuonDIS / MuDISGenerator):
  InMuon[0]       TVectorD(14) pid, px, py, pz, E, x, y, z [m, FairShip frame z = z_veto + 2.14], w (per spill of 4e13 PoT),
                  isProton (1 p, 0 n: Pythia; -1: Geant4 on the He nucleus), xsec (mb per nucleon, sigma_kept total at E),
                  t (0), nDIS (1), nmuons (1)
  DISParticles[i] TVectorD(5) pid, px, py, pz, E (lab, GeV); [0] = scattered muon (MuDISGenerator stores xsec on it)
  SoftParticles   empty
  DISInfo[0]      TVectorD(12) component (0 Pythia, 1 Geant4), nu, Q2, W, E_mu, nu_x(E), tries, evt_n, type, run,
                  store row, charge
"""
import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STORE = HERE / "data/store/dis-parents-design-optimization-dataset-nov4-shell-3220seeds-2026-11-11-types0123"
LIB = HERE / "data/interactions/dis/mu_library_2pct.npz"   # main library since 2026-12-01: 0.5-400 GeV, 2 % steps
TABLES = HERE / "data/interactions/dis/he_split_tables.npz"
Z_FS = 2.14                        # FairShip z = veto z + 2.14 m
ZA_HE = 0.5
M_MU, M_N = 0.1056584, 0.9389
MAX_TRIES = 1000
HANG_S = 30                        # Pythia 6 can loop forever in PYEVNT: SIGALRM (default action) kills the process,
                                   # the .sbatch reruns the p6 step with another --seed-offset
FS_STABLE = [211, 321, 130, 310, 3112, 3122, 3222, 3312, 3322, 3334]
COLS = ("x_30", "y_30", "z_30", "px_30", "py_30", "pz_30", "weight", "pdg", "evt_n", "type", "run")


def rows_of(a):
    n = int(json.load(open(STORE / "meta.json"))["n"])
    if a.stride > 1:                             # test: every stride-th row (representative of the whole store)
        idx = np.arange(0, n, a.stride)
        return idx[a.chunk * a.n:(a.chunk + 1) * a.n]
    return np.arange(a.chunk * a.n, min((a.chunk + 1) * a.n, n))


# ---------------------------------------------------------------- split tables (from the library, as fastveto.dis)
def make_tables(_a):
    z = np.load(LIB)
    E = z["E_grid"].astype(float); nE = len(E); nu_x = z["nu_x"].astype(float)

    def frac(prefix, pythia):
        ie = z[f"{prefix}_ev_ie"].astype(np.int64); tgt = z[f"{prefix}_ev_tgt"].astype(np.int64)
        nu = z[f"{prefix}_ev_nu"]
        keep = nu >= nu_x[ie] if pythia else nu < nu_x[ie]
        key = tgt * 1000 + ie
        na, nk = np.bincount(key, minlength=2000), np.bincount(key[keep], minlength=2000)
        f = np.divide(nk, na, out=np.zeros(2000), where=na > 0)
        return np.stack([f[:nE], f[1000:1000 + nE]])
    fp = frac("p6", True)
    fg = frac("g4_helium", False)[0]
    np.savez(TABLES, E=E, nu_x=nu_x, p6_sigma=z["p6_sigma"], p6_frac=fp, g4_sigma=z["g4_helium_sigma"], g4_frac=fg)
    print("E      nu_x   sP6p_kept sP6n_kept sG4_kept [ub/nucleon]  P(Pythia)")
    for i in range(0, nE, 4):
        sp = ZA_HE * z["p6_sigma"][0, i] * fp[0, i] + (1 - ZA_HE) * z["p6_sigma"][1, i] * fp[1, i]
        sg = z["g4_helium_sigma"][i] * fg[i]
        print(f"{E[i]:7.2f} {nu_x[i]:6.2f} {z['p6_sigma'][0, i] * fp[0, i]:9.4g} {z['p6_sigma'][1, i] * fp[1, i]:9.4g} "
              f"{sg:9.4g}   {sp / max(sp + sg, 1e-30):.3f}")
    print("->", TABLES)


class Split:
    def __init__(self):
        t = np.load(TABLES)
        self.logE = np.log(t["E"]); self.E0, self.E1 = t["E"][0], t["E"][-1]
        self.t = {k: t[k] for k in t.files}

    def _i(self, y, E):
        x = np.log(np.clip(E, self.E0, self.E1))
        return np.where(E < self.E0, 0.0, np.interp(x, self.logE, y))

    def at(self, E):
        t = self.t
        sp = self._i(t["p6_sigma"][0] * t["p6_frac"][0], E) * ZA_HE
        sn = self._i(t["p6_sigma"][1] * t["p6_frac"][1], E) * (1 - ZA_HE)
        sg = self._i(t["g4_sigma"] * t["g4_frac"], E)
        nux = np.interp(np.log(np.clip(E, self.E0, self.E1)), self.logE, t["nu_x"])
        return sp, sn, sg, nux


def kin(E, pmu, mu_out):
    """nu, Q2, W for beam (E, pmu along z) and scattered muon momentum mu_out (3,) in the beam frame."""
    e_out = np.sqrt(np.dot(mu_out, mu_out) + M_MU ** 2)
    nu = E - e_out
    q2 = 2 * (E * e_out - pmu * mu_out[2]) - 2 * M_MU ** 2
    return nu, q2, np.sqrt(max(M_N ** 2 + 2 * M_N * nu - q2, 0.0))


def rotate(p, px, py, pz):
    """FairShip makeMuonDIS rotation (RotateY(theta), RotateZ(phi)) of (n,3) momenta from the beam frame."""
    pt = np.hypot(px, py); ptot = np.sqrt(pt ** 2 + pz ** 2)
    ct, st = pz / ptot, pt / ptot
    cp, sp = (px / pt, py / pt) if pt > 0 else (1.0, 0.0)
    x = ct * p[:, 0] + st * p[:, 2]; y = p[:, 1]; zz = -st * p[:, 0] + ct * p[:, 2]
    return np.stack([cp * x - sp * y, sp * x + cp * y, zz], 1)


def load_rows(a):
    idx = rows_of(a)
    d = {c: np.asarray(np.load(STORE / f"{c}.npy", mmap_mode="r")[idx]) for c in COLS}
    d["row"] = idx
    p = np.sqrt(d["px_30"].astype(float) ** 2 + d["py_30"] ** 2 + d["pz_30"] ** 2)
    d["p"], d["E"] = p, np.sqrt(p ** 2 + M_MU ** 2)
    return d


# ---------------------------------------------------------------- step 1: plan + Geant4 11.4 (pixi env, cpp/build_pixi)
def run_g4(a):
    sys.path.insert(0, str(HERE / "cpp/build_pixi")); sys.path.insert(0, str(HERE / "lib"))
    import g4dis
    from fastveto import decay
    t0 = time.time()
    d = load_rows(a); n = len(d["row"])
    rng = np.random.default_rng(1_000_003 * a.chunk + 17 + (a.stride > 1) * 7)
    sp, sn, sg, nux = Split().at(d["E"])
    comp = (rng.random(n) * (sp + sn + sg) >= sp + sn).astype(np.int8)       # 1 = Geant4
    tgt_p = (rng.random(n) * (sp + sn) < sp).astype(np.int8)                 # Pythia: 1 = proton
    g4dis.initialize(seed=int(1 + a.chunk + (a.stride > 1) * 100000), material="G4_He")
    stable = tuple(k for k in decay.CHANNELS if k not in (111, 221, 3212))
    out = {k: [] for k in ("ev", "pdg", "p")}
    info = np.full((n, 4), np.nan)                                            # nu, q2, W, tries
    for i in np.nonzero(comp == 1)[0]:
        E, pdg = float(d["E"][i]), (-13 if d["pdg"][i] > 0 else 13)
        for tries in range(1, MAX_TRIES + 1):
            o = g4dis.generate(pdg, E, 1)
            ev, pr = o["events"], o["products"]
            if ev["done"][0] > 0 and ev["nu"][0] < nux[i]:
                break
        mu = np.array([ev["mu_px"][0], ev["mu_py"][0], ev["mu_pz"][0]])
        info[i] = (*kin(E, d["p"][i], mu), tries)
        pg = np.asarray(pr["pdg"]); keep = np.abs(pg) < 1_000_000_000
        P = np.stack([np.asarray(pr[k])[keep] for k in ("px", "py", "pz", "E")], 1)
        _, q, pp, _ = decay.decay_all(np.zeros(int(keep.sum()), np.int64), pg[keep].astype(np.int32), P,
                                      np.zeros((int(keep.sum()), 3)), rng, stable=stable)
        q = np.concatenate([[pdg], q]); pp = np.concatenate([[[*mu, np.sqrt(mu @ mu + M_MU ** 2)]], pp])
        out["ev"].append(np.full(len(q), i)); out["pdg"].append(q); out["p"].append(pp)
    cat = {k: (np.concatenate(v) if v else np.zeros((0, 4) if k == "p" else 0)) for k, v in out.items()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"plan_{a.chunk:04d}.npz", comp=comp, tgt_p=tgt_p, sp=sp, sn=sn, sg=sg, nux=nux, info=info,
             **{f"g4_{k}": v for k, v in cat.items()}, **{f"row_{k}": v for k, v in d.items()})
    ng = int(comp.sum())
    print(f"chunk {a.chunk}: {n} muons, {ng} Geant4 ({ng / max(n, 1):.3f}), mean tries {np.nanmean(info[comp == 1, 3]):.2f},"
          f" {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- step 2: Pythia 6 + ROOT file (FairShip pixi env)
def run_p6(a):
    import ROOT as r
    from array import array
    t0 = time.time()
    pl = dict(np.load(Path(a.out) / f"plan_{a.chunk:04d}.npz"))
    n = len(pl["comp"]); info = pl["info"]
    g4ev, g4pdg, g4p = pl["g4_ev"], pl["g4_pdg"], pl["g4_p"]
    g4start = np.searchsorted(g4ev, np.arange(n)); g4end = np.searchsorted(g4ev, np.arange(n), side="right")
    py = r.TPythia6(); py.SetMSEL(2); py.SetPARP(2, 2)
    for kf in FS_STABLE:
        py.SetMDCY(py.Pycomp(kf), 1, 0)
    py.SetMRPY(1, 4_000_037 + 7919 * a.chunk + (a.stride > 1) * 13 + 104_729 * a.seed_offset); py.SetMSTU(11, 11)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    f = r.TFile.Open(str(Path(a.out) / f"muonDis_{a.chunk:04d}.root"), "recreate")
    tree = r.TTree("DIS", "muon DIS in helium (veto bin/he_dis_fairship.py)")
    iMuon, dPart, dSoft, dInfo = (r.TClonesArray("TVectorD") for _ in range(4))
    for name, arr in (("InMuon", iMuon), ("DISParticles", dPart), ("SoftParticles", dSoft), ("DISInfo", dInfo)):
        tree.Branch(name, arr, 32000, -1)
    def put(ca, k, vals):
        v = ca.ConstructedAt(k); v.ResizeTo(len(vals)); v.SetElements(vals)

    xs_mb = (pl["sp"] + pl["sn"] + pl["sg"]) * 1e-3
    ntot, nrej = 0, 0
    for i in range(n):
        E, p = float(pl["row_E"][i]), float(pl["row_p"][i])
        q = int(pl["row_pdg"][i]); pid = -13 if q > 0 else 13
        px, ppy, pz = (float(pl[f"row_p{c}_30"][i]) for c in "xyz")
        if pl["comp"][i] == 0:
            tgt = "p+" if pl["tgt_p"][i] else "n0"
            signal.alarm(HANG_S)
            py.Initialize("FIXT", "gamma/mu+" if pid == -13 else "gamma/mu-", tgt, p)
            for tries in range(1, MAX_TRIES + 1):
                py.GenerateEvent()
                N = py.GetN()
                K1 = [py.GetK(j, 1) for j in range(1, N + 1)]; K2 = [py.GetK(j, 2) for j in range(1, N + 1)]
                mus = [j for j in range(1, N + 1) if K1[j - 1] == 1 and K2[j - 1] == pid]
                if not mus:
                    continue
                jm = max(mus, key=lambda j: py.GetP(j, 4))
                mu = np.array([py.GetP(jm, 1), py.GetP(jm, 2), py.GetP(jm, 3)])
                nu, q2, W = kin(E, p, mu)
                if nu >= pl["nux"][i]:
                    break
                nrej += 1
            signal.alarm(0)
            info[i] = (nu, q2, W, tries)
            fin = [j for j in range(1, N + 1) if K1[j - 1] == 1]
            fin = [jm] + [j for j in fin if j != jm]                  # scattered muon first
            pdgs = np.array([K2[j - 1] for j in fin])
            P = np.array([[py.GetP(j, 1), py.GetP(j, 2), py.GetP(j, 3), py.GetP(j, 4)] for j in fin])
            isp = int(pl["tgt_p"][i])
        else:
            s, e = g4start[i], g4end[i]
            pdgs, P, isp = g4pdg[s:e], g4p[s:e], -1
        p3 = rotate(P[:, :3].astype(float), px, ppy, pz)
        iMuon.Clear(); dPart.Clear(); dSoft.Clear(); dInfo.Clear()
        mv = array("d", [pid, px, ppy, pz, E, float(pl["row_x_30"][i]), float(pl["row_y_30"][i]),
                         float(pl["row_z_30"][i]) + Z_FS, float(pl["row_weight"][i]), isp, float(xs_mb[i]), 0.0, 1.0, 1.0])
        put(iMuon, 0, mv)
        for k in range(len(pdgs)):
            put(dPart, k, array("d", [float(pdgs[k]), *p3[k], float(P[k, 3])]))
        put(dInfo, 0, array("d", [float(pl["comp"][i]), *info[i, :3], E, float(pl["nux"][i]), info[i, 3],
                                              float(pl["row_evt_n"][i]), float(pl["row_type"][i]), float(pl["row_run"][i]),
                                              float(pl["row_row"][i]), float(q)]))
        tree.Fill(); ntot += 1
    tree.Write(); f.Close()
    py.SetMSTU(11, 6)
    c = pl["comp"]
    summ = {"chunk": a.chunk, "n": n, "pythia": int((c == 0).sum()), "geant4": int((c == 1).sum()),
            "mean_tries_p6": float(np.mean(info[c == 0, 3])) if (c == 0).any() else None,
            "mean_tries_g4": float(np.mean(info[c == 1, 3])) if (c == 1).any() else None,
            "sum_w": float(pl["row_weight"].sum()), "time_p6_s": round(time.time() - t0, 1), "seed_offset": a.seed_offset}
    json.dump(summ, open(Path(a.out) / f"muonDis_{a.chunk:04d}.json", "w"), indent=1)
    (Path(a.out) / f"plan_{a.chunk:04d}.npz").unlink() if a.cleanup else None
    print(json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tables", "g4", "p6"])
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n", type=int, default=100_000, help="muons per chunk")
    ap.add_argument("--stride", type=int, default=1, help=">1: every stride-th store row (test sample)")
    ap.add_argument("--out", default=str(HERE.parents[1] / "Muon_DIS_Helium"))
    ap.add_argument("--seed-offset", type=int, default=0, help="p6: other Pythia seed (retry after a hang)")
    ap.add_argument("--cleanup", action="store_true", help="delete the plan npz after writing the ROOT file")
    a = ap.parse_args()
    {"tables": make_tables, "g4": run_g4, "p6": run_p6}[a.step](a)


if __name__ == "__main__":
    main()
