#!/usr/bin/env python3
"""Geant4 muonNuclear final states at DIS kinematics (Q^2 > Q2_MIN), for the comparison with COMPASS / HERMES kaon
multiplicities (bin/kaon_dis_multiplicity.py).

The chain library (mu_library_iron.npz) holds 2e4 events per energy, of which only ~0.3 % have Q^2 > 1 GeV^2: too few.
Here many forced interactions (cpp/g4dis, same model: G4KokoulinMuonNuclearXS + G4MuonVDNuclearModel, FTFP_BERT) are
generated at the COMPASS (161.87 GeV) and HERMES (27.6 GeV) beam energies and only the Q^2 > Q2_MIN events are kept,
raw Geant4 products (no decays: K_S kept as K_S), scattered muon stored first as pdg 13.

    G4PIXI_MODULES=g4dis bin/g4pixi.sh build
    bin/g4pixi.sh python3 bin/g4dis_dis_sample.py [--n 2e7] [--jobs 32] [--out data/interactions/dis/g4_dis_sample_g4v114.npz]

Output: npz with E_grid and, per material part (g4_iron, g4_helium), ev_ie, ev_n, pdg, p (px, py, pz, E) as in the
libraries; n_generated per (material, energy).
"""

import _bootstrap  # noqa: F401
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from veto import paths

M_MU, M_N = 0.105658, 0.938918
ENERGIES = [27.6, 161.87]
MATERIALS = {"g4_iron": "G4_Fe", "g4_helium": "G4_He"}
Q2_MIN = 0.8
CHUNK = 100_000


def worker(args):
    mat, E, n, seed = args
    sys.path.insert(0, str(paths.PROJECT_DIR / "cpp" / "build_pixi"))
    import g4dis
    g4dis.initialize(seed=seed, material=MATERIALS[mat])
    ev_n, pdg_l, p_l = [], [], []
    for _ in range(int(np.ceil(n / CHUNK))):
        o = g4dis.generate(13, float(E), CHUNK)
        ev = {k: np.asarray(v) for k, v in o["events"].items()}
        pr = {k: np.asarray(v) for k, v in o["products"].items()}
        mu = np.stack([ev["mu_px"], ev["mu_py"], ev["mu_pz"]], 1)
        ok = (ev["done"] > 0) & np.isfinite(mu).all(1)
        mu0 = np.where(ok[:, None], mu, 0.0)
        e_out = np.sqrt((mu0 ** 2).sum(1) + M_MU ** 2)
        q2 = 2 * (E * e_out - np.sqrt(E ** 2 - M_MU ** 2) * mu0[:, 2]) - 2 * M_MU ** 2
        keep_ev = ok & (q2 > Q2_MIN)
        idx = np.nonzero(keep_ev)[0]
        if not len(idx):
            continue
        new = np.full(len(ok), -1)
        new[idx] = np.arange(len(idx))
        kp = keep_ev[pr["ev"]] & (np.abs(pr["pdg"]) < 1000000000)
        e_ = np.concatenate([np.arange(len(idx)), new[pr["ev"][kp]]])
        pd = np.concatenate([np.full(len(idx), 13), pr["pdg"][kp]]).astype(np.int32)
        pm = mu[idx]
        pp = np.concatenate([np.concatenate([pm, np.sqrt((pm ** 2).sum(1) + M_MU ** 2)[:, None]], 1),
                             np.stack([pr["px"][kp], pr["py"][kp], pr["pz"][kp], pr["E"][kp]], 1)])
        o_ = np.argsort(e_, kind="stable")
        ev_n.append(np.bincount(e_, minlength=len(idx)))
        pdg_l.append(pd[o_])
        p_l.append(pp[o_].astype(np.float32))
    if not ev_n:
        return mat, E, n, np.zeros(0, int), np.zeros(0, np.int32), np.zeros((0, 4), np.float32)
    return mat, E, n, np.concatenate(ev_n), np.concatenate(pdg_l), np.concatenate(p_l)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=float, default=2e7, help="interactions per (material, energy)")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--out", default=str(paths.PROJECT_DIR / "data/interactions/dis/g4_dis_sample_g4v114.npz"))
    a = ap.parse_args()
    per_job = int(np.ceil(a.n / a.jobs * len(MATERIALS) * len(ENERGIES) / (len(MATERIALS) * len(ENERGIES))))
    tasks = [(m, E, per_job, 1000 + 100 * i + j) for i, (m, E) in enumerate((m, E) for m in MATERIALS for E in ENERGIES)
             for j in range(a.jobs)]
    res = {}
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as ex:   # g4dis: one initialize per process
        for mat, E, n, ev_n, pdg, p in ex.map(worker, tasks):
            res.setdefault(mat, []).append((ENERGIES.index(E), n, ev_n, pdg, p))
    out = {"E_grid": np.array(ENERGIES), "q2_min": np.array(Q2_MIN)}
    for mat, parts in res.items():
        out[f"{mat}_ev_ie"] = np.concatenate([np.full(len(r[2]), r[0], np.int16) for r in parts])
        out[f"{mat}_ev_n"] = np.concatenate([r[2] for r in parts]).astype(np.int32)
        out[f"{mat}_pdg"] = np.concatenate([r[3] for r in parts])
        out[f"{mat}_p"] = np.concatenate([r[4] for r in parts])
        out[f"{mat}_n_generated"] = np.array([sum(r[1] for r in parts if r[0] == i) for i in range(len(ENERGIES))])
        print(mat, "generated", out[f"{mat}_n_generated"], "kept", np.bincount(out[f"{mat}_ev_ie"], minlength=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print("->", a.out)


if __name__ == "__main__":
    main()
