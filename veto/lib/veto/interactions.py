"""Backgrounds from particle interactions after the muon shield (lib/fastveto) through our selection and veto.

fastveto (fastveto.dis for muons, fastveto.nudis for neutrinos) forces interactions in the vessel helium, the
air (z = 30.6 - 82 m), the vessel walls (350 um Mylar; target key 'wall', was 'pvc' until ISSUES D8) and every plane of a design, with a weight (interactions per spill) and the
final-state particles (pdg, momentum, production point, beam = the scattered muon / outgoing lepton). Here:

  tracks     charged particles are straight lines from their production point (no field before the
             spectrometer); for muon interactions the scattered muon's path starts at the PARENT muon's
             z = 30.6 m state (its row of the muon dataset), kinks at the interaction vertex and goes on to
             z = 82 m, so the parent's real hits upstream of the vertex are digitised
  selection  as the combinatorial pairs (bin/benchmark_designs.candidates): two opposite-charge tracks of the
             same interaction that are good tracks (p > 1 GeV, all 4 straw stations + timing detector), DOCA < 2 cm, vertex in the
             vessel, IP < 2.5 m. No time-coincidence factor: the particles of one interaction are in time.
             Then, as for every sample (RecoConfig): measured IP < ip_max (0.1 m) and at most max_tracks (2)
             tracks in the SST1 acceptance in the event (a two-body decay has two; interactions usually more).
  veto       reco.run_events (multiple scattering, own and random hits, algorithm A) at three levels:
               a  algorithm A on the two vertex tracks (planes upstream of the vertex)
               b  algorithm A on every reconstructed track of the event (SST1 acceptance): the scattered
                  muon, if it is not a vertex track, is followed back past the vertex to its parent's hits
               c  truth bound: the parent muon crossed a plane upstream of the interaction (no efficiency,
                  no reconstruction): the best any algorithm can do. Neutrinos have no parent.
Results per target (helium, air, wall (was 'pvc'), each plane): interactions, selected, surviving a / b / c, per 15 years,
with errors from a bootstrap over input muons (evt_n: rows of one input muon are not independent).
"""

import os

import numpy as np

from . import geometry as geo
from . import muon_types as mt
from . import reco

from .config import SPILLS_15Y  # noqa: E402  (4e13 p.o.t. per spill)
CHARGE = {11: -1, 13: -1, 15: -1, 211: 1, 321: 1, 2212: 1, 3222: 1, 3112: -1, 3312: -1, 3334: -1, 411: 1, 431: 1,
          4122: 1, 521: 1}
CODE_NAMES = {0: "helium", 1: "air", 2: "wall", 3: "shield_iron", 4: "shield_iron_v0", 5: "rock_wall", 6: "rock_floor", 7: "neutral_he", 8: "air_upstream"}   # bin/shield_dis.py: last 50 cm of
# MS7; 4 = copies of those interactions with a K_L / K_S / Lambda forced to decay in the vessel (weight x P(decay))


def charge(pdg):
    """Electric charge of PDG codes (0 for neutral or unknown)."""
    a = np.abs(pdg)
    q = np.zeros(len(pdg), np.int8)
    for code, c in CHARGE.items():
        q[a == code] = c
    return np.where(pdg < 0, -q, q)


def target_name(code, design):
    code = int(code)
    return CODE_NAMES[code] if code < 10 else design.planes[code - 10].name


def charged_tracks(part, g4=None):
    """Charged final-state particles moving downstream, as straight lines to SST1 (state B, z = geometry.Z_SST1).
    acc = inside the SST1 aperture; good = GOOD TRACK: p > 1 GeV, inside the straw aperture at all 4 stations
    and reaching the timing detector (spectrometer.good_track_acceptance, field map; SST1 itself is not required).
    Returns a dict of arrays (one row per particle)."""
    q = charge(part["pdg"])
    p, v = part["p"][:, :3], part["v"]
    keep = np.nonzero((q != 0) & (p[:, 2] > 0) & (v[:, 2] < geo.Z_SST1))[0]
    p, v = p[keep], v[keep]
    b = v + p / p[:, 2:3] * (geo.Z_SST1 - v[:, 2:3])
    pt = np.linalg.norm(p, axis=1)
    acc = (np.abs(b[:, 0]) < geo.SST1_HALF_X) & (np.abs(b[:, 1]) < geo.SST1_HALF_Y)
    good = pt > 1
    if good.any():                      # all 4 straw stations + timing detector, through the field (A6)
        from . import spectrometer
        g = np.nonzero(good)[0]
        good[g] = spectrometer.good_track_acceptance(b[g], p[g], q[keep][g])[0]
    out = dict(row=keep, inter=part["int"][keep], q=q[keep], beam=part["beam"][keep], v=v, p=p, b=b, acc=acc, good=good)
    if g4 is None:
        return out
    # interactions transported with Geant4 (bin/g4_vessel_transport.py, the helium ones): their straight-line tracks
    # are replaced by the Geant4 tracks at SST1 (decays in flight, interactions in the gas, field, yoke losses)
    from . import g4vessel
    done = np.asarray(g4["transported"])
    drop = np.isin(out["inter"], done)
    gt = g4vessel.tracks_from_g4(g4, part, charge)
    merged = {k: np.concatenate([out[k][~drop], gt[k]]) for k in out}
    order = np.argsort(merged["inter"], kind="stable")
    return {k: v[order] for k, v in merged.items()}


def select(tr, n_inter, device="cpu", cfg=None, rng=None):
    """Vertex candidates among the good tracks of each interaction (benchmark_designs.candidates), with the
    pointing cut on measured tracks (cfg.ip_max, vertex_selection) if cfg is given. Returns (selected
    interactions, the first passing pair per selected interaction as track indices, its vertex)."""
    import torch
    from benchmark_designs import candidates
    good = np.nonzero(tr["good"])[0]
    n_good = np.bincount(tr["inter"][good], minlength=n_inter)
    good = good[n_good[tr["inter"][good]] >= 2]
    if not len(good):
        return np.zeros(0, int), np.zeros((0, 2), int), np.zeros((0, 3))
    ids, group = np.unique(tr["inter"][good], return_inverse=True)
    t = {k: torch.as_tensor(a, dtype=torch.float64, device=device) for k, a in
         (("x", tr["b"][good, 0]), ("y", tr["b"][good, 1]), ("z", tr["b"][good, 2]),
          ("px", tr["p"][good, 0]), ("py", tr["p"][good, 1]), ("pz", tr["p"][good, 2]),
          ("pdg", -tr["q"][good].astype(float)))}         # candidates() wants opposite pdg signs
    t["file_index"] = torch.as_tensor(group, device=device)
    pairs, vertex, _ = candidates(t, device, spill_chunk=20000)
    pairs, vertex = pairs.cpu().numpy(), vertex.cpu().numpy()
    if cfg is not None and cfg.ip_max is not None and len(pairs):
        from . import vertex_selection as vsel
        g0, g1 = good[pairs[:, 0]], good[pairs[:, 1]]
        ip = vsel.measured_ip(tr["b"][g0], tr["p"][g0], tr["b"][g1], tr["p"][g1], cfg, rng or np.random.default_rng(779))
        pairs, vertex = pairs[ip < cfg.ip_max], vertex[ip < cfg.ip_max]
    if cfg is not None and getattr(cfg, "straw_cuts", None) not in (None, "none") and len(pairs):
        # A6b: both vertex tracks must pass the straw track-fit quality cuts (ACTS parametrisation pending, D14)
        from . import paths, straws
        g0, g1 = good[pairs[:, 0]], good[pairs[:, 1]]
        rows = np.unique(np.concatenate([g0, g1]))
        ok_rows, _ = straws.track_quality(tr["b"][rows], tr["p"][rows], tr["q"][rows].astype(float),
                                          rng or np.random.default_rng(780), paths.results_dir() / "straws" / "interactions")
        ok = np.zeros(len(tr["b"]), bool); ok[rows] = ok_rows
        keep = ok[g0] & ok[g1]
        pairs, vertex = pairs[keep], vertex[keep]
    if not len(pairs):
        return np.zeros(0, int), np.zeros((0, 2), int), np.zeros((0, 3))
    inter = ids[group[pairs[:, 0]]]
    first = np.unique(inter, return_index=True)[1]
    return inter[first], good[pairs[first]], vertex[first]


def event_tracks(inter, tr, sel, pair, vertex, muons=None):
    """Tracks of the selected events in reco's muon-track format, their event ids and z limits for the
    veto levels a (vertex tracks only) and b (every reconstructed track)."""
    rows = np.nonzero(np.isin(tr["inter"], sel))[0]
    ev_of = {int(i): k for k, i in enumerate(sel)}
    ev = np.array([ev_of[int(i)] for i in tr["inter"][rows]], dtype=np.int64)
    n = len(rows)
    a, k, b, p = tr["v"][rows].copy(), tr["v"][rows].copy(), tr["b"][rows], tr["p"][rows]
    ap = p.copy()
    if muons is not None:                       # the scattered muon starts as its parent at z = 30.6 m
        beam = np.nonzero(tr["beam"][rows])[0]
        mrow = inter["muon"][tr["inter"][rows[beam]]]
        a_par = np.stack([np.asarray(muons[f"{c}_30"][mrow], float) for c in "xyz"], 1)
        k_par = np.stack([np.asarray(muons[f"k{c}"][mrow], float) for c in "xyz"], 1)
        bounced = np.isfinite(k_par[:, 2]) & (k_par[:, 2] < k[beam, 2])
        a[beam] = np.where(bounced[:, None], k_par, a_par)
        ap[beam] = np.stack([np.asarray(muons[f"p{c}_30"][mrow], float) for c in "xyz"], 1)
        # k stays at the interaction vertex: the path is A -> vertex -> B (its own scattering after the vertex)
        k[beam] = np.stack([inter["x"], inter["y"], inter["z"]], 1)[tr["inter"][rows[beam]]]
    trk = dict(ax=a[:, 0], ay=a[:, 1], az=a[:, 2], apx=ap[:, 0], apy=ap[:, 1], apz=ap[:, 2],
               kx=k[:, 0], ky=k[:, 1], kz=k[:, 2], bx=b[:, 0], by=b[:, 1], bz=b[:, 2],
               bpx=p[:, 0], bpy=p[:, 1], bpz=p[:, 2])
    zv = vertex[ev, 2]
    in_pair = np.isin(rows, pair.ravel())
    z_a = np.where(in_pair, zv, -np.inf)                  # level a: only the two vertex tracks search
    z_b = np.where(tr["acc"][rows], zv, -np.inf)          # level b: every track in the SST1 acceptance
    return trk, ev, z_a, z_b, rows


MASS = {11: 0.000511, 13: 0.10566, 211: 0.13957, 321: 0.49368, 2212: 0.93827, 3112: 1.19745, 3222: 1.18937, 3312: 1.32171,
        3334: 1.67245}
C_M_NS = 0.299792458


def common_clock(part, tr, rows, ev, pair, n_ev):
    """Common event clock t_b [ns] per track (ISSUES 11; same definition as results_rerun/common_clock/build_tb.py v2,
    26 Nov 2026, there for the MS7 cache only). reco.own_hits / sbt.own_hits time a track's hits as -L(plane -> B)/c + t_b
    and reco.measure adds t_b to the track time, so the clock of every track is anchored at its start x0 (true time t0):
        t_b = t0 + |B - x0| / c - t_ref,   t_ref = mean true arrival at B of the two pair tracks (t0 + |B - x0| / (beta c)).
    For the scattered beam muon x0 is the interaction vertex, so its upstream hits (parent path) are at t0 - d/c.
    Returns (t_b per track, t_ref per event); bin/sbt_prepare.py times the own SBT deposits from the same t_ref.
    On only with VETO_COMMON_CLOCK=1 (the caches of the 2 % re-run, 4 Dec 2026, are made without it)."""
    r = tr["row"][rows]
    x0, b = tr["v"][rows], tr["b"][rows]
    t0 = np.asarray(part["t0"], float)[r]
    p = np.linalg.norm(tr["p"][rows], axis=1)
    m = np.array([MASS.get(abs(int(c)), 0.13957) for c in part["pdg"][r]])
    L = np.linalg.norm(b - x0, axis=1)
    t_arr = t0 + L * np.hypot(p, m) / (p * C_M_NS)
    in_pair = np.isin(rows, pair.ravel())
    s = np.bincount(ev[in_pair], t_arr[in_pair], minlength=n_ev)
    n = np.bincount(ev[in_pair], minlength=n_ev)
    ref = np.divide(s, n, out=np.full(n_ev, np.nan), where=n > 0)
    return np.nan_to_num(t0 + L / C_M_NS - ref[ev]), ref


def parent_crossed(inter, sel, muons, design):
    """Truth (level c): the parent muon of each selected interaction crossed a plane upstream of the vertex."""
    mrow = inter["muon"][sel]
    tr = {f"{s}{c}": np.asarray(muons[f"{c}_30" if s == "a" else f"{c}_82"][mrow], float) for s in "ab" for c in "xyz"}
    tr.update({f"k{c}": np.asarray(muons[f"k{c}"][mrow], float) for c in "xyz"})
    tr["apz"] = np.asarray(muons["pz_30"][mrow], float)
    zint = inter["z"][sel]
    hit = np.zeros(len(sel), bool)
    for plane in design.planes:
        _, _, _, ok = reco.true_crossing(tr, plane)
        hit |= ok & (plane.z < zint + 1e-3)      # a plane at the vertex counts (interactions in the plane)
    return hit


CL90 = 2.30   # Poisson 90 % CL upper limit for 0 observed events


def ul90(w):
    """90 % CL upper limit [same units as w] when none of the weighted events w survives (Guglielmo 18 Nov 2026):
    2.30 x the effective weight of one event, sum(w^2) / sum(w), of the sample before tagging."""
    w = np.asarray(w, float)
    return float(CL90 * (w ** 2).sum() / w.sum()) if len(w) and w.sum() > 0 else 0.0


def bootstrap(w, groups, n_boot=200, rng=None):
    """1-sigma error of sum(w), resampling the groups (input muons) with replacement; at least sum / sqrt(number of
    groups), so that a sum resting on one input muon gets 100 % (the bootstrap cannot vary a single group)."""
    if not len(w):
        return 0.0
    rng = rng or np.random.default_rng(0)
    g, inv = np.unique(groups, return_inverse=True)
    wg = np.bincount(inv, weights=w)
    sums = [wg[rng.integers(0, len(wg), len(wg))].sum() for _ in range(n_boot)]
    return float(max(np.std(sums), w.sum() / np.sqrt(len(wg))))


def evaluate(inter, part, design, maps, cfg, rng, muons=None, levels=("a", "b"), max_tracks="cfg", g4=None):
    """Selection and veto of one design's interactions. inter / part: the int_* / part_* arrays of fastveto
    (muons: the muon dataset the interactions were drawn from, for the parents; None for neutrinos; g4: the Geant4
    transport of some interactions, bin/g4_vessel_transport.py, used for their tracks instead of straight lines).
    Returns per target: interactions, selected and surviving (a, b, c) per 15 years, errors, counts."""
    n_inter = len(inter["weight"])
    tr = charged_tracks(part, g4)
    sel, pair, vertex = select(tr, n_inter, cfg=cfg)
    max_tracks = cfg.max_tracks if max_tracks == "cfg" else max_tracks
    if max_tracks is not None and len(sel):        # selection: at most max_tracks reconstructed tracks in the event
        n_acc = np.bincount(tr["inter"][tr["acc"]], minlength=n_inter)[sel]
        keep = n_acc <= max_tracks
        sel, pair, vertex = sel[keep], pair[keep], vertex[keep]
    w15 = inter["weight"] * SPILLS_15Y
    survive = {}
    strip_tagged = None
    if len(sel):
        trk, ev, z_a, z_b, _ = event_tracks(inter, tr, sel, pair, vertex, muons)
        v0 = dict(vtx=vertex, pvis=tr["p"][pair[:, 0]] + tr["p"][pair[:, 1]])
        scfg = getattr(design, "sbt", None)
        if scfg and (scfg.get("selftag_hits") or scfg.get("zone_rule")):   # D19: the interaction's own LS deposits
            from . import sbt_material
            v0["sbt_hits"] = sbt_material.own_hits_from_part(sel, inter, part, tr, pair, scfg,
                                                             np.random.default_rng(int(rng.integers(2 ** 31))), muons)
        for lev, z in (("a", z_a), ("b", z_b)):
            if lev in levels:
                r = reco.run_events(trk, ev, z, design, maps, cfg, rng, v0=v0)
                survive[lev] = ~r["vetoed"][:len(sel)]
        survive["c"] = ~parent_crossed(inter, sel, muons, design) if muons is not None else np.ones(len(sel), bool)
        strips = getattr(design, "shield_strips", None)
        if strips is not None and len(strips["stations"]):   # silicon strip stations at the MS7 exit (16 Nov 2026)
            from . import shield_strips
            st = shield_strips.tag_events(strips, part, inter["z"], None, sel, vertex, tr["p"][pair[:, 0]] + tr["p"][pair[:, 1]], rng)
            strip_tagged = st["tagged"]
            for lev in list(survive):
                survive[lev] = survive[lev] & ~strip_tagged
    groups = inter["evt_n"] if "evt_n" in inter else np.arange(n_inter)
    diag = {}
    if len(sel) and muons is not None:           # why level b misses: per selected event
        beam = np.nonzero(tr["beam"])[0]
        b_of = np.full(n_inter, -1); b_of[tr["inter"][beam]] = beam
        bi = b_of[sel]
        has = bi >= 0
        mrow = inter["muon"][sel]
        pin = np.stack([np.asarray(muons[f"p{c}_30"][mrow], float) for c in "xyz"], 1)
        pout = np.where(has[:, None], tr["p"][np.maximum(bi, 0)], np.nan)
        cosang = (pin * pout).sum(1) / np.linalg.norm(pin, axis=1) / np.linalg.norm(pout, axis=1)
        diag = dict(beam_reconstructed=has & tr["acc"][np.maximum(bi, 0)], beam_in_pair=has & np.isin(bi, pair.ravel()),
                    parent_tagged=~survive["c"], angle_mrad=1e3 * np.arccos(np.clip(cosang, -1, 1)),
                    parent_p=np.linalg.norm(pin, axis=1))
    out = {}
    for code in np.unique(inter["code"]):
        m_all = inter["code"] == code
        name = target_name(code, design)
        m_sel = inter["code"][sel] == code
        row = dict(interactions=float(w15[m_all].sum()), n_interactions=int(m_all.sum()),
                   selected=float(w15[sel][m_sel].sum()), n_selected=int(m_sel.sum()),
                   selected_err=bootstrap(w15[sel][m_sel], groups[sel][m_sel], rng=rng))
        if strip_tagged is not None:
            ws_ = w15[sel][m_sel]
            row["strip_tagged_frac"] = float((ws_ * strip_tagged[m_sel]).sum() / max(ws_.sum(), 1e-300))
            row["strip_tagged_15y"] = float((ws_ * strip_tagged[m_sel]).sum())
        for lev, s in survive.items():
            mm = m_sel & s
            row[f"survive_{lev}"] = float(w15[sel][mm].sum())
            row[f"survive_{lev}_err"] = bootstrap(w15[sel][mm], groups[sel][mm], rng=rng)
            row[f"n_survive_{lev}"] = int(mm.sum())
        if diag:
            ws = w15[sel][m_sel]
            frac = lambda k: float((ws * diag[k][m_sel]).sum() / max(ws.sum(), 1e-300))
            row["diag"] = dict(beam_reconstructed=frac("beam_reconstructed"), beam_in_pair=frac("beam_in_pair"),
                               parent_tagged=frac("parent_tagged"),
                               angle_mrad_median=float(np.nanmedian(diag["angle_mrad"][m_sel])) if m_sel.any() else None,
                               parent_p_median=float(np.median(diag["parent_p"][m_sel])) if m_sel.any() else None)
            if "b" in survive and m_sel.any():
                miss = m_sel & survive["b"] & diag["parent_tagged"]
                row["diag"]["b_missed_but_taggable_15y"] = float(w15[sel][miss].sum())
                row["diag"]["missed_angle_mrad_median"] = float(np.nanmedian(diag["angle_mrad"][miss])) if miss.any() else None
                row["diag"]["missed_beam_reconstructed"] = float((w15[sel] * diag["beam_reconstructed"])[miss].sum()
                                                                 / max(w15[sel][miss].sum(), 1e-300))
        out[name] = row
    return out


# ---------------------------------------------------------------- cached, for the objective
DESIGN_FREE_CODES = (0, 1, 2, 8)   # helium, air, wall (Mylar): drawn from the muon dataset alone, the same for every design


def prepare(inter, part, cfg, muons=None, codes=DESIGN_FREE_CODES, g4=None):
    """Everything before the veto, for the design-independent targets: the selected events (cfg.ip_max,
    cfg.max_tracks) with their tracks in reco's format. The planes' own interactions are left out: in every
    design studied they are either never selected (fins, outside the vessel) or always vetoed by the parent's
    hit in that very plane (UBT). Returns a flat dict of arrays (np.savez-able)."""
    keep = np.isin(inter["code"], codes)
    idx = np.nonzero(keep)[0]
    inter = {k: v[idx] for k, v in inter.items()}
    pmask = np.isin(part["int"], idx)
    remap = np.full(len(keep), -1); remap[idx] = np.arange(len(idx))
    part = {k: v[pmask] for k, v in part.items()}
    part["int"] = remap[part["int"]]
    n_inter = len(idx)
    if g4 is not None:                                   # renumber the Geant4 crossings to the kept interactions
        keep_g = np.isin(g4["inter"], idx)
        rowmap = np.full(len(pmask), -1); rowmap[np.nonzero(pmask)[0]] = np.arange(pmask.sum())
        g4 = {k: (v[keep_g] if k != "transported" else v) for k, v in g4.items()}
        g4["inter"] = remap[g4["inter"]]
        g4["row"] = np.where(g4["row"] >= 0, rowmap[np.maximum(g4["row"], 0)], -1)
        tt = np.asarray(g4["transported"]); g4["transported"] = remap[tt[np.isin(tt, idx)]]
    tr = charged_tracks(part, g4)
    sel, pair, vertex = select(tr, n_inter, cfg=cfg)
    if cfg.max_tracks is not None and len(sel):
        n_acc = np.bincount(tr["inter"][tr["acc"]], minlength=n_inter)[sel]
        sel, pair, vertex = sel[n_acc <= cfg.max_tracks], pair[n_acc <= cfg.max_tracks], vertex[n_acc <= cfg.max_tracks]
    out = dict(event_weight15=inter["weight"][sel] * SPILLS_15Y, event_code=inter["code"][sel],
               event_group=(inter["evt_n"] if "evt_n" in inter else np.arange(n_inter))[sel],
               event_zint=inter["z"][sel], event_muon=(inter["muon"][sel] if "muon" in inter else np.full(len(sel), -1)),
               interactions15={int(c): float(inter["weight"][inter["code"] == c].sum() * SPILLS_15Y) for c in codes})
    out["interactions15"] = np.array([out["interactions15"].get(c, 0.0) for c in codes])
    out["event_inter"] = idx[sel]                         # row of each selected event in the input inter (D19: own deposits)
    out["codes"] = np.array(codes)
    if len(sel):
        trk, ev, z_a, z_b, rows_tr = event_tracks(inter, tr, sel, pair, vertex, muons)
        out.update({f"trk_{k}": v for k, v in trk.items()}, track_event=ev, track_z_a=z_a, track_z_b=z_b)
        if os.environ.get("VETO_COMMON_CLOCK") == "1" and "t0" in part:     # ISSUES 11 (4 Dec 2026): t_b in every cache
            out["trk_t_b"], out["event_t_ref"] = common_clock(part, tr, rows_tr, ev, pair, len(sel))
        # for the shield-end strip stations (16 Nov 2026): vertex, visible momentum and the exit-plane hits of the products
        from . import shield_strips
        pos = np.full(n_inter, -1); pos[sel] = np.arange(len(sel))
        he, hx, hy, htx, hty = shield_strips.exit_hits(part["int"], part["pdg"], part["p"], part["v"], slopes=True)
        k = pos[he] >= 0
        out.update(event_vtx=vertex, event_pvis=tr["p"][pair[:, 0]] + tr["p"][pair[:, 1]],
                   strip_hit_event=pos[he[k]], strip_hit_x=hx[k], strip_hit_y=hy[k], strip_hit_tx=htx[k], strip_hit_ty=hty[k],
                   strip_parent_row=np.full(len(sel), -1))      # set by the caller when the parents are MS7 muons
    return out


def veto(prep, design, maps, cfg, rng, level="b", muons=None):
    """Veto of the prepared events for one design: surviving events per 15 years per target, bootstrap errors
    over input muons, counts; and the truth bound (parent crossed a plane upstream) if muons are given."""
    w, code, grp = prep["event_weight15"], prep["event_code"], prep["event_group"]
    n = len(w)
    surv = np.zeros(0, bool)
    scfg = getattr(design, "sbt", None)
    exists = np.ones(n, bool)
    if "sbt_material" in prep:          # D19 (bin/sbt_prepare.py): the SBT material exists only where the design has SBT cells
        from . import sbt as _sbt, sbt_material as _sm
        _sm.register()                               # target names 9101-9104
        if not scfg:
            exists[:] = False
        else:
            ring = np.clip(np.searchsorted(_sbt.RING_EDGES, prep["event_zint"], side="right") - 1, 0, _sbt.N_RING - 1)
            exists = np.isin(ring, scfg["cell_rings"])
    exists_ring = exists.copy()
    if "event_beyond_stop" in prep and scfg and scfg.get("shell_energy_loss"):   # D19: beyond the parent's stopping point
        exists &= ~np.asarray(prep["event_beyond_stop"], bool)
    if n:
        trk = {k[4:]: prep[k] for k in prep if k.startswith("trk_")}
        z = prep["track_z_b" if level == "b" else "track_z_a"]
        v0 = dict(vtx=prep["event_vtx"], pvis=prep["event_pvis"]) if "event_vtx" in prep else None
        if v0 is not None and "sbt_dep_event" in prep and scfg and (scfg.get("selftag_hits") or scfg.get("zone_rule")):
            from . import sbt_material
            d = sbt_material.fired(dict(pid=prep["sbt_dep_event"], cell=prep["sbt_dep_cell"], edep=prep["sbt_dep_edep"],
                                        t=prep["sbt_dep_t"]), scfg, np.random.default_rng(int(rng.integers(2 ** 31))))
            v0["sbt_hits"] = dict(event=d["pid"].astype(np.int64), cell=d["cell"].astype(np.int64), t=d["t"])
        surv = ~reco.run_events(trk, prep["track_event"], z, design, maps, cfg, rng, v0=v0)["vetoed"][:n]
        strips = getattr(design, "shield_strips", None)
        if strips is not None and len(strips["stations"]) and "event_vtx" in prep:     # shield-end strip stations
            from . import shield_strips
            if "strip_hit_tx" in prep:                    # layers: products back to each layer, parent muon upstream
                hits = shield_strips.layer_hits(strips, prep["strip_hit_event"], prep["strip_hit_x"], prep["strip_hit_y"],
                                                prep["strip_hit_tx"], prep["strip_hit_ty"], prep["event_zint"],
                                                prep.get("strip_parent_row", np.full(n, -1)), rng)
            else:                                         # older caches: exit-face hits only
                hits = shield_strips.on_stations(strips, prep["strip_hit_event"], prep["strip_hit_x"], prep["strip_hit_y"], rng)
            strips = dict(strips, random=getattr(cfg, "random_hits", False))
            surv &= ~shield_strips.tag(strips, prep["event_vtx"], prep["event_pvis"], rng, hits=hits)["tagged"]
    if n and not exists.all():                       # no SBT material there: those events do not exist for this design
        w = np.where(exists, w, 0.0)
    out = {}
    for i, c in enumerate(prep["codes"]):
        m = code == c
        out[CODE_NAMES.get(int(c), str(int(c)))] = dict(interactions=float(prep["interactions15"][i]) * float(exists_ring.mean() if n else 1.0),
                                       selected=float(w[m].sum()),
                                       n_selected=int(m.sum()), survive=float(w[m & surv].sum()),
                                       survive_err=bootstrap(w[m & surv], grp[m & surv], rng=rng),
                                       n_survive=int((m & surv).sum()))
    total = sum(r["survive"] for r in out.values())
    err = bootstrap(w[surv], grp[surv], rng=rng) if n else 0.0
    return dict(per_target=out, total=float(total), total_err=float(err), n_events=int(n), n_survive=int(surv.sum()),
                ul90=(ul90(w[exists]) if n else 0.0) if not (n and (surv & exists).any()) else None)   # 90 % CL if none left
