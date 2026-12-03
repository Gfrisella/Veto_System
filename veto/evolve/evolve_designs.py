#!/usr/bin/env python3
"""AlphaEvolve-style search over veto designs: an LLM proposes design JSONs, the cluster scores them.

Same recipe as supply2/srq_alphaevolve/evolve_heuristic.py, with designs instead of code:
  1. a population of designs (seeded with designs/*.json) and their evaluation reports;
  2. each generation, children are proposed by the LLM from a rank-weighted parent, the top of the
     population as inspiration and a directive (refine / explore / combine), with the full problem
     context: geometry and limits, the JSON schema, technologies, where the muons are, the objective;
  3. all children of a generation are evaluated in parallel on the cluster (evaluate_designs.py,
     sent over our SSH proxy: the LLM key never leaves this machine);
  4. truncation selection on the reward of objective.py (veto.objective on the run_reco result);
  5. at the end the best designs are re-evaluated with other random seeds (--confirm-top, --confirm-seeds):
     rewards differ by about their statistical error from seed to seed, best.json is the best mean.
Every candidate, its report and the LLM's rationale go to results/evolve/<run>/history.jsonl; the best
design so far is written to results/evolve/<run>/best.json (a normal designs/*.json file).

  bin/remote.sh sync                                  # once, so the cluster has the current code
  evolve/evolve_designs.py --generations 10 --children 8                 # Claude Code CLI, sonnet
  evolve/evolve_designs.py --model opus --generations 20
  evolve/evolve_designs.py --backend codex --effort high                  # OpenAI Codex CLI (ChatGPT login)
  evolve/evolve_designs.py --backend openrouter --model anthropic/claude-sonnet-4.5
  evolve/run_on_cluster.sh                            # everything on farm-gpu3 (LLM there too), in tmux

LLM backends: "claude" runs the Claude Code CLI headless (`claude -p`, the user's own login, no tools,
no session saved, run from an empty directory); "codex" runs `codex exec` the same way (ephemeral, user
config ignored, read-only sandbox, empty directory) on the user's ChatGPT login; "openrouter" reads OPENROUTER_API_KEY from the
environment, else from the .env file at --env-file (default: the supply2 project's .env).
"""

import argparse
import functools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VETO = HERE.parent
sys.path[:0] = [str(HERE), str(VETO / "lib")]

import objective  # noqa: E402
from veto import design as dsg  # noqa: E402
from veto import geometry as geo  # noqa: E402
from veto import muon_types as mt  # noqa: E402
from veto import paths  # noqa: E402
from veto import budget  # noqa: E402
from veto import technology as tech  # noqa: E402

print = functools.partial(print, flush=True)

REMOTE_VETO = "/disk/users/sqasim/workspace/uzh/Veto_System/veto"
EXEC = "bash /disk/lhcb_data/sqasim/images/shared/exec_cudabear_november_2025.sh python3"
SEEDS = ["R1_ubt_only", "R2_sbt_ubt"]   # Guglielmo 16 Nov 2026: the reference designs only (old D / E designs dropped)
DIRECTIVES = {
    "refine": "Refine the parent: keep its structure, fix its clearest weakness from the report "
              "(a violation first: a plane over its rate limit or the budget; then a plane costing signal "
              "for little veto, a gap that lets muons through, or cost that buys nothing).",
    "explore": "Try a substantially different layout from the parent (other fin positions, reaches, heights, "
               "technologies, or fewer / more fins), even at a risk.",
    "combine": "Combine the strongest ideas of the parent and the inspirations into one design.",
}


# ------------------------------------------------------------------ problem context for the LLM
def flux_summary():
    """Muons per spill crossing fin planes, per side, z and band of distance from the vessel wall."""
    f = np.load(paths.results_dir() / "reco" / paths.RECO_INPUTS)
    maps, zs, ub, yb = f["fin_maps"], f["z_slices"], f["u_bins"], f["y_bins"]
    uc, yc = 0.5 * (ub[1:] + ub[:-1]), 0.5 * (yb[1:] + yb[:-1])
    bands = [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5)]
    lines = ["Muons per spill (1 s spill, i.e. Hz) crossing an x-y plane at z, outside the vessel, per m^2,",
             "averaged in bands of distance u from the vessel wall, for |y| < 1 m and 1 < |y| < 3 m:"]
    for s_idx, side in ((1, "right (-x)"), (0, "left (+x)")):
        for z in (30.6, 40.6, 50.6, 60.6, 70.6, 80.6):
            iz = int(np.argmin(np.abs(zs - z)))
            cells = []
            for ylo, yhi in ((0, 1), (1, 3)):
                ym = (np.abs(yc) >= ylo) & (np.abs(yc) < yhi)
                vals = []
                for a, b in bands:
                    um = (uc >= a) & (uc < b)
                    area = (b - a) * (np.diff(yb)[ym].sum())
                    vals.append(f"{maps[s_idx, iz][np.ix_(um, ym)].sum() / area:.1e}")
                cells.append(f"|y|{'<1' if ylo == 0 else ' 1-3'}: " + " ".join(vals))
            lines.append(f"  {side:<10} z={z:5.1f}  u bands {[f'{a}-{b}' for a, b in bands]}  " + "  ".join(cells))
    f.close()
    return "\n".join(lines)


def technology_table():
    rows = []
    for key, t in tech.TECHNOLOGIES.items():
        timing = f"{t['sigma_t'] * 1e9:.2f} ns" if t["sigma_t"] else f"drift window {t['time_window'] * 1e9:.0f} ns"
        rows.append(f"  {key:<6} {t['name']}: pitch {t['pitch'] * 1e3:g} mm, timing {timing}, "
                    f"veto window {'+-%.1f ns' % (t['veto_window'] * 1e9) if t['veto_window'] else '+-3 sigma'}, "
                    f"efficiency {t['efficiency']}, x0 {tech.x0(t) * 100:.2f} % per plane, "
                    + ("" if GRID == "modules" else f"cost {budget.drachma(tech.module_cost(key) / (tech.MODULES[tech.ALIASES.get(key, key)]['size'][0] * tech.MODULES[tech.ALIASES.get(key, key)]['size'][1])):.2f} drachmas per m^2, ")
                    + f"rate limit {t['max_rate'] or '-'} Hz/cm^2, {t['max_channel_rate'] or '-'} Hz per channel")
        if GRID == "modules":
            m = tech.MODULES[key]
            rows.append(f"         module {m['size'][0]:g} x {m['size'][1]:g} m (u x y) = {int(round(m['size'][0] / tech.SLOT))} x "
                        f"{int(round(m['size'][1] / tech.SLOT))} slots, dead frame {m['frame'] * 100:g} cm "
                        f"({'readout end, y_hi' if m['frame_edges'] == 'y_hi' else 'every edge'}), "
                        f"cost {budget.drachma(tech.module_cost(key)):.2f} drachmas per module")
    return "\n".join(rows)


CONTINUOUS_FORMAT = f"""DESIGN JSON (all lengths in metres; omit a block to get its default, "ubt_tiles": null / "sbt": null /
"shield_strips": null switch that system off):
{{"name": "<short unique name>", "description": "<one line>", "frame": "fairship-2026", "ubt_layout": "2026-11-11",
  "ubt": {{"y_lo": -1.35, "y_hi": 1.35}},
  "ubt_tiles": {{"half_x": 2.0, "y_lo": -2.0, "y_hi": 2.0,
                "regions": [{{"x": [-1.0, 1.0], "y": [-2.0, 2.0], "technology": "tile"}},
                            {{"x": [-2.0, -1.0], "y": [-0.6, 0.6], "technology": "tile2"}}, ...]}},
  "fins": [{{"side": "right"|"left", "z": 46.13, "length": 3.0, "y_lo": -3.0, "y_hi": 3.0, "tilt": 0, "technology": "tile"}}, ...],
  "sbt": {{"ring_set": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "threshold_mev": 30.0, "mode": "pointing"}},
  "shield_strips": {{"layers": [29.39, 29.59, 29.79], "stations": [[-1.2, 0.15], [-0.9, 0.15], ...], "size": 0.3,
                    "rule": "point", "theta": 0.01, "time_window_ns": 1.5}},
  "detector": {{"v0_rule": {{"p_max": 20.0, "theta_p": 0.25, "early_tof": true}}}}}}
- "ubt": the vertical-straw station at z = {geo.Z_UBT_STRAW:.2f} on the window (|x| < 0.5); y extent at least -1.35 .. 1.35.
  Two optional straw upgrades (off by default and in R1 / R2 / R3): "straw_t0_sigma_ns": 3.0 (segment t0 from the drift
  times: time window +- 3 sigma instead of the 50 ns drift window; ~-0.6 points of signal loss) and "segment_cut": true
  (>= 4 of 6 layers with a segment slope matching the track: rejects ~95 % of the steep EM debris; ~-1 point). No extra
  cost in the model (same channels; t0 needs drift-time readout).
- "ubt_tiles": the tile plane at z = {geo.Z_UBT_TILES:.2f}, |x| < half_x, y_lo .. y_hi; "regions" are non-overlapping rectangles
  that tile it, each "tile" (4 x 4 cm) or "tile2" (2 x 2 cm, for the flames at 1 < |x| < 2, |y| < 0.6). Default: R1's plane.
- Fins at the entrance z are dropped (the tile plane covers it); fins further downstream are allowed.
- "sbt": the Surround Background Tagger on the four vessel walls, in TEN full rings around the vessel (SR-389), ring k
  covering about z = 31.1 + 5 k .. 36.1 + 5 k m; "ring_set" lists the instrumented rings (any subset; each ring is a full
  ring around the vessel). Cost scales with the instrumented area (ring 0 ~16, ring 9 ~33 drachmas).
  "mode": "pointing" (recommended; "any" vetoes on any SBT hit in time and loses ~15 % of the signal).
  The SBT physics model is FIXED by the evaluator for every design, as in R2 / R3 (D19): v0_line, selftag_hits, zone rule,
  scattering and mean energy loss of the muons in the shell, random-hit rate x4 (cavern back-scatter, e / gamma). Only
  "ring_set" / "faces", "threshold_mev" and "mode" are yours; other keys in the "sbt" block are ignored.
- "shield_strips": silicon strip stations (size x size m), the same x-y layout repeated on each z in "layers" (inside the
  MS7 iron 29.39 .. 29.89, default one layer at the exit face 29.90), superimposed on the shield; centres [x, y] (the MS7 iron box is |x| < 1.71, |y| < 1.27; the V0 parents are in the return yokes, 1 < |x| < 1.7,
  more on the cavern-wall side -x). They tag the MS7 V0 background (a muon interacting in the last iron, a K_L / K_S /
  Lambda decaying in the vessel): the V0 vertex is traced back along its visible momentum to z = 29.90 and the products
  of the interaction are looked for within r0 + theta x distance; "rule" "point" (>= 1 hit) or "vertex" (>= 2 hits).
  Each 20 x 20 cm station ~2 100 channels, ~1.3 drachmas; up to ~45 MHz per station (random hits cost signal only
  if a signal vertex traces back onto a station, which is rare: signal points to the target). "time_window_ns" is the
  half window of a strip hit (R3: 1.5).
- "detector": {{"v0_rule": {{...}}}}: the V0 rule on the planes (UBT): every vertex candidate is also traced back as a NEUTRAL
  from its vertex along its visible momentum to every plane upstream, and ANY hit within r0 + theta_ev x distance, in a
  window opened early_ns before a light-speed back-extrapolation, tags it (the other products of the interaction that made
  a K_L / K_S / Lambda). Keys (defaults): "theta" 0.025 rad, "r0" 0.05 m, "early_ns" 3.0, "min_hits" 1, "p_max" null
  (apply only to candidates with visible momentum below p_max GeV), "theta_p" null (theta_ev = max(theta, theta_p / p_vis):
  wider for slow candidates, whose missing neutrino makes the largest angle), "early_tof" false (open the early window by
  the K_L time of flight from the return yoke at the candidate's momentum, up to 6 ns), "yoke" false with "yoke_theta" 0.08
  (also try back-trace lines toward the two return-yoke legs; costly in signal). Omit "v0_rule" for no rule. The rule
  removes the MS7 K_L and the K_L made in the SBT material, but its disc is large far from the UBT (R3: 0.6-2.9 m for
  vertices 23-50 m downstream), so it costs signal through the random UBT hits in that disc.

REFERENCE DESIGNS (full Nov-4 sample, per 15 years, full selection; signal lost full / partial; code 0eb5209, 18 Nov 2026):
- R1 (UBT only, 99.7 drachmas): MS7 muon V0 1.70e4, muon interactions in the vessel 69.5, neutrinos in the vessel 3.4 and
  in MS7 2.6, rock x muon pairs 0.59; signal lost 2.45 / 2.24 %; single SST1 muons tagged 64 %.
- R2 (R1 + full SBT + V0 rule p_max 20, theta_p 0.25, early_tof; 333.5 = the budget; V0 rule added 18 Nov 2026, Slurm
  2125101): MS7 muon V0 0.67, SBT-material K_L < 13, muon interactions in the vessel 1.3, neutrinos in the vessel 1.09 and
  in MS7 0.70; signal lost 6.7 / 9.7 % (9.3 / 14.1 % if the UBT random rate is twice the model's); single SST1 muons
  tagged 95 %. Without the V0 rule R2 left MS7 muon V0 1.42e4 and SBT-material K_L 112 for 5.0 / 5.2 % signal lost: the
  rule is now R2's main signal cost, so cheaper / narrower ways to kill the V0 background are worth exploring.
- R3 (R2 + 3 x 8 strip stations in MS7; 378.7, over the budget): MS7 muon V0 0.7, SBT-material 0, muon interactions in
  the vessel 1.3, neutrinos in the vessel 1.13 and in MS7 0.70; signal lost 6.8 / 10.2 % (9.2 / 14.9 % if the UBT random
  rate is twice the model's: the V0 rule's large disc is the cost). With the V0 rule in R2 the strips add little.
Combinatorial muon pairs: none left in R2 / R3 (statistics: < 0.05 at 90 % CL). The score counts a class with no simulated
survivor as 0. The one muon interaction in the helium left by R2 and R3 (1.3 / 15 y, a single simulated event) is a
157 GeV muon kinked by ~5 mrad at z = 73.8 m."""
GRID = "continuous"   # 16 Nov 2026: the reference designs are continuous ("modules": the 50 cm module grid of A7)   # A7 (2026-11-05): designs on the 50 cm module grid ("continuous": the old free lengths)

MODULE_FORMAT = f"""DESIGN JSON (module grid, ISSUES A7):
{{"name": "<short unique name>", "description": "<one line>",
  "ubt": {{"y0": -1.5, "modules": [{{"tech": "straw", "u": 0, "y": 0}}, {{"tech": "straw", "u": 0, "y": 2}},
                                  {{"tech": "straw", "u": 0, "y": 4}}]}},
  "fins": [{{"side": "right"|"left", "z": {geo.Z_UBT:.2f}, "tilt": 0, "y0": -3.0,
            "modules": [{{"tech": "tile2", "u": 0, "y": 5, "stations": 1}}, ...]}}, ...],
  "detector": {{}}}}
Every plane is a grid of {tech.SLOT:g} x {tech.SLOT:g} m slots: u = slot index outward from the fin's inner edge on the vessel
wall (UBT: from x = -0.5), y = slot index upward from y0 (fins -3.0, UBT -1.5). A module occupies its technology's
footprint in slots (table above) starting at (u, y); modules must not overlap; technologies can be mixed slot by slot;
"stations" (1-3) stacks identical modules in z at that place. Each module has a dead frame (no hits there). Right fins
must stay inside the cavern wall (room = 4.56 - X(z) m), nothing below y = -3.2. Cost = sum of the modules."""


def system_prompt():
    return f"""You design the background tagging (veto) of the SHiP decay vessel: the Upstream Background Tagger (UBT), the
Surround Background Tagger (SBT), optional fins and optional silicon strip stations at the end of the muon shield. You propose
COMPLETE design JSON files; each is simulated and reconstructed (muon-pair background candidates, muon and neutrino
interactions in and around the vessel, the MS7 V0 background, signal decays, single muons) and scored. Goal: the highest score.
COSTS are in DRACHMAS (1 drachma = one 0.5 x 0.5 m module of 4 x 4 cm tiles). The two reference designs are R1 (UBT only,
~100 drachmas) and R2 (full SBT + UBT, ~334 drachmas = the budget).

GEOMETRY (metres; z along the beam; looking from the target, right = -x, left = +x):
- Muon shield ends at z = 29.89 (last magnet MS7: iron |x| < 1.71, |y| < 1.27, z 29.39 .. 29.89).
- Decay vessel: frustum z = {geo.Z_VESSEL_MIN:.2f} .. {geo.Z_VESSEL_MAX:.2f}, half widths x 0.5 -> 2.0, y 1.35 -> 3.0. SST1 tracker at
  z = {geo.Z_SST1:.2f} (|x| < 2, |y| < 3), spectrometer and timing detector at z = {geo.Z_TIMING:.2f}. Cavern wall x = -4.56, floor y = -3.36.
- Fins (optional): thin vertical x-y planes at a z downstream of the entrance, inner edge on the vessel side wall
  (|x| = X(z) = 0.5 + 0.03 (z - {geo.Z_VESSEL_MIN:.2f})), reaching out by `length`, y_lo (>= -3.2) .. y_hi; tilt 0.

HOW THE VETO WORKS: every spectrometer track is extrapolated backwards in a straight line to every plane upstream of its
vertex; a hit in a space window (grows with distance and 1/p) and time window explains it. The SBT is searched along the
wall around the line's crossing point (window r / sin(alpha)). A muon pair is vetoed if either muon is explained; an
interaction if any of its tracks is. Signal (a neutral from the target decaying in the vessel) has no hits of its own and is
lost only when RANDOM hits fall in its windows: signal loss grows with the local rate x cell size x time window.
The UBT tile plane sees ~1.3e9 muons/s, almost all in the two flame blocks next to the window; the SBT tags muons entering
through the walls and bounced muons; the strips are the only handle on the MS7 V0 (neutral, it crosses no plane).

TECHNOLOGIES:
{technology_table()}

WHERE THE MUONS ARE:
{flux_summary()}

RATE LIMITS: a plane's peak rate per channel (or per cm^2) is set by its technology's pitch and the muon
density where it sits (table above); readout cell sizes do not change it. The report of every design lists
each plane's peak rate next to its limit.

OBJECTIVE (the reward; higher is better):
{objective.__doc__}

{MODULE_FORMAT if GRID == "modules" else CONTINUOUS_FORMAT}
BUDGET: the cost of the full SBT + UBT configuration (R2), ~334 drachmas; above it a design is penalised like a rate violation.
"detector": {{"cone_mrad": ..}} (the vertex cone) is FIXED at 0 by the evaluator (Guglielmo 18 Nov 2026: it costs signal).
"detector": {{"bounce_r_slope": .., "bounce_r0": ..}} tune the second search window for muons that bounced off the cavern
wall / floor (ISSUES A2): mirrored line from the bounce point, radius bounce_r0 (m; default the track's own window) +
bounce_r_slope x distance from the bounce point. Wider catches more bounced muons but more random hits (signal).
Values are clamped to the range of bin/scan_bounce.py around its best start value; omit them to use the start.
"stations": 2 (or 3) in the "ubt" or a fin entry: identical layers behind each other read out as an OR, plane
inefficiency 1e-3 -> 1e-6, n x channels, cost and material; rates and random hits as one station.
A fin may also give "cell_u"/"cell_y" (readout cell size, m) to read a technology out more coarsely: this only
loses signal (bigger search windows), it changes neither rates, channels nor cost.
Each evaluation reports: reward +- error, feasibility and violations, the reward terms and the sensitivity, false vertices in 15 years,
signal efficiency, cost, how often the muons of the background pairs escape the veto per type, and per plane:
peak rates vs limits, cost, signal decays it loses (random hits) and background pairs it vetoes (a pair is
often vetoed by several planes, so these overlap).

Return JSON only: {{"design": <the complete design JSON>, "rationale": "<two sentences: what you changed and why>"}}"""


def compact(report):
    """The parts of an evaluation report the LLM needs, rounded."""
    if report.get("error"):
        return {"error": report["error"]}
    sc, r = objective.evaluate(report), report["result"]
    bg, sg = sc["confusion"]["background"], sc["confusion"]["signal"]
    rates = {p["plane"]: p for p in r["planes"]}
    lost, vetoed = r["signal"].get("FP_by_plane", {}), r["background"].get("veto_by_plane", {})
    planes = []
    for g in report["planes"]:
        p = rates[g["name"]]
        t = tech.TECHNOLOGIES.get(p["technology"]) if p["technology"] else None
        ch_limit = t.get("max_channel_rate") if t else None
        planes.append({
            "name": g["name"], "tech": g["technology"], "reach": g["reach_m"], "y": [g["y_lo"], g["y_hi"]],
            "muons_per_s": f"{p['rate']:.2g}",
            "peak_MHz_per_channel": round(p["peak_channel_hz"] / 1e6, 3),
            "limit_MHz_per_channel": ch_limit / 1e6 if ch_limit else None,
            "peak_Hz_per_cm2": f"{p['peak_hz_cm2']:.2g}", "limit_Hz_per_cm2": p["max_rate_hz_cm2"],
            "cost_drachmas": round(budget.drachma(p["cost"]), 1) if p["cost"] == p["cost"] else None,
            "signal_lost": lost.get(g["name"], 0), "pairs_vetoed": vetoed.get(g["name"], 0)})
    return {
        "reward": round(sc["reward"], 3), "reward_err": round(sc["reward_err"], 3), "feasible": sc["feasible"],
        "terms": {k: round(-v, 3) for k, (v, _) in sc["terms"].items()},
        "sensitivity": round(sc["sensitivity"], 4),
        "violations": sc["over_rate_limit"] + ([f"over the budget (the cost of the full SBT + UBT configuration)"] if sc["over_budget"] else []),
        "false_vertices_15y": f"{sc['bkg_events_15y']:.2g} +- {sc['bkg_events_15y_err']:.1g}",
        "false_vertices_15y_by_source": {k: f"{v:.2g} +- {e:.1g}" for k, (v, e) in sc["bkg_by_source"].items()},
        "combinatorial_factorised_vs_direct": f"{bg['FN_factorised'] * bg['events_15y_before']:.2g} / {bg['FN_direct'] * bg['events_15y_before']:.2g}",
        "cone_mrad": r.get("cone_mrad", 0.0),
        "bounce_r_slope": r.get("bounce_r_slope"), "bounce_r0": r.get("bounce_r0"),
        "surviving_pairs_counted": f"{bg['n_survive_direct']} of {bg['n_candidates']}",
        "signal_efficiency_pct": f"{100 * sg['efficiency']:.2f} +- {100 * sg['efficiency_err']:.2f}",
        "signal_decays_simulated": sg["n"],
        "cost_drachmas": round(sc["cost_drachma"], 1), "budget_drachmas": round(sc["budget_drachma"], 1), "channels": r["n_channels"],
        "pair_muons_unvetoed": {k: f"{e:.2g} +- {de:.1g}" for k, (e, de) in sc["confusion"]["single_inefficiency"].items()},
        "planes": planes,
        "loader_notes": report.get("notes", []),
    }


def parse_json(text):
    """The JSON object in an LLM answer (code fences and text around it ignored)."""
    text = text.strip()
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


# ------------------------------------------------------------------ LLM backends
_LIMIT_LOCK = threading.Lock()


def wait_for_limit(msg):
    """Sleep until the usage limit resets ("... resets 7:40pm (Europe/Zurich)"), else 15 min; one thread
    reports it, the others wait on the same lock."""
    import re
    with _LIMIT_LOCK:
        wait = 900
        m = re.search(r"(?:resets|try again at)\s+(\d{1,2})(?::(\d\d))?\s*([ap]m)", msg, re.I)
        if m:
            h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
            now = datetime.now()
            reset = now.replace(hour=h, minute=int(m.group(2) or 0), second=0, microsecond=0)
            ahead = (reset - now).total_seconds()
            wait = ahead + 120 if 0 <= ahead < 6 * 3600 else (120 if -3600 < ahead < 0 else 900)
        print(f"  [llm] usage limit ({msg.strip()[:80]}): waiting {wait / 60:.0f} min")
        time.sleep(wait)


class ClaudeCLI:
    """Claude Code headless (`claude -p`) on the user's own login: no tools, no settings, no session saved,
    run from an empty directory so no project context is picked up."""

    def __init__(self, model, effort=None):
        self.model, self.effort = model, effort
        self.cost, self.calls = 0.0, 0
        self.lock = threading.Lock()
        self.cwd = tempfile.mkdtemp(prefix="veto_evolve_llm_")

    def ask(self, system, user, retries=3):
        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
               "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--output-format", "json"]
        if self.effort:
            cmd += ["--effort", self.effort]
        attempt = 0
        while attempt < retries:
            try:
                proc = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=900, cwd=self.cwd)
                js = json.loads(proc.stdout)
                with self.lock:
                    self.cost += float(js.get("total_cost_usd") or 0)
                    self.calls += 1
                if js.get("is_error"):
                    msg = str(js.get("result"))
                    if "limit" in msg.lower():           # usage limit of the subscription: wait, not an attempt
                        wait_for_limit(msg)
                        continue
                    raise RuntimeError(msg[:300])
                return parse_json(js["result"])
            except Exception as e:  # noqa: BLE001
                attempt += 1
                print(f"  [llm] attempt {attempt} failed: {str(e)[:200]} {proc.stderr[-200:] if 'proc' in locals() else ''}")
        return None


class CodexCLI:
    """OpenAI Codex CLI headless (`codex exec`) on the user's own ChatGPT login: ephemeral (no session saved),
    the user's config.toml ignored (no MCP servers, plugins or rules), read-only sandbox in an empty directory.
    Codex has no system-prompt flag, so the system prompt leads the prompt; the reply is its last message."""

    def __init__(self, model=None, effort=None):
        if model is None:                              # the model of the user's Codex config (which is otherwise ignored)
            cfg = Path.home() / ".codex" / "config.toml"
            line = next((l for l in cfg.read_text().splitlines() if l.strip().startswith("model =")), None) if cfg.exists() else None
            model = line.split("=", 1)[1].strip().strip('"') if line else None
        self.model, self.effort = model, effort
        self.cost, self.calls = 0.0, 0                 # subscription: no per-call cost reported
        self.lock = threading.Lock()
        self.cwd = tempfile.mkdtemp(prefix="veto_evolve_codex_")

    def ask(self, system, user, retries=3):
        attempt = 0
        while attempt < retries:
            out = Path(tempfile.mktemp(dir=self.cwd, suffix=".txt"))
            cmd = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
                   "-s", "read-only", "-C", self.cwd, "--color", "never", "-o", str(out)]
            if self.model:
                cmd += ["-m", self.model]
            if self.effort:
                cmd += ["-c", f'model_reasoning_effort="{self.effort}"']
            prompt = (f"{system}\n\n---\nAnswer directly in this message: do not run commands or read files, "
                      f"nothing in this directory is relevant.\n---\n\n{user}")
            try:
                proc = subprocess.run(cmd + ["-"], input=prompt, capture_output=True, text=True, timeout=1200)
                text = out.read_text() if out.exists() else ""
                out.unlink(missing_ok=True)
                if proc.returncode != 0 or not text.strip():
                    msg = (proc.stderr or proc.stdout)[-600:]
                    if "usage limit" in msg.lower() or "rate limit" in msg.lower():
                        wait_for_limit(msg)
                        continue
                    raise RuntimeError(f"exit {proc.returncode}: {msg[-300:]}")
                with self.lock:
                    self.calls += 1
                return parse_json(text)
            except Exception as e:  # noqa: BLE001
                attempt += 1
                print(f"  [llm] attempt {attempt} failed: {str(e)[:300]}")
        return None


class OpenRouter:
    def __init__(self, model, env_file, temperature, max_tokens):
        if not os.environ.get("OPENROUTER_API_KEY") and Path(env_file).exists():
            for line in Path(env_file).read_text().splitlines():
                if line.strip().startswith("OPENROUTER_API_KEY"):
                    os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
        self.key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.key:
            raise SystemExit(f"no OPENROUTER_API_KEY (environment or {env_file})")
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.cost, self.calls = 0.0, 0
        self.lock = threading.Lock()

    def ask(self, system, user, retries=3):
        import requests
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}, "usage": {"include": True}}
        for attempt in range(retries):
            try:
                r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=180,
                                  headers={"Authorization": f"Bearer {self.key}"})
                r.raise_for_status()
                js = r.json()
                with self.lock:
                    self.cost += float((js.get("usage") or {}).get("cost") or 0)
                    self.calls += 1
                return parse_json(js["choices"][0]["message"]["content"])
            except Exception as e:  # noqa: BLE001
                print(f"  [llm] attempt {attempt + 1} failed: {str(e)[:200]}")
        return None


# ------------------------------------------------------------------ evaluation on the cluster
EVAL_DATA = dict(inputs=paths.RECO_INPUTS, prep_tag="_nov4full_d19,ms7=_v0statk,sbt=_nov4full_eloss")   # which reco inputs / interaction caches (--inputs, --prep-tag)


def evaluate_slurm(designs, workers, n_signal, seed=1):
    """Evaluate on the farm through Slurm (16 Nov 2026): one job per generation, evaluate_designs.py on all designs with
    `workers` processes; waits for it (sbatch --wait)."""
    tmp = Path(tempfile.mkdtemp(prefix="eval_", dir=paths.results_dir() / "evolve"))
    (tmp / "in.json").write_text(json.dumps(designs))
    script = (f"#!/bin/bash\nexport VETO_CODE={VETO}\nsource {VETO}/bin/batch/env.sh\ncd {VETO}\n"
              f"export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
              f"python3 evolve/evaluate_designs.py --workers {workers} --n-signal {n_signal} --seed {seed} "
              f"--inputs {EVAL_DATA['inputs']} --prep-tag '{EVAL_DATA['prep_tag']}' < {tmp}/in.json > {tmp}/out.txt\n")
    (tmp / "job.sh").write_text(script)
    cpus = max(4, min(32, workers))
    proc = subprocess.run(["sbatch", "--wait", "--parsable", "--partition=standard", f"--cpus-per-task={cpus}",
                           f"--mem={min(240, 16 + 10 * workers)}G", "--time=04:00:00", f"--job-name=evo_{len(designs)}",
                           f"--output={tmp}/slurm.log", str(tmp / "job.sh")], capture_output=True, text=True, timeout=5 * 3600)
    try:
        return json.loads((tmp / "out.txt").read_text().strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        err = ((tmp / "slurm.log").read_text() if (tmp / "slurm.log").exists() else proc.stderr or "")[-800:]
        return [dict(name=d.get("name"), error=f"slurm evaluation failed: {err}") for d in designs]


def evaluate_remote(designs, proxy_port, host, workers, n_signal, seed=1):
    """Evaluate on `host` over our SSH proxy, or here (host "local": when this runs on the cluster), or through Slurm
    (host "slurm")."""
    if host == "slurm":
        return evaluate_slurm(designs, workers, n_signal, seed)
    run = (f"OMP_NUM_THREADS=1 {EXEC} evolve/evaluate_designs.py --workers {workers} "
           f"--n-signal {n_signal} --seed {seed} --inputs {EVAL_DATA['inputs']} --prep-tag '{EVAL_DATA['prep_tag']}'")
    if host == "here":                    # 25 Nov 2026: this node, own python + env.sh (no container), e.g. the GPU nodes' CPUs
        run_here = run.replace(EXEC, "python3")
        cmd = ["bash", "-c", f"cd {VETO} && export VETO_THREADS=1 && source bin/batch/env.sh >/dev/null 2>&1 && export PYTHONPATH=lib:evolve:bin && {run_here}"]   # 1 thread per worker (env.sh: 8 outside Slurm; 25 Nov 2026 overload)
    elif host == "local":
        cmd = ["bash", "-c", f"cd {VETO} && {run}"]
    else:
        cmd = ["ssh", "-J", f"127.0.0.1:{proxy_port}", host, f"cd {REMOTE_VETO} && {run}"]
    proc = subprocess.run(cmd, input=json.dumps(designs), capture_output=True, text=True, timeout=3600)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        err = (proc.stderr or "")[-800:]
        return [dict(name=d.get("name"), error=f"cluster evaluation failed: {err}") for d in designs]


def design_key(d):
    """Identity of a design for de-duplication: everything but its name and description."""
    return json.dumps({k: v for k, v in d.items() if k not in ("name", "description")}, sort_keys=True, default=str)


def reward_err(report):
    s = objective.evaluate(report)
    return s["reward_err"] if s else 0.0


def valid_locally(design):
    if GRID == "modules" and ("modules" not in design.get("ubt", {}) or any("modules" not in f for f in design.get("fins", []))):
        return "ValueError: use the module format (every plane as a list of modules on the 50 cm grid)"
    try:
        dsg.from_dict(design)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ the loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["claude", "codex", "openrouter"], default="claude")
    ap.add_argument("--model", default=None, help="claude: sonnet (default) / opus / a model id; codex: an OpenAI model "
                                                 "(default: Codex's own); openrouter: its model id")
    ap.add_argument("--effort", default=None, help="claude / codex backends: reasoning effort (claude low .. max; codex low / medium / high)")
    ap.add_argument("--confirm-top", type=int, default=5, help="re-evaluate this many best designs at the end")
    ap.add_argument("--confirm-seeds", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--children", type=int, default=8, help="LLM proposals per generation")
    ap.add_argument("--population", type=int, default=10)
    ap.add_argument("--seeds", nargs="*", default=SEEDS, help="designs/*.json to start from")
    ap.add_argument("--grid", choices=["modules", "continuous"], default="continuous",
                    help="design format: free lengths (default since 16 Nov 2026, the R designs) or the 50 cm module grid (A7)")
    ap.add_argument("--seed-runs", nargs="*", default=[], help="earlier runs (results/evolve/<run>) whose best designs join gen 0")
    ap.add_argument("--seed-top", type=int, default=6, help="designs taken from each of --seed-runs")
    ap.add_argument("--bkg-estimate", choices=["max", "factorised", "direct"], default="direct",
                    help="false vertices: direct count of surviving pairs (default, A1 16 Nov 2026), factorised, or the max of both")
    ap.add_argument("--inspirations", type=int, default=3)
    ap.add_argument("--n-signal", type=int, default=100_000)   # 18 Nov 2026: 40k read 0.5 points low (closure)
    ap.add_argument("--temperature", type=float, default=0.9, help="openrouter only")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--env-file", default=str(Path.home() / "workspace/uzh/supply2/.env"))
    ap.add_argument("--proxy-port", default=os.environ.get("PROXY_PORT", "2226"))
    ap.add_argument("--host", default="slurm", help='"slurm" (default: one Slurm job per generation), a cluster node over the '
                                                    'proxy, or "local" to evaluate on this machine')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inputs", default=paths.RECO_INPUTS, help="results/reco file (inputs_delta.npz: the enriched dataset); "
                                                         "needed here too, for the pair statistics of the objective")
    ap.add_argument("--prep-tag", default=EVAL_DATA["prep_tag"], help="interaction caches prepared_<kind><tag>.npz: '<default>[,kind=tag,...]' (evaluate_designs.PREP_TAGS)")
    args = ap.parse_args()
    global GRID
    GRID = args.grid
    EVAL_DATA.update(inputs=args.inputs, prep_tag=args.prep_tag)
    objective.INPUTS = args.inputs
    random.seed(args.seed)
    objective.configure(bkg_estimate=args.bkg_estimate)

    if args.backend == "claude":
        llm = ClaudeCLI(args.model or "sonnet", args.effort)
    elif args.backend == "codex":
        llm = CodexCLI(args.model, args.effort)
    else:
        llm = OpenRouter(args.model, args.env_file, args.temperature, args.max_tokens)
    run = paths.results_dir() / "evolve" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))
    system = system_prompt()
    (run / "system_prompt.txt").write_text(system)
    history = run / "history.jsonl"
    print(f"run {run}\n{args.backend} {args.model}, {args.generations} generations x {args.children} children\n")

    def record(cand):
        with history.open("a") as fh:
            fh.write(json.dumps(cand, default=float) + "\n")

    # generation 0: the seed designs
    def seed(n):
        raw = json.loads((dsg.DESIGN_DIR / f"{n}.json").read_text())
        if GRID != "modules":
            return raw
        snapped = dsg.DESIGN_DIR / "modules" / f"{n}_mod.json"
        return json.loads(snapped.read_text()) if snapped.exists() else dsg.snap_to_modules(raw)
    seeds = [seed(n) for n in args.seeds]
    for prev in args.seed_runs:              # best designs of earlier runs, re-scored with today's objective
        prev = Path(prev) if Path(prev).is_absolute() else paths.results_dir() / "evolve" / prev
        hist = [json.loads(line) for line in (prev / "history.jsonl").open()]
        ok = sorted((c for c in hist if c["score"] is not None and math.isfinite(c["score"])), key=lambda c: -c["score"])
        seeds += [c["design"] for c in ok if c["design"]["name"] not in {d["name"] for d in seeds}][:args.seed_top]
    t0 = time.time()
    reports = evaluate_remote(seeds, args.proxy_port, args.host, len(seeds), args.n_signal)
    population = []
    for d, r in zip(seeds, reports):
        sc, _ = objective.score(r)
        cand = dict(id=d["name"], gen=0, design=d, report=r, score=sc, score_err=reward_err(r), rationale="seed design")
        record(cand)
        population.append(cand)
    population.sort(key=lambda c: -c["score"])
    print(f"gen 0  {len(seeds)} seeds in {time.time() - t0:.0f} s:  " +
          "  ".join(f"{c['id']}={c['score']:.2f}" for c in population))
    best = population[0]
    (run / "best.json").write_text(json.dumps(best["design"], indent=1))

    seen = {design_key(c["design"]) for c in population}
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        weights = [1.0 / (1 + i) for i in range(len(population))]
        def propose(k):
            parent = random.Random(args.seed * 1000 + gen * 100 + k).choices(population, weights=weights, k=1)[0]
            others = [c for c in population if c is not parent][:args.inspirations]
            directive = list(DIRECTIVES)[k % len(DIRECTIVES)]
            user = json.dumps({
                "directive": DIRECTIVES[directive],
                "parent": {"design": parent["design"], "evaluation": compact(parent["report"])},
                "inspirations": [{"design": c["design"], "evaluation": compact(c["report"])} for c in others],
                "population_rewards": [{"name": c["id"], "reward": round(c["score"], 3), "err": round(c.get("score_err", 0), 3)} for c in population],
                "request": f"Propose one improved complete design. Name it g{gen}c{k}_<short words>.",
            })
            return k, parent, directive, llm.ask(system, user)

        with ThreadPoolExecutor(max_workers=args.children) as pool:      # the LLM calls in parallel
            proposals = list(pool.map(propose, range(args.children)))
        children = []
        for k, parent, directive, out in proposals:
            if not out or "design" not in out or not isinstance(out["design"], dict):
                continue
            d = out["design"]
            d["name"] = str(d.get("name") or f"g{gen}c{k}")[:60]
            d.setdefault("detector", {})
            d.setdefault("description", out.get("rationale", "")[:200])
            key = design_key(d)
            if key in seen:
                continue
            seen.add(key)
            children.append(dict(id=d["name"], gen=gen, design=d, parent=parent["id"], directive=directive,
                                 rationale=out.get("rationale", "")))
        # designs the loader rejects are scored without going to the cluster
        to_run = []
        for c in children:
            err = valid_locally(c["design"])
            if err:
                c["report"], c["score"] = dict(name=c["id"], error=err), -math.inf
            else:
                to_run.append(c)
        if to_run:
            for c, r in zip(to_run, evaluate_remote([c["design"] for c in to_run], args.proxy_port, args.host,
                                                    len(to_run), args.n_signal)):
                c["report"] = r
                c["score"], _ = objective.score(r)
                c["score_err"] = reward_err(r)
        for c in children:
            record(c)
        population = sorted(population + children, key=lambda c: -c["score"])[:args.population]
        if population[0]["score"] > best["score"]:
            best = population[0]
            (run / "best.json").write_text(json.dumps(best["design"], indent=1))
        ok = sum(1 for c in children if math.isfinite(c["score"]))
        print(f"gen {gen}  children {ok}/{len(children)} valid  best {best['id']}={best['score']:.3f}  "
              f"pop mean {np.mean([c['score'] for c in population if math.isfinite(c['score'])]):.3f}  "
              f"{time.time() - t0:.0f} s  llm ${llm.cost:.3f} ({llm.calls} calls)")
        for c in sorted(children, key=lambda c: -c["score"])[:3]:
            print(f"    {c['score']:9.3f} +- {c.get('score_err', 0):.3f}  {c['id']}: {c['rationale'][:140]}")

    # the best designs again with other seeds: the ranking at the top is within the statistical errors
    hist = [json.loads(line) for line in history.open()]
    top = sorted((c for c in hist if math.isfinite(c["score"])), key=lambda c: -c["score"])[:args.confirm_top]
    if top and args.confirm_seeds:
        scores = {c["id"]: [c["score"]] for c in top}
        for seed in args.confirm_seeds:
            for c, r in zip(top, evaluate_remote([c["design"] for c in top], args.proxy_port, args.host,
                                                 len(top), args.n_signal, seed)):
                scores[c["id"]].append(objective.score(r)[0])
        rows = sorted(({"id": c["id"], "scores": scores[c["id"]], "mean": float(np.mean(scores[c["id"]])),
                        "spread": float(np.std(scores[c["id"]])), "design": c["design"]} for c in top),
                      key=lambda x: -x["mean"])
        (run / "confirm.json").write_text(json.dumps(rows, indent=1, default=float))
        print(f"\nre-evaluated with seeds {args.confirm_seeds}:")
        for x in rows:
            print(f"  {x['mean']:9.3f} (spread {x['spread']:.3f})  {x['id']}   {np.round(x['scores'], 3).tolist()}")
        best = next(c for c in top if c["id"] == rows[0]["id"])
        (run / "best.json").write_text(json.dumps(best["design"], indent=1))

    print(f"\nbest: {best['id']} score {best['score']:.3f} -> {run / 'best.json'}   llm ${llm.cost:.2f} ({llm.calls} calls)")
    print(json.dumps(compact(best["report"]), indent=1)[:3000])


if __name__ == "__main__":
    main()
