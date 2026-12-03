# Master project: ML optimisation of the Background Tagger layout. Plan and assessment

Written 27 Nov 2026. Based on the deck `Study_on_Veto_System/Presentation_Combinatorial/bt_beamer` (main.tex, 25 Nov,
no-MSMS version) and the optimiser code in `veto/evolve/` (objective.py, evolve_designs.py; ga_designs.py so far only in
the worktrees nov4-source / fairship-nosbt). Nothing has been run for this plan.

## 1. Where things stand (what the student inherits)

| item | state (deck, 25 Nov) |
|---|---|
| Evaluator | the full chain per design (every background + 10⁵ EventCalc signal decays) runs in **72 s on one core**; the GA scores 12 designs per generation in about 65 s on the farm |
| Design space | about 45 GA genes: 10 SBT ring bits and the threshold, UBT straw extent, tile-plane size, flame blocks and their tile type (2×2 / 4×4 cm), V0-rule parameters, bounce slope (strip genes parked with R3) |
| Objective | `objective.py` "sensitivity": −100(1 − S90(0)/S90(N+σN)) − 100·f_sig − 100(1 − ε_bounced) − C(drachmas) − P_rate |
| References | R1 (99.7 dr): 1.33×10⁴ background / 15 y. R2 (333.5 dr = budget): 4.3 ± 1.4, signal lost 6.1 %, score −93.3 |
| Best so far | Z1′ = ga10c18 (238.2 dr, 71 % of the budget): 3.9 ± 1.3 / 15 y, signal lost 3.0 %, score −82.4 |
| Search done | GA, 24 children per generation, about 10 generations, seeds R1/R2/Z1; converges in a few hundred evaluations |

**Key observation.** The optimiser is not the bottleneck. The noise in the objective is. Background left after tagging is
set by a handful of weighted MC events: R2 μ in the vessel is 1.3 ± 1.0 (2 events), MS7 K_L is 0.74 ± 0.23, and the first
Z1 sat at 160 ± 150 because of one heavy event. The 19 Nov GA "won" by removing rings and tiles where the ×1 MS7 sample had no
weighted K_L, and the ×4 sample showed the hole. That is overfitting to the training sample, in ML terms. Any ML method
used naively will exploit these holes better than the GA does, so it will make this worse.

## 2. Is it a good Master project?

Yes, provided it is framed as **"learning the layout from MC without overfitting the MC"**, not "replace the GA by a
neural network". As things are now:

- **For:** the evaluator is fast, deterministic per seed, and already wrapped (design JSON → report → reward). The
  references (R1, R2, Z1′) give the student a baseline on day one. There is a real physics deliverable: a cost-vs-background
  curve for the collaboration.
- **Against, unless fixed before the start:** (a) the chain is still moving. The good-track definition changed on 23 Nov,
  the V0 rule on 25 Nov, and SBT-material and rock rows were re-run in the last week. (b) The code is spread over worktrees
  (ga_designs.py is not on the main checkout) and depends on Shah Rukh's farm paths and on Slurm. (c) The plain
  gene-level GA already reaches a good optimum, so "BO beats GA" alone is a weak thesis result.

## 3. Proposed project: three ML pieces, in order of priority

### A. Element-level, differentiable layout optimisation (core of the thesis)
Each event's tag is an OR over detector elements. So the score can be written per event and per element:

- split the layout into elements j (SBT cells or rings, 0.5×0.5 m tile modules, straw sections), each with a cost c_j in
  drachmas, a random-hit rate R_j and an efficiency ε_j;
- from the chain, store once a **hit-incidence matrix**: for each background event e, which elements its own hits fall in
  (H_e); for each signal event s, which elements its search windows (track and V0 disc) cover (W_s). This can be derived
  from `reco.true_crossing` / `own_hits` / `predictions`; it is not stored today;
- with occupancies x_j ∈ [0,1]:
  P(tag e) = 1 − Π_{j∈H_e}(1 − ε_j x_j), P(signal s lost) = 1 − exp(−Σ_{j∈W_s} R_j · 2W · x_j), cost = Σ c_j x_j;
- the objective of `objective.py` is then an analytic, differentiable function of x. Optimise it with gradient descent on a
  sigmoid relaxation (annealed to 0/1), and check against an exact MILP (budgeted weighted set cover) for the discrete optimum.

Why this is the right core: it moves from about 45 hand-made genes to about 10³ elements (per-cell SBT, per-module tiles),
each optimum comes in seconds instead of hours, and the **gradient tells which element buys which background**. The
student has to check whether it agrees with the full 72 s chain (closure test on R1, R2, Z1′: same N and f_sig within the errors).
Limits: the track and V0 windows do not depend on the layout, but the V0 rule parameters and the SBT threshold are not
element bits. Keep them as a few outer parameters scanned or tuned by BO (piece B).

### B. Surrogate-assisted search for the non-element parameters (benchmark)
For the V0 rule (p*, p_max, r0, early window), SBT threshold, bounce slope and tile-type choices: Bayesian optimisation
(mixed-variable GP or TPE / SMAC), the inner loop being piece A. Benchmark against the existing GA, CMA-ES and random
search **at equal number of full-chain evaluations**, with the full chain as the final judge. Expected result: similar
optima with 3–10× fewer evaluations. Useful but modest. It is a chapter, not the thesis.

### C. Robustness and statistical hygiene (must be done, also gives a thesis chapter)
- **Train / validation / test split of the MC**: split the 3 220 spills, the ×4 MS7 sample and the signal decays into
  independent halves or thirds by seed. Optimise on train, select on validation, and quote the final design on test only.
  Measure the "optimisation bias" (train − test score) for the GA, piece A and piece B. Today this is done with N + 1σ and a
  seed re-score. A proper split replaces both.
- **Regularisation against one-event holes**: N + kσ, or a smoothed per-event tag (bootstrap over events), or a
  minimum-weight prior per region. Compare their test-sample bias.
- **Systematics in the loop**: UBT rate ×2 (signal loss +2–3 points already seen for the V0 disc), SBT efficiency, Geant4 vs
  Pythia K_L yield in MS7. The design has to hold up under these, so optimise the worst case or the mean over variations.

### Output
**Pareto front cost (drachmas) vs background left vs signal lost**, from R1 to the budget, on the test sample, with the
designs along it. This is what the collaboration needs to choose a design, more than a single "best" design. Final check of
1–2 points in FairShip (as the deck's next steps already plan).

Out of scope (only as an outlook): learned tagging rules (GNN on hits replacing the windows and the V0 disc); RL or
generative design. Both change the evaluator itself and do not fit in a Master project next to A–C.

## 4. Timeline (12-month UZH Master thesis; a 6-month version keeps A and C only)

| months | work | milestone |
|---|---|---|
| 0–1.5 | physics of the backgrounds and tagging (this deck, the report), run the chain, reproduce R1 / R2 / Z1′ | R2 = 4.3 ± 1.4 and 6.1 % reproduced |
| 1.5–3 | element definition, incidence matrices, analytic objective; closure vs the full chain | closure within errors for R1, R2, Z1′ |
| 3–5 | MC split, re-run GA baseline on train / test, measure optimisation bias | GA bias quantified |
| 5–7.5 | piece A: relaxation + MILP, element-level optimum, Pareto front | first Pareto front (train/test) |
| 7.5–9 | piece B: BO over the outer parameters, benchmark vs GA / CMA-ES / random | evaluations-to-optimum table |
| 9–10 | systematics in the loop, robust optimum; FairShip check of 1–2 designs | robust design and its test-sample numbers |
| 10–12 | writing, talk at the BT meeting | thesis |

## 5. What has to be ready before the student starts (our side)

1. **Freeze an "evaluator v1"**: one git tag with the current chain (4-station good track, DOCA < 1 cm, V0 rule p* = 0.24,
   p_max 25 GeV, own hits for background, random hits for signal only), caches `_nov4full_d19_4st_doca1`, MS7 ×4, SBT ls11.
   Later changes of the chain go into v2 with a changelog. The student does not chase moving numbers.
2. Merge `ga_designs.py` into the main branch. Give one Python call `evaluate(design_json, seed, sample="train") → report`,
   runnable on the farm CPUs without Slurm and without Shah Rukh's paths.
3. Seed-split the caches (train / validation / test) once, and document which seeds are where.
4. A short "design JSON + objective" note (genes, ranges, drachma costs, rate limits). Most of it is in the docstrings of
   ga_designs.py / objective.py.
5. Compute: farm CPUs (respect the env.sh thread caps), one GPU on farm-gpu3 for the relaxation. No new production needed.

## 6. Risks

| risk | effect | mitigation |
|---|---|---|
| the chain changes again (rock model, SBT ν, selection) | optimum out of date | evaluator v1 frozen; re-score the final Pareto front on the latest chain at the end |
| low statistics in the rare classes (vessel μ, MS7 K_L) | optimiser fits holes; test numbers worse than train | piece C from month 3; enriched samples (already in the next steps of the deck) |
| incidence closure fails (effects not per element: bounce search, SBT pointing, thresholds) | piece A only approximate | keep those as outer parameters (piece B), use A as a proposal generator, full chain as the judge |
| result "same optimum as the GA" | weak ML result | the thesis claims are the Pareto front, the bias measurement and the element-level granularity, not beating the GA |

## 7. Recommendation

Go ahead, with **A + C as the thesis core and B as the benchmark chapter**. Do the five preparation items of Section 5 first
(about 1–2 weeks of our time). Without the frozen evaluator and the seed split, the project risks ending as a re-run of the GA
on numbers that keep changing.

## Log
- 2026-11-27: written (Claude, from bt_beamer main.pdf of 25 Nov and veto/evolve). Not discussed with the student or Shah Rukh yet.
