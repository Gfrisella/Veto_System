#!/bin/bash
#SBATCH --job-name=heDIS
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --array=0-319%64
#SBATCH --output=/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Muon_DIS_Helium/log/task_%a.log
# Muon DIS in the vessel helium, FairShip muonDis format (bin/he_dis_fairship.py, 2026-12-01): one event per parent of the
# Nov-4 vessel-DIS store (31 901 373 rows), chunks of 1e5 muons -> 320 tasks, ~9 min each (10k test, Geant4 11.4: 55 s).
# Submit from veto/:  sbatch bin/he_dis_fairship.sbatch      (single-threaded, farm caps respected: %64)
R=${VETO_DIR:-$SLURM_SUBMIT_DIR}
OUT=${HE_DIS_OUT:-/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Muon_DIS_Helium/production}
K=$SLURM_ARRAY_TASK_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$R" || exit 1
[ -f "$OUT/muonDis_$(printf %04d $K).json" ] && { echo "chunk $K already done"; exit 0; }
# Shared with local runners on farm-gpu3 (2026-12-01): a chunk is claimed atomically with mkdir; the claimer runs it.
mkdir -p "$OUT/claims"; mkdir "$OUT/claims/$K" 2>/dev/null || { echo "chunk $K claimed by $(cat "$OUT/claims/$K/who" 2>/dev/null)"; exit 0; }
echo "${SLURM_JOB_ID:-local}@$(hostname) $(date)" > "$OUT/claims/$K/who"
[ -f "$OUT/plan_$(printf %04d $K).npz" ] || bin/g4pixi.sh python3 bin/he_dis_fairship.py g4 --chunk $K --out "$OUT" || exit 1
# Pythia hang guard: the p6 step dies after 30 s in one muon (SIGALRM); rerun it with another seed, up to 5 times
for TRY in 0 1 2 3 4; do
    bin/fairship_env.sh python bin/he_dis_fairship.py p6 --chunk $K --out "$OUT" --seed-offset $TRY --cleanup; RC=$?
    [ $RC -eq 0 ] && exit 0
    echo "chunk $K: p6 attempt $TRY failed (exit $RC), retrying with another seed"
done
exit 1
