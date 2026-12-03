#!/bin/bash
#SBATCH --job-name=rock2pct
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --array=0-4287%200
#SBATCH --output=/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Optimization_Veto_System/veto/logs/rock2pct/task_%a.log
# Cavern-rock library on the 2 % grid (Guglielmo 2026-12-02: same grid as every library): 268 energies 2-400 GeV x 8 angles x
# 2 parts = 4288 tasks, Pythia part from mu_library_2pct.npz. Shared with local runners on farm-gpu3: a task is claimed
# atomically (mkdir <out>/claims/K); the claimer runs it. Run from the d6-rescale worktree (cpp/build has g4rock).
#   sbatch bin/batch/rock_lib_2pct.sbatch        (local: VETO_CODE=<worktree> SLURM_ARRAY_TASK_ID=K bash bin/batch/rock_lib_2pct.sbatch)
W=${VETO_CODE:-$SLURM_SUBMIT_DIR}
L=/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Optimization_Veto_System/veto/data/interactions
OUT=$L/rock_2pct; K=$SLURM_ARRAY_TASK_ID
[ -f $OUT/parts/part_$(printf %04d $K).npz ] && { echo "task $K done"; exit 0; }
mkdir -p $OUT/claims; mkdir $OUT/claims/$K 2>/dev/null || { echo "task $K claimed by $(cat $OUT/claims/$K/who 2>/dev/null)"; exit 0; }
echo "${SLURM_JOB_ID:-local}@$(hostname) $(date)" > $OUT/claims/$K/who
source /disk/users/sqasim/apptainer_shared/env.sh
cd $W || exit 1
apptainer exec -B /disk/users -B /disk/lhcb_data -B /disk/gfs_lhcb /disk/lhcb_data/sqasim/images/cudabear_november_2025.sif \
  env GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16777216 PYTHONPATH=$W/external/pylib ROCK_MU_LIB=$L/dis/mu_library_2pct.npz \
  ROCK_LIB=$OUT OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 bin/rock_library.py task --index $K 2>&1 | grep -v 'WARNING - Attempt to delete'
RC=${PIPESTATUS[0]}; [ $RC -eq 0 ] || echo "task $K FAILED rc $RC" >> $OUT/claims/$K/who
exit $RC
