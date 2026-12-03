#!/bin/bash
#SBATCH --job-name=libs2pct
#SBATCH --partition=standard
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-1
# Muon interaction libraries on the 0.5-400 GeV / 2 % grid (user, 2026-12-01: max 400 GeV, smaller step; becomes the main
# library, older libraries deleted after the comparison). Geant4 11.2.2 (cudabear container), Pythia 6.4.28.
#   task 0: all 10 materials (helium, pvc, mylar, polystyrene, silicon, pvt, air, iron, aluminium, ls) -> dis/mu_library_2pct.npz
#   task 1: iron, K_S / Lambda stable (MS7 shield chain)                                          -> dis/mu_library_iron_v0stable_2pct.npz
# Submit from the d6 worktree's veto/:  sbatch --output=<logdir>/libs2pct_%a.log bin/batch/libs_2pct.sbatch
R=${VETO_CODE:-$SLURM_SUBMIT_DIR}
MAIN=${VETO_MAIN:-/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Optimization_Veto_System/veto}
LIB=$MAIN/data/interactions
export VETO_LIB_EMAX=400 VETO_LIB_STEP=0.02 VETO_INTERACTIONS=$LIB
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd $R
source ${APPTAINER_ENV:-/disk/users/sqasim/apptainer_shared/env.sh}
case $SLURM_ARRAY_TASK_ID in
  0) OUT=$LIB/dis/mu_library_2pct.npz; ARGS="" ;;
  1) OUT=$LIB/dis/mu_library_iron_v0stable_2pct.npz; ARGS="--materials iron --stable-v0" ;;
esac
apptainer exec -B /disk/users -B /disk/lhcb_data -B /disk/gfs_lhcb ${CUDABEAR_SIF:-/disk/lhcb_data/sqasim/images/cudabear_november_2025.sif} \
  env GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16777216 PYTHONPATH=$R/external/pylib \
  VETO_LIB_EMAX=$VETO_LIB_EMAX VETO_LIB_STEP=$VETO_LIB_STEP VETO_INTERACTIONS=$LIB \
  python3 bin/dis_library.py --jobs $SLURM_CPUS_PER_TASK $ARGS --out $OUT
