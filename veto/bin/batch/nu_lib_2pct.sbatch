#!/bin/bash
#SBATCH --job-name=nulib2pct
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00
# GENIE neutrino library on the 1-400 GeV / 2 % grid (user, 2026-12-01), 304 E x 6 nu x 15 nuclei = 27 360 points of 2000
# events, cached as gst in data/interactions/genie/lib_gst; each array task K does points K, K+N, ... (N = NTASKS).
# Splines: gxspl-fvs.xml with the concrete nuclei (copied from sqasim, 9 Nov; the v1 file lacked them -> D6 timeouts).
#   sbatch --array=0-<N-1>%<M> --export=ALL,NTASKS=<N> --output=<log>/nu_%a.log bin/batch/nu_lib_2pct.sbatch
#   then the combine (no generation, reads the cache):  NTASKS=0 -> builds genie/nu_library_2pct.npz
R=${VETO_CODE:-$SLURM_SUBMIT_DIR}
MAIN=${VETO_MAIN:-/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Optimization_Veto_System/veto}
export VETO_LIB_EMAX=400 VETO_LIB_STEP=0.02 VETO_INTERACTIONS=$MAIN/data/interactions
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $R
if [ "${NTASKS:-0}" -gt 0 ]; then
  bin/lcg.sh python3 bin/nu_library.py --task $SLURM_ARRAY_TASK_ID --ntasks $NTASKS ${MAXPTS:+--max-points $MAXPTS}
else
  bin/lcg.sh python3 bin/nu_library.py --jobs ${SLURM_CPUS_PER_TASK:-1} --out $MAIN/data/interactions/genie/nu_library_2pct.npz
fi
