#!/bin/bash
#SBATCH --job-name=heDIStab
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/disk/gfs_lhcb/gfrise/Study_on_Veto_System/Muon_DIS_Helium/log/tables.log
# Split tables for bin/he_dis_fairship.py from the 2 % library (run after the library job, before the production array).
cd ${VETO_DIR:-$SLURM_SUBMIT_DIR} || exit 1
test -s data/interactions/dis/mu_library_2pct.npz || { echo "no mu_library_2pct.npz"; exit 1; }
bin/fairship_env.sh python bin/he_dis_fairship.py tables
