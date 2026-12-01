#!/bin/bash
#SBATCH -J build_mae
#SBATCH -p shortq
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/build_mae_%j.out
# Submit from the study folder after report/mae_compute.sbatch: sbatch report/build_mae.sbatch
# Writes report_mae.html at the study root from out/mae/mae.csv.
set -euo pipefail
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python report/build_mae.py
