#!/bin/bash
#SBATCH -J mae_compute
#SBATCH -p shortq
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/mae_compute_%j.out
# Submit from the study folder: sbatch report/mae_compute.sbatch
# Writes out/mae/ridge_preds.csv (the ridge baselines, report/mae_ridge.py) and out/mae/mae.csv (report/mae.py).
set -euo pipefail
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export TOGL_VARIANT=fm
.venv/bin/python report/mae_ridge.py
.venv/bin/python -m report.mae --write
