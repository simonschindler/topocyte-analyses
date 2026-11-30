#!/bin/bash
#SBATCH -J report-runmeta
#SBATCH -p shortq
#SBATCH --time 00:30:00
#SBATCH --cpus-per-task 2
#SBATCH --mem 8G
#SBATCH -o logs/report_run_metadata_%j.out
#SBATCH -e logs/report_run_metadata_%j.out
# Run metadata snapshot (report/fetch_run_metadata.py): training logs, then W&B. Read-only on W&B.
# Submit from the study folder: sbatch report/fetch_run_metadata.sbatch
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
set -a; source secrets/wandb.env; set +a
.venv/bin/python report/fetch_run_metadata.py
