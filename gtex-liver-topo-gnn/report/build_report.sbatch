#!/bin/bash
#SBATCH -J build-report
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH -o logs/build_report_%j.out
#SBATCH -e logs/build_report_%j.out
# Build one report (report/build_report.py) from the output files, offline, in the study venv.
# Submit from the study folder: sbatch report/build_report.sbatch phase1   (or phase2; --wait to block)
# Writes report_phase1.html / report_phase2.html at the study root and prints the size per section.
set -euo pipefail
PHASE="${1:?usage: sbatch report/build_report.sbatch phase1|phase2}"
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python report/build_report.py "$PHASE"
