#!/bin/bash
#SBATCH -J liver-p1-display-refs
#SBATCH -p shortq
#SBATCH --time 00:30:00
#SBATCH --cpus-per-task 2
#SBATCH --mem 16G
#SBATCH -o logs/phase1_display_refs_%j.out
#SBATCH -e logs/phase1_display_refs_%j.out
# After every task of phase1_display.sbatch: cohort refs, display_check.csv, viewer_slides.csv. Refuses (non-zero
# exit) if a slide lacks layers or the check CSVs do not hold every slide exactly once.
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python phase1_display.py refs
