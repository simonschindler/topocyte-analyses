#!/bin/bash
#SBATCH -J liver-p1-display
#SBATCH -p shortq
#SBATCH --time 00:30:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH --array 0-19
#SBATCH -o logs/phase1_display_%A_%a.out
#SBATCH -e logs/phase1_display_%A_%a.out
# Phase 1 display layers (display only: Phase 1 statistics, classes and results are never written).
# 20 tasks of ~30 slides, ~30 s each (smoke job 13946851). After all tasks, once: phase1_display.py refs.
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python phase1_display.py run "$SLURM_ARRAY_TASK_ID" 20
