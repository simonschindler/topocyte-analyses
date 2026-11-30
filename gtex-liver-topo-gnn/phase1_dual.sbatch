#!/bin/bash
#SBATCH -J liver-p1-dual
#SBATCH -p shortq
#SBATCH --time 04:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --array 0-29
#SBATCH -o logs/phase1_dual_%A_%a.out
#SBATCH -e logs/phase1_dual_%A_%a.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python phase1_dual_recheck.py "$SLURM_ARRAY_TASK_ID" 30
