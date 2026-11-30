#!/bin/bash
#SBATCH -J liver-p1-alpha
#SBATCH -p shortq
#SBATCH --time 06:00:00
#SBATCH --cpus-per-task 2
#SBATCH --mem 24G
#SBATCH --array 0-29
#SBATCH -o logs/phase1_alpha_%A_%a.out
#SBATCH -e logs/phase1_alpha_%A_%a.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export PYTHONPATH=/nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte
.venv/bin/python phase1_alpha.py "$SLURM_ARRAY_TASK_ID" 30
