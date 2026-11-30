#!/bin/bash
#SBATCH -J liver-sigma-sweep
#SBATCH -p shortq
#SBATCH --time 00:30:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --array 0-3
#SBATCH -o logs/sigma_sweep_%A_%a.out
#SBATCH -e logs/sigma_sweep_%A_%a.out
SIGMAS=(50 75 100 150)
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python run_sigma_sweep.py "${SIGMAS[$SLURM_ARRAY_TASK_ID]}"
