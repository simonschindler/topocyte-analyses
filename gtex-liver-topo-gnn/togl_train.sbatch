#!/bin/bash
#SBATCH -J togl-train
#SBATCH -p shortq
#SBATCH --time 03:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 16G
#SBATCH --array 0-44
#SBATCH -o logs/togl_train_%A_%a.out
#SBATCH -e logs/togl_train_%A_%a.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
set -a; source secrets/wandb.env; set +a
export WANDB_PROJECT=topocyte-analyses
.venv/bin/python togl_train.py run "$SLURM_ARRAY_TASK_ID"
