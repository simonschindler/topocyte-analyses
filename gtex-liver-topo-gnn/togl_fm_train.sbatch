#!/bin/bash
#SBATCH -J togl-fm-train
#SBATCH -p gpu
#SBATCH --gres gpu:l4_gpu:1
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --array 0-44
#SBATCH -o logs/togl_fm_train_%A_%a.out
#SBATCH -e logs/togl_fm_train_%A_%a.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 TOGL_VARIANT=fm
set -a; source secrets/wandb.env; set +a
export WANDB_PROJECT=topocyte-analyses
.venv-gpu/bin/python togl_train.py run "$SLURM_ARRAY_TASK_ID"
