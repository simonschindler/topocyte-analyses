#!/bin/bash
#SBATCH -J togl-reg-train-comp
#SBATCH -p gpu
#SBATCH --gres gpu:l4_gpu:1
#SBATCH --time 01:30:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --array 0-44
#SBATCH -o logs/togl_reg_train_comp_%A_%a.out
#SBATCH -e logs/togl_reg_train_comp_%A_%a.out
export TOGL_VARIANT=comp
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
set -a; source secrets/wandb.env; set +a
export WANDB_PROJECT=topocyte-analyses
.venv-gpu/bin/python togl_train.py run_reg "$SLURM_ARRAY_TASK_ID"
