#!/bin/bash
#SBATCH -J togl-fm-export
#SBATCH -p gpu
#SBATCH --gres gpu:l4_gpu:1
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --array 0-4
#SBATCH -o logs/togl_fm_export_%A_%a.out
#SBATCH -e logs/togl_fm_export_%A_%a.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 TOGL_VARIANT=fm
.venv-gpu/bin/python togl_train.py export "$SLURM_ARRAY_TASK_ID"
