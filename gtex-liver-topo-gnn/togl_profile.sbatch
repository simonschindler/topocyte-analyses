#!/bin/bash
#SBATCH -J togl-profile
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH -o logs/togl_profile_%j.out
#SBATCH -e logs/togl_profile_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
.venv/bin/python togl_train.py profile
