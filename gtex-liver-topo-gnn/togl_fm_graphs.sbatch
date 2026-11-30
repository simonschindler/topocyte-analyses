#!/bin/bash
#SBATCH -J togl-fm-graphs
#SBATCH -p shortq
#SBATCH --time 02:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 48G
#SBATCH -o logs/togl_fm_graphs_%j.out
#SBATCH -e logs/togl_fm_graphs_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=1
.venv/bin/python togl_fm_graphs.py 8
