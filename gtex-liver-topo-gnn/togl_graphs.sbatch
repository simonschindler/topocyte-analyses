#!/bin/bash
#SBATCH -J liver-togl-graphs
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --array 0-29
#SBATCH -o logs/togl_graphs_%A_%a.out
#SBATCH -e logs/togl_graphs_%A_%a.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python togl_graphs.py "$SLURM_ARRAY_TASK_ID" 30
