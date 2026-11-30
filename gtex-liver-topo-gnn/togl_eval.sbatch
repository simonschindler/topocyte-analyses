#!/bin/bash
#SBATCH -J togl-eval
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH -o logs/togl_eval_%j.out
#SBATCH -e logs/togl_eval_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python togl_eval.py
