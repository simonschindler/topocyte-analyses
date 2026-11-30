#!/bin/bash
#SBATCH -J liver-p1-smoke
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH -o logs/phase1_smoke_%j.out
#SBATCH -e logs/phase1_smoke_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python phase1_run.py stats 0 600 && .venv/bin/python phase1_run.py nulls 0 130
