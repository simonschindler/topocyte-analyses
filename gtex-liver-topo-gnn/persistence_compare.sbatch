#!/bin/bash
#SBATCH -J liver-ph-compare
#SBATCH -p shortq
#SBATCH --time 02:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH -o logs/persistence_compare_%j.out
#SBATCH -e logs/persistence_compare_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python run_persistence_compare.py
