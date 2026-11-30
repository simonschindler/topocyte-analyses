#!/bin/bash
#SBATCH -J liver-p1-tests
#SBATCH -p shortq
#SBATCH --time 08:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH -o logs/phase1_tests_%j.out
#SBATCH -e logs/phase1_tests_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export PYTHONPATH=/nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte
.venv/bin/python phase1_tests.py
