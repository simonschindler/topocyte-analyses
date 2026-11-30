#!/bin/bash
#SBATCH -J liver-p1b-tests
#SBATCH -p shortq
#SBATCH --time 02:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH -o logs/phase1b_tests_%j.out
#SBATCH -e logs/phase1b_tests_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python phase1b.py tests
