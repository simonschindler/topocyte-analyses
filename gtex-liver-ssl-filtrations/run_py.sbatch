#!/bin/bash
#SBATCH -J ssl-py
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH -o logs/py_%j.out
#SBATCH -e logs/py_%j.out
# Runs one python command of this study: sbatch --wait run_py.sbatch stability.py
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-ssl-filtrations
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
../gtex-liver-topo-gnn/.venv/bin/python "$@"
