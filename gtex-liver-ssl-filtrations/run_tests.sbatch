#!/bin/bash
#SBATCH -J ssl-tests
#SBATCH -p shortq
#SBATCH --time 00:30:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH -o logs/tests_%j.out
#SBATCH -e logs/tests_%j.out
# Runs one test file of this study: sbatch --wait run_tests.sbatch test_graphs.py
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-ssl-filtrations
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
../gtex-liver-topo-gnn/.venv/bin/python -m pytest -q -p no:cacheprovider "$@"
