#!/bin/bash
#SBATCH -J ssl-gate
#SBATCH -p shortq
#SBATCH --time 04:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH -o logs/gate_%j.out
#SBATCH -e logs/gate_%j.out
# Null-validity gate: every graph x null x scale; then the selection (gate.py).
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-ssl-filtrations
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
../gtex-liver-topo-gnn/.venv/bin/python gate.py run "$@"
