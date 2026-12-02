#!/bin/bash
#SBATCH -J ssl-graphs
#SBATCH -p shortq
#SBATCH --time 02:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH -o logs/graphs_%j.out
#SBATCH -e logs/graphs_%j.out
# Builds the fm and comp graphs of the 12 dev slides into out/graphs/ (graphs.py build).
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-ssl-filtrations
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
../gtex-liver-topo-gnn/.venv/bin/python graphs.py build fm
../gtex-liver-topo-gnn/.venv/bin/python graphs.py build comp
