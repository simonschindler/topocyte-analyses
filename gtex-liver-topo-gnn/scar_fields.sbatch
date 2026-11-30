#!/bin/bash
#SBATCH -J liver-scar-fields
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH -o logs/scar_fields_%j.out
#SBATCH -e logs/scar_fields_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python run_scar_fields.py
