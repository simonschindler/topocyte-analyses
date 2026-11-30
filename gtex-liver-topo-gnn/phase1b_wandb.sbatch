#!/bin/bash
#SBATCH -J p1-wandb
#SBATCH -p shortq
#SBATCH --time 00:10:00
#SBATCH --cpus-per-task 1
#SBATCH --mem 2G
#SBATCH -o logs/phase1_wandb_%j.out
#SBATCH -e logs/phase1_wandb_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
set -a; source secrets/wandb.env; set +a
.venv/bin/python phase1b_wandb.py
