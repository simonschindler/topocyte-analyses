#!/bin/bash
#SBATCH -J togl-domains
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 2
#SBATCH --mem 16G
#SBATCH -o logs/togl_domains_%j.out
#SBATCH -e logs/togl_domains_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python togl_domain_metrics.py
