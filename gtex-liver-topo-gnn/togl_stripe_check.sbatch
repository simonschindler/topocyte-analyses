#!/bin/bash
#SBATCH -J togl-stripe-check
#SBATCH -p shortq
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH -t 00:45:00
#SBATCH -o logs/togl_stripe_check_%j.out
#SBATCH -e logs/togl_stripe_check_%j.out
# Scan-stripe check (togl_stripe_check.py) of the one-way and the symmetrised Virchow2 runs:
# out/togl_stripe_check.csv and out/togl_stripe_check_sym.csv. Submit from the study folder.
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
TOGL_SYM=0 .venv/bin/python togl_stripe_check.py
TOGL_SYM=1 .venv/bin/python togl_stripe_check.py
