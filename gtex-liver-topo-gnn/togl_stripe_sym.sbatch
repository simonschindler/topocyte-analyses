#!/bin/bash
#SBATCH -J togl-stripe-sym
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH -t 00:30:00
#SBATCH -o logs/togl_stripe_sym_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
TOGL_SYM=1 .venv/bin/python togl_stripe_check.py
