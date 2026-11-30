#!/bin/bash
#SBATCH -J togl-reg-eval-comp
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 16G
#SBATCH -o logs/togl_reg_eval_comp_%j.out
#SBATCH -e logs/togl_reg_eval_comp_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
TOGL_VARIANT=comp .venv/bin/python togl_eval.py
