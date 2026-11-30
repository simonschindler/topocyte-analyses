#!/bin/bash
#SBATCH -J togl-sym-post
#SBATCH -p shortq
#SBATCH --time 03:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH -o logs/togl_sym_post_%j.out
#SBATCH -e logs/togl_sym_post_%j.out
# After togl_sym_*: eval (both variants), domain metrics and viewer layers of the symmetrised-edge runs.
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export TOGL_SYM=1
TOGL_VARIANT=comp .venv/bin/python togl_eval.py > /dev/null && echo eval comp ok
TOGL_VARIANT=fm .venv/bin/python togl_eval.py > /dev/null && echo eval fm ok
.venv/bin/python togl_domain_metrics.py
.venv/bin/python togl_fm_render.py | tail -n 1
