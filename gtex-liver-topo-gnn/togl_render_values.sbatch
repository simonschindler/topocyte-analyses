#!/bin/bash
#SBATCH -J togl-render-values
#SBATCH -p shortq
#SBATCH --time 03:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH -o logs/togl_render_values_%j.out
#SBATCH -e logs/togl_render_values_%j.out
# Value-encoded viewer layers (field_layers.py) with fold-model references, in order: the composition viewer
# (out/togl/viewer) first, since both FM renders copy si_share / filt_* and their reference sidecars from it; then the
# one-way FM viewer (out/togl_fm/viewer) and the symmetrised one (out/togl_fm_sym/viewer, incl. comp_* layers).
set -euo pipefail
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python togl_render.py
TOGL_SYM=0 .venv/bin/python togl_fm_render.py | tail -n 1
TOGL_SYM=1 .venv/bin/python togl_fm_render.py | tail -n 1
