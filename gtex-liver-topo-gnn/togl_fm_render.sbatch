#!/bin/bash
#SBATCH -J togl-fm-render
#SBATCH -p shortq
#SBATCH --time 02:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH -o logs/togl_fm_render_%j.out
#SBATCH -e logs/togl_fm_render_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python togl_fm_render.py
