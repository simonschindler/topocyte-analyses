#!/bin/bash
#SBATCH -J togl-scores
#SBATCH -p shortq
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH -t 00:20:00
#SBATCH -o logs/togl_scores_%j.out
#SBATCH -e logs/togl_scores_%j.out
# Per-slide held-out predictions of every complete model (togl_scores.py) -> out/scores.csv, for the viewer and the
# Phase 2 report's stage counts. Submit from the study folder.
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
.venv/bin/python togl_scores.py
