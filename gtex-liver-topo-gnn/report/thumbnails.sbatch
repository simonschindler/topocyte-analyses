#!/bin/bash
#SBATCH -J report-thumbs
#SBATCH -p shortq
#SBATCH --time 00:30:00
#SBATCH --cpus-per-task 2
#SBATCH --mem 8G
#SBATCH -o logs/report_thumbnails_%j.out
#SBATCH -e logs/report_thumbnails_%j.out
# H&E thumbnails of the panel slides (report/thumbnails.py) in the chromatic-domains venv, which has openslide.
# Submit from the study folder: sbatch report/thumbnails.sbatch
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
../gtex-liver-chromatic-domains/.venv/bin/python report/thumbnails.py
