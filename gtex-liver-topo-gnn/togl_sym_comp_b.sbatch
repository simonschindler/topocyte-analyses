#!/bin/bash
#SBATCH -J togl-sym-comp
#SBATCH -p gpu
#SBATCH --gres gpu:l4_gpu:1
#SBATCH --time 01:30:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --array 90-134
#SBATCH -o logs/togl_sym_comp_%A_%a.out
#SBATCH -e logs/togl_sym_comp_%A_%a.out
# Symmetrised edges (togl_config.SYM). Tasks 0-119: all 8 models x 3 repeats x 5 folds; 120-134: exports of the
# repeat-0 fold models of togl, togl_regstrong, togl_regv2 (filtrations for the viewer and domain metrics).
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 TOGL_VARIANT=comp TOGL_SYM=1
set -a; source secrets/wandb.env; set +a
export WANDB_PROJECT=topocyte-analyses
if [ "$SLURM_ARRAY_TASK_ID" -lt 120 ]; then
  .venv-gpu/bin/python togl_train.py run_all "$SLURM_ARRAY_TASK_ID"
else
  .venv-gpu/bin/python togl_train.py export_all "$((SLURM_ARRAY_TASK_ID - 120))"
fi
