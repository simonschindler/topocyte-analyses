#!/bin/bash
#SBATCH -J gfl-h1-cpu-comp
#SBATCH -p shortq
#SBATCH --time 04:00:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH --array 0-34
#SBATCH -o logs/gfl_h1_cpu_comp_%A_%a.out
#SBATCH -e logs/gfl_h1_cpu_comp_%A_%a.out
# CPU copy of gfl_h1_comp.sbatch (GPU queue busy, 2026-11-30). GFL with dimension-1 bars (gfl_model.py), symmetrised edges. Tasks 0-29: gfl_h01, gfl_h1 x 3 repeats
# x 5 folds; 30-34: retrain gfl_h01 repeat 0 per fold and export filtrations and bar attributions and H1 regions.
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 TOGL_VARIANT=comp TOGL_SYM=1
set -a; source secrets/wandb.env; set +a
export WANDB_PROJECT=topocyte-analyses
if [ "$SLURM_ARRAY_TASK_ID" -lt 30 ]; then
  .venv/bin/python togl_train.py run_gfl_h1 "$SLURM_ARRAY_TASK_ID"
else
  .venv/bin/python togl_train.py export_gfl_h1 "$((SLURM_ARRAY_TASK_ID - 30))"
fi
