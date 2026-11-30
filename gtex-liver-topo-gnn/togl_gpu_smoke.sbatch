#!/bin/bash
#SBATCH -J togl-gpu-smoke
#SBATCH -p gpu
#SBATCH --gres gpu:l4_gpu:1
#SBATCH --time 00:20:00
#SBATCH --cpus-per-task 8
#SBATCH --mem 32G
#SBATCH -o logs/togl_gpu_smoke_%j.out
#SBATCH -e logs/togl_gpu_smoke_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
nvidia-smi
.venv-gpu/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
.venv-gpu/bin/python togl_train.py profile
