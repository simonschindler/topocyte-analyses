#!/bin/bash
#SBATCH -J liver-recon
#SBATCH -p shortq
#SBATCH --time 01:00:00
#SBATCH --cpus-per-task 4
#SBATCH --mem 64G
#SBATCH -o logs/recon_%j.out
#SBATCH -e logs/recon_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn/recon
echo "host $(hostname)"; nproc; free -g | head -2; nvidia-smi -L 2>/dev/null
echo "--- W&B reachability (HEAD request, no credentials)"
curl -sS -o /dev/null -m 20 -w "forge.coreweave.com %{http_code}\n" https://forge.coreweave.com/ || echo "forge unreachable"
curl -sS -o /dev/null -m 20 -w "api.wandb.ai %{http_code}\n" https://api.wandb.ai/ || echo "api.wandb.ai unreachable"
../.venv/bin/python recon_cells.py
