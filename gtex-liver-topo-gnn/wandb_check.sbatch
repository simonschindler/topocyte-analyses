#!/bin/bash
#SBATCH -J wandb-check
#SBATCH -p shortq
#SBATCH --time 00:10:00
#SBATCH --cpus-per-task 1
#SBATCH --mem 2G
#SBATCH -o logs/wandb_check_%j.out
#SBATCH -e logs/wandb_check_%j.out
cd /nobackup/lab_rendeiro/users/sschindler/agent/work/gtex-liver-topo-gnn/topocyte-analyses/gtex-liver-topo-gnn
set -a; source secrets/wandb.env; set +a
.venv/bin/python - <<'PY'
import os, wandb
print("wandb", wandb.__version__, "base", os.environ.get("WANDB_BASE_URL", "default"))
try:
    ok = wandb.login(key=os.environ["WANDB_API_KEY"], verify=True, relogin=True)
    api = wandb.Api()
    print("login ok", ok, "viewer entity:", api.default_entity)
    print("project reachable:", bool(api.project(os.environ["WANDB_PROJECT"], entity=os.environ["WANDB_ENTITY"]).name))
except Exception as e:
    print("FAILED", type(e).__name__, str(e)[:300])
PY
