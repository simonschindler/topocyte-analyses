"""Log Phase 1's aggregate results (results.json) and settings to W&B: summary numbers only, no slide or donor ids."""
import json
from pathlib import Path

import wandb

import phase1b_config as cfg

HERE = Path(__file__).resolve().parent


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "/"))
        elif isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            out[key + "_lo"], out[key + "_hi"] = v
        elif isinstance(v, (int, float, bool)):
            out[key] = v
    return out


results = json.loads((HERE / "out" / "phase1b" / "results.json").read_text())
config = {k: v for k, v in vars(cfg).items() if k.isupper()}
run = wandb.init(job_type="phase1b-vlm-collagen", name="phase1b-omiclip-scar-ensemble", group="gtex-liver-topo-gnn",
                 config=config, tags=["phase1b", "no-go"])
run.summary.update(flat(results))
run.finish()
print("logged", run.url)
