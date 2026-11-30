"""Snapshot of per-run compute metadata for the experiment reports -> report/run_metadata.json.

    set -a; source secrets/wandb.env; set +a      # never print the key
    .venv/bin/python report/fetch_run_metadata.py [--no-wandb]

Keys: "<run group>/<model>/r<k>/f<f>", run group in togl-minimal, togl-fm, togl-minimal-sym, togl-fm-sym, phase1,
phase1b. Values: {"job_id", "hardware", "seconds", "source": "log"|"wandb"} (null where unknown). Runs without a
record are absent; the report renders them as "not recorded". "_summary" holds, per run group, the number of runs,
summed seconds and hours and hardware counts; "_by_model" the same per run group and model, plus the job IDs.

Sources, in order of precedence:
1. Training logs logs/<prefix>_<job>_<task>.out: JSON lines with model, repeat, fold, seconds, gpu (togl_train.py).
   The run group of a prefix comes from its sbatch file (TOGL_VARIANT, TOGL_SYM, as togl_train.py names its W&B
   group). Export tasks (export-only sbatch files, and array tasks at or above the file's `-lt N` threshold) retrain
   a fold model for its filtrations and are not benchmark runs; they are skipped. When one run appears in several
   logs, the latest job wins (a rerun supersedes).
2. W&B runs (project $WANDB_PROJECT, entity $WANDB_ENTITY or the key's default), finished runs only:
   name "<model>-r<k>-f<f>", summary.runtime_s, metadata.gpu (null if absent: no GPU recorded does not prove a CPU run), metadata.slurm array/job ids. Phase 1 and
   1b log one summary run each (group gtex-liver-topo-gnn, job_type phase1-*/phase1b-*), stored as
   "phase1|phase1b/<run name>/r0/f0"; they carry no runtime_s (their W&B runtime is the logging script's).
Only the four fields above are stored: no slide, donor or config fields.
"""
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUT = HERE / "run_metadata.json"
TOGL_GROUPS = ("togl-minimal", "togl-fm", "togl-minimal-sym", "togl-fm-sym")
PHASE1_GROUP = "gtex-liver-topo-gnn"
LOG_NAME = re.compile(r"^(?P<prefix>.+)_(?P<job>\d+)_(?P<task>\d+)\.out$")
RUN_NAME = re.compile(r"^(?P<model>.+)-r(?P<repeat>\d+)-f(?P<fold>\d+)$")


def run_group(variant, sym):
    """W&B group name as togl_train.py builds it."""
    return ("togl-minimal" if variant == "comp" else f"togl-{variant}") + ("-sym" if sym else "")


def sbatch_prefixes(study=STUDY):
    """{log prefix: {"group", "train_below"}} for the sbatch files that train (togl_train.py run*)."""
    out = {}
    for f in sorted(study.glob("*.sbatch")):
        text = f.read_text()
        m = re.search(r"^#SBATCH\s+-o\s+logs/(\S+?)_%A_%a\.out", text, re.M)
        if not m or not re.search(r"togl_train\.py\s+run\w*\s", text):
            continue
        variant = re.search(r"TOGL_VARIANT=(\w+)", text)
        sym = re.search(r"TOGL_SYM=(\d)", text)
        below = re.search(r'SLURM_ARRAY_TASK_ID"\s+-lt\s+(\d+)', text)
        out[m.group(1)] = {"group": run_group(variant.group(1) if variant else "comp", bool(sym and sym.group(1) == "1")),
                           "train_below": int(below.group(1)) if below else None}
    return out


def from_logs(logs=STUDY / "logs", prefixes=None):
    prefixes = sbatch_prefixes() if prefixes is None else prefixes
    found = {}
    for f in sorted(logs.glob("*.out")):
        m = LOG_NAME.match(f.name)
        if not m or m["prefix"] not in prefixes:
            continue
        spec, job, task = prefixes[m["prefix"]], int(m["job"]), int(m["task"])
        if spec["train_below"] is not None and task >= spec["train_below"]:
            continue
        for line in f.read_text(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not {"model", "repeat", "fold", "seconds"} <= d.keys():
                continue
            key = f"{spec['group']}/{d['model']}/r{d['repeat']}/f{d['fold']}"
            if key in found and found[key][0] > (job, task):
                continue
            found[key] = ((job, task), {"job_id": f"{job}_{task}", "hardware": d.get("gpu"),
                                        "seconds": float(d["seconds"]), "source": "log"})
    return {k: v for k, (_, v) in found.items()}


def _job_id(md):
    s = (md or {}).get("slurm") or {}
    if s.get("array_job_id") and s.get("array_task_id") is not None:
        return f"{s['array_job_id']}_{s['array_task_id']}"
    return s.get("job_id")


def from_wandb(skip=()):
    """W&B records for runs not in `skip` (keys the logs already hold; their metadata is not fetched: about 0.6 s
    per run through the proxy)."""
    import wandb

    api = wandb.Api(timeout=120)
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    # Filtered client-side: a server-side group filter hung on this W&B host.
    runs = api.runs(f"{entity}/{os.environ.get('WANDB_PROJECT', 'topocyte-analyses')}", per_page=500)
    found, states = {}, Counter()
    for r in runs:
        if r.group not in (*TOGL_GROUPS, PHASE1_GROUP):
            continue
        states[(r.group, r.state)] += 1
        if r.state != "finished":
            continue
        if r.group == PHASE1_GROUP:
            jt = r.job_type or ""
            group = "phase1b" if jt.startswith("phase1b") else "phase1" if jt.startswith("phase1") else None
            if group is None:
                continue
            key = f"{group}/{r.name}/r0/f0"
        else:
            m = RUN_NAME.match(r.name or "")
            if not m:
                continue
            key = f"{r.group}/{m['model']}/r{int(m['repeat'])}/f{int(m['fold'])}"
        if key in skip:
            continue
        md = r.metadata or {}
        sec = r.summary.get("runtime_s")
        rec = {"job_id": _job_id(md), "hardware": md.get("gpu"),  # null when W&B recorded no GPU: CPU is not proven
               "seconds": float(sec) if isinstance(sec, (int, float)) else None, "source": "wandb"}
        if key in found and found[key][0] > r.created_at:
            continue
        found[key] = (r.created_at, rec)
    return {k: v for k, (_, v) in found.items()}, states


def merge(log_recs, wandb_recs):
    """Logs win over W&B where both hold a run."""
    return {**wandb_recs, **log_recs}


def summarise(recs, by_model=False):
    """Per run group (by_model: per run group and model, as {group: {model: ...}}): number of runs, summed seconds
    and hours (null when no run of it has seconds), how many lack seconds, hardware counts (null hardware counted as
    "unknown"), sources and, by model, the Slurm array job IDs (comma-separated, sorted)."""
    if by_model:
        groups = {}
        for key, v in recs.items():
            g, m = key.split("/")[:2]
            groups.setdefault(g, {}).setdefault(m, {})[key] = v
        out = {g: {m: summarise(r)[g] for m, r in sorted(ms.items())} for g, ms in sorted(groups.items())}
        for g, ms in out.items():
            for m, s in ms.items():
                jobs = {str(v["job_id"]).split("_")[0] for k, v in recs.items()
                        if k.split("/")[:2] == [g, m] and v.get("job_id")}
                s["job_ids"] = ", ".join(sorted(jobs, key=int)) if jobs else None
        return out
    out = {}
    for key, v in sorted(recs.items()):
        g = key.split("/", 1)[0]
        s = out.setdefault(g, {"n_runs": 0, "seconds": 0.0, "n_seconds_missing": 0, "hardware": Counter(),
                               "source": Counter()})
        s["n_runs"] += 1
        if v["seconds"] is None:
            s["n_seconds_missing"] += 1
        else:
            s["seconds"] += v["seconds"]
        s["hardware"][v["hardware"] or "unknown"] += 1
        s["source"][v["source"]] += 1
    for s in out.values():
        s["seconds"] = round(s["seconds"], 1) if s["n_seconds_missing"] < s["n_runs"] else None  # none recorded
        s["hours"] = round(s["seconds"] / 3600, 4) if s["seconds"] is not None else None
        s["hardware"], s["source"] = dict(s["hardware"]), dict(s["source"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    logs = from_logs()
    wb, states = ({}, Counter()) if a.no_wandb else from_wandb(skip=set(logs))
    recs = merge(logs, wb)
    allowed = {"job_id", "hardware", "seconds", "source"}
    assert all(set(v) == allowed for v in recs.values())
    data = {"_summary": summarise(recs), "_by_model": summarise(recs, by_model=True), **dict(sorted(recs.items()))}
    a.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"logs: {len(logs)} runs; wandb: {len(wb)} finished runs not in the logs; merged: {len(recs)} -> {a.out}")
    print("wandb run states:", dict(sorted(states.items())))
    for g, s in data["_summary"].items():
        print(g, s)


if __name__ == "__main__":
    main()
