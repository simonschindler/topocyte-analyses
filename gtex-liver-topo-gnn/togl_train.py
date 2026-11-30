"""Train one (model, repeat, fold) of the minimal TOGL benchmark (togl_config.py) and write held-out predictions.

  togl_train.py splits            write out/togl/splits.csv (repeats x stratified folds, by stage)
  togl_train.py run INDEX         run the INDEX-th of models x repeats x folds (a Slurm array index)
  togl_train.py profile           time one epoch of each model on the largest graphs (no file written)

Held-out predictions: out/togl/preds/<model>_r<repeat>_f<fold>.csv (slide, y, pred). W&B: metrics and config only,
no slide ids.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_undirected

import togl_config as cfg
import togl_persistence as tp
from gfl_model import GFLNet
from togl_model import Net

HERE = Path(__file__).resolve().parent
OUT = cfg.OUT


def write_splits() -> None:
    import togl_graphs

    s = togl_graphs.slides()
    rows = []
    for r in range(cfg.REPEATS):
        skf = StratifiedKFold(cfg.FOLDS, shuffle=True, random_state=cfg.SEED + r)
        for fold, (_, te) in enumerate(skf.split(s, s["stage"].astype(int))):
            rows += [{"slide": s.loc[i, "slide"], "repeat": r, "fold": fold} for i in te]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.SPLITS, index=False)
    print(pd.DataFrame(rows).groupby(["repeat", "fold"]).size().unstack())


def load_graphs(slides: list[str]) -> dict[str, Data]:
    out = {}
    for s in slides:
        z = np.load(cfg.GRAPHS / f"{s}.npz")
        ei = torch.from_numpy(z["edge_index"]).long()
        if cfg.SYM:
            ei = to_undirected(ei, num_nodes=len(z["x"]))
        # 8-neighbour lattice edges and border mask for H1 (togl_persistence.h1_pairs, gfl_model.py)
        e8, border = tp.dual_edges(z["rc"]) if "rc" in z.files else tp.dual_edges(z["ij"], z["tissue"])
        out[s] = Data(x=torch.from_numpy(z["x"]), edge_index=ei, edge_index8=torch.from_numpy(e8),
                      border=torch.from_numpy(border), y=torch.tensor([float(z["y"])]))
    return out


def jobs(models=cfg.MODELS) -> list[tuple[str, int, int]]:
    return [(m, r, f) for m in models for r in range(cfg.REPEATS) for f in range(cfg.FOLDS)]


def parse(model_name: str) -> tuple[str, tuple[float, float] | None, int]:
    """'togl_regstrong' -> ('togl', REGS['strong'], 1); 'gin' -> ('gin', None, 0)."""
    if "_reg" in model_name:
        base, strength = model_name.split("_reg")
        return base, cfg.REGS[strength], cfg.REG_VERSION[strength]
    return model_name, None, 0


def run(index: int, profile_only: bool = False, export: bool = False, models=cfg.MODELS) -> None:
    model_name, repeat, fold = jobs(models)[index]
    base, lambdas, version = parse(model_name)
    splits = pd.read_csv(cfg.SPLITS)
    sp = splits[splits["repeat"] == repeat]
    test = sorted(sp.loc[sp["fold"] == fold, "slide"])
    train = sorted(sp.loc[sp["fold"] != fold, "slide"])
    graphs = load_graphs(train + test)
    xs = torch.cat([graphs[s].x for s in train])
    mu, sd = xs.mean(0), xs.std(0).clamp_min(1e-6)
    for g in graphs.values():
        g.x = (g.x - mu) / sd
    ytr = np.array([float(graphs[s].y) for s in train])
    counts = {v: (ytr == v).sum() for v in np.unique(ytr)}
    weight = {v: len(ytr) / (len(counts) * c) for v, c in counts.items()}  # each stage the same total weight
    torch.manual_seed(cfg.SEED + 1000 * repeat + fold)
    np.random.seed(cfg.SEED + 1000 * repeat + fold)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_in = graphs[train[0]].x.shape[1]
    if base.startswith("gfl"):
        net = GFLNet(n_in, cfg.HIDDEN, cfg.K, base).to(dev)
    else:
        net = Net(n_in, cfg.HIDDEN, cfg.K, base, regularise=version, min_area=cfg.MIN_AREA).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    loader = DataLoader([graphs[s] for s in train], batch_size=cfg.BATCH, shuffle=True)
    run_ = None
    if not profile_only and not export and os.environ.get("WANDB_API_KEY"):
        import wandb

        run_ = wandb.init(group=("togl-minimal" if cfg.VARIANT == "comp" else f"togl-{cfg.VARIANT}") + ("-sym" if cfg.SYM else ""), job_type="train", name=f"{model_name}-r{repeat}-f{fold}",
                          config={**{k: v for k, v in vars(cfg).items() if k.isupper() and isinstance(v, (int, float, str, tuple))}, "model": model_name, "variant": cfg.VARIANT, "sym": cfg.SYM, "lambdas": lambdas,
                                  "repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test)},
                          tags=["togl", "minimal", model_name])
    t_start = time.time()
    epochs = 1 if profile_only else cfg.EPOCHS
    for epoch in range(epochs):
        net.train()
        total, t0, t_pers = 0.0, time.time(), 0.0
        reg_sum = {"tv": 0.0, "topo": 0.0}
        for batch in loader:
            batch = batch.to(dev)
            w = torch.tensor([weight[float(v)] for v in batch.y.cpu()], device=dev)
            loss = (w * (net(batch) - batch.y) ** 2).mean()
            if lambdas is not None:
                reg = net.togl.reg
                loss = loss + lambdas[0] * reg["tv"] + lambdas[1] * reg.get("topo", 0.0)
                reg_sum["tv"] += float(reg["tv"]) * batch.num_graphs
                reg_sum["topo"] += float(reg.get("topo", 0.0)) * batch.num_graphs
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * batch.num_graphs
        log = {"epoch": epoch, "train_loss": total / len(train), "epoch_s": time.time() - t0}
        if lambdas is not None:
            log.update({f"train_{k}": v / len(train) for k, v in reg_sum.items()})
        if net.togl is not None and net.togl.persistence:
            log["tie_fraction"] = net.togl.last_ties
        if run_:
            run_.log(log)
    preds = predict(net, [graphs[s] for s in test], dev)
    y = np.array([float(graphs[s].y) for s in test])
    rho = stats.spearmanr(y, preds)[0]
    print(json.dumps({"model": model_name, "repeat": repeat, "fold": fold, "spearman": rho,
                      "seconds": time.time() - t_start, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                      "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0}), flush=True)
    if profile_only:
        return
    if export and base.startswith("gfl"):
        export_gfl(net, {s: graphs[s] for s in test}, dev, mu, sd, f"{model_name}_r{repeat}_f{fold}", fold, rho,
                   f"filtrations_{model_name}")
        return
    if export:
        export_filtrations(net, {s: graphs[s] for s in test}, dev, mu, sd, f"{model_name}_r{repeat}_f{fold}", fold, rho,
                           "filtrations" if model_name == "togl" else f"filtrations_{model_name}")
        return
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"slide": test, "y": y, "pred": preds}).to_csv(
        OUT / "preds" / f"{model_name}_r{repeat}_f{fold}.csv", index=False)
    if run_:
        run_.summary.update({"test_spearman": rho, "runtime_s": time.time() - t_start})
        run_.finish()


@torch.no_grad()
def export_filtrations(net, graphs, dev, mu, sd, tag, fold, rho, sub="filtrations") -> None:
    """Save the model and, for every held-out slide, its k learned filtrations per node and the persistence of the
    class born at each node (death - birth), for the viewer (prompt 6, Phase 2)."""
    import togl_persistence as tp

    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / sub).mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "mu": mu, "sd": sd, "test_spearman": rho}, OUT / "models" / f"{tag}.pt")
    net.eval()
    for slide, g in graphs.items():
        batch = next(iter(DataLoader([g], batch_size=1))).to(dev)
        pred, F = net(batch, return_filtrations=True)
        F = F.cpu().numpy()
        D = tp.death_vertices(F, g.edge_index.numpy())
        pers = np.take_along_axis(F, D, axis=0) - F
        np.savez_compressed(OUT / sub / f"{slide}.npz", F=F.astype(np.float32), pers=pers.astype(np.float32),
                            fold=fold, pred=float(pred.cpu()[0]))


def export_gfl(net, graphs, dev, mu, sd, tag, fold, rho, sub) -> None:
    """Like export_filtrations, plus ``attr``: per node and filtration, gradient x input of the prediction with respect
    to the node's H0 structure-element responses (its bar's contribution to the prediction; 0 off the diagram). Models
    with H1 also get ``h1_pers``/``h1_attr``: per node, the persistence and contribution of the most persistent
    enclosed region (H1 bar) that contains it (gfl_model.h1_regions; 0 outside all)."""
    from gfl_model import h1_regions

    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / sub).mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "mu": mu, "sd": sd, "test_spearman": rho}, OUT / "models" / f"{tag}.pt")
    net.eval()
    for slide, g in graphs.items():
        batch = next(iter(DataLoader([g], batch_size=1))).to(dev)
        pred, F, per_node, _ = net(batch, return_parts=True)
        (grad,) = torch.autograd.grad(pred.sum(), per_node)
        k = F.shape[1]
        contrib = (grad * per_node).detach().view(per_node.shape[0], k, -1)
        sizes = [m for _, m in net.groups]
        chunks = dict(zip([name for name, _ in net.groups], torch.split(contrib, sizes, dim=-1)))
        F = F.detach().cpu().numpy()
        D = tp.death_vertices(F, g.edge_index.numpy())
        pers = np.take_along_axis(F, D, axis=0) - F
        out = {"F": F.astype(np.float32), "pers": pers.astype(np.float32), "fold": fold,
               "pred": float(pred.detach().cpu()[0])}
        if "h0" in chunks:
            out["attr"] = (chunks["h0"].sum(-1) + chunks["h0_ess"].sum(-1)).cpu().numpy().astype(np.float32)
        if "h1" in chunks:
            a1 = chunks["h1"].sum(-1).cpu().numpy()
            killer, _ = tp.h1_pairs(F, g.edge_index8.numpy(), g.border.numpy())
            hp, ha = h1_regions(F, killer, g.edge_index8.numpy(), a1)
            out.update(h1_pers=hp.astype(np.float32), h1_attr=ha.astype(np.float32))
        np.savez_compressed(OUT / sub / f"{slide}.npz", **out)


@torch.no_grad()
def predict(net, graphs, dev) -> np.ndarray:
    net.eval()
    out = []
    for batch in DataLoader(graphs, batch_size=cfg.BATCH, shuffle=False):
        out.append(net(batch.to(dev)).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "splits":
        write_splits()
    elif mode == "run":
        run(int(sys.argv[2]))
    elif mode == "run_reg":  # the INDEX-th of REG_MODELS x repeats x folds
        run(int(sys.argv[2]), models=cfg.REG_MODELS)
    elif mode == "export":  # retrain TOGL repeat 0, fold FOLD, keep the model and export held-out filtrations
        run(jobs().index(("togl", 0, int(sys.argv[2]))), export=True)
    elif mode == "run_all":  # the INDEX-th of all models (MODELS + REG_MODELS + REG2_MODELS) x repeats x folds
        run(int(sys.argv[2]), models=cfg.MODELS + cfg.REG_MODELS + cfg.REG2_MODELS)
    elif mode == "export_all":  # INDEX = 5 * i + fold over (togl, togl_regstrong, togl_regv2)
        ms = cfg.MODELS + cfg.REG_MODELS + cfg.REG2_MODELS
        i, fold = divmod(int(sys.argv[2]), cfg.FOLDS)
        name = ("togl", "togl_regstrong", "togl_regv2")[i]
        run(jobs(ms).index((name, 0, fold)), export=True, models=ms)
    elif mode == "run_gfl":  # the INDEX-th of GFL_MODELS x repeats x folds
        run(int(sys.argv[2]), models=cfg.GFL_MODELS)
    elif mode == "export_gfl":  # retrain gfl repeat 0, fold FOLD; export filtrations and bar attributions
        run(jobs(cfg.GFL_MODELS).index(("gfl", 0, int(sys.argv[2]))), export=True, models=cfg.GFL_MODELS)
    elif mode == "run_gfl_h1":  # the INDEX-th of GFL_H1_MODELS x repeats x folds
        run(int(sys.argv[2]), models=cfg.GFL_H1_MODELS)
    elif mode == "export_gfl_h1":  # retrain gfl_h01 repeat 0, fold FOLD; export with H1 regions
        run(jobs(cfg.GFL_H1_MODELS).index(("gfl_h01", 0, int(sys.argv[2]))), export=True, models=cfg.GFL_H1_MODELS)
    elif mode == "run_reg2":  # the INDEX-th of REG2_MODELS x repeats x folds
        run(int(sys.argv[2]), models=cfg.REG2_MODELS)
    elif mode == "export_reg":  # the same for MODEL (one of REG_MODELS or REG2_MODELS), fold FOLD
        ms = cfg.REG_MODELS + cfg.REG2_MODELS
        run(jobs(ms).index((sys.argv[3], 0, int(sys.argv[2]))), export=True, models=ms)
    elif mode == "profile":
        for i, (m, r, f) in enumerate(jobs()):
            if r == 0 and f == 0:
                run(i, profile_only=True)
