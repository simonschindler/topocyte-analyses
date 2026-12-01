# Liver scar topology (gtex-liver-topo-gnn)

Does the topology of cell arrangement in GTEx liver H&E slides say more about fibrosis than the amount of scar-like
tissue already does? Phase 0 reviewed a cohort and its labels; Phase 1 (and 1b) tested fixed persistent homology of a
scar-proxy field (stromal and immune cells by colocalization) against matched controls with criteria fixed in advance;
Phase 2 trained learned filtrations (TOGL, GFL) on a composition grid graph and a Virchow2 tile graph and is exploratory.
Data are read only; the cohort is the GTEx liver object (`liver_cohort_review.csv` is the reviewed table and is never
rewritten).

## Reports

All three are self-contained HTML files, committed here, whose header names the commit they were built from:

- [report_phase1.html](report_phase1.html): Phase 0, 1 and 1b (verdict NO-GO for Phase 1).
- [report_phase2.html](report_phase2.html): Phase 2, learned filtrations (exploratory).
- [report_mae.html](report_mae.html): stage MAE of every Phase 2 model and the ridge baselines (Phase 1 fitted no
  stage predictor). Rebuild: `sbatch report/mae_compute.sbatch`, then `sbatch report/build_mae.sbatch`.

Map links in them open the viewers below on the laptop, so start a viewer and its tunnel first.

## Rebuilding the reports

From this folder, sbatch only (each job writes `logs/<name>_<jobid>.out`). Run in this order:

```bash
sbatch phase1_display.sbatch                 # 1. Phase 1 display layers, array 0-19 (wait for all tasks)
sbatch phase1_display_refs.sbatch            #    then once: cohort refs, checks, out/phase1/viewer_slides.csv
sbatch report/fetch_run_metadata.sbatch      # 2. run metadata snapshot (training logs, W&B read only; needs secrets/wandb.env)
sbatch report/thumbnails.sbatch              #    H&E thumbnails of the panel slides (panel: report/panel.py)
sbatch togl_render_values.sbatch             # 3. value-encoded viewer layers with fold references (out/*/viewer)
sbatch togl_scores.sbatch                    # 4. per-slide held-out predictions -> out/scores.csv
sbatch report/build_report.sbatch phase1     # 5. report_phase1.html
sbatch report/build_report.sbatch phase2     #    report_phase2.html
```

`sbatch --wait` may return "broker did not answer" while the job runs; check with
`sacct -n -X -o JobID,State | grep <id>` and the log. Commit your changes before the last two steps: the build stamps
the commit and marks the report "uncommitted" if the tree is dirty. Run metadata records hardware W&B does not know as
null. `out/`, `logs/`, `secrets/` and `wandb/` are never committed.

## The viewers

Both run the liver viewer (`../gtex-liver-viewer/serve.py`, see its README for the value layers, scaling, `--scores` and
address parameters) on the login node:

```bash
bash start_togl_fm_viewer.sh [RUN]    # port 8766; RUN defaults to togl_fm_sym (togl_fm: one-way runs); passes --scores out/scores.csv if present
bash start_phase1_viewer.sh           # port 8767; the Phase 1 display folder out/phase1/viewer
```

Tunnel: run `share-port 8766` (or 8767) on the login node, then the command it prints on your laptop, and open
http://127.0.0.1:8766/ (or 8767).

## Tests

The whole-directory pytest hangs, so run each file separately, inside a job when it is heavy:

```bash
cd gtex-liver-topo-gnn
for f in test_*.py report/test_*.py; do timeout 900 .venv/bin/python -m pytest -q $f; done
cd ../gtex-liver-viewer
../gtex-liver-chromatic-domains/.venv/bin/python -m pytest -q -W error test_viewer.py test_tissues.py test_local_colocalization.py test_review_store.py
```
