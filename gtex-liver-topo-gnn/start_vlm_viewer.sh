#!/bin/bash
# The viewer on the 6 + 6 development slides with the VLM (Phase 1b) candidate fields over the H&E, on port 8766.
# Log: logs/scar_viewer.log. Fields: run_scar_fields.py (sbatch scar_fields.sbatch) writes out/vlm_fields/.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../gtex-liver-viewer"
exec ../gtex-liver-chromatic-domains/.venv/bin/python serve.py \
  --tissues /nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver \
  --wsi-dir /nobackup/lab_rendeiro/projects/histopath/data/gtex/svs \
  --slides "$HERE/dev_set.csv" --fields "$HERE/out/vlm_fields" --port 8766
