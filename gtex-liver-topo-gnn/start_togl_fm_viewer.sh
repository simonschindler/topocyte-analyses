#!/bin/bash
# The viewer on the TOGL benchmark slides (default: symmetrised-edge runs, out/togl_fm_sym; pass togl_fm for the one-way runs) with filtrations learned on Virchow2 embeddings and on composition (out/togl_fm/viewer), port 8766.
# Log: logs/scar_viewer.log. Fields: run_scar_fields.py (sbatch scar_fields.sbatch) writes out/vlm_fields/.
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="${1:-togl_fm_sym}"
cd "$HERE/../gtex-liver-viewer"
exec ../gtex-liver-chromatic-domains/.venv/bin/python serve.py \
  --tissues /nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver \
  --wsi-dir /nobackup/lab_rendeiro/projects/histopath/data/gtex/svs \
  --slides "$HERE/out/$RUN/viewer_slides.csv" --fields "$HERE/out/$RUN/viewer" --port 8766
