#!/bin/bash
# The viewer on the 76 matched Phase 1 controls (H&E and HistoPLUS cells only, no fields), on port 8765.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../gtex-liver-viewer"
exec ../gtex-liver-chromatic-domains/.venv/bin/python serve.py \
  --tissues /nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver \
  --wsi-dir /nobackup/lab_rendeiro/projects/histopath/data/gtex/svs \
  --slides "$HERE/out/controls_view.csv" --port 8765
