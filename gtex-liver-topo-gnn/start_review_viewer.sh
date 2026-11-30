#!/bin/bash
# Start the liver review viewer (H&E + HistoPLUS cells + review form) on port 8765. Log: logs/review_viewer.log.
cd "$(dirname "$0")/../gtex-liver-viewer"
exec ../gtex-liver-chromatic-domains/.venv/bin/python serve.py \
  --tissues /nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver \
  --wsi-dir /nobackup/lab_rendeiro/projects/histopath/data/gtex/svs \
  --review ../gtex-liver-topo-gnn/liver_cohort_review.csv --port 8765
