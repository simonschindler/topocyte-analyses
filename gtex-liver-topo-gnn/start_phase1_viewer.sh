#!/bin/bash
# The viewer on the Phase 1 display layers (report_phase1.html links here), port 8767: the 585 Phase 1 slides with
# the stromal + immune field and the regions of the H1 classes (out/phase1/viewer, written by phase1_display.py).
# Then, on the cluster: share-port 8767; on the laptop:
#   ssh -N -L 8767:/tmp/agent-sschindler/gtex-liver-topo-gnn/web/8767.sock d001.int.cemm.at
# and open http://127.0.0.1:8767/.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../gtex-liver-viewer"
exec ../gtex-liver-chromatic-domains/.venv/bin/python serve.py \
  --tissues /nobackup/lab_rendeiro/projects/topocyte/topocyte_data/gtex_tissues/liver \
  --wsi-dir /nobackup/lab_rendeiro/projects/histopath/data/gtex/svs \
  --slides "$HERE/out/phase1/viewer_slides.csv" --fields "$HERE/out/phase1/viewer" --port 8767
