"""H&E thumbnails of the panel slides (both panels) for the experiment reports.

    gtex-liver-chromatic-domains/.venv/bin/python report/thumbnails.py      # openslide lives in that venv

Writes out/report_cache/he_<slide>.png, 600 px wide (aspect kept), for the slides of report/panel_phase1.csv and
report/panel_phase2.csv only. Existing thumbnails are kept. A slide without an svs file is reported, not fatal.
"""
import csv
import sys
from pathlib import Path

import openslide

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SVS = Path("/nobackup/lab_rendeiro/projects/histopath/data/gtex/svs")
CACHE = STUDY / "out" / "report_cache"
WIDTH = 600


def panel_slides():
    slides = []
    for name in ("panel_phase1.csv", "panel_phase2.csv"):
        with open(HERE / name, newline="") as f:
            slides += [row["slide"] for row in csv.DictReader(f)]
    return list(dict.fromkeys(slides))


def thumbnail(svs, out, width=WIDTH):
    with openslide.OpenSlide(str(svs)) as s:
        w, h = s.dimensions
        img = s.get_thumbnail((width, max(1, round(h * width / w))))
    if img.width != width:  # get_thumbnail fits into the box; force the exact width
        img = img.resize((width, max(1, round(img.height * width / img.width))))
    tmp = out.with_suffix(".png.tmp")
    img.convert("RGB").save(tmp, format="PNG")
    tmp.replace(out)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    missing, failed, written = [], [], 0
    for slide in panel_slides():
        out = CACHE / f"he_{slide}.png"
        if out.exists():
            continue
        svs = SVS / f"{slide}.svs"
        if not svs.exists():
            missing.append(slide)
            continue
        try:
            thumbnail(svs, out)
            written += 1
        except Exception as e:  # one unreadable slide must not stop the others
            failed.append(f"{slide}: {type(e).__name__}: {e}")
    print(f"thumbnails written: {written}; missing svs: {missing or 'none'}; failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
