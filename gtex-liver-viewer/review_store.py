"""The review answers of ``serve.py --review``: one append-only log of every save, and a reviewed copy of the cohort
table rebuilt from it after each save. The cohort table itself is only read.

The log (``answers_log.csv``) keeps every save with its time, so nothing typed is ever lost; a slide's answer is its
latest row. The reviewed copy (``<table stem>_reviewed.csv``) is the cohort table with the review columns filled in
from the latest answers, every other column and row as in the table, written to a temporary file and renamed so that
a reader never sees half a file.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import threading
from pathlib import Path

# The review columns the page fills in, each with its allowed values (None: free text). Empty is always allowed:
# a field not yet decided.
CHOICES: dict[str, tuple[str, ...] | None] = {
    "fibrosis_stage_reviewed": ("0", "1", "2", "3", "4"),
    "architecture_reviewed": ("nodular", "non_nodular_fibrosis", "none", "unclear"),
    "complete_nodule_in_piece": ("yes", "no", "na"),
    "include_primary": ("yes", "no"),
    "exclude_reason": None,
    "review_basis": ("slide", "note_only"),
    "review_comment": None,
    "reviewer": None,
}
DATE = "review_date"  # set by the store at each save, not by the page
LOG_COLUMNS = ["saved_at", "Tissue Sample ID", *CHOICES, DATE]
MAX_TEXT = 2000


def clean(answer: dict) -> dict[str, str]:
    """The page's answer checked against ``CHOICES``: every field present, as text; ``ValueError`` on anything else."""
    unknown = set(answer) - set(CHOICES)
    if unknown:
        raise ValueError(f"unknown review fields: {sorted(unknown)}")
    out = {}
    for field, allowed in CHOICES.items():
        value = answer.get(field, "")
        if value is None:
            value = ""
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError(f"{field}: not text")
        value = str(value).strip()
        if allowed is not None and value and value not in allowed:
            raise ValueError(f"{field}: {value!r} is not one of {', '.join(allowed)}")
        if len(value) > MAX_TEXT:
            raise ValueError(f"{field}: longer than {MAX_TEXT} characters")
        out[field] = value
    return out


class ReviewStore:
    def __init__(self, table: Path, folder: Path, queue: list[str]) -> None:
        self.table = Path(table)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = self.folder / "answers_log.csv"
        self.reviewed = self.folder / f"{self.table.stem}_reviewed.csv"
        if self.reviewed.resolve() == self.table.resolve() or self.log.resolve() == self.table.resolve():
            raise ValueError("the review store must not write the cohort table itself")
        self.queue = list(queue)
        self._lock = threading.Lock()
        with open(self.table, newline="") as f:
            reader = csv.DictReader(f)
            self.columns = list(reader.fieldnames or [])
            self.rows = list(reader)
        missing = [c for c in [*CHOICES, DATE] if c not in self.columns]
        if missing:
            raise ValueError(f"{self.table} lacks the review columns {missing}")
        self.ids = {row["Tissue Sample ID"] for row in self.rows}
        self.answers: dict[str, dict[str, str]] = {}
        if self.log.exists():
            with open(self.log, newline="") as f:
                for row in csv.DictReader(f):
                    self.answers[row["Tissue Sample ID"]] = {c: row.get(c, "") for c in [*CHOICES, DATE, "saved_at"]}

    def get(self) -> dict[str, dict[str, str]]:
        with self._lock:
            return {k: dict(v) for k, v in self.answers.items()}

    def save(self, slide_id: str, answer: dict, now: dt.datetime | None = None) -> dict[str, str]:
        if slide_id not in self.queue:
            raise KeyError(f"{slide_id} is not in the review queue")
        values = clean(answer)
        now = now or dt.datetime.now().astimezone()
        values[DATE] = now.date().isoformat()
        record = {"saved_at": now.isoformat(timespec="seconds"), "Tissue Sample ID": slide_id, **values}
        with self._lock:
            new = not self.log.exists()
            with open(self.log, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerow(record)
                f.flush()
                os.fsync(f.fileno())
            self.answers[slide_id] = {k: record[k] for k in [*CHOICES, DATE, "saved_at"]}
            self._write_reviewed()
            return dict(self.answers[slide_id])

    def _write_reviewed(self) -> None:
        tmp = self.reviewed.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            writer.writeheader()
            for row in self.rows:
                answer = self.answers.get(row["Tissue Sample ID"])
                writer.writerow({**row, **{c: answer[c] for c in [*CHOICES, DATE]}} if answer else row)
        os.replace(tmp, self.reviewed)
