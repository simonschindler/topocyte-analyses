import csv
import datetime as dt

import pytest

import review_store as rs

COLUMNS = ["review_order", "Tissue Sample ID", "Pathology Notes", *rs.CHOICES, rs.DATE, "Hardy Scale"]


def write_table(path):
    rows = [
        {"review_order": "1", "Tissue Sample ID": "GTEX-A-1", "Pathology Notes": "nodular cirrhosis, 2 pieces"},
        {"review_order": "", "Tissue Sample ID": "GTEX-B-1", "Pathology Notes": "steatosis"},
        {"review_order": "2", "Tissue Sample ID": "GTEX-C-1", "Pathology Notes": "cardiac cirrhosis"},
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_a_save_fills_the_reviewed_copy_and_leaves_the_table_alone(tmp_path):
    table = write_table(tmp_path / "cohort.csv")
    before = table.read_bytes()
    store = rs.ReviewStore(table, tmp_path / "review", ["GTEX-A-1", "GTEX-C-1"])
    now = dt.datetime(2026, 11, 27, 15, 0, tzinfo=dt.timezone.utc)
    store.save("GTEX-A-1", {"fibrosis_stage_reviewed": 4, "architecture_reviewed": "nodular",
                            "review_comment": "two nodules, one complete; \"quoted\", comma"}, now)
    assert table.read_bytes() == before
    rows = read(store.reviewed)
    assert [r["Tissue Sample ID"] for r in rows] == ["GTEX-A-1", "GTEX-B-1", "GTEX-C-1"]
    assert rows[0]["fibrosis_stage_reviewed"] == "4" and rows[0]["architecture_reviewed"] == "nodular"
    assert rows[0]["review_comment"] == "two nodules, one complete; \"quoted\", comma"
    assert rows[0]["review_date"] == "2026-11-27" and rows[0]["Pathology Notes"] == "nodular cirrhosis, 2 pieces"
    assert rows[2]["fibrosis_stage_reviewed"] == "" and list(rows[0]) == COLUMNS


def test_the_latest_save_wins_and_every_save_stays_in_the_log(tmp_path):
    table = write_table(tmp_path / "cohort.csv")
    store = rs.ReviewStore(table, tmp_path / "review", ["GTEX-A-1", "GTEX-C-1"])
    store.save("GTEX-A-1", {"fibrosis_stage_reviewed": "3"})
    store.save("GTEX-A-1", {"fibrosis_stage_reviewed": "4", "include_primary": "yes"})
    assert len(read(store.log)) == 2
    again = rs.ReviewStore(table, tmp_path / "review", ["GTEX-A-1", "GTEX-C-1"])  # a restarted server
    assert again.get()["GTEX-A-1"]["fibrosis_stage_reviewed"] == "4"
    assert again.get()["GTEX-A-1"]["include_primary"] == "yes"


@pytest.mark.parametrize("answer", [
    {"fibrosis_stage_reviewed": "5"}, {"architecture_reviewed": "cirrhotic"}, {"include_primary": True},
    {"something_else": "x"}, {"review_comment": "x" * (rs.MAX_TEXT + 1)},
])
def test_answers_outside_the_choices_are_refused(tmp_path, answer):
    store = rs.ReviewStore(write_table(tmp_path / "cohort.csv"), tmp_path / "review", ["GTEX-A-1"])
    with pytest.raises(ValueError):
        store.save("GTEX-A-1", answer)
    assert not store.log.exists()


def test_only_queue_slides_can_be_saved_and_the_table_is_never_the_output(tmp_path):
    table = write_table(tmp_path / "cohort.csv")
    store = rs.ReviewStore(table, tmp_path / "review", ["GTEX-A-1"])
    with pytest.raises(KeyError):
        store.save("GTEX-B-1", {})
    named_as_log = write_table(tmp_path / "answers_log.csv")
    with pytest.raises(ValueError):
        rs.ReviewStore(named_as_log, tmp_path, ["GTEX-A-1"])
