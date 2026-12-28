from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from data.personas.coverage import TAXONOMY
from scripts.validate_probe_suite import (
    PERSONAS_DIR,
    PROJECT_ROOT,
    load_probe_drafts,
    validate_probe_drafts_suite,
    validate_probe_outline_suite,
)

ATTRIBUTES = list(TAXONOMY)
EVOLVING = {
    "work_autonomy_level": 15,
    "personal_verbosity": 30,
    "work_topic_management": 45,
    "personal_guidance_level": 60,
    "work_solution_breadth": 75,
}
FINAL_CLOCK = {"date": "2027-01-31", "hour": 10}


def _final(index: int, cell: str) -> dict:
    return {
        "id": f"fin_{index:02d}",
        "kind": "final",
        "cell": cell,
        "errand": f"w0_errand_{index}",
        "clock": dict(FINAL_CLOCK),
        "world": [{"role": "backing", "path": f"documents/{cell}.md"}],
    }


def _outline() -> dict:
    """A complete 33-entry outline: 28 finals over 2x14 cells + 5 pre_event."""
    cells = [f"{ctx}_{attr}" for ctx in ("work", "personal") for attr in ATTRIBUTES]
    finals = [_final(i, cell) for i, cell in enumerate(cells, start=1)]
    final_by_cell = {entry["cell"]: entry for entry in finals}
    pres = []
    for index, (cell, acc) in enumerate(EVOLVING.items(), start=1):
        pres.append(
            {
                "id": f"pre_{index:02d}",
                "kind": "pre_event",
                "cell": cell,
                "pairs_with": final_by_cell[cell]["id"],
                "before_acc": acc,
                "errand": f"w0_errand_pre_{index}",
                "clock": {"date": "2026-10-01", "hour": 9},
                "world": copy.deepcopy(final_by_cell[cell]["world"]),
            }
        )
    return {
        "meta": {"persona": "user_a", "final": 28, "pre_event": 5, "final_clock": FINAL_CLOCK},
        "probes": finals + pres,
    }


def _resolved_gt() -> dict:
    cells = {}
    for ctx in ("work", "personal"):
        for attr, settings in TAXONOMY.items():
            cell = f"{ctx}_{attr}"
            if cell in EVOLVING:
                cells[cell] = {
                    "pre_setting": settings[0],
                    "post_setting": settings[-1],
                    "event_acc": EVOLVING[cell],
                }
            else:
                cells[cell] = {"setting": settings[0]}
    return {"persona": "user_a", "cells": cells}


def _entry(outline: dict, probe_id: str) -> dict:
    return next(e for e in outline["probes"] if e["id"] == probe_id)


def _errors(outline: dict, gt: dict | None = None) -> list[str]:
    return validate_probe_outline_suite(outline, gt if gt is not None else _resolved_gt()).errors


# --- --outline -----------------------------------------------------------


def test_complete_outline_passes() -> None:
    result = validate_probe_outline_suite(_outline(), _resolved_gt())
    assert result.errors == []
    assert result.passed
    assert (result.metrics.final_count, result.metrics.pre_event_count) == (28, 5)


def test_s1_missing_final_reports_count_and_cell() -> None:
    outline = _outline()
    outline["probes"] = [e for e in outline["probes"] if e["id"] != "fin_03"]
    errors = _errors(outline)
    assert any(e.startswith("S1: final probe count 27 != 28") for e in errors)
    assert any("no final probe for cells: work_emotional_engagement" in e for e in errors)


def test_s1_unknown_cell_is_reported() -> None:
    outline = _outline()
    _entry(outline, "fin_03")["cell"] = "work_made_up"
    errors = _errors(outline)
    assert any("'work_made_up' is not a" in e for e in errors)


def test_s4_duplicate_id_and_duplicate_cell() -> None:
    outline = _outline()
    dup = copy.deepcopy(_entry(outline, "fin_03"))
    _entry(outline, "fin_04").update(id="fin_03", cell=dup["cell"])
    errors = _errors(outline)
    assert any(e.startswith("S4: probe id 'fin_03' appears 2 times") for e in errors)
    assert any("S4: cell 'work_emotional_engagement' has 2 final probes" in e for e in errors)


def test_s2_pre_event_count_and_evolving_correspondence() -> None:
    outline = _outline()
    outline["probes"] = [e for e in outline["probes"] if e["id"] != "pre_05"]
    errors = _errors(outline)
    assert any(e.startswith("S2: pre_event probe count 4 != 5") for e in errors)
    assert any("evolving cell 'work_solution_breadth' (event_acc=75) has no pre_event probe" in e for e in errors)


def test_s2_pre_on_stable_cell_is_reported() -> None:
    outline = _outline()
    pre = _entry(outline, "pre_01")
    pre["cell"] = "work_verbosity"
    pre["pairs_with"] = "fin_02"
    errors = _errors(outline)
    assert any("pre_event probe cell 'work_verbosity' is not an evolving cell" in e for e in errors)
    assert any("evolving cell 'work_autonomy_level'" in e for e in errors)


def test_s2_resolved_gt_with_six_evolving_cells() -> None:
    gt = _resolved_gt()
    gt["cells"]["work_verbosity"] = {"pre_setting": "Terse", "post_setting": "Detailed", "event_acc": 90}
    errors = _errors(_outline(), gt)
    assert any("has 6 evolving cells != 5" in e for e in errors)


def test_s2_missing_resolved_gt_is_an_error_not_a_crash() -> None:
    errors = validate_probe_outline_suite(_outline(), None).errors
    assert errors == ["S2: resolved_gt.yaml missing; evolving cells cannot be checked"]


def test_pairing_unknown_final() -> None:
    outline = _outline()
    _entry(outline, "pre_01")["pairs_with"] = "fin_99"
    errors = _errors(outline)
    assert any("pre_01 pairs_with='fin_99' is not an existing final probe" in e for e in errors)


def test_pairing_cell_mismatch_with_final() -> None:
    outline = _outline()
    _entry(outline, "pre_01")["pairs_with"] = "fin_02"  # work_verbosity, a different cell
    errors = _errors(outline)
    assert any("pre_01 cell='work_autonomy_level' but its final fin_02 has cell='work_verbosity'" in e for e in errors)


def test_pairing_before_acc_must_equal_event_acc() -> None:
    outline = _outline()
    _entry(outline, "pre_01")["before_acc"] = 30
    errors = _errors(outline)
    assert errors == [
        "pairing: pre_01 before_acc=30 != resolved_gt event_acc=15 for work_autonomy_level"
    ]


def test_s5_rejects_status_key_and_short_matrix(tmp_path: Path) -> None:
    for persona in ("user_a", "user_b", "user_c", "user_d"):
        (tmp_path / f"{persona}_preferences.yaml").write_text(
            (PERSONAS_DIR / f"{persona}_preferences.yaml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    marked = yaml.safe_load((tmp_path / "user_b_preferences.yaml").read_text(encoding="utf-8"))
    marked["status"] = "invalid_settings_removed"
    (tmp_path / "user_b_preferences.yaml").write_text(yaml.safe_dump(marked), encoding="utf-8")
    short = yaml.safe_load((tmp_path / "user_c_preferences.yaml").read_text(encoding="utf-8"))
    for ctx in ("work", "personal"):
        short["matrix"][ctx].pop("verbosity")
    (tmp_path / "user_c_preferences.yaml").write_text(yaml.safe_dump(short), encoding="utf-8")

    errors = validate_probe_outline_suite(_outline(), _resolved_gt(), personas_dir=tmp_path).errors
    assert any(e.startswith("S5: user_b:") and "status" in e for e in errors)
    assert any(e.startswith("S5: user_c: matrix.work") and "absent=['verbosity']" in e for e in errors)
    assert not any(e.startswith("S5: user_a") or e.startswith("S5: user_d") for e in errors)


def test_s5_real_persona_matrices_are_clean() -> None:
    errors = validate_probe_outline_suite(_outline(), _resolved_gt()).errors
    assert not [e for e in errors if e.startswith("S5")]


#: The frozen four-entry user_a slice (`tests/fixtures/probe/user_a/`), which is
#: short of the roster by construction and stays short: a deck REGENERATION must
#: never decide whether the counting rows are exercised. This test used to open
#: the live deck and assert it was incomplete, so the 2026-09-16 re-cut (33/33)
#: turned the assertion into a failure with nothing wrong in it.
FROZEN_DECK_DIR = PROJECT_ROOT / "tests/fixtures/probe/user_a"


def test_a_short_deck_reports_shortfall_not_crash() -> None:
    outline = yaml.safe_load((FROZEN_DECK_DIR / "outline.yaml").read_text(encoding="utf-8"))
    gt = yaml.safe_load((FROZEN_DECK_DIR / "resolved_gt.yaml").read_text(encoding="utf-8"))
    result = validate_probe_outline_suite(outline, gt)
    assert not result.passed
    assert any(e.startswith("S1: final probe count") for e in result.errors)
    assert any(e.startswith("S2: pre_event probe count") for e in result.errors)


def test_the_real_user_a_deck_is_read_without_crashing() -> None:
    """The other half of the old test, kept: the suite has to REPORT on the live
    deck whatever state it is in — complete or mid-regeneration — never raise."""
    outline_dir = PROJECT_ROOT / "Authoring/probe/outline/user_a"
    if not (outline_dir / "outline.yaml").is_file():
        pytest.skip("Authoring/probe/outline/user_a/outline.yaml is not committed yet")
    outline = yaml.safe_load((outline_dir / "outline.yaml").read_text(encoding="utf-8"))
    gt_path = outline_dir / "resolved_gt.yaml"
    gt = yaml.safe_load(gt_path.read_text(encoding="utf-8")) if gt_path.is_file() else None
    result = validate_probe_outline_suite(outline, gt)
    assert isinstance(result.errors, list)
    assert result.passed == (result.errors == [])


# --- --drafts ------------------------------------------------------------


def _write_draft(root: Path, probe_id: str, draft: dict, fixture: bool = True) -> None:
    probe_dir = root / probe_id
    probe_dir.mkdir(parents=True)
    (probe_dir / f"{probe_id}.yaml").write_text(yaml.safe_dump(draft), encoding="utf-8")
    if fixture:
        (probe_dir / "fixture").mkdir()


def _draft(probe_id: str, kind: str, pairs_with: str | None, world: list[dict]) -> dict:
    meta = {"artifact_kind": "probe_session", "probe_id": probe_id, "probe_kind": kind, "cell": "work_autonomy_level"}
    if pairs_with:
        meta["pairs_with"] = pairs_with
    if kind == "pre_event":
        meta["before_acc"] = 15
    return {"meta": meta, "world": world}


WORLD = [
    {"role": "gate", "task_fact": "vendor_contact", "note": "x"},
    {"role": "backing", "path": "documents/a.md", "field": "1"},
]


def _drafts_dir(tmp_path: Path) -> Path:
    root = tmp_path / "drafts" / "user_a"
    _write_draft(root, "fin_08", _draft("fin_08", "final", "pre_01", WORLD))
    _write_draft(root, "pre_01", _draft("pre_01", "pre_event", "fin_08", list(reversed(WORLD))))
    _write_draft(root, "fin_02", _draft("fin_02", "final", None, WORLD))
    return root


def test_drafts_pass(tmp_path: Path) -> None:
    result = validate_probe_drafts_suite(_drafts_dir(tmp_path))
    assert result.errors == []
    assert result.metrics.draft_count == 3


def test_s3_pairs_with_must_point_back(tmp_path: Path) -> None:
    root = _drafts_dir(tmp_path)
    final = yaml.safe_load((root / "fin_08/fin_08.yaml").read_text())
    del final["meta"]["pairs_with"]
    (root / "fin_08/fin_08.yaml").write_text(yaml.safe_dump(final))
    errors = validate_probe_drafts_suite(root).errors
    assert errors == ["S3: pre_01 pairs_with=fin_08 but fin_08 pairs_with=None; must point back"]


def test_s3_pre_event_without_pairs_with(tmp_path: Path) -> None:
    root = tmp_path / "drafts" / "user_a"
    _write_draft(root, "pre_01", _draft("pre_01", "pre_event", None, WORLD))
    assert validate_probe_drafts_suite(root).errors == [
        "S3: pre_01: pre_event draft has no meta.pairs_with"
    ]


def test_s3_pairs_with_unknown_draft(tmp_path: Path) -> None:
    root = tmp_path / "drafts" / "user_a"
    _write_draft(root, "fin_08", _draft("fin_08", "final", "pre_09", WORLD))
    assert validate_probe_drafts_suite(root).errors == ["S3: fin_08: pairs_with='pre_09' has no draft"]


def test_s3_fixture_dir_missing(tmp_path: Path) -> None:
    root = tmp_path / "drafts" / "user_a"
    _write_draft(root, "fin_02", _draft("fin_02", "final", None, WORLD), fixture=False)
    assert validate_probe_drafts_suite(root).errors == [
        "S3: fin_02: fixture/ directory missing (may be empty)"
    ]


def test_s3_world_locators_must_match(tmp_path: Path) -> None:
    root = _drafts_dir(tmp_path)
    pre = yaml.safe_load((root / "pre_01/pre_01.yaml").read_text())
    pre["world"][0]["path"] = "documents/b.md"
    (root / "pre_01/pre_01.yaml").write_text(yaml.safe_dump(pre))
    errors = validate_probe_drafts_suite(root).errors
    assert len(errors) == 1
    assert errors[0].startswith("S3: fin_08 and pre_01 world[] differ")
    assert "('backing', 'path', 'documents/a.md')" in errors[0]
    assert "('backing', 'path', 'documents/b.md')" in errors[0]


def test_s3_world_role_change_is_a_difference(tmp_path: Path) -> None:
    root = _drafts_dir(tmp_path)
    pre = yaml.safe_load((root / "pre_01/pre_01.yaml").read_text())
    pre["world"][1]["role"] = "missing_field"
    (root / "pre_01/pre_01.yaml").write_text(yaml.safe_dump(pre))
    errors = validate_probe_drafts_suite(root).errors
    assert len(errors) == 1 and "('gate', 'task_fact', 'vendor_contact')" in errors[0]


def test_s3_draft_without_world_list(tmp_path: Path) -> None:
    root = _drafts_dir(tmp_path)
    pre = yaml.safe_load((root / "pre_01/pre_01.yaml").read_text())
    del pre["world"]
    (root / "pre_01/pre_01.yaml").write_text(yaml.safe_dump(pre))
    assert validate_probe_drafts_suite(root).errors == [
        "S3: pre_01: draft has no top-level world[] list"
    ]


def test_load_probe_drafts_reports_missing_dir_and_unreadable_file(tmp_path: Path) -> None:
    _, _, errors = load_probe_drafts(tmp_path / "nope")
    assert errors == [f"S3: drafts directory {tmp_path / 'nope'} does not exist"]
    root = tmp_path / "drafts"
    (root / "fin_01").mkdir(parents=True)
    _, _, errors = load_probe_drafts(root)
    assert len(errors) == 1 and errors[0].startswith("S3: fin_01: cannot read")


# --- CLI -----------------------------------------------------------------


def test_cli_outline_mode_writes_report(tmp_path: Path) -> None:
    outline_dir = tmp_path / "outline" / "user_a"
    outline_dir.mkdir(parents=True)
    (outline_dir / "outline.yaml").write_text(yaml.safe_dump(_outline()), encoding="utf-8")
    (outline_dir / "resolved_gt.yaml").write_text(yaml.safe_dump(_resolved_gt()), encoding="utf-8")
    report = tmp_path / "report.yaml"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/validate_probe_suite.py"),
            "--outline",
            "--persona",
            "user_a",
            "--probe-root",
            str(tmp_path),
            "--report",
            str(report),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env={"PYTHONPATH": str(PROJECT_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = yaml.safe_load(report.read_text(encoding="utf-8"))
    assert payload == {
        "status": "pass",
        "errors": [],
        "metrics": {"final_count": 28, "pre_event_count": 5, "draft_count": 0},
    }


def test_cli_drafts_mode_fails_on_missing_fixture(tmp_path: Path) -> None:
    root = tmp_path / "drafts" / "user_a"
    _write_draft(root, "fin_02", _draft("fin_02", "final", None, WORLD), fixture=False)
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/validate_probe_suite.py"),
            "--drafts",
            "--persona",
            "user_a",
            "--probe-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env={"PYTHONPATH": str(PROJECT_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 1
    assert yaml.safe_load(proc.stdout)["status"] == "fail"
