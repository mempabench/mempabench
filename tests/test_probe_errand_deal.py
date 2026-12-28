from __future__ import annotations

import pytest

from scripts import freeze_errand_deal, probe_errand_deal
from scripts.probe_errand_deal import (
    PROBE_IDS,
    ProbeErrand,
    parse_probe_errands,
    probe_errand_for,
)
from scripts.validate_outline import PROJECT_ROOT

CELLS = {"work_verbosity", "work_autonomy_level", "personal_verbosity", "personal_autonomy_level"}

_ROW = "| `{eid}` | {pid} | {cell} | Ask about {eid} | documents/{eid}.md |"


def _rows() -> list[str]:
    rows = []
    for index, probe_id in enumerate(PROBE_IDS):
        cell = "work_verbosity" if index < 14 or index >= 28 else "personal_verbosity"
        rows.append(_ROW.format(eid=f"{cell[0]}0_task_{probe_id}", pid=probe_id, cell=cell))
    return rows


def _world_design(rows: list[str]) -> str:
    return "\n".join(
        [
            "## 11. Fixture Design Plan",
            "",
            "## Probe errands",
            "",
            "| Errand id | Probe | Cell | Task | World object |",
            "|---|---|---|---|---|",
            *rows,
            "",
            "## Changelog",
            "",
        ]
    )


@pytest.fixture
def probe_env(monkeypatch, tmp_path):
    """A World Design with 33 probe errands plus a throwaway deal path."""
    world_design = tmp_path / "World_Design.md"
    world_design.write_text(_world_design(_rows()), encoding="utf-8")
    deal_path = tmp_path / "errand_deal.yaml"
    monkeypatch.setattr(freeze_errand_deal, "_world_design_path", lambda persona: world_design)
    monkeypatch.setattr(probe_errand_deal, "probe_errand_deal_path", lambda persona: deal_path)
    monkeypatch.setattr(probe_errand_deal, "persona_cells", lambda persona: CELLS)
    monkeypatch.setattr(freeze_errand_deal, "persona_cells", lambda persona: CELLS)
    return world_design, deal_path


def test_parse_reads_all_33_entries(probe_env) -> None:
    world_design, _ = probe_env
    deck = parse_probe_errands(world_design, valid_cells=CELLS)
    assert list(deck) == list(PROBE_IDS) and len(deck) == 33
    assert deck["fin_02"] == ProbeErrand(
        errand_id="w0_task_fin_02",
        probe_id="fin_02",
        cell="work_verbosity",
        task="Ask about w0_task_fin_02",
        world_object="documents/w0_task_fin_02.md",
    )


def test_missing_section_is_a_hard_error_naming_it(tmp_path) -> None:
    path = tmp_path / "World_Design.md"
    path.write_text("## 11. Fixture Design Plan\n\n## Changelog\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing section '## Probe errands'"):
        parse_probe_errands(path, valid_cells=CELLS)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda rows: rows[:-1], "missing=\\['pre_05'\\]"),
        (lambda rows: rows[:-1] + [rows[0]], "duplicate probe errand id"),
        (lambda rows: rows[:-1] + [rows[-1].replace("| pre_05 |", "| pre_01 |")], "dealt twice"),
        (lambda rows: rows[:-1] + [rows[-1].replace("pre_05", "fin_29")], "must be one of fin_01"),
        (lambda rows: [rows[0].replace("w0_", "w1_")] + rows[1:], "must match"),
        (lambda rows: [rows[0].replace("w0_", "p0_")] + rows[1:], "context letter must match"),
        (lambda rows: [rows[0].replace("work_verbosity", "work_nope")] + rows[1:], "not an active"),
        (lambda rows: [rows[0].replace("Ask about w0_task_fin_01", "")] + rows[1:], "non-empty"),
    ],
)
def test_parse_rules_are_hard_errors(tmp_path, edit, message) -> None:
    path = tmp_path / "World_Design.md"
    path.write_text(_world_design(edit(_rows())), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        parse_probe_errands(path, valid_cells=CELLS)


def test_probe_mode_freezes_then_loader_round_trips(probe_env) -> None:
    world_design, deal_path = probe_env
    assert freeze_errand_deal.main(["--persona", "user_a", "--probe"]) == 0
    text = deal_path.read_text(encoding="utf-8")
    assert f"source: {world_design}" in text and "source_sha256:" in text
    assert "persona: user_a" in text
    assert probe_errand_for("user_a", "fin_02") == parse_probe_errands(
        world_design, valid_cells=CELLS
    )["fin_02"]


def test_source_overrides_the_world_design_and_is_what_the_loader_rechecks(probe_env) -> None:
    world_design, deal_path = probe_env
    # The World Design has no section at all; the section lives in a repo file instead.
    world_design.write_text("## 11. Fixture Design Plan\n\n## Changelog\n", encoding="utf-8")
    source = deal_path.parent / "probe_errands.md"
    source.write_text(_world_design(_rows()), encoding="utf-8")
    assert freeze_errand_deal.main(["--persona", "user_a", "--probe", "--source", str(source)]) == 0
    assert f"source: {source}" in deal_path.read_text(encoding="utf-8")
    assert probe_errand_for("user_a", "fin_02").errand_id == "w0_task_fin_02"
    source.write_text(
        source.read_text(encoding="utf-8").replace("w0_task_fin_02", "w0_task_fin_02_v2"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"stale for 1 probe\(s\).*--probe --source {source}"):
        probe_errand_for("user_a", "fin_02")


def test_source_without_probe_is_rejected(probe_env) -> None:
    world_design, _ = probe_env
    with pytest.raises(SystemExit):
        freeze_errand_deal.main(["--persona", "user_a", "--source", str(world_design)])


def test_loader_hard_errors_when_missing_or_stale(probe_env) -> None:
    world_design, deal_path = probe_env
    with pytest.raises(FileNotFoundError, match=r"freeze_errand_deal\.py --persona <persona> --probe"):
        probe_errand_for("user_a", "fin_02")
    freeze_errand_deal.main(["--persona", "user_a", "--probe"])
    # The section changes one row after the freeze: every probe lookup is refused.
    world_design.write_text(
        world_design.read_text(encoding="utf-8").replace("w0_task_fin_02", "w0_task_fin_02_v2"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"stale for 1 probe\(s\): \['fin_02'\].*--probe"):
        probe_errand_for("user_a", "pre_01")


def test_probe_mode_rejects_acc_only_flags(probe_env) -> None:
    with pytest.raises(SystemExit):
        freeze_errand_deal.main(["--persona", "user_a", "--probe", "--redeal", "3"])


def test_acc_mode_deal_is_byte_identical_to_the_committed_deal(monkeypatch, tmp_path) -> None:
    from scripts import validate_outline

    committed = PROJECT_ROOT / "Authoring/outline/drafts/user_a/errand_deal.yaml"
    scratch = tmp_path / "errand_deal.yaml"
    scratch.write_bytes(committed.read_bytes())
    monkeypatch.setattr(validate_outline, "errand_deal_path", lambda persona: scratch)
    monkeypatch.setattr(freeze_errand_deal, "errand_deal_path", lambda persona: scratch)
    assert freeze_errand_deal.main(["--persona", "user_a"]) == 0
    expected = committed.read_text(encoding="utf-8").splitlines()
    actual = scratch.read_text(encoding="utf-8").splitlines()
    # frozen_at is today's date and the two hashes follow the live Obsidian docs, which
    # move on after a freeze; the deal itself must come back byte for byte.
    stamps = ("frozen_at:", "timeline_sha256:", "world_design_sha256:")
    assert [line for line in actual if not line.startswith(stamps)] == [
        line for line in expected if not line.startswith(stamps)
    ]
