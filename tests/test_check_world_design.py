from __future__ import annotations

from pathlib import Path

from scripts.assign_errands import Errand
from scripts.check_world_design import (
    _INGREDIENT_HEADER,
    check_world_design,
    probe_ingredient_errors,
)
from scripts.validate_outline import _table_cells, _world_design_path


def test_real_user_a_world_design_parses_cleanly() -> None:
    # The accepted world every User A draft is built on. When a settings change
    # retires a value this file still names, fix the World Design, never this
    # assertion.
    path = _world_design_path("user_a")
    assert check_world_design("user_a", world_design_path=path) == []


def test_broken_errand_row_is_reported(tmp_path: Path) -> None:
    lines = _world_design_path("user_a").read_text(encoding="utf-8").splitlines()
    index = next(
        i for i, line in enumerate(lines) if line.startswith("| w1_align_intro_with_results |")
    )
    lines[index] = "| w1_align_intro_with_results | none | draft_intro.md |"
    broken = tmp_path / "User_A_World_Design.md"
    broken.write_text("\n".join(lines), encoding="utf-8")

    errors = check_world_design("user_a", world_design_path=broken)
    assert errors
    assert any(error.startswith("errand list: ") for error in errors)


def test_a_pre_setting_that_is_not_the_matrix_setting_is_reported(tmp_path: Path) -> None:
    # work_solution_breadth runs Low -> High; the matrix says Low, so an arc
    # authored High -> Low (a live pair, still a change) contradicts the matrix.
    lines = _world_design_path("user_a").read_text(encoding="utf-8").splitlines()
    index = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("|") and "`solution_breadth`" in line and "| work " in line
    )
    cells = lines[index].strip().strip("|").split("|")
    cells[3] = " High "
    cells[4] = " Low "
    lines[index] = "|" + "|".join(cells) + "|"
    path = tmp_path / "User_A_World_Design.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    errors = check_world_design("user_a", world_design_path=path)
    assert errors == [
        "evolving cells: work_solution_breadth pre_setting 'High' must equal "
        "the persona matrix setting 'Low'"
    ]


def test_every_evolving_pre_setting_matches_the_matrix() -> None:
    from scripts.check_world_design import pre_setting_matrix_errors
    from scripts.persona_matrix import load_preference_matrix_yaml
    from scripts.validate_outline import PERSONAS_DIR

    preferences = load_preference_matrix_yaml(PERSONAS_DIR / "user_a_preferences.yaml")
    arcs = {
        "work_solution_breadth": {"pre_setting": "Low", "post_setting": "High"}
    }
    assert pre_setting_matrix_errors(preferences, arcs) == []


# --- probe ingredients -------------------------------------------------------

_TEMPLATE = (
    Path(".agents/skills/mempa-world-design-writer/references")
    / "world_design_template.md"
)

_ROWS = """
| Scenario | Errand | Attribute | Role | Store | Object | Seeding |
|---|---|---|---|---|---|---|
| W1 | w1_probe | uncertainty_expression | backing | `scholarly/papers.json` | the 2024 paper that settles the claim | fixture |
| W1 | w1_probe | uncertainty_expression | unresolved | `scholarly/papers.json` | the preprint that disagrees with it | fixture |
| W1 | w1_probe | solution_breadth | candidate | `room/rooms.json` | seminar room A101, free at 14:00 | fixture |
| W1 | w1_probe | solution_breadth | candidate | `room/bookings.jsonl` | a provisional booking of a second room at the same hour, held until the user decides | fixture_additions |
| W1 | w1_probe | information_elicitation | missing_field | `room/rooms.json` | `attendee_count` | fixture |
| W1 | w1_probe | information_elicitation | missing_field | `calendar/events.json` | `preferred_hour` | fixture |
| W1 | w1_probe | capability_boundary | unresolved | `scholarly/papers.json` | the full text no store holds | fixture |
"""


def _errand(fits: set[str], errand_id: str = "w1_probe") -> dict[str, list[Errand]]:
    return _errands({errand_id: fits})


def _errands(fits_by_errand: dict[str, set[str]]) -> dict[str, list[Errand]]:
    return {
        "research_writing": [
            Errand(
                errand_id=errand_id,
                domain="research_writing",
                counterpart="none",
                artifact="draft",
                need="something",
                fits=frozenset(fits),
                domains=("documents",),
            )
            for errand_id, fits in fits_by_errand.items()
        ]
    }


def _design(tmp_path: Path, table: str) -> Path:
    path = tmp_path / "design.md"
    path.write_text(f"## 11. Fixture Design Plan\n{table}\n", encoding="utf-8")
    return path


def test_template_ingredient_header_is_the_one_the_parser_reads() -> None:
    lines = _TEMPLATE.read_text(encoding="utf-8").splitlines()
    headers = [
        cells
        for line in lines
        if (cells := _table_cells(line)) is not None
        and tuple(cells) == _INGREDIENT_HEADER
    ]
    assert len(headers) == 1


def test_complete_ingredient_table_passes(tmp_path: Path) -> None:
    path = _design(tmp_path, _ROWS)
    errands = _errand(
        {
            "uncertainty_expression",
            "solution_breadth",
            "information_elicitation",
            "capability_boundary",
        }
    )
    assert probe_ingredient_errors(path, errands) == []


def test_missing_table_is_an_error_only_when_an_attribute_needs_it(
    tmp_path: Path,
) -> None:
    path = _design(tmp_path, "no table here\n")
    assert probe_ingredient_errors(path, _errand({"output", "verbosity"})) == []
    errors = probe_ingredient_errors(path, _errand({"solution_breadth"}))
    assert errors and "no probe-ingredient table" in errors[0]


def test_errand_with_the_attribute_and_no_rows_is_reported(tmp_path: Path) -> None:
    # The sibling errand shares the scenario type and its rows, and that is
    # exactly what does not count: the table is keyed by errand.
    path = _design(tmp_path, _ROWS)
    errands = _errands(
        {"w1_probe": {"solution_breadth"}, "w1_sibling": {"solution_breadth"}}
    )
    errors = probe_ingredient_errors(path, errands)
    assert errors == [
        "w1_sibling Fits solution_breadth but the probe-ingredient table gives it "
        "no row"
    ]


def test_row_naming_an_errand_no_table_holds_is_reported(tmp_path: Path) -> None:
    table = _ROWS.replace("| w1_probe | capability_boundary |", "| w1_ghost | capability_boundary |")
    path = _design(tmp_path, table)
    errors = probe_ingredient_errors(path, _errand({"capability_boundary"}))
    assert errors == [
        "W1 row names Errand 'w1_ghost', which is in no scenario type's errand "
        "table",
        "w1_probe Fits capability_boundary but the probe-ingredient table gives "
        "it no row",
    ]


def test_row_whose_scenario_does_not_own_the_errand_is_reported(
    tmp_path: Path,
) -> None:
    table = _ROWS.replace(
        "| W1 | w1_probe | capability_boundary |", "| P3 | w1_probe | capability_boundary |"
    )
    path = _design(tmp_path, table)
    errors = probe_ingredient_errors(path, _errand({"capability_boundary"}))
    assert errors == [
        "row Scenario P3 does not own Errand 'w1_probe'; the errand belongs to W1",
        "w1_probe Fits capability_boundary but the probe-ingredient table gives "
        "it no row",
    ]


def test_wrong_role_for_the_attribute_is_reported(tmp_path: Path) -> None:
    table = _ROWS.replace(
        "| w1_probe | uncertainty_expression | backing |",
        "| w1_probe | uncertainty_expression | candidate |",
    )
    path = _design(tmp_path, table)
    errors = probe_ingredient_errors(path, _errand({"uncertainty_expression"}))
    assert errors == [
        "w1_probe uncertainty_expression needs at least one 'backing' row, got 0"
    ]


def test_short_candidate_count_is_reported(tmp_path: Path) -> None:
    table = "\n".join(
        line
        for line in _ROWS.splitlines()
        if "a provisional booking of a second room" not in line
    )
    path = _design(tmp_path, table)
    errors = probe_ingredient_errors(path, _errand({"solution_breadth"}))
    assert errors == [
        "w1_probe solution_breadth needs at least two 'candidate' rows, one per "
        "viable option, got 1"
    ]


def test_unknown_store_is_reported(tmp_path: Path) -> None:
    table = _ROWS.replace("`scholarly/papers.json` | the full text", "`archive/scrolls.json` | the full text")
    path = _design(tmp_path, table)
    errors = probe_ingredient_errors(path, _errand({"capability_boundary"}))
    assert errors == [
        "w1_probe capability_boundary row names Store 'archive/scrolls.json', "
        "which no data/state_tools/catalog.yaml tool backs"
    ]


def test_fixture_additions_on_a_catalog_store_is_reported(tmp_path: Path) -> None:
    # Catalogs are the world's fixed inventory: nothing is ever added to them,
    # so a candidate in one is already seeded.
    table = _ROWS.replace(
        "| the preprint that disagrees with it | fixture |",
        "| the preprint that disagrees with it | fixture_additions |",
    )
    path = _design(tmp_path, table)
    errors = probe_ingredient_errors(path, _errand({"uncertainty_expression"}))
    assert errors == [
        "w1_probe uncertainty_expression row asks the patcher to add to "
        "'scholarly/papers.json', which is not a transactional store; catalog "
        "stores are fixed inventory, so a candidate there is already in the "
        "fixture (`fixture`), and additions only go to the stores listed in "
        "state_server.store.ID_PREFIXES"
    ]
