from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from scripts.check_anonymization import check_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
OUT_ROOT = PROJECT_ROOT / "data/anonymizer/out"

NAMED_IDENTITY: dict[str, Any] = {
    "name": "Alex Example",
    "source": "Example Show",
    "sources": {"synth": "data/extraction/alex_identity_pass2.json"},
    "background": "Marine biologist at Zelbrook.",
    "personality_traits": ["Obsessively precise — demands exact specifications"],
    "speech_style": {
        "tone": "Condescending to matter-of-fact",
        "vocabulary_level": "Academic",
        "sentence_patterns": ["Full causal chains: premise, derivation, conclusion"],
        "catchphrases": ["Tadaa"],
        "quirks": ["Corrects others' language unprompted"],
    },
    "act_repertoire": ["Correct others' factual or linguistic mistakes"],
    "sim_rules": [],
}

ANON_IDENTITY: dict[str, Any] = {
    "name": "User A",
    "source": None,
    "background": "Marine biologist at Westlake Institute of Technology.",
    "personality_traits": ["Obsessively precise — demands exact specifications"],
    "speech_style": {
        "tone": "Condescending to matter-of-fact",
        "vocabulary_level": "Academic",
        "sentence_patterns": ["Full causal chains: premise, derivation, conclusion"],
        "quirks": ["Corrects others' language unprompted"],
    },
    "act_repertoire": ["Correct others' factual or linguistic mistakes"],
    "sim_rules": [],
}

NAMED_PREFERENCES: dict[str, Any] = {
    "character": "Alex",
    "sources": {"pass2": "data/extraction/alex_s01-s03_preference_pass2.json"},
    "matrix": {
        "work": {
            "verbosity": {
                "setting": "Detailed",
                "source": "extractor_high",
                "confidence": "High",
                "notes": "Alex lectures at length; external cell taken.",
            }
        },
        "personal": {
            "verbosity": {
                "setting": "Detailed",
                "source": "extractor_high",
                "confidence": "High",
                "notes": None,
            }
        },
    },
    "_merged_from": "4-context (work_internal/work_external) -> 2-context (work/personal)",
}

ANON_PREFERENCES: dict[str, Any] = {
    "character": "User A",
    "matrix": {
        "work": {"verbosity": {"setting": "Detailed", "source": "extractor_high", "confidence": "High"}},
        "personal": {"verbosity": {"setting": "Detailed", "source": "extractor_high", "confidence": "High"}},
    },
    "_merged_from": "4-context (work_internal/work_external) -> 2-context (work/personal)",
}

RECORD: dict[str, Any] = {
    "user_label": "User A",
    "source_character": "Alex Example",
    "source_show": "Example Show",
    "substitutions": [
        {"type": "institution", "from": "Zelbrook", "to": "Westlake Institute of Technology"}
    ],
    "removed_notes": {"work.verbosity": "Alex lectures at length; external cell taken."},
}


def _write(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8")
    return path


def build(
    tmp_path: Path,
    *,
    anon_identity: Any = None,
    anon_preferences: Any = None,
    record: dict[str, Any] | None = None,
    user: str = "user_a",
) -> dict[str, Any]:
    """Materialise a bundle in tmp_path and return check_bundle's kwargs."""
    out_root = tmp_path / "out"
    named_identity = _write(tmp_path / "named_identity.yaml", NAMED_IDENTITY)
    named_preferences = _write(tmp_path / "named_preferences.yaml", NAMED_PREFERENCES)
    entry = deepcopy(record or RECORD)
    entry["named_identity"] = {"path": str(named_identity), "sha256": ""}
    entry["named_preferences"] = {"path": str(named_preferences), "sha256": ""}
    return {
        "user": user,
        "anon_identity": _write(out_root / user / "identity.yaml", anon_identity or ANON_IDENTITY),
        "anon_preferences": _write(
            out_root / user / "preferences.yaml", anon_preferences or ANON_PREFERENCES
        ),
        "record_path": _write(out_root / user / "record.yaml", entry),
        "out_root": out_root,
    }


def items(errors: list[dict[str, str]]) -> list[str]:
    return [error["item"] for error in errors]


def test_clean_bundle_has_no_errors(tmp_path: Path) -> None:
    _, errors, _ = check_bundle(**build(tmp_path))
    assert errors == []


def test_named_institution_left_in_identity_is_a_residual_marker(tmp_path: Path) -> None:
    identity = deepcopy(ANON_IDENTITY)
    identity["background"] = "Marine biologist at Zelbrook."
    _, errors, _ = check_bundle(**build(tmp_path, anon_identity=identity))
    assert items(errors) == ["residual_marker"]
    assert "Zelbrook" in errors[0]["detail"]


def test_changed_cell_setting_is_a_field_mismatch(tmp_path: Path) -> None:
    preferences = deepcopy(ANON_PREFERENCES)
    preferences["matrix"]["work"]["verbosity"]["setting"] = "Terse"
    _, errors, _ = check_bundle(**build(tmp_path, anon_preferences=preferences))
    assert items(errors) == ["field_mismatch"]
    assert "matrix.work.verbosity.setting" in errors[0]["detail"]


def test_sources_left_in_anonymized_matrix_is_a_field_mismatch(tmp_path: Path) -> None:
    preferences = deepcopy(ANON_PREFERENCES)
    preferences["sources"] = {"pass2": "data/extraction/alex_s01-s03_preference_pass2.json"}
    _, errors, _ = check_bundle(**build(tmp_path, anon_preferences=preferences))
    assert "field_mismatch" in items(errors)
    assert any("sources" in error["detail"] for error in errors)
    # A left-behind `sources` also points at the named extraction, so it leaks a marker.
    assert "residual_marker" in items(errors)


def test_status_on_anonymized_matrix_is_not_reported_as_schema(tmp_path: Path) -> None:
    preferences = deepcopy(ANON_PREFERENCES)
    preferences["status"] = "invalid_settings_removed_20260905"
    _, errors, _ = check_bundle(**build(tmp_path, anon_preferences=preferences))
    assert "invalid_matrix_status" in items(errors)
    assert "schema" not in items(errors)


def test_replacement_name_used_by_another_persona_collides(tmp_path: Path) -> None:
    kwargs = build(tmp_path)
    _write(
        kwargs["out_root"] / "user_c" / "record.yaml",
        {
            "user_label": "User C",
            "substitutions": [
                {"type": "institution", "from": "MIT", "to": "Westlake Institute of Technology"}
            ],
        },
    )
    _, errors, _ = check_bundle(**kwargs)
    assert items(errors) == ["cross_persona_collision"]
    assert "Westlake Institute of Technology" in errors[0]["detail"]


def test_unparseable_yaml_is_a_schema_error(tmp_path: Path) -> None:
    _, errors, _ = check_bundle(**build(tmp_path, anon_identity="name: [User A\n"))
    assert "schema" in items(errors)


def test_residual_hits_match_whole_words_only():
    from scripts.check_anonymization import residual_hits

    text = "the momentum of grievances\nMom called about Bob Vance\n"
    assert residual_hits(text, ["Mom", "Vance"]) == [("Mom", 2), ("Vance", 2)]
    assert residual_hits("momentum grievances", ["Mom", "Vance"]) == []


def test_a_shared_town_is_not_a_collision(tmp_path: Path) -> None:
    kwargs = build(tmp_path)
    _write(
        kwargs["out_root"] / "user_c" / "record.yaml",
        {
            "user_label": "User C",
            "substitutions": [{"type": "place", "from": "Scranton, Pennsylvania", "to": "Glenmont, CA"}],
        },
    )
    _, errors, _ = check_bundle(**kwargs)
    assert "cross_persona_collision" not in items(errors)


def test_from_value_planted_in_another_personas_fixture_is_reported(tmp_path: Path) -> None:
    kwargs = build(tmp_path)
    fixture_root = tmp_path / "state_fixtures"
    _write(fixture_root / "user_d" / "scholarly" / "papers.json", '{"author": "Zelbrook Press"}\n')
    _, errors, _ = check_bundle(**kwargs, fixture_root=fixture_root)
    assert items(errors) == ["cross_persona_marker"]
    assert "Zelbrook" in errors[0]["detail"]
    assert errors[0]["path"].endswith("user_d/scholarly/papers.json")


def test_from_value_only_as_a_substring_is_not_reported(tmp_path: Path) -> None:
    kwargs = build(tmp_path)
    fixture_root = tmp_path / "state_fixtures"
    _write(fixture_root / "user_d" / "scholarly" / "papers.json", '{"author": "Zelbrooknica Press"}\n')
    _, errors, _ = check_bundle(**kwargs, fixture_root=fixture_root)
    assert "cross_persona_marker" not in items(errors)


def test_from_value_planted_in_another_personas_world_design_is_reported(tmp_path: Path) -> None:
    kwargs = build(tmp_path)
    docs_root = tmp_path / "Script Writing"
    docs_root.mkdir(parents=True)
    (docs_root / "User_D_World_Design.md").write_text(
        "| W1 | lunch with Zelbrook alumni |\n", encoding="utf-8"
    )
    _, errors, _ = check_bundle(**kwargs, docs_root=docs_root)
    assert items(errors) == ["cross_persona_marker"]
    assert "Zelbrook" in errors[0]["detail"]
    assert errors[0]["path"].endswith("User_D_World_Design.md")


def test_the_personas_own_world_design_is_not_scanned(tmp_path: Path) -> None:
    kwargs = build(tmp_path)
    docs_root = tmp_path / "Script Writing"
    docs_root.mkdir(parents=True)
    (docs_root / "User_A_World_Design.md").write_text(
        "| W1 | lunch with Zelbrook alumni |\n", encoding="utf-8"
    )
    _, errors, _ = check_bundle(**kwargs, docs_root=docs_root)
    assert "cross_persona_marker" not in items(errors)
