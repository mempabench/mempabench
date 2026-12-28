"""Bundle anonymization: identity + matrix, record first, files on approval (step 4)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml

from data.anonymizer import anonymize
from data.extractor.apply_identity_decisions import render_background
from scripts.check_anonymization import check_bundle

NAMED_IDENTITY: dict[str, Any] = {
    "name": "Alex Example",
    "source": "Example Show",
    "sources": {"synth": "data/extraction/alex_s01-s03_identity_pass2.json"},
    "life": {
        "occupation": {
            "role": "Marine biologist", "field": "Physics",
            "workplace": "Zelbrook", "workplace_type": "University",
        },
        "living": {"place": "Quillmere, CA", "arrangement": "Shares an apartment"},
        "relationships": [
            {"name": "Robin Sample", "role": "roommate", "closeness": "close"}
        ],
        "routines": ["Eats the same takeaway on a fixed weekday"],
        "hobbies": ["Collects comic books"],
    },
    "personality_traits": ["Obsessively precise — demands exact specifications"],
    "speech_style": {
        "tone": "Condescending to matter-of-fact",
        "vocabulary_level": "Academic",
        "sentence_patterns": ["Full causal chains"],
        "catchphrases": ["Tadaa"],
        "quirks": ["Corrects others' language unprompted"],
    },
    "act_repertoire": ["Correct others' factual mistakes"],
    "sim_rules": [],
    "background": "Marine biologist at Zelbrook.",
}

NAMED_PREFERENCES: dict[str, Any] = {
    "character": "Alex",
    "sources": {"pass2": "data/extraction/alex_s01-s03_preference_pass2.json"},
    "matrix": {
        "work": {
            "verbosity": {
                "setting": "Detailed", "source": "extractor_high",
                "confidence": "High", "notes": "External cell taken over the internal one.",
            }
        },
        "personal": {
            "verbosity": {
                "setting": "Detailed", "source": "extractor_high",
                "confidence": "High", "notes": None,
            }
        },
    },
    "_merged_from": "4-context -> 2-context (work/personal)",
}

SUBSTITUTIONS = [
    {"type": "institution", "from": "Zelbrook", "to": "Westlake Institute of Technology"},
    {"type": "person", "from": "Robin Sample", "to": "Marcus Chen"},
    {"type": "place", "from": "Quillmere, CA", "to": "Glenmont, CA"},
]


def _write(path: Path, document: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


class FakeModel:
    """Stands in for the one LLM call; records whether it was reached."""

    def __init__(self, substitutions: list[dict] | None = None) -> None:
        self.substitutions = SUBSTITUTIONS if substitutions is None else substitutions
        self.calls = 0

    def __call__(
        self, life: dict, model: str, timeout: float, taken: list[str] | None = None
    ) -> tuple[dict, list[dict]]:
        self.calls += 1
        return anonymize.apply_substitutions(life, self.substitutions), self.substitutions


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A named pair on disk, an out root, and a stubbed model."""
    fake = FakeModel()
    monkeypatch.setattr(anonymize, "anonymize_life", fake)

    def run(*extra: str, identity: dict | None = None, preferences: dict | None = None) -> int:
        return anonymize.main([
            "--identity", str(_write(tmp_path / "named_identity.yaml",
                                     identity or NAMED_IDENTITY)),
            "--preferences", str(_write(tmp_path / "named_preferences.yaml",
                                        preferences or NAMED_PREFERENCES)),
            "--label", "User A", "--user", "user_a",
            "--out-root", str(tmp_path / "out"), *extra,
        ])

    run.fake = fake  # type: ignore[attr-defined]
    run.out = tmp_path / "out" / "user_a"  # type: ignore[attr-defined]
    return run


def test_first_run_writes_only_the_record_and_stops(bundle) -> None:
    assert bundle() == 1

    assert (bundle.out / "record.yaml").exists()
    assert not (bundle.out / "identity.yaml").exists()
    assert not (bundle.out / "preferences.yaml").exists()

    record = yaml.safe_load((bundle.out / "record.yaml").read_text(encoding="utf-8"))
    assert record["user_label"] == "User A"
    assert record["source_character"] == "Alex Example"
    assert record["source_show"] == "Example Show"
    assert record["substitutions"] == SUBSTITUTIONS
    assert record["anonymizer_model"] == anonymize.DEFAULT_MODEL
    assert len(record["named_identity"]["sha256"]) == 64
    assert len(record["named_preferences"]["sha256"]) == 64


def test_cell_notes_move_into_the_record(bundle) -> None:
    bundle()
    record = yaml.safe_load((bundle.out / "record.yaml").read_text(encoding="utf-8"))
    assert record["removed_notes"] == {
        "work.verbosity": "External cell taken over the internal one."
    }


def test_approve_writes_both_anonymized_files(bundle) -> None:
    assert bundle() == 1
    assert bundle("--approve") == 0

    identity = yaml.safe_load((bundle.out / "identity.yaml").read_text(encoding="utf-8"))
    preferences = yaml.safe_load((bundle.out / "preferences.yaml").read_text(encoding="utf-8"))

    assert identity["name"] == "User A"
    assert identity["source"] is None
    assert "sources" not in identity
    assert "catchphrases" not in identity["speech_style"]
    assert identity["life"]["occupation"]["workplace"] == "Westlake Institute of Technology"
    assert identity["life"]["relationships"][0]["name"] == "Marcus Chen"
    assert identity["background"] == render_background(identity["life"])
    # Everything outside the whitelist is carried over untouched.
    assert identity["personality_traits"] == NAMED_IDENTITY["personality_traits"]
    assert identity["act_repertoire"] == NAMED_IDENTITY["act_repertoire"]

    assert preferences["character"] == "User A"
    assert "sources" not in preferences
    assert "status" not in preferences
    assert preferences["matrix"]["work"]["verbosity"] == {
        "setting": "Detailed", "source": "extractor_high", "confidence": "High"
    }
    assert preferences["_merged_from"] == NAMED_PREFERENCES["_merged_from"]


def test_approve_replays_the_record_a_human_edited(bundle) -> None:
    bundle()
    record_path = bundle.out / "record.yaml"
    record = yaml.safe_load(record_path.read_text(encoding="utf-8"))
    record["substitutions"][1]["to"] = "Priya Raman"
    _write(record_path, record)

    assert bundle("--approve") == 0
    identity = yaml.safe_load((bundle.out / "identity.yaml").read_text(encoding="utf-8"))
    assert identity["life"]["relationships"][0]["name"] == "Priya Raman"
    # The approval run never calls the model again.
    assert bundle.fake.calls == 1


def test_a_named_matrix_marked_status_is_refused(bundle) -> None:
    preferences = deepcopy(NAMED_PREFERENCES)
    preferences["status"] = "invalid_settings_removed_20260905"

    assert bundle(preferences=preferences) == 1
    assert not (bundle.out / "record.yaml").exists()
    assert bundle.fake.calls == 0


def test_a_replacement_another_persona_uses_stops_the_run(bundle, tmp_path: Path) -> None:
    _write(
        tmp_path / "out" / "user_c" / "record.yaml",
        {"user_label": "User C", "substitutions": [{"from": "MIT", "to": "Marcus Chen"}]},
    )
    assert bundle() == 1
    assert not (bundle.out / "record.yaml").exists()


def test_an_identity_without_life_skips_the_call_and_replays_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeModel()
    monkeypatch.setattr(anonymize, "anonymize_life", fake)
    identity = {key: value for key, value in NAMED_IDENTITY.items() if key != "life"}
    named_identity = _write(tmp_path / "named_identity.yaml", identity)
    named_preferences = _write(tmp_path / "named_preferences.yaml", NAMED_PREFERENCES)
    out_root = tmp_path / "out"
    # A record a human already filled in: it must survive the model-less run.
    _write(out_root / "user_a" / "record.yaml",
           {"user_label": "User A", "substitutions": SUBSTITUTIONS, "anonymizer_model": None})

    argv = [
        "--identity", str(named_identity), "--preferences", str(named_preferences),
        "--label", "User A", "--user", "user_a", "--out-root", str(out_root),
    ]
    assert anonymize.main(argv) == 1
    assert fake.calls == 0
    record = yaml.safe_load((out_root / "user_a" / "record.yaml").read_text(encoding="utf-8"))
    assert record["substitutions"] == SUBSTITUTIONS

    assert anonymize.main(argv + ["--approve"]) == 0
    anon = yaml.safe_load((out_root / "user_a" / "identity.yaml").read_text(encoding="utf-8"))
    assert "life" not in anon
    assert anon["background"] == "Marine biologist at Westlake Institute of Technology."


def test_the_produced_pair_passes_the_deterministic_checker(bundle, tmp_path: Path) -> None:
    bundle()
    bundle("--approve")

    _inputs, errors, _warnings = check_bundle(
        user="user_a",
        anon_identity=bundle.out / "identity.yaml",
        anon_preferences=bundle.out / "preferences.yaml",
        record_path=bundle.out / "record.yaml",
        out_root=tmp_path / "out",
    )
    assert errors == []
