import json
import sys
from pathlib import Path

import pytest
import yaml

from data.extractor import apply_decisions, extract, generate_hitl


class _FakeExtractorClient:
    def __init__(self, response: dict):
        self.response = response
        self.calls: list[dict] = []

    def chat(self, **request: object) -> str:
        self.calls.append(request)
        return json.dumps(self.response)


def test_load_prompts_reads_and_strips_all_four_templates(
    tmp_path,
    monkeypatch,
) -> None:
    prompt_names = {
        "pass1_system": "pass1_system.md",
        "pass1_user": "pass1_user.md",
        "pass2_system": "pass2_system.md",
        "pass2_user": "pass2_user.md",
    }
    for prompt_key, filename in prompt_names.items():
        (tmp_path / filename).write_text(
            f"\n  {prompt_key} template  \n",
            encoding="utf-8",
        )
    monkeypatch.setattr(extract, "PROMPTS_DIR", tmp_path)

    assert extract.load_prompts() == {
        prompt_key: f"{prompt_key} template"
        for prompt_key in prompt_names
    }


def test_group_evidence_by_attribute_context_filters_and_groups_pass1_records() -> None:
    pass1_results = [
        {
            "scene_ref": "S01E01 Scene 1",
            "relevant": True,
            "context": "work",
            "attributes": [
                {
                    "attribute": "verbosity",
                    "evidence_type": "reception",
                    "evidence": "Asked for a shorter answer.",
                    "signal_direction": "terse",
                    "asymmetry": "Speaks at length but rejects long replies.",
                },
                {
                    "attribute": "not_an_active_attribute",
                    "evidence": "Must be ignored.",
                },
            ],
        },
        {
            "scene_ref": "S01E01 Scene 2",
            "relevant": True,
            "context": "work",
            "attributes": [
                {
                    "attribute": "verbosity",
                    "evidence_type": "production",
                    "evidence": "Gave a concise instruction.",
                    "signal_direction": "terse",
                },
            ],
        },
        {
            "scene_ref": "S01E01 Scene 3",
            "relevant": False,
            "context": "personal",
            "attributes": [{"attribute": "verbosity"}],
        },
    ]

    assert extract.group_evidence_by_attribute_context(pass1_results) == {
        ("verbosity", "work"): [
            {
                "scene_ref": "S01E01 Scene 1",
                "evidence_type": "reception",
                "evidence": "Asked for a shorter answer.",
                "signal_direction": "terse",
                "asymmetry": "Speaks at length but rejects long replies.",
            },
            {
                "scene_ref": "S01E01 Scene 2",
                "evidence_type": "production",
                "evidence": "Gave a concise instruction.",
                "signal_direction": "terse",
                "asymmetry": None,
            },
        ]
    }


def test_run_pass1_writes_normalized_offline_result(tmp_path, monkeypatch) -> None:
    client = _FakeExtractorClient({
        "scene_ref": "model supplied value is replaced",
        "relevant": True,
        "context": "work",
        "context_reasoning": "The exchange is task-focused.",
        "attributes": [{
            "attribute": "verbosity",
            "evidence_type": "production",
            "evidence": "Gave a concise instruction.",
            "signal_direction": "terse",
        }],
    })
    output_path = tmp_path / "pass1.jsonl"
    scenes = [{
        "season": 1,
        "episode": 2,
        "scene_id": 3,
        "scene_description": "A short work exchange.",
        "turns": [
            {
                "speaker": "Alex",
                "text": "First.",
                "stage_direction": None,
                "is_stage_direction": False,
            },
            {
                "speaker": "Robin",
                "text": "Second.",
                "stage_direction": None,
                "is_stage_direction": False,
            },
            {
                "speaker": "Alex",
                "text": "Third.",
                "stage_direction": None,
                "is_stage_direction": False,
            },
        ],
    }]
    prompts = {
        "pass1_system": "system",
        "pass1_user": (
            "{character}|{season}|{episode}|{scene_id}|"
            "{scene_description}|{scene_text}"
        ),
    }
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)

    pass1_results = extract.run_pass1(
        client=client,
        model="offline-model",
        character="Alex",
        scenes=scenes,
        output_path=output_path,
        prompts=prompts,
    )

    assert pass1_results[0]["scene_ref"] == "S01E02 Scene 3"
    assert pass1_results[0]["attributes"][0]["attribute"] == "verbosity"
    assert json.loads(output_path.read_text(encoding="utf-8")) == pass1_results[0]
    assert len(client.calls) == 1


def test_run_pass2_writes_complete_two_by_fourteen_matrix(tmp_path) -> None:
    pass2_result = {
        "attribute": "verbosity",
        "context": "work",
        "setting": "Terse",
        "confidence": "High",
        "evidence_summary": "Two concise-response signals.",
        "production_evidence": ["S01E01 Scene 2"],
        "reception_evidence": ["S01E01 Scene 1"],
        "asymmetry": None,
        "context_note": None,
    }
    client = _FakeExtractorClient(pass2_result)
    output_path = tmp_path / "pass2.json"
    pass1_results = [{
        "scene_ref": "S01E01 Scene 1",
        "relevant": True,
        "context": "work",
        "attributes": [{
            "attribute": "verbosity",
            "evidence_type": "reception",
            "evidence": "Asked for a shorter answer.",
            "signal_direction": "terse",
        }],
    }]
    prompts = {
        "pass2_system": "system",
        "pass2_user": (
            "{character}|{attribute}|{attribute_description}|{settings}|{context}|"
            "{context_description}|{rubric}|{evidence_segments}"
        ),
    }

    matrix = extract.run_pass2(
        client=client,
        model="offline-model",
        character="Alex",
        pass1_results=pass1_results,
        rubric_path=None,
        output_path=output_path,
        prompts=prompts,
    )

    assert set(matrix) == set(extract.CONTEXTS)
    assert all(set(cells) == set(extract.ALL_ATTRIBUTES) for cells in matrix.values())
    assert matrix["work"]["verbosity"] == pass2_result
    assert matrix["personal"]["verbosity"]["setting"] is None
    assert matrix["personal"]["verbosity"]["confidence"] == "Low"
    assert json.loads(output_path.read_text(encoding="utf-8")) == matrix
    assert len(client.calls) == 1


# --- every cell names a setting -------------------------------------------
#
# There is no indifferent / unset outcome: the pass-2 prompt may not offer one,
# the HITL queue may not offer one, and apply_decisions must reject a decision
# that names no setting.


def test_pass2_prompt_never_offers_a_null_setting() -> None:
    prompt = (extract.PROMPTS_DIR / "pass2_system.md").read_text(encoding="utf-8")

    assert '"setting": null' not in prompt
    assert "setting` is always one of the possible settings" in prompt


def test_hitl_queue_offers_only_the_named_settings() -> None:
    assert generate_hitl._options_hint("verbosity") == "Terse | Detailed"

    entries = generate_hitl.sort_for_review(
        generate_hitl.classify_cells({
            "work": {"verbosity": {"setting": "Terse", "confidence": "Medium"}},
        })
    )
    doc = generate_hitl.render_document(
        entries, "Alex", extract.PROMPTS_DIR / "pass2.json", {}, 28
    )

    assert "no_preference" not in doc


def test_apply_decisions_rejects_a_decision_that_names_no_setting() -> None:
    errors = apply_decisions.validate_queue([
        {"cell_id": "work.verbosity", "status": "non_high",
         "decision": "override", "final_setting": None},
        {"cell_id": "personal.verbosity", "status": "non_high",
         "decision": "override", "final_setting": ""},
        {"cell_id": "work.tone_formality", "status": "empty_seed_required",
         "decision": "seed", "final_setting": None},
        {"cell_id": "personal.tone_formality", "status": "empty_mbti_projectable",
         "decision": "accept", "final_setting": None, "mbti_prediction": None},
    ])

    assert len(errors) == 4
    assert all("final_setting" in e for e in errors)


def test_apply_decisions_rejects_the_retired_no_preference_sentinel() -> None:
    errors = apply_decisions.validate_queue([
        {"cell_id": "work.verbosity", "status": "non_high",
         "decision": "override", "final_setting": "no_preference"},
    ])

    assert errors == [
        "work.verbosity: final_setting='no_preference' is not a valid value for verbosity. "
        "Valid options: ['Terse', 'Detailed']"
    ]


def test_apply_decisions_writes_a_named_setting_for_every_cell() -> None:
    pass2 = {
        ctx: {attr: {"setting": "Terse" if attr == "verbosity" else "Casual",
                     "confidence": "High"}
              for attr in apply_decisions.ALL_ATTRIBUTES}
        for ctx in apply_decisions.CONTEXTS
    }
    pass2["work"]["verbosity"] = {"setting": "Terse", "confidence": "Medium"}

    final, stats = apply_decisions.build_final_matrix(pass2, [
        {"cell_id": "work.verbosity", "status": "non_high",
         "decision": "override", "final_setting": "Detailed", "notes": "thin evidence"},
    ])

    assert final["work"]["verbosity"] == {
        "setting": "Detailed", "source": "hitl_override",
        "confidence": None, "notes": "thin evidence",
    }
    assert all(
        cell["setting"] and "no_preference" not in cell
        for cells in final.values() for cell in cells.values()
    )
    assert "no_preference" not in stats


# --- partial re-extraction of single cells ---------------------------------
#
# When settings are removed from the taxonomy only the affected cells are
# re-extracted: Pass 2 runs with --cells, the HITL queue covers just those
# cells, and apply_decisions merges them into the existing persona matrix.


def test_run_pass2_cells_restricts_the_run_to_the_named_cells(tmp_path) -> None:
    client = _FakeExtractorClient({
        "attribute": "reasoning_visibility",
        "context": "work",
        "setting": "Hide",
        "confidence": "High",
        "evidence_summary": "Skips reasoning chains.",
        "production_evidence": [],
        "reception_evidence": [],
        "asymmetry": None,
        "context_note": None,
    })
    pass1_results = [{
        "scene_ref": "S01E01 Scene 1",
        "relevant": True,
        "context": "work",
        "attributes": [
            {"attribute": "reasoning_visibility", "evidence_type": "reception",
             "evidence": "Asked for the action point.", "signal_direction": "hide"},
            {"attribute": "verbosity", "evidence_type": "reception",
             "evidence": "Asked for a shorter answer.", "signal_direction": "terse"},
        ],
    }]
    prompts = {
        "pass2_system": "system",
        "pass2_user": (
            "{character}|{attribute}|{attribute_description}|{settings}|{context}|"
            "{context_description}|{rubric}|{evidence_segments}"
        ),
    }
    output_path = tmp_path / "partial_pass2.json"

    matrix = extract.run_pass2(
        client=client,
        model="offline-model",
        character="Alex",
        pass1_results=pass1_results,
        rubric_path=None,
        output_path=output_path,
        prompts=prompts,
        cells=extract.parse_cells("work.reasoning_visibility,work.topic_management"),
    )

    # Only the named cells — verbosity had evidence but was not requested.
    assert matrix == {"work": {
        "reasoning_visibility": {
            "attribute": "reasoning_visibility", "context": "work",
            "setting": "Hide", "confidence": "High",
            "evidence_summary": "Skips reasoning chains.",
            "production_evidence": [], "reception_evidence": [],
            "asymmetry": None, "context_note": None,
        },
        "topic_management": matrix["work"]["topic_management"],
    }}
    # A requested cell with no evidence still gets a placeholder to review.
    assert matrix["work"]["topic_management"]["setting"] is None
    assert matrix["work"]["topic_management"]["confidence"] == "Low"
    assert len(client.calls) == 1
    assert json.loads(output_path.read_text(encoding="utf-8")) == matrix


def test_generate_hitl_queues_only_the_cells_a_partial_pass2_holds() -> None:
    partial = {
        "work": {
            "reasoning_visibility": {"setting": "Hide", "confidence": "High"},
            "autonomy_level": {"setting": "Self-directed", "confidence": "Medium-High"},
        },
    }

    entries = generate_hitl.classify_cells(partial)

    assert generate_hitl.matrix_cell_ids(partial) == [
        "work.reasoning_visibility", "work.autonomy_level",
    ]
    # High auto-accepts; the other 26 cells of the grid are not in this file.
    assert [e["cell_id"] for e in entries] == ["work.autonomy_level"]
    assert entries[0]["status"] == "non_high"

    doc = generate_hitl.render_document(
        entries, "Alex", Path("partial_pass2.json"), {"non_high": 1}, 2,
    )
    assert "**Summary**: 2 cells · 1 auto-accepted (High confidence) · **1 to review**" in doc
    assert "--merge-into" in doc


# --- the MBTI reference belongs to one character ---------------------------

_MBTI_MATRIX = {
    "work": {
        "verbosity": {"setting": "Terse", "confidence": "Medium"},
        "tone_formality": {"setting": None, "confidence": "Low"},
    },
}


def _mbti_queue(character: str) -> str:
    entries = generate_hitl.sort_for_review(generate_hitl.classify_cells(_MBTI_MATRIX))
    return generate_hitl.render_document(
        entries, character, Path("pass2.json"),
        {"non_high": 1, "empty_mbti_projectable": 1}, 2,
    )


def test_hitl_queue_shows_no_mbti_reference_for_a_character_without_a_table(tmp_path: Path) -> None:
    assert generate_hitl.get_mbti_reference("Alex", "verbosity", "work") is None

    doc = _mbti_queue("Alex")

    assert "MBTI reference" not in doc
    assert "MBTI prediction" not in doc

    queue_path = tmp_path / "penny_queue.md"
    queue_path.write_text(doc, encoding="utf-8")
    _, entries = apply_decisions.load_queue(queue_path)
    assert [e["mbti_prediction"] for e in entries] == [None, None]


def test_apply_decisions_still_needs_a_setting_when_the_prediction_is_null() -> None:
    errors = apply_decisions.validate_queue([
        {"cell_id": "work.tone_formality", "status": "empty_mbti_projectable",
         "decision": "accept", "final_setting": None, "mbti_prediction": None},
        {"cell_id": "personal.tone_formality", "status": "empty_mbti_projectable",
         "decision": "accept", "final_setting": "Casual", "mbti_prediction": None},
    ])

    assert len(errors) == 1
    assert errors[0].startswith("work.tone_formality: decision='accept' needs final_setting")


def _persona_doc(status: str | None = None) -> dict:
    """A complete persona matrix, optionally marked unusable by `status`."""
    doc: dict = {"character": "Alex"}
    if status:
        doc["status"] = status
    doc["sources"] = {"pass2": "data/extraction/penny_pass2.json"}
    doc["matrix"] = {
        ctx: {
            attr: {
                "setting": apply_decisions.VALID_SETTINGS[attr][0],
                "source": "extractor_high",
                "confidence": "High",
                "notes": None,
            }
            for attr in apply_decisions.ALL_ATTRIBUTES
        }
        for ctx in apply_decisions.CONTEXTS
    }
    return doc


_FILLED_QUEUE = """# HITL queue

## 1. `work` · `proactive_outreach`

```yaml
cell_id: work.proactive_outreach
status: non_high
extractor_setting: Low
decision: accept
final_setting: null
notes: thin but consistent
```
"""


def _write_partial_case(tmp_path, persona_doc: dict, queue_text: str):
    persona_path = tmp_path / "penny_preferences.yaml"
    persona_path.write_text(yaml.safe_dump(persona_doc, sort_keys=False), encoding="utf-8")
    pass2_path = tmp_path / "partial_pass2.json"
    pass2_path.write_text(json.dumps({
        "work": {
            "reasoning_visibility": {"setting": "Hide", "confidence": "High"},
            "proactive_outreach": {"setting": "Low", "confidence": "Medium"},
        },
    }), encoding="utf-8")
    queue_path = tmp_path / "queue.md"
    queue_path.write_text(queue_text, encoding="utf-8")
    return persona_path, pass2_path, queue_path


def test_merge_into_persona_replaces_only_the_reextracted_cells(tmp_path, monkeypatch) -> None:
    before = _persona_doc(status="invalid_settings_removed_20260905")
    persona_path, pass2_path, queue_path = _write_partial_case(
        tmp_path, before, _FILLED_QUEUE,
    )

    monkeypatch.setattr(sys, "argv", [
        "apply_decisions.py",
        "--pass2", str(pass2_path),
        "--queue", str(queue_path),
        "--merge-into", str(persona_path),
    ])
    apply_decisions.main()

    after = yaml.safe_load(persona_path.read_text(encoding="utf-8"))

    assert "status" not in after
    assert after["sources"] == {
        "pass2": "data/extraction/penny_pass2.json",
        "recells_pass2": str(pass2_path),
        "recells_hitl_queue": str(queue_path),
    }
    assert after["matrix"]["work"]["reasoning_visibility"] == {
        "setting": "Hide", "source": "extractor_high",
        "confidence": "High", "notes": None,
    }
    assert after["matrix"]["work"]["proactive_outreach"] == {
        "setting": "Low", "source": "extractor_accepted",
        "confidence": "Medium", "notes": "thin but consistent",
    }
    # The other 26 cells are untouched.
    untouched = {"work.reasoning_visibility", "work.proactive_outreach"}
    for ctx in apply_decisions.CONTEXTS:
        for attr in apply_decisions.ALL_ATTRIBUTES:
            if f"{ctx}.{attr}" in untouched:
                continue
            assert after["matrix"][ctx][attr] == before["matrix"][ctx][attr]
    assert all(
        cell["setting"]
        for cells in after["matrix"].values() for cell in cells.values()
    )


def test_merge_into_persona_refuses_a_cell_that_still_names_no_setting(tmp_path) -> None:
    before = _persona_doc(status="invalid_settings_removed_20260905")
    before["matrix"]["personal"]["solution_breadth"] = {
        "setting": None, "source": "no_preference", "confidence": None, "notes": None,
    }
    persona_path, pass2_path, queue_path = _write_partial_case(
        tmp_path, before, _FILLED_QUEUE,
    )
    original_text = persona_path.read_text(encoding="utf-8")
    _meta, entries = apply_decisions.load_queue(queue_path)

    with pytest.raises(RuntimeError, match="personal.solution_breadth"):
        apply_decisions.merge_into_persona(
            persona_path, json.loads(pass2_path.read_text(encoding="utf-8")),
            entries, pass2_path, queue_path,
        )

    assert persona_path.read_text(encoding="utf-8") == original_text


def test_merge_into_persona_goes_through_the_strict_queue_validation(tmp_path, monkeypatch) -> None:
    unfilled_queue = _FILLED_QUEUE.replace("decision: accept", "decision: null")
    persona_path, pass2_path, queue_path = _write_partial_case(
        tmp_path, _persona_doc(status="invalid_settings_removed_20260905"), unfilled_queue,
    )
    original_text = persona_path.read_text(encoding="utf-8")

    monkeypatch.setattr(sys, "argv", [
        "apply_decisions.py",
        "--pass2", str(pass2_path),
        "--queue", str(queue_path),
        "--merge-into", str(persona_path),
    ])
    with pytest.raises(SystemExit) as excinfo:
        apply_decisions.main()

    assert excinfo.value.code == 1
    assert persona_path.read_text(encoding="utf-8") == original_text
