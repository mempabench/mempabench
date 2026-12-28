from pathlib import Path

import pytest

from scripts.preference_operational import (
    DEFAULT_ACTOR_SPEC_ROOT,
    DEFAULT_OPERATIONAL_PATH,
    PROJECT_ROOT,
    PreferenceOperationalError,
    load_operational_index,
    resolve_forced_preference,
    resolve_matrix_target,
    resolve_normal_preference,
)


EXPECTED_ATTRIBUTES = {
    "tone_formality",
    "verbosity",
    "emotional_engagement",
    "guidance_level",
    "reasoning_visibility",
    "uncertainty_expression",
    "process_visibility",
    "autonomy_level",
    "proactive_outreach",
    "task_expansion",
    "solution_breadth",
    "capability_boundary",
    "information_elicitation",
    "topic_management",
}


def test_default_operational_path_is_the_repo_copy() -> None:
    """The canon is read from the repo, not from the iCloud vault (unification U1)."""
    assert DEFAULT_OPERATIONAL_PATH == PROJECT_ROOT / "docs/definitions/PA_Interaction_Preference.md"
    assert DEFAULT_OPERATIONAL_PATH.is_file()


def test_canonical_source_resolves_every_active_attribute_and_actor_spec() -> None:
    index = load_operational_index()

    assert set(index.attributes) == EXPECTED_ATTRIBUTES
    assert {item.contract_class for item in index.attributes.values()} == {
        "output_realization",
        "interaction_sequence",
        "action_scope",
        "triggered_interaction",
    }

    for attribute, definition in index.attributes.items():
        for setting in definition.settings:
            bundle = resolve_normal_preference(
                target_cell=f"work_{attribute}",
                setting=setting.name,
            )
            assert bundle.attribute == attribute
            assert bundle.selected_settings == (setting.name,)
            assert bundle.actor_specs[0].path.is_file()


def test_forced_bundle_contains_pre_and_post_settings() -> None:
    bundle = resolve_forced_preference(
        target_cell="personal_uncertainty_expression",
        pre_setting="Express",
        post_setting="Hide",
        expected_contract_class="output_realization",
    )

    assert bundle.selected_settings == ("Express", "Hide")
    assert bundle.operational_heading == "Uncertainty Expression"
    assert [spec.setting for spec in bundle.actor_specs] == ["Express", "Hide"]
    assert bundle.attribute_constraints is None
    assert bundle.to_prompt_payload()["contract_class"] == "output_realization"


def test_resolver_rejects_contract_mismatch() -> None:
    with pytest.raises(PreferenceOperationalError, match="contract mismatch"):
        resolve_normal_preference(
            target_cell="work_topic_management",
            setting="Organize",
            expected_contract_class="output_realization",
        )


def test_resolver_rejects_unknown_setting() -> None:
    with pytest.raises(PreferenceOperationalError, match="unknown setting"):
        resolve_normal_preference(
            target_cell="work_information_elicitation",
            setting="Softened",
        )


def test_duplicate_operational_heading_fails_closed(tmp_path: Path) -> None:
    source = DEFAULT_OPERATIONAL_PATH.read_text(encoding="utf-8")
    duplicate = "\n\n### Topic Management\n\n| Setting | Operational behavior |\n|---|---|\n| `Organize` | Duplicate. |\n"
    marker = "\n## Benchmark Session Design Constraints"
    modified = source.replace(marker, duplicate + marker, 1)
    path = tmp_path / "operational.md"
    path.write_text(modified, encoding="utf-8")

    with pytest.raises(PreferenceOperationalError, match="duplicate operational heading"):
        load_operational_index(path)


def test_missing_actor_spec_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(PreferenceOperationalError, match="actor skill spec is unavailable"):
        resolve_normal_preference(
            target_cell="personal_verbosity",
            setting="Terse",
            actor_spec_root=tmp_path,
        )


def test_index_is_cached_until_source_metadata_changes() -> None:
    first = load_operational_index(DEFAULT_OPERATIONAL_PATH)
    second = load_operational_index(DEFAULT_OPERATIONAL_PATH)

    assert first is second
    assert DEFAULT_ACTOR_SPEC_ROOT.is_dir()


def test_unrelated_document_edit_does_not_change_resolved_target_definition(
    tmp_path: Path,
) -> None:
    original = resolve_normal_preference(
        target_cell="work_process_visibility",
        setting="Bookend",
    )
    source = DEFAULT_OPERATIONAL_PATH.read_text(encoding="utf-8")
    path = tmp_path / "operational.md"
    path.write_text(
        source.replace("## Motivation", "## Motivation\n\nUnrelated authoring note.", 1),
        encoding="utf-8",
    )

    modified = resolve_normal_preference(
        target_cell="work_process_visibility",
        setting="Bookend",
        operational_path=path,
    )

    assert modified.operational_definition == original.operational_definition
    assert modified.setting_definitions == original.setting_definitions
    assert modified.actor_specs == original.actor_specs


def _prefs(cell: dict) -> dict:
    return {"matrix": {"work": {"verbosity": cell}, "personal": {"verbosity": cell}}}


def test_resolve_matrix_target_returns_the_named_setting() -> None:
    target = resolve_matrix_target(
        _prefs({"setting": " Detailed ", "source": "extractor_high"}), "personal_verbosity"
    )
    assert (target.setting, target.source, target.context) == (
        "Detailed",
        "extractor_high",
        "personal",
    )


@pytest.mark.parametrize(
    "cell",
    [
        {"setting": None, "source": "hitl_override"},
        {"setting": "", "source": "seed"},
        {"setting": "Terse", "source": "hitl_override", "no_preference": True},
    ],
)
def test_resolve_matrix_target_rejects_cells_without_a_setting(cell: dict) -> None:
    with pytest.raises(PreferenceOperationalError):
        resolve_matrix_target(_prefs(cell), "work_verbosity")


def test_resolve_matrix_target_rejects_missing_cell() -> None:
    with pytest.raises(PreferenceOperationalError, match="no cell"):
        resolve_matrix_target(_prefs({"setting": "Terse", "source": "seed"}), "work_tone_formality")


def test_resolve_session_preference_selects_the_setting() -> None:
    from scripts.preference_operational import resolve_session_preference

    bundle = resolve_session_preference(
        target_cell="work_verbosity", setting="Detailed",
        expected_contract_class="output_realization",
    )
    assert bundle.selected_settings == ("Detailed",)
    assert [spec.setting for spec in bundle.actor_specs] == ["Detailed"]

    with pytest.raises(PreferenceOperationalError, match="contract mismatch"):
        resolve_session_preference(
            target_cell="work_verbosity", setting="Detailed",
            expected_contract_class="triggered_interaction",
        )


def test_a_blanked_behavior_cell_fails_closed(tmp_path: Path) -> None:
    """A damaged canon must not present as "that setting does not exist".

    `_parse_settings` skips a row whose behavior cell is empty — right for a
    separator row, wrong for a damaged one. Before this check the setting simply
    vanished from the parse and every reader downstream saw an attribute with
    one setting fewer (the canon incident of 2026-09-16). The shape is now held
    against `pa/agent/ix/specs.py`, on names and count only.
    """
    source = DEFAULT_OPERATIONAL_PATH.read_text(encoding="utf-8")
    row = next(
        line
        for line in source.splitlines()
        if line.startswith("| `Suggest alternatives` |")
    )
    blanked = "| `Suggest alternatives` |  |"
    path = tmp_path / "operational.md"
    path.write_text(source.replace(row, blanked, 1), encoding="utf-8")

    with pytest.raises(PreferenceOperationalError) as excinfo:
        load_operational_index(path)
    message = str(excinfo.value)
    assert "capability_boundary" in message
    assert "Suggest alternatives" in message
    assert "pa/agent/ix/specs.py" in message


def test_the_canon_settings_match_the_wrapper_for_every_attribute() -> None:
    """The green half: the real canon agrees with the wrapper, attribute by
    attribute. This is the check that would have caught the damage at once."""
    from pa.agent.ix.specs import IX_PASSIVE_SPECS

    index = load_operational_index(DEFAULT_OPERATIONAL_PATH)
    for attribute, spec in IX_PASSIVE_SPECS.items():
        parsed = {item.name for item in index.attributes[attribute].settings}
        assert parsed == set(spec.setting_descriptions), attribute


def test_constraint_blocks_do_not_carry_the_next_dimension_heading() -> None:
    """`_parse_attribute_constraints` cuts at the next bold line, so a
    `### Dimension N: ...` heading standing between two blocks used to land at the
    tail of the block above (`process_visibility` kept `### Dimension 3`,
    `capability_boundary` kept `### Dimension 4`) and went into that cell's
    generation prompt as noise."""
    index = load_operational_index(DEFAULT_OPERATIONAL_PATH)
    assert set(index.attributes) == EXPECTED_ATTRIBUTES
    for attribute, definition in index.attributes.items():
        text = definition.constraint_text
        if text is None:
            continue
        assert not text.splitlines()[-1].strip().startswith("###"), attribute
        assert "\n### " not in text, attribute
