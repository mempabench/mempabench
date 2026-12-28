"""The Outline binds the fixture documents and terms its stories actually use."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from scripts.validate_outline import (
    fixture_binding_errors,
    load_outline_validation_context,
    scoped_outline,
    validate_outline,
)
from scripts.world_context import (
    _CATALOG_FIELDS,
    catalog_digest,
    document_paths,
    fixture_digest,
    fixture_terms,
)

OUTLINE_PATH = Path("Authoring/outline/drafts/user_a/outline.yaml")
CITATION_NOTES = "documents/research/citation_notes.md"


@pytest.fixture(scope="module")
def context():
    return load_outline_validation_context("user_a")


@pytest.fixture(scope="module")
def outline():
    return yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))


def _bound(outline: dict, **story_overrides) -> dict:
    """The accepted Outline with acc_001's story carrying a fixture binding."""
    copied = copy.deepcopy(outline)
    story = next(
        item["story"] for item in copied["sessions"] if item["identity"]["acc_num"] == 1
    )
    story["documents"] = [CITATION_NOTES]
    story["key_terms"] = ["Citation notes"]
    story.update(story_overrides)
    return copied


BOUND_ACC = 1


def _loadable(outline: dict) -> dict:
    """acc_001 on its own, carrying the ingredient its verbosity probe needs.

    `probe.ingredient_objects` is required with no compat path, and acc_001 predates it, so without this the entry does
    not load and no binding rule is ever reached. The object is a stand-in: these
    tests are about `story.documents` and `story.key_terms` and nothing else.
    """
    scoped = scoped_outline(copy.deepcopy(outline), {BOUND_ACC})
    scoped["sessions"][0]["probe"]["ingredient_objects"] = [
        {
            "ref": "notes",
            "role": "backing",
            "store": "documents/research",
            "path": CITATION_NOTES,
        }
    ]
    return scoped


def _binding_errors(outline: dict, context) -> list[str]:
    """Every validation error of the one entry these tests bind documents to."""
    return validate_outline(
        _loadable(outline), context=context, expected_acc_nums=[BOUND_ACC]
    )


def _unbound(outline: dict) -> dict:
    """The accepted Outline with acc_001's fixture binding stripped back off."""
    copied = copy.deepcopy(outline)
    story = next(
        item["story"] for item in copied["sessions"] if item["identity"]["acc_num"] == 1
    )
    story["documents"] = []
    story["key_terms"] = []
    return copied


def test_digest_covers_every_document_and_paper_and_fits_one_prompt() -> None:
    digest = fixture_digest("user_a")
    assert set(digest["documents"]) == set(document_paths("user_a"))
    assert all(sections for sections in digest["documents"].values())
    papers = json.loads(
        Path("data/state_fixtures/user_a/scholarly/papers.json").read_text(encoding="utf-8")
    )["papers"]
    assert len(digest["scholarly_records"]) == len(papers) == 24
    assert all(paper["paper_id"] in "\n".join(digest["scholarly_records"]) for paper in papers)
    rendered = yaml.safe_dump(digest, sort_keys=False, allow_unicode=True)
    assert len(rendered.encode("utf-8")) < 40_000  #: raised from 30_000 (user_a digest was 44 bytes from the cap)


def test_catalog_digest_names_every_record_the_world_offers() -> None:
    """The generator could not name a restaurant, a room or a flight honestly:
    `fixture_digest` carries documents and papers, and `capability_inventory`
    carries store file names, so the ids in a probe were invented."""
    digest = catalog_digest("user_a")
    records = digest["records"]
    stores = {line.split(" | ")[0] for line in records}
    assert stores == set(_CATALOG_FIELDS)
    assert all(len(line) <= 200 for line in records)

    rooms = json.loads(
        Path("data/state_fixtures/user_a/room/rooms.json").read_text(encoding="utf-8")
    )["rooms"]
    assert len(_lines(records, "room/rooms.json")) == len(rooms)
    assert (
        "room/rooms.json | A101 | Seminar Room A101 | Physics Building | 12 | "
        "dates 2026-10-08"
    ) in _lines(records, "room/rooms.json")[0]

    # An id-less catalog is named by the key its records carry instead.
    assert _lines(records, "places/nearby.json")[0].startswith(
        "places/nearby.json | Siam Garden | restaurant | "
    )


def _lines(records: list[str], store: str) -> list[str]:
    return [line for line in records if line.startswith(f"{store} | ")]


def test_a_documents_only_file_headings_reach_the_digest() -> None:
    sections = fixture_digest("user_a")["documents"][CITATION_NOTES]
    headings = [section["heading"] for section in sections]
    assert "Citation notes — decoherence pathways manuscript" in headings
    assert all(len(line) <= 200 for section in sections for line in section["lines"])
    assert all(len(section["lines"]) <= 2 for section in sections)


def test_accepted_outline_still_validates_without_bindings(outline, context) -> None:
    # The corpus is regenerated with bindings, not backfilled, so an unbound
    # story stays valid and only warns.
    assert _binding_errors(outline, context) == []
    pending_recut = (
        "autonomy_probe_needs_outward_step",
        "autonomy_probe_is_outward",
        "missing_field_needs_candidates",
        "capability_probe_needs_recovery",
        "needs exactly one object with role capability_limit",
    )
    errors = validate_outline(outline, context=context)
    unexpected = [
        error for error in errors if not any(code in error for code in pending_recut)
    ]
    assert unexpected == []


def test_a_bound_document_and_verbatim_term_validate(outline, context) -> None:
    assert _binding_errors(_bound(outline), context) == []


def test_unknown_bound_document_is_an_error(outline, context) -> None:
    errors = _binding_errors(
        _bound(outline, documents=["documents/research/no_such_file.md"]), context
    )
    assert errors == [
        "acc_001.story.documents are not fixture files: "
        "['documents/research/no_such_file.md']",
        "acc_001.story.documents have no self_view entry: "
        "['documents/research/no_such_file.md']",
        "acc_001.story.key_terms are not verbatim in the bound documents or a "
        "scholarly record: ['Citation notes']",
    ]


def test_term_absent_from_the_bound_document_is_an_error(outline, context) -> None:
    errors = _binding_errors(_bound(outline, key_terms=["Quarterly Travel Budget"]), context)
    assert errors == [
        "acc_001.story.key_terms are not verbatim in the bound documents or a "
        "scholarly record: ['Quarterly Travel Budget']"
    ]


def test_a_scholarly_record_term_needs_no_bound_document(outline, context) -> None:
    papers = json.loads(
        Path("data/state_fixtures/user_a/scholarly/papers.json").read_text(encoding="utf-8")
    )["papers"]
    assert _binding_errors(
        _bound(outline, documents=[], key_terms=[papers[0]["title"]]), context
    ) == []


def test_a_quoted_span_must_be_listed_in_key_terms(outline, context) -> None:
    copied = _bound(outline)
    task = next(
        item["task"] for item in copied["sessions"] if item["identity"]["acc_num"] == 1
    )
    task["background"] = 'The "working definition" paragraph is the one under review.'
    errors = _binding_errors(copied, context)
    assert errors == [
        "acc_001.task.background quotes terms missing from story.key_terms: "
        "['working definition']"
    ]
    task["background"] = 'The "Citation notes" file is the one under review.'
    assert _binding_errors(copied, context) == []


def test_errand_artifact_files_are_a_warning_not_an_error(outline, context) -> None:
    unbound = fixture_binding_errors(_unbound(outline), context=context)
    assert (
        f"acc_001.story.documents: errand artifact files not bound ['{CITATION_NOTES}']"
        in unbound
    )
    assert fixture_binding_errors(_bound(outline), context=context) == [
        warning for warning in unbound if not warning.startswith("acc_001.")
    ]


def test_non_file_artifacts_never_warn(context) -> None:
    artifacts = {
        assignment.errand_id: context.errand(acc).artifact
        for acc, assignment in context.errand_by_acc.items()
    }
    assert "referee report" in artifacts.values()
    warned = {
        int(warning[4:7])
        for warning in fixture_binding_errors({"sessions": []}, context=context)
    }
    assert warned == set()


def test_fixture_terms_are_normalised_for_matching() -> None:
    texts = fixture_terms("user_a")
    assert "citation notes — decoherence pathways manuscript" in texts[CITATION_NOTES]
    assert "\n" not in texts[CITATION_NOTES]
