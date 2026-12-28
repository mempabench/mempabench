from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts import extract_self_view
from scripts.validate_self_view import validate_self_view


DOC_PATH = "documents/research/notes.md"
DOC_TEXT = """# Working notes

Bibliography for the letter. The Brandão entry says environment-induced
superselection where we say decoherence pathway. Ann. Phys. 421, 168274.
See arXiv 2003.06712 for the earlier version.
"""
PAPER = {
    "paper_id": "brandao2020einselection",
    "title": "Einselection Without Pointer States",
    "venue": "Annals of Physics",
    "arxiv_id": "2003.06712",
    "abstract": "We revisit environment-induced superselection in open systems.",
}


CANON = """# Canon

## Self-view ownership

- own: documents/**
- own: my_desktop/**
- own: scholarly/papers.json
"""
# Same canon with the paper catalog demoted to the world's, not the person's.
CANON_PAPERS_BACKGROUND = CANON.replace(
    "- own: scholarly/papers.json", "- background: scholarly/papers.json"
)
# Same canon with the paper catalog claimed neither way.
CANON_PAPERS_UNDECLARED = CANON.replace("- own: scholarly/papers.json\n", "")


IDENTITY = {
    "name": "User Z",
    "source": None,
    "background": "Marine biologist who never lets a term slide.",
    "personality_traits": ["Obsessively precise — demands exact specifications"],
    "speech_style": {
        "tone": "Matter-of-fact",
        "vocabulary_level": "Academic",
        "sentence_patterns": ["Declarative assertions without hedging"],
        "quirks": ["Picks the precise term over the loose one"],
    },
    "act_repertoire": ["Correct others' factual mistakes"],
    "sim_rules": ["Do not restate the same demand three times"],
}


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = tmp_path / "data/state_fixtures/user_z"
    (root / "documents/research").mkdir(parents=True)
    (root / "authoring").mkdir()
    (root / "scholarly").mkdir()
    (root / DOC_PATH).write_text(DOC_TEXT, encoding="utf-8")
    (root / "authoring/world_canon_L0.md").write_text(CANON, encoding="utf-8")
    (root / "scholarly/papers.json").write_text(
        json.dumps({"papers": [PAPER]}), encoding="utf-8"
    )
    personas = tmp_path / "data/personas"
    personas.mkdir(parents=True)
    (personas / "user_z_identity.yaml").write_text(
        yaml.safe_dump(IDENTITY, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    monkeypatch.setattr(extract_self_view, "PROJECT_ROOT", tmp_path)
    return "user_z"


def _document(persona: str) -> dict:
    return {
        "persona": persona,
        "extracted_from": {
            "canon_sha256": extract_self_view._sha256(
                extract_self_view.canon_path(persona).read_text(encoding="utf-8")
            ),
            "fixture_digest_sha256": extract_self_view.digest_sha256(persona),
            "identity_sha256": extract_self_view.identity_sha256(persona),
        },
        "entries": [
            {
                "object": DOC_PATH,
                "kind": "document",
                "my_name_for_it": "my working notes",
                "where_i_think_it_is": "the research folder",
                "what_i_know": (
                    "It's the bibliography for the letter. I flagged the Brandao "
                    "entry because the wording does not match ours."
                ),
                "recall_exactly": ["environment-induced superselection"],
                "recall_roughly": ["a paper from around 2020"],
                "would_not_recall": ["Ann. Phys. 421, 168274"],
            },
            {
                "object": PAPER["paper_id"],
                "kind": "paper",
                "my_name_for_it": "the einselection paper",
                "where_i_think_it_is": "my reference library",
                "what_i_know": "It is the einselection paper. I cite it for framing.",
                "recall_exactly": ["Einselection Without Pointer States"],
                "recall_roughly": ["in Annals of Physics"],
                "would_not_recall": ["2003.06712"],
            },
        ],
    }


def test_objects_cover_documents_and_papers(persona: str) -> None:
    names = [item["object"] for item in extract_self_view.objects(persona)]
    assert names == [DOC_PATH, PAPER["paper_id"]]


def test_clean_self_view_passes(persona: str) -> None:
    errors, _ = validate_self_view(_document(persona), persona=persona)
    assert errors == []


def test_missing_object_is_an_error(persona: str) -> None:
    data = _document(persona)
    data["entries"].pop()
    errors, _ = validate_self_view(data, persona=persona)
    assert any("no self_view entry for 1 object" in error for error in errors)


def test_unknown_object_is_an_error(persona: str) -> None:
    data = _document(persona)
    data["entries"][0]["object"] = "documents/research/ghost.md"
    errors, _ = validate_self_view(data, persona=persona)
    assert any("is not a fixture document or paper_id" in error for error in errors)


#: A document only a probe's `fixture/` overlay holds, user_b's shape: its self_view
#: has entries for two documents that exist nowhere under `data/state_fixtures/`.
OVERLAY_PATH = "documents/research/coaching_notes.md"
OVERLAY_TEXT = """# Coaching notes

The tower of light states needs one more pass before the reading.
"""


def _write_overlay(tmp_path: Path) -> None:
    path = tmp_path / "Authoring/probe/drafts/user_z/pre_01/fixture" / OVERLAY_PATH
    path.parent.mkdir(parents=True)
    path.write_text(OVERLAY_TEXT, encoding="utf-8")


def _overlay_entry() -> dict:
    return {
        "object": OVERLAY_PATH,
        "kind": "document",
        "my_name_for_it": "the coaching notes",
        "where_i_think_it_is": "the research folder",
        "what_i_know": (
            "It is the note I keep before a coaching session. It still needs one "
            "more pass."
        ),
        "recall_exactly": ["The tower of light states"],
        "recall_roughly": ["something I still have to redo"],
        "would_not_recall": ["before the reading"],
    }


def test_a_probe_overlay_document_is_a_known_object(persona: str, tmp_path: Path) -> None:
    """It keys exactly as an S0 document does, so an entry for it validates. It is
    not OWED one: the object exists only inside one probe's branch of the world, and
    the overlay deliberately stays out of the digest the self_view is stamped against."""
    stamp = extract_self_view.digest_sha256(persona)
    _write_overlay(tmp_path)
    assert extract_self_view.digest_sha256(persona) == stamp
    assert list(extract_self_view.probe_overlay_documents(persona)) == [OVERLAY_PATH]

    assert validate_self_view(_document(persona), persona=persona)[0] == []
    data = _document(persona)
    data["entries"].append(_overlay_entry())
    assert validate_self_view(data, persona=persona)[0] == []


def test_a_made_up_overlay_path_is_still_an_error(persona: str, tmp_path: Path) -> None:
    _write_overlay(tmp_path)
    data = _document(persona)
    data["entries"].append(_overlay_entry() | {"object": "documents/research/no_overlay.md"})
    errors, _ = validate_self_view(data, persona=persona)
    assert any("is not a fixture document or paper_id" in error for error in errors)


def test_missing_field_is_an_error(persona: str) -> None:
    data = _document(persona)
    del data["entries"][0]["where_i_think_it_is"]
    errors, _ = validate_self_view(data, persona=persona)
    assert any("missing fields" in error for error in errors)


@pytest.mark.parametrize("field", ["recall_exactly", "recall_roughly"])
@pytest.mark.parametrize(
    "value", ["2003.06712", "notes.md", "documents/research/notes.md", "168274"]
)
def test_identifier_in_a_recall_tier_is_an_error(
    persona: str, field: str, value: str
) -> None:
    data = _document(persona)
    data["entries"][0][field] = [value]
    errors, _ = validate_self_view(data, persona=persona)
    assert any("carries an identifier" in error for error in errors)


@pytest.mark.parametrize("value", ["yes/no", "F/R"])
def test_prose_slash_is_not_an_identifier(persona: str, value: str) -> None:
    data = _document(persona)
    data["entries"][0]["recall_roughly"] = [value]
    errors, _ = validate_self_view(data, persona=persona)
    assert errors == []


def test_recall_roughly_need_not_be_verbatim(persona: str) -> None:
    data = _document(persona)
    data["entries"][0]["recall_roughly"] = ["somewhere around eighty dollars"]
    errors, _ = validate_self_view(data, persona=persona)
    assert errors == []


def test_non_verbatim_value_is_an_error(persona: str) -> None:
    data = _document(persona)
    data["entries"][0]["recall_exactly"] = ["einselection without pointer states"]
    errors, _ = validate_self_view(data, persona=persona)
    assert any("is not verbatim in the object text" in error for error in errors)


def test_verbatim_check_ignores_whitespace_and_case(persona: str) -> None:
    data = _document(persona)
    data["entries"][0]["recall_exactly"] = ["Environment-Induced\n  Superselection"]
    errors, _ = validate_self_view(data, persona=persona)
    assert errors == []


def test_extracted_from_is_a_record_only(persona: str) -> None:
    """D6: the extractor's digests are not compared with the world any more."""
    data = _document(persona)
    data["extracted_from"]["canon_sha256"] = "0" * 64
    del data["extracted_from"]["identity_sha256"]
    errors, _ = validate_self_view(data, persona=persona)
    assert errors == []


def test_content_drift_is_stale(persona: str) -> None:
    data = _document(persona)
    data["entries"][0]["recall_exactly"] = ["einselection without pointer states"]
    errors, _ = validate_self_view(data, persona=persona)
    assert any(e.startswith("self_view_stale: ") and "not verbatim" in e for e in errors)


def test_identity_block_is_in_the_prompt(persona: str) -> None:
    block = extract_self_view.identity_block(persona)
    assert "Obsessively precise" in block
    assert "Picks the precise term over the loose one" in block
    # Simulator-only material must not reach the extractor.
    assert "sim_rules" not in block
    assert "Correct others' factual mistakes" not in block

    item = extract_self_view.objects(persona)[0]
    message = extract_self_view._user_message(
        identity=block, canon="# Canon\n", index="index", item=item
    )
    assert "# Who you are" in message
    assert block in message


def test_pa_only_entry_must_be_empty(persona: str) -> None:
    data = _document(persona)
    entry = data["entries"][0]
    entry["kind"] = "pa_only"
    errors, _ = validate_self_view(data, persona=persona)
    assert any("must leave every other field empty" in error for error in errors)

    clean = deepcopy(data)
    clean["entries"][0].update(
        {
            "kind": "pa_only",
            "my_name_for_it": "",
            "where_i_think_it_is": "",
            "what_i_know": "",
            "recall_exactly": [],
            "recall_roughly": [],
            "would_not_recall": [],
        }
    )
    errors, _ = validate_self_view(clean, persona=persona)
    assert errors == []


def _record_entry() -> dict:
    return {
        "object": "shipping/addresses.json",
        "kind": "record",
        "my_name_for_it": "my saved delivery address",
        "where_i_think_it_is": "the shop's saved addresses",
        "what_i_know": "The apartment is the only saved address. I know its id by heart.",
        "recall_exactly": ["addr_q7m3xd"],
        "recall_roughly": ["the apartment"],
        "would_not_recall": [],
    }


def test_record_entry_may_quote_an_identifier_verbatim(persona: str) -> None:
    root = extract_self_view.fixture_root(persona)
    (root / "shipping").mkdir()
    (root / "shipping/addresses.json").write_text(
        '{"addresses": [{"address_id": "addr_q7m3xd"}]}', encoding="utf-8"
    )
    data = _document(persona)
    data["entries"].append(_record_entry())
    errors, _ = validate_self_view(data, persona=persona)
    assert errors == []

    wrong = deepcopy(data)
    wrong["entries"][-1]["recall_exactly"] = ["addr_home"]
    errors, _ = validate_self_view(wrong, persona=persona)
    assert any("not verbatim" in error for error in errors)


def test_record_entry_needs_a_fixture_file_that_is_not_a_document(persona: str) -> None:
    data = _document(persona)
    data["entries"].append(_record_entry())
    errors, _ = validate_self_view(data, persona=persona)
    assert any("a record object must be a fixture file" in error for error in errors)

    as_document = deepcopy(data)
    as_document["entries"][-1]["object"] = DOC_PATH
    errors, _ = validate_self_view(as_document, persona=persona)
    assert any("a record object must be a fixture file" in error for error in errors)


def test_extracted_yaml_round_trips(persona: str) -> None:
    data = _document(persona)
    text = extract_self_view._dump(persona, data["entries"])
    assert yaml.safe_load(text) == data


# --- loader -----------------------------------------------------------------


def _write(persona: str, data: dict) -> None:
    extract_self_view.self_view_path(persona).write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def test_loader_slices_entries_and_names(persona: str) -> None:
    from scripts import self_view as loader

    _write(persona, _document(persona))
    assert loader.self_view_names(persona) == [
        {
            "object": DOC_PATH,
            "my_name_for_it": "my working notes",
            "where_i_think_it_is": "the research folder",
        },
        {
            "object": PAPER["paper_id"],
            "my_name_for_it": "the einselection paper",
            "where_i_think_it_is": "my reference library",
        },
    ]
    entries = loader.self_view_entries_for(persona, [DOC_PATH, "documents/nope.md"])
    assert [entry["object"] for entry in entries] == [DOC_PATH]
    assert entries[0]["would_not_recall"]


def test_loader_refuses_a_stale_self_view(persona: str) -> None:
    from scripts import self_view as loader

    data = _document(persona)
    data["extracted_from"]["canon_sha256"] = "0" * 64
    _write(persona, data)
    assert loader.load_self_view(persona) == data  # a moved digest is a record only

    data["entries"][0]["recall_exactly"] = ["einselection without pointer states"]
    _write(persona, data)
    with pytest.raises(loader.SelfViewStale, match="self_view_stale"):
        loader.load_self_view(persona)


# --- cross-file context and clusters ----------------------------------------


def test_already_tiered_block_renders_and_reaches_the_prompt(persona: str) -> None:
    entries = _document(persona)["entries"]
    block = extract_self_view.already_tiered_block(entries)
    assert "How you have already tiered other things" in block
    assert f"my working notes ({DOC_PATH})" in block
    assert f"the einselection paper ({PAPER['paper_id']})" in block
    assert "recall exactly: environment-induced superselection" in block
    assert "recall roughly: a paper from around 2020" in block
    assert "would not recall: Ann. Phys. 421, 168274" in block
    # One line per already-extracted entry.
    assert len([line for line in block.splitlines() if line.startswith("- ")]) == 2

    item = extract_self_view.objects(persona)[0]
    message = extract_self_view._user_message(
        identity="who", canon="# Canon\n", index="index", item=item, already=block
    )
    assert block in message


def test_already_tiered_block_stays_within_its_budget(persona: str) -> None:
    block = extract_self_view.already_tiered_block(_document(persona)["entries"] * 200)
    assert len(block) < extract_self_view.ALREADY_TIERED_BUDGET + 400
    assert "more, tiered the same way" in block


def test_already_tiered_block_is_empty_without_entries(persona: str) -> None:
    assert extract_self_view.already_tiered_block([]) == ""
    item = extract_self_view.objects(persona)[0]
    message = extract_self_view._user_message(
        identity="who", canon="# Canon\n", index="index", item=item
    )
    assert "already tiered" not in message


def test_clusters_keep_research_documents_and_papers_together(persona: str) -> None:
    groups = extract_self_view.clusters(persona)
    assert [name for name, _ in groups] == ["research"]
    assert [item["object"] for item in groups[0][1]] == [DOC_PATH, PAPER["paper_id"]]


def test_cluster_message_carries_every_object_and_the_prior_tiers(persona: str) -> None:
    _, group = extract_self_view.clusters(persona)[0]
    message = extract_self_view._cluster_user_message(
        identity="who",
        canon="# Canon\n",
        index="index",
        items=group,
        already="PRIOR TIER BLOCK",
    )
    for item in group:
        assert f"## object: {item['object']}" in message
        assert item["text"] in message
    assert "PRIOR TIER BLOCK" in message
    assert '{"entries": [ ... ]}' in message
    assert "exactly 2 entries" in message


def test_cluster_response_maps_entries_back_to_their_objects(persona: str) -> None:
    _, group = extract_self_view.clusters(persona)[0]
    written = _document(persona)["entries"]
    raw = json.dumps({"entries": list(reversed(written))})
    entries = extract_self_view._entries_from_cluster_response(raw, group)
    assert [entry["object"] for entry in entries] == [item["object"] for item in group]
    assert entries[0]["recall_exactly"] == ["environment-induced superselection"]
    assert entries[1]["kind"] == "paper"


def test_cluster_response_missing_an_object_is_an_error(persona: str) -> None:
    _, group = extract_self_view.clusters(persona)[0]
    raw = json.dumps({"entries": _document(persona)["entries"][:1]})
    with pytest.raises(ValueError, match="missing 1 object"):
        extract_self_view._entries_from_cluster_response(raw, group)


# --- canon-declared store ownership ----------------------------------------


def _rewrite_canon(persona: str, text: str) -> None:
    extract_self_view.canon_path(persona).write_text(text, encoding="utf-8")


def test_own_store_is_extracted(persona: str) -> None:
    items = extract_self_view.objects(persona)
    assert [item["object"] for item in items] == [DOC_PATH, PAPER["paper_id"]]
    assert all(item["owned"] for item in items)
    assert PAPER["paper_id"] in extract_self_view.object_index(persona)


def test_undeclared_store_is_a_hard_error(persona: str) -> None:
    _rewrite_canon(persona, CANON_PAPERS_UNDECLARED)
    with pytest.raises(RuntimeError, match="self_view_ownership_undeclared"):
        extract_self_view.objects(persona)


def test_background_store_yields_pa_only_without_a_call(
    persona: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rewrite_canon(persona, CANON_PAPERS_BACKGROUND)
    items = extract_self_view.objects(persona)
    assert [item["owned"] for item in items] == [True, False]
    # The paper never reaches the model: not in a cluster, not in the index.
    groups = extract_self_view.clusters(persona)
    assert [item["object"] for _, group in groups for item in group] == [DOC_PATH]
    assert PAPER["paper_id"] not in extract_self_view.object_index(persona)

    calls: list[list[str]] = []

    def fake_call(*, system: str, user: str, model: str, **kwargs: object) -> tuple[str, float]:
        _, group = extract_self_view.clusters(persona)[0]
        calls.append([item["object"] for item in group])
        entry = deepcopy(_document(persona)["entries"][0])
        return json.dumps({"entries": [entry]}), 0.0

    monkeypatch.setattr(extract_self_view, "_call_openrouter", fake_call)
    monkeypatch.setattr(extract_self_view, "PROMPT_PATH", extract_self_view.canon_path(persona))
    monkeypatch.setattr("sys.argv", ["extract", "--persona", persona, "--cluster"])
    assert extract_self_view.main() == 0

    assert calls == [[DOC_PATH]]
    written = yaml.safe_load(
        extract_self_view.self_view_path(persona).read_text(encoding="utf-8")
    )
    kinds = {entry["object"]: entry["kind"] for entry in written["entries"]}
    assert kinds == {DOC_PATH: "document", PAPER["paper_id"]: "pa_only"}
    assert validate_self_view(written, persona=persona)[0] == []


def test_a_background_object_may_not_be_owned_in_the_file(persona: str) -> None:
    _rewrite_canon(persona, CANON_PAPERS_BACKGROUND)
    data = _document(persona)
    errors, _ = validate_self_view(data, persona=persona)
    assert any("must be pa_only" in error for error in errors)


def test_pa_only_clause_spares_an_export_the_person_acts_on() -> None:
    """An export is pa_only only when nobody opens it (user_c export_log.txt).

    `document_without_self_view_entry` breaks the Outline when a re-extraction
    demotes a file the person opened to `pa_only`, so the narrowing lives in the
    prompt's own wording rather than in a per-object override.
    """
    prompt = " ".join(extract_self_view.PROMPT_PATH.read_text(encoding="utf-8").split())
    assert "log or raw dump that you never open and never act on" in prompt
    assert "Neither is an export or a log you opened and did something about" in prompt
