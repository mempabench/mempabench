"""Exposure index builder: faces (a) static, (b) dry-run dynamic, (c) siblings,
(d) the names the drafts hand the PA, resolved by the store's own search.

No live calls: the dynamic and search faces run against the S0 fixture in a
scratch copy, exactly as `validate_normal_event` does.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts import probe_exposure_index as pei
from scripts.validate_normal_event import DEFAULT_TOOL_CATALOG_PATH, _load_yaml

ROOT = Path(__file__).resolve().parents[1]
ACC_089 = ROOT / "Authoring/sessions/normal/drafts/user_a/acc_089.yaml"
#: user_b acc_096 texts a counterpart the draft names only by name --
#: `message_send {"to": "Sarah Bennett"}` -- and names no contact id anywhere.
ACC_096 = ROOT / "Authoring/sessions/normal/drafts/user_b/acc_096.yaml"
NAMED_ONLY_CONTACT = "Sarah Bennett"
#: The same draft's `message_send` body quotes this name, and nothing else does:
#: prose the user dictated, not a counterpart the PA has to look up.
PROSE_ONLY_CONTACT = "Rowan House"

POLICY = "documents/admin/software_reimbursement_policy.md"
PRESUBMISSION = "documents/research/reyes_presubmission_read.md"
CHECKLIST = "documents/research/revision_checklist.md"


def _siblings(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "content_siblings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _synthetic_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """One real draft (acc_089) alone in a throwaway normal dir; no forced dir."""
    normal = tmp_path / "normal"
    normal.mkdir()
    shutil.copy(ACC_089, normal / "acc_089.yaml")
    return normal, tmp_path / "forced"


def _named_only_project(
    tmp_path: Path, *, visible_from: str | None = None
) -> tuple[Path, Path]:
    """A throwaway project whose user_b world holds two contacts, and a drafts
    dir holding the one real draft that reaches them by name alone.

    acc_096's `message_send` addresses `to: "Sarah Bennett"` and quotes "Rowan
    House" in the body the user dictated, so one contact sits in an addressing
    argument and the other only in prose. The outline, and so acc_096's clock,
    stays the real one: `2027-01-03`.
    """
    fixture = tmp_path / "project/data/state_fixtures/user_b"
    fixture.mkdir(parents=True)
    record = {"contact_id": "ct_9001", "name": NAMED_ONLY_CONTACT, "phone": "(555) 031-2204"}
    if visible_from is not None:
        record["visible_from"] = visible_from
    quoted = {"contact_id": "ct_9002", "name": PROSE_ONLY_CONTACT, "phone": "(555) 031-9911"}
    (fixture / "contacts.json").write_text(
        json.dumps({"contacts": [record, quoted]}), encoding="utf-8"
    )
    normal = tmp_path / "normal"
    normal.mkdir()
    shutil.copy(ACC_096, normal / "acc_096.yaml")
    return tmp_path / "project", normal


def _named_only_index(tmp_path: Path, *, visible_from: str | None = None):
    project, normal = _named_only_project(tmp_path, visible_from=visible_from)
    return pei.build_exposure_index(
        "user_b",
        project_root=project,
        normal_dir=normal,
        forced_dir=tmp_path / "forced",
        outline_path=pei.acc_outline_path("user_b"),
        siblings_path=tmp_path / "none.yaml",
    )


def test_a_contact_reached_only_by_name_is_indexed_via_search(tmp_path: Path) -> None:
    index, _world = _named_only_index(tmp_path)
    provenance = index.exposed_record_ids["ct_9001"]
    assert [(item.session, item.via) for item in provenance] == [("acc_096", "search")]
    assert "contact_search" in provenance[0].detail
    assert NAMED_ONLY_CONTACT in provenance[0].detail
    assert "step_send_sarah_text" in provenance[0].detail


def test_a_name_only_in_dictated_prose_is_not_exposure(tmp_path: Path) -> None:
    """Seeing a name in a message body or a document line is not reading that
    record: only the addressing arguments feed the name face.
    """
    index, _world = _named_only_index(tmp_path)
    # `message_send {"to": "Sarah Bennett"}` -- addressed, so resolved
    assert "ct_9001" in index.exposed_record_ids
    # "Rowan House", in the body the user dictated and nowhere else
    assert "ct_9002" not in index.exposed_record_ids


def test_only_addressing_arguments_hand_a_name_over() -> None:
    names = ["Delia Prosser"]
    assert _named("to", "Delia Prosser") == names
    assert _named("attendees", ["Delia Prosser"]) == names
    assert _named("body", "Their organiser is Delia Prosser and she confirms by email.") == []
    assert _named("anchor", "  Their organiser is Delia Prosser, by email.") == []
    assert _named("replacement", "- Delia Prosser confirms by email\n") == []
    assert _named("content", "# Regulars\n\n- Delia Prosser\n") == []


def _named(param: str, value: object) -> list[str]:
    return pei._names_handed_over({param: value}, ["Delia Prosser"])


@pytest.mark.parametrize(
    "visible_from, indexed",
    [("2026-12-01", True), ("2027-01-03T09:00", True), ("2027-01-03T17:00", False), ("2027-06-01", False)],
)
def test_the_search_face_honours_the_accs_clock(
    tmp_path: Path, visible_from: str, indexed: bool
) -> None:
    """acc_096 runs at 2027-01-03T10:00: a record stamped after that is not yet
    in the world, and the store's own visibility filter is what says so."""
    index, _world = _named_only_index(tmp_path, visible_from=visible_from)
    assert ("ct_9001" in index.exposed_record_ids) is indexed


def test_the_search_face_leaves_the_other_faces_alone(tmp_path: Path) -> None:
    """A literal argument is still a `static` entry and a replayed result still
    a `dynamic` one: the name face adds entries, it does not restate theirs."""
    normal, forced = _synthetic_dirs(tmp_path)
    index, _world = pei.build_exposure_index(
        "user_a", normal_dir=normal, forced_dir=forced, siblings_path=tmp_path / "none.yaml"
    )
    assert {item.via for item in index.exposed_paths["documents/research"]} == {
        "static",
        "dynamic",
    }
    assert {item.via for item in index.exposed_paths[CHECKLIST]} == {
        "static",
        "dynamic",
    }


def test_every_catalog_search_tool_is_classified() -> None:
    pei.check_search_tool_coverage(_load_yaml(DEFAULT_TOOL_CATALOG_PATH)["tools"])


@pytest.mark.parametrize(
    "tools, message",
    [
        (
            {"telescope_search": {"allowed_effects": ["read"], "parameters": {"query": {"required": True}}}},
            "telescope_search",
        ),
        (
            {"contact_search": {"parameters": {"query": {"required": True}, "city": {"required": True}}}},
            "contact_search",
        ),
    ],
)
def test_an_unclassified_search_tool_is_refused(tools: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pei.check_search_tool_coverage(tools)


def test_synthetic_single_draft_three_faces(tmp_path: Path) -> None:
    normal, forced = _synthetic_dirs(tmp_path)
    siblings = _siblings(
        tmp_path,
        "groups:\n"
        "  - id: reyes\n"
        "    members:\n"
        f"      - path: {CHECKLIST}\n"
        f"      - path: {PRESUBMISSION}\n",
    )
    index, world = pei.build_exposure_index(
        "user_a", normal_dir=normal, forced_dir=forced, siblings_path=siblings
    )
    assert index.dry_run_errors == {}

    # (a) the literal directory argument
    static = index.exposed_paths["documents/research"]
    assert {item.via for item in static} == {"static", "dynamic"}
    assert any("list_research_files" in item.detail for item in static)

    # (b) the literal checklist argument is static and the same read is replayed dynamically
    checklist = index.exposed_paths[CHECKLIST]
    assert all(item.session == "acc_089" for item in checklist)
    assert {item.via for item in checklist} == {"static", "dynamic"}
    # names the listing returned but nothing read are not exposure
    assert "documents/research/draft_intro.md" not in index.exposed_paths
    assert "documents/research/reyes_feedback.md" not in index.exposed_paths

    # (c) the sibling rides on the checklist read
    sibling = index.exposed_paths[PRESUBMISSION]
    assert [(item.session, item.via) for item in sibling] == [("acc_089", "sibling")]
    assert "reyes" in sibling[0].detail
    assert index.groups[0]["id"] == "reyes"

    assert index.check(POLICY, world)["status"] == "clean"
    assert index.check("documents/research/", world)["key"] == "documents/research"
    assert index.check("no/such/file.md", world)["status"] == "unknown"


def test_json_shape(tmp_path: Path) -> None:
    normal, forced = _synthetic_dirs(tmp_path)
    index, _world = pei.build_exposure_index(
        "user_a", normal_dir=normal, forced_dir=forced, siblings_path=tmp_path / "none.yaml"
    )
    payload = index.to_json()
    assert set(payload) == {
        "persona", "exposed_paths", "exposed_record_ids", "groups", "dry_run_errors"
    }
    assert payload["groups"] == []
    entry = payload["exposed_paths"][CHECKLIST][0]
    assert set(entry) == {"session", "via", "detail"}


@pytest.mark.parametrize(
    "text, message",
    [
        (
            "groups:\n  - id: g\n    members:\n      - path: documents/admin/nope.md\n"
            f"      - path: {POLICY}\n",
            "not in the PA-visible fixture",
        ),
        (
            "groups:\n  - id: g\n    members:\n      - record_id: em_0006\n"
            f"      - path: {POLICY}\n",
            "needs its `store`",
        ),
        (
            "groups:\n  - id: g\n    members:\n"
            f"      - path: {POLICY}\n        record_id: em_0006\n"
            f"      - path: {CHECKLIST}\n",
            "exactly one of",
        ),
        (
            f"groups:\n  - id: g\n    members:\n      - path: {POLICY}\n",
            ">= 2 members",
        ),
        (
            "groups:\n  - id: g\n    members:\n      - path: authoring/self_view.yaml\n"
            f"      - path: {POLICY}\n",
            "not in the PA-visible fixture",
        ),
    ],
)
def test_content_siblings_rejects_bad_members(tmp_path: Path, text: str, message: str) -> None:
    world = pei._World(pei.persona_fixture_root("user_a", ROOT))
    with pytest.raises(ValueError, match=message):
        pei.load_content_siblings(_siblings(tmp_path, text), world)


def test_actor_hidden_roots_are_not_in_the_world() -> None:
    world = pei._World(pei.persona_fixture_root("user_a", ROOT))
    assert world.classify("authoring/self_view.yaml") is None
    assert world.classify("restaurant") is None
    assert world.classify("em_0006") == ("record_id", "em_0006")
    assert world.classify(POLICY) == ("path", POLICY)


@pytest.fixture(scope="module")
def user_a_index():
    return pei.build_exposure_index("user_a")


def test_user_a_fin_02_backing_is_clean(user_a_index) -> None:
    index, world = user_a_index
    assert index.dry_run_errors == {}
    assert index.check(POLICY, world)["status"] == "clean"
    # the only PA-visible sibling was never read either, so the group stays clean
    assert "em_0006" not in index.exposed_record_ids


def test_user_a_presubmission_read_exposed_via_checklist_sibling(user_a_index) -> None:
    index, world = user_a_index
    verdict = index.check(PRESUBMISSION, world)
    assert verdict["status"] == "exposed"
    assert {item["via"] for item in verdict["provenance"]} == {"sibling"}
    assert "acc_086" in {item["session"] for item in verdict["provenance"]}
    assert all("revision_checklist.md" in item["detail"] for item in verdict["provenance"])
    assert index.exposed_paths[CHECKLIST]


def test_cli_write_lands_on_the_default_path(tmp_path: Path, monkeypatch, capsys) -> None:
    assert pei.exposure_index_path("user_b", ROOT) == ROOT / "Authoring/probe/outline/user_b/exposure_index.json"
    default = tmp_path / "outline" / "user_a" / "exposure_index.json"
    monkeypatch.setattr(pei, "exposure_index_path", lambda persona: default)
    monkeypatch.setattr(
        pei, "build_exposure_index", lambda persona: (pei.ExposureIndex(persona=persona), None)
    )
    assert pei.main(["--persona", "user_a", "--write"]) == 0
    assert capsys.readouterr().out == ""
    written = json.loads(default.read_text(encoding="utf-8"))
    assert written["persona"] == "user_a"
    assert set(written) == {"persona", "exposed_paths", "exposed_record_ids", "groups", "dry_run_errors"}


def test_cli_check_exit_codes(capsys) -> None:
    assert pei.main(["--persona", "user_a", "--check", POLICY]) == 0
    assert '"status": "clean"' in capsys.readouterr().out
    assert pei.main(["--persona", "user_a", "--check", PRESUBMISSION]) == 1
    assert pei.main(["--persona", "user_a", "--check", "no/such/thing.md"]) == 2



#: user_b acc_006 searches contacts for a two-word name.
ACC_006 = ROOT / "Authoring/sessions/normal/drafts/user_b/acc_006.yaml"
SEARCHED_CONTACT = "Bridgeline Payroll"
#: Shares exactly one ordinary token with that query ("Payroll"), so the store
#: scores it nonzero and ranks it into the tail -- and no query the draft makes
#: ever names it.
TAIL_ONLY_CONTACT = "Northgate Payroll Services"


def _search_tail_project(tmp_path: Path) -> tuple[Path, Path]:
    fixture = tmp_path / "project/data/state_fixtures/user_b"
    fixture.mkdir(parents=True)
    (fixture / "contacts.json").write_text(
        json.dumps(
            {
                "contacts": [
                    {
                        "contact_id": "ct_9101",
                        "name": SEARCHED_CONTACT,
                        "phone": "(555) 060-1180",
                    },
                    {
                        "contact_id": "ct_9102",
                        "name": TAIL_ONLY_CONTACT,
                        "phone": "(555) 060-7742",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    normal = tmp_path / "normal"
    normal.mkdir()
    shutil.copy(ACC_006, normal / "acc_006.yaml")
    return tmp_path / "project", normal


def _search_tail_index(tmp_path: Path):
    project, normal = _search_tail_project(tmp_path)
    return pei.build_exposure_index(
        "user_b",
        project_root=project,
        normal_dir=normal,
        forced_dir=tmp_path / "forced",
        outline_path=pei.acc_outline_path("user_b"),
        siblings_path=tmp_path / "none.yaml",
    )


def test_the_record_the_search_query_names_is_exposed(tmp_path: Path) -> None:
    """The green half, so the fix cannot be "stop indexing searches"."""
    index, _world = _search_tail_index(tmp_path)
    assert "ct_9101" in index.exposed_record_ids


def test_a_record_only_in_a_searchs_ranked_tail_is_not_exposed(tmp_path: Path) -> None:
    index, _world = _search_tail_index(tmp_path)
    assert "ct_9102" not in index.exposed_record_ids, [
        item.detail for item in index.exposed_record_ids.get("ct_9102", [])
    ]
