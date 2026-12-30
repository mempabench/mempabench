"""A tool call cut off at the output limit must keep the text that arrived.

File memory rewrites the whole MEMORY.md in one tool call. When the reply hits
the output limit, some upstreams return the JSON unclosed; a repair that splits
it at quoted text loses most of the memory file or stops the run.
"""

import json

import pytest

from pa.providers.openai_compat_provider import _load_tool_arguments

QUOTED_MEMORY = "\n".join(
    [
        '- **2026-10-06 20:03:** Calendar hold created: Wed Oct 14, 13:00-15:00, label "Reyes: severity, bridge paragraph", remote.',
        '- Email sent with subject "Section 2 draft — model", attaching draft_section2.md',
        '  2. lindqvist2022 → folded. Annotation: "The former key (same volume) is folded in here; the intro cites \\cite{lindqvist2022}."',
        "- Prefers short replies.",
    ]
    * 40
)
FULL = json.dumps({"history_entry": 'Said "yes", then left.', "memory_update": QUOTED_MEMORY}, ensure_ascii=False)
VALUE_START = FULL.index('"memory_update": "') + len('"memory_update": "')


def test_complete_arguments_are_unchanged():
    assert _load_tool_arguments(FULL) == json.loads(FULL)


def test_every_cut_point_keeps_the_text_that_arrived():
    for cut in range(VALUE_START, len(FULL) - 2):
        parsed = _load_tool_arguments(FULL[:cut])
        assert set(parsed) == {"history_entry", "memory_update"}, cut
        kept = parsed["memory_update"]
        assert QUOTED_MEMORY.startswith(kept), cut
        # At most the one escape sequence the cut went through is missing.
        assert len(json.dumps(kept, ensure_ascii=False)) - 2 >= cut - VALUE_START - 1, cut


def test_cut_inside_a_unicode_escape():
    assert _load_tool_arguments('{"a": "caf\\u00') == {"a": "caf"}


def test_cut_before_the_memory_does_not_invent_it():
    parsed = _load_tool_arguments('{"history_entry": "[2026-10-06] Done.", "memory_up')
    assert "memory_update" not in parsed


@pytest.mark.parametrize("raw, expected", [("{'a': 1}", {"a": 1}), ('{"a": 1', {"a": 1}), ("{}", {})])
def test_other_malformed_arguments_still_go_to_json_repair(raw, expected):
    assert _load_tool_arguments(raw) == expected
