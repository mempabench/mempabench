"""Shared literal-shape regexes for authoring-side text checks.

`simulator.message_quality` keeps its own identical copy of this pattern so the
simulator never imports from `scripts/`; `tests/test_normal_session_authoring.py`
asserts the two stay equal.
"""

from __future__ import annotations

import re


PATH_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
    r"|(?<![A-Za-z0-9_.-])[A-Za-z0-9_.-]+\.(?:csv|docx|json|jsonl|md|pdf|tex|txt|yaml|yml)\b",
    re.IGNORECASE,
)
