#!/usr/bin/env python3
"""The benchmark arc window and the date scan both validators run over prose.

Draft-side (`validate_normal_event`) and Outline-side (`validate_outline`) must
flag the same dates; the helper lives here so neither imports the other.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

ARC_DATE_RANGE = (date(2026, 9, 1), date(2027, 2, 28))
_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")


def _out_of_arc_dates(value: Any, path: str = "") -> list[str]:
    """Flag calendar dates outside the benchmark arc (Sept 2026 – Feb 2027)."""
    if isinstance(value, str):
        errors = []
        for match in _ISO_DATE_RE.finditer(value):
            try:
                found = date(int(match[1]), int(match[2]), int(match[3]))
            except ValueError:
                errors.append(f"{path}: invalid calendar date {match[0]!r}")
                continue
            if not (ARC_DATE_RANGE[0] <= found <= ARC_DATE_RANGE[1]):
                errors.append(
                    f"{path}: date {match[0]!r} is outside the benchmark arc "
                    f"{ARC_DATE_RANGE[0]}..{ARC_DATE_RANGE[1]}"
                )
        return errors
    if isinstance(value, dict):
        return [
            item
            for key, child in value.items()
            for item in _out_of_arc_dates(child, f"{path}.{key}" if path else str(key))
        ]
    if isinstance(value, list):
        return [
            item
            for index, child in enumerate(value)
            for item in _out_of_arc_dates(child, f"{path}[{index}]")
        ]
    return []
