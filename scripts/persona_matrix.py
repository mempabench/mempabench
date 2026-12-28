"""Single entry point for reading a persona preference matrix in authoring scripts.

`simulator/schemas.py` refuses to build a `PreferenceMatrix` from a file that
carries a top-level `status` (matrices whose settings were removed from the IPaS
taxonomy).  The authoring scripts read the same files as plain YAML, so they need
the same refusal here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from scripts.outline_schema import retired_setting_reason


class InvalidPreferenceMatrix(ValueError):
    """Raised when a persona matrix is marked unusable by its `status` key, or when
    a cell still names a setting the IPaS taxonomy has dropped."""


def load_preference_matrix_yaml(path: str | Path) -> dict[str, Any]:
    """Parse a persona preference matrix, refusing one marked with a `status`."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must parse to a YAML mapping")
    status = data.get("status")
    if status:
        raise InvalidPreferenceMatrix(
            f"{path} is marked status={status!r} and must not be loaded: it holds "
            "settings removed from the IPaS taxonomy. Re-extract the affected cells "
            "under the current settings and drop the status key before using this persona."
        )
    for context, cells in (data.get("matrix") or {}).items():
        for attribute, cell in (cells or {}).items():
            setting = (cell or {}).get("setting") if isinstance(cell, dict) else None
            replacement = retired_setting_reason(attribute, str(setting or ""))
            if replacement is not None:
                raise InvalidPreferenceMatrix(
                    f"{path}: matrix[{context}][{attribute}].setting={setting!r} is not "
                    f"a taxonomy setting any more: {replacement}. Re-extract the cell "
                    "before using this persona."
                )
    return data
