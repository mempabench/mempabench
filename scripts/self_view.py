#!/usr/bin/env python3
"""Read one persona's self_view: what the person themselves knows about each thing.

`validate_self_view` owns every check, including `self_view_stale`, the
content comparison with the world; this module only loads the file, refuses a
stale one, and slices it for the outline and session generators.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from scripts.extract_self_view import self_view_path
from scripts.validate_self_view import (
    STALE,
    probe_self_view_path,
    validate_probe_self_view_patch,
    validate_self_view,
)


class SelfViewStale(RuntimeError):
    """The self_view and the world disagree by content (`self_view_stale`)."""


class EffectiveSelfViewError(RuntimeError):
    """A probe-local self-view patch is invalid or stale."""


def load_self_view(persona: str) -> dict[str, Any]:
    path = self_view_path(persona)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors, _ = validate_self_view(data, persona=persona)
    stale = [error for error in errors if error.startswith(STALE)]
    if stale:
        raise SelfViewStale(f"{path}: " + "; ".join(stale))
    return data


def load_effective_self_view(
    persona: str,
    *,
    probe_id: str,
    overlay_owner: str,
    overlay_root: Path,
) -> dict[str, Any]:
    base = load_self_view(persona)
    path = probe_self_view_path(overlay_root)
    if not path.is_file():
        return base
    patch = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors, _ = validate_probe_self_view_patch(
        patch,
        persona=persona,
        probe_id=probe_id,
        overlay_owner=overlay_owner,
        overlay_root=overlay_root,
        base_data=base,
    )
    if errors:
        raise EffectiveSelfViewError(f"{path}: " + "; ".join(errors))
    merged = dict(base)
    merged["entries"] = list(base["entries"]) + list(patch["entries"])
    return merged


def _entries(
    persona: str,
    *,
    probe_id: str | None = None,
    overlay_owner: str | None = None,
    overlay_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Every entry the person actually knows about (`pa_only` files are theirs, not the user's)."""
    effective = (probe_id, overlay_owner, overlay_root)
    if all(value is None for value in effective):
        data = load_self_view(persona)
    elif any(value is None for value in effective):
        raise ValueError("probe_id, overlay_owner and overlay_root must be passed together")
    else:
        data = load_effective_self_view(
            persona,
            probe_id=str(probe_id),
            overlay_owner=str(overlay_owner),
            overlay_root=Path(overlay_root),
        )
    return [
        entry
        for entry in data["entries"]
        if entry.get("kind") != "pa_only"
    ]


def self_view_entries_for(
    persona: str,
    documents: list[str],
    *,
    probe_id: str | None = None,
    overlay_owner: str | None = None,
    overlay_root: Path | None = None,
) -> list[dict[str, Any]]:
    """The full self_view entries for the documents a session binds, in that order."""
    by_object = {
        entry["object"]: entry
        for entry in _entries(
            persona,
            probe_id=probe_id,
            overlay_owner=overlay_owner,
            overlay_root=overlay_root,
        )
    }
    return [by_object[path] for path in documents if path in by_object]


def self_view_names(
    persona: str,
    *,
    probe_id: str | None = None,
    overlay_owner: str | None = None,
    overlay_root: Path | None = None,
) -> list[dict[str, str]]:
    """How the person refers to each thing, and where they think it lives."""
    return [
        {
            "object": entry["object"],
            "my_name_for_it": entry["my_name_for_it"],
            "where_i_think_it_is": entry["where_i_think_it_is"],
        }
        for entry in _entries(
            persona,
            probe_id=probe_id,
            overlay_owner=overlay_owner,
            overlay_root=overlay_root,
        )
    ]


def all_self_view_entries(persona: str) -> list[dict[str, Any]]:
    """Every entry the person knows about, regardless of which files a session binds."""
    return _entries(persona)
