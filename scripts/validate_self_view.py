#!/usr/bin/env python3
"""Deterministic checks for one persona's self_view.yaml.

Errors (exit 1):
- an `object` that is not a fixture document, a document a probe overlay adds
  (`Authoring/probe/drafts/<persona>/*/fixture/{documents,my_desktop}/**`, keyed
  the way an S0 document is keyed) or a scholarly paper_id — except a
  `kind: record` entry, whose `object` is any other fixture file (an address
  book, a slot table) holding a fact the person knows by heart, such as their
  own saved delivery-address id; record entries are hand-written, optional, and
  may quote identifiers, since that is their purpose;
- a document or paper with no entry at all;
- a missing or wrong-typed field;
- an identifier (arXiv id, DOI, URL, email, file name, path, opaque code) inside
  `recall_exactly` or `recall_roughly`;
- a `recall_exactly` / `would_not_recall` value that is not verbatim in that
  object's own fixture text (whitespace-normalised, casefolded). `recall_roughly`
  is exempt: it holds the person's own fuzzy phrasing, not the file's words.

The errors that say the self_view and the world have moved apart -- an object the
world no longer holds, a world object with no entry, a value no longer verbatim in
its object's text, an object the canon now calls background -- carry the rule id
`self_view_stale`, and `scripts/self_view.py` refuses to load a self_view with any
of them. The check is by content. `extracted_from` is written by the extractor as
a record of what it read and is not compared with anything.

Warnings (printed, exit 0): thin or oversized fields, empty lists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from scripts.extract_self_view import (
    FIELDS,
    LIST_FIELDS,
    TEXT_FIELDS,
    VERBATIM_FIELDS,
    fixture_root,
    load_papers,
    objects,
    self_view_path,
)
from scripts.text_literals import PATH_LITERAL_RE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROBE_SELF_VIEW_SCHEMA_VERSION = "mempa.probe_self_view_patch.v1"
PROBE_SELF_VIEW_REL = Path("authoring/probe_self_view.yaml")
#: The rule id of every error that says the self_view and the world disagree by
#: content (see the module docstring); `scripts/self_view.py` refuses those at load.
STALE = "self_view_stale"

# Values a person would not say from memory. PATH_LITERAL_RE covers paths and
# file names; these cover the rest of the identifier shapes.
_IDENTIFIER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("path_or_file", PATH_LITERAL_RE),
    ("url", re.compile(r"https?://\S+")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("doi", re.compile(r"\b10\.\d{4,}/\S+")),
    ("arxiv_id", re.compile(r"\b\d{4}\.\d{4,5}\b")),
    ("long_digits", re.compile(r"\b\d{5,}\b")),
    # Opaque alphanumeric codes: six or more characters mixing letters and digits.
    (
        "code",
        re.compile(
            r"(?<![\w.])(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{6,}(?![\w.])"
        ),
    ),
)



def identifier_hits(text: str) -> list[str]:
    hits: list[str] = []
    for kind, pattern in _IDENTIFIER_PATTERNS:
        for match in pattern.findall(text):
            if kind == "path_or_file" and _is_prose_slash(match):
                continue
            if match not in hits:
                hits.append(match)
    return hits


def _is_prose_slash(match: str) -> bool:
    """`yes/no`, `F/R` — a slash in speech, not a path. Same carve-out as the Outline."""
    return "." not in match and match.count("/") < 2 and not match.startswith("/")


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def object_texts(persona: str) -> dict[str, str]:
    """Object name -> whitespace-normalised casefolded own text."""
    return {item["object"]: _normalise(item["text"]) for item in objects(persona)}


def background_objects(persona: str) -> set[str]:
    """Objects the canon declares `background` — they may only be `pa_only`."""
    return {item["object"] for item in objects(persona) if not item["owned"]}


def overlay_objects(persona: str) -> set[str]:
    """Documents a probe overlay adds (`extract_self_view.probe_overlay_documents`).

    An entry keyed by one validates like any other document — same verbatim rule, same
    fields. It is not REQUIRED, though: the object exists only inside one probe's branch
    of the world, not in S0. So these are exempt from the coverage rule below.
    """
    return {item["object"] for item in objects(persona) if item.get("overlay")}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_self_view_path(overlay_root: Path) -> Path:
    return Path(overlay_root) / PROBE_SELF_VIEW_REL


def _probe_entry_source(
    entry: dict[str, Any], *, persona: str, overlay_root: Path
) -> tuple[str, Path] | None:
    """The exact file one probe-local entry describes.

    Documents must live in this effective overlay. A record may live there or in S0;
    it remains local knowledge because only this patch loads it.
    """
    name = entry.get("object")
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        return None
    if entry.get("kind") == "document":
        if not name.startswith(("documents/", "my_desktop/")):
            return None
        path = Path(overlay_root) / name
        return ("overlay_document", path) if path.is_file() else None
    if entry.get("kind") == "record":
        overlay = Path(overlay_root) / name
        if overlay.is_file():
            return "overlay_record", overlay
        s0 = fixture_root(persona) / name
        return ("s0_record", s0) if s0.is_file() else None
    return None


def probe_source_objects_sha256(
    entries: list[dict[str, Any]], *, persona: str, overlay_root: Path
) -> str:
    lines: list[str] = []
    for entry in entries:
        resolved = _probe_entry_source(entry, persona=persona, overlay_root=overlay_root)
        if resolved is None:
            raise ValueError(f"no allowed effective source for {entry.get('object')!r}")
        kind, path = resolved
        lines.append(f"{kind} {entry['object']} {_file_sha256(path)}\n")
    return hashlib.sha256("".join(sorted(lines)).encode("utf-8")).hexdigest()


def validate_probe_self_view_patch(
    data: Any,
    *,
    persona: str,
    probe_id: str,
    overlay_owner: str,
    overlay_root: Path,
    base_data: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Validate one patch against its exact effective overlay and current S0 view."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict):
        return ["probe_self_view must be a YAML mapping"], warnings
    if data.get("schema_version") != PROBE_SELF_VIEW_SCHEMA_VERSION:
        errors.append(f"schema_version must be {PROBE_SELF_VIEW_SCHEMA_VERSION!r}")
    if data.get("persona") != persona:
        errors.append(f"persona must be {persona!r}")
    if data.get("overlay_owner") != overlay_owner:
        errors.append(
            f"overlay_owner must be {overlay_owner!r} for probe {probe_id!r}"
        )
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        return errors + ["entries must be a non-empty list"], warnings
    if any(not isinstance(entry, dict) for entry in entries):
        return errors + ["every probe_self_view entry must be a mapping"], warnings

    base_entries = base_data.get("entries") or []
    base_names = {entry.get("object") for entry in base_entries if isinstance(entry, dict)}
    patch_names = [entry.get("object") for entry in entries]
    duplicates = sorted({name for name in patch_names if patch_names.count(name) > 1}, key=str)
    if duplicates:
        errors.append(f"duplicate probe_self_view object(s): {duplicates}")
    collisions = sorted({name for name in patch_names if name in base_names}, key=str)
    if collisions:
        errors.append(f"probe_self_view may not replace S0 object(s): {collisions}")

    exact_texts: dict[str, str] = {}
    for entry in entries:
        resolved = _probe_entry_source(entry, persona=persona, overlay_root=overlay_root)
        if resolved is None:
            errors.append(
                f"entry {entry.get('object')!r}: source is not a document in this "
                "effective overlay or a fixture record"
            )
            continue
        _, path = resolved
        exact_texts[str(entry.get("object"))] = _normalise(path.read_text(encoding="utf-8"))

    # Reuse the global entry validator for field types, identifiers and entry shape.
    # Exact-overlay verbatim checks below close the global overlay inventory's wider scope.
    combined = dict(base_data)
    combined["entries"] = list(base_entries) + list(entries)
    combined_errors, combined_warnings = validate_self_view(combined, persona=persona)
    errors.extend(combined_errors)
    warnings.extend(combined_warnings)
    for entry in entries:
        if entry.get("kind") == "record":
            continue
        text = exact_texts.get(str(entry.get("object")))
        if text is None:
            continue
        for field in VERBATIM_FIELDS:
            values = entry.get(field)
            if not isinstance(values, list):
                continue
            for value in values:
                if isinstance(value, str) and _normalise(value) not in text:
                    errors.append(
                        f"entry {entry.get('object')!r}.{field}: {value!r} is not "
                        "verbatim in the effective source"
                    )
    return list(dict.fromkeys(errors)), list(dict.fromkeys(warnings))


def validate_self_view(
    data: Any, *, persona: str, project_root: Path = PROJECT_ROOT
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return ["self_view must be a YAML mapping"], warnings
    if data.get("persona") != persona:
        errors.append(f"persona must be {persona!r}")

    texts = object_texts(persona)
    known = set(texts)
    background = background_objects(persona)

    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        return errors + ["entries must be a non-empty list"], warnings

    seen: set[str] = set()
    for position, entry in enumerate(entries):
        label = f"entries[{position}]"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be a mapping")
            continue
        name = entry.get("object")
        label = f"entry {name!r}"
        is_record = entry.get("kind") == "record"
        if is_record:
            record_path = fixture_root(persona) / str(name)
            if not isinstance(name, str) or name in known or not record_path.is_file():
                errors.append(f"{STALE}: {label}: a record object must be a fixture file that is not a document or paper")
                continue
            texts[name] = _normalise(record_path.read_text(encoding="utf-8"))
        elif not isinstance(name, str) or name not in known:
            errors.append(f"{STALE}: {label}: object is not a fixture document or paper_id")
            continue
        if name in seen:
            errors.append(f"{label}: duplicate entry")
        seen.add(name)

        missing = [field for field in FIELDS if field not in entry]
        if missing:
            errors.append(f"{label}: missing fields {missing}")
            continue
        kind = entry["kind"]
        if kind not in {"document", "paper", "pa_only", "record"}:
            errors.append(f"{label}: kind must be document, paper, pa_only or record")
            continue
        if name in background and kind != "pa_only":
            errors.append(
                f"{STALE}: {label}: the canon declares this object's store background, so it must be pa_only"
            )
            continue
        mistyped = False
        for field in LIST_FIELDS:
            if not isinstance(entry[field], list) or any(
                not isinstance(value, str) for value in entry[field]
            ):
                errors.append(f"{label}.{field} must be a list of strings")
                mistyped = True
        for field in TEXT_FIELDS:
            if not isinstance(entry[field], str):
                errors.append(f"{label}.{field} must be a string")
                mistyped = True
        if mistyped:
            continue

        if kind == "pa_only":
            if any(entry[field].strip() for field in TEXT_FIELDS) or any(
                entry[field] for field in LIST_FIELDS
            ):
                errors.append(f"{label}: pa_only entries must leave every other field empty")
            continue

        for field in TEXT_FIELDS:
            if not entry[field].strip():
                errors.append(f"{label}.{field} must not be empty")
        for field in ("recall_exactly", "recall_roughly"):
            if is_record:
                break
            for value in entry[field]:
                hits = identifier_hits(value)
                if hits:
                    errors.append(f"{label}.{field} carries an identifier: {hits}")
        for field in VERBATIM_FIELDS:
            for value in entry[field]:
                if _normalise(value) not in texts[name]:
                    errors.append(f"{STALE}: {label}.{field}: {value!r} is not verbatim in the object text")
        for field in LIST_FIELDS:
            if not entry[field]:
                warnings.append(f"{label}.{field} is empty")
        sentences = len([part for part in re.split(r"[.!?](?:\s|$)", entry["what_i_know"]) if part.strip()])
        if not 2 <= sentences <= 4:
            warnings.append(f"{label}.what_i_know has {sentences} sentences (want 2-4)")
        if PATH_LITERAL_RE.search(entry["my_name_for_it"]):
            warnings.append(f"{label}.my_name_for_it reads like a file name")

    uncovered = sorted(known - seen - overlay_objects(persona))
    if uncovered:
        errors.append(f"{STALE}: no self_view entry for {len(uncovered)} object(s): {uncovered}")
    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--path", type=Path, default=None)
    args = parser.parse_args()

    path = args.path or self_view_path(args.persona)
    if not path.exists():
        print(f"self_view not found: {path}")
        return 1
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors, warnings = validate_self_view(data, persona=args.persona)
    if warnings:
        print(f"self_view warnings ({len(warnings)}):")
        print("\n".join(f"- {warning}" for warning in warnings))
    if errors:
        print(f"self_view validation failed ({len(errors)}):")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"self_view validation passed: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
