#!/usr/bin/env python3
"""Deterministic anonymization checks for one persona bundle (plan step 5a).

Compares the anonymized identity + preference matrix against the named pair they
came from, using the substitution record as the source of truth for what was
replaced.

Errors (exit 1):
- `residual_marker`: a named identifier (character name and its tokens, source
  show, catchphrase, life name, or any record `substitutions[].from` and its
  tokens) still appears anywhere in an anonymized file, comments included;
- `field_mismatch`: a whitelisted field does not hold its expected value, or any
  field outside the whitelist is added, missing, or not verbatim identical to
  the named value;
- `cross_persona_collision`: a replacement name is already used by another
  persona's record;
- `cross_persona_marker`: one of this persona's `substitutions[].from` values
  appears in ANOTHER persona's state fixture tree, or in another persona's
  World Design / Timeline (shared catalogs and cast names are copied
  between personas, so a named marker can ride along into a persona that never
  knew it);
- `invalid_matrix_status`: the named or the anonymized matrix carries a non-empty
  `status` (the matrix is known stale, so it must not be anonymized or shipped);
- `schema`: a file does not parse, or its model refuses to load for a reason
  other than `status`.

Whitelist (allowed to differ from named) — identity: `name` (= label), `source`
(= null), `sources` (absent), `speech_style.catchphrases` (absent), `background`,
`life.*` (free); preferences: `character` (= label), `sources` (absent), `status`
(absent), each cell's `notes` (absent).

`background` is specified to equal `render_background(life)` from
`data/extractor/apply_identity_decisions.py` (plan step 3). While that module or
the `life` block is missing, the equality is skipped and `background` is only
scanned for residual markers; the skip is reported as a warning.

Usage:
    python3 scripts/check_anonymization.py --user user_a
    python3 scripts/check_anonymization.py --user user_a \\
        --anon-identity data/personas/user_a_identity.yaml \\
        --anon-preferences data/personas/user_a_preferences.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from simulator.schemas import PersonaIdentity, PreferenceMatrix, YamlModelLoadError  # noqa: E402
from scripts.preference_operational import AUTHORING_DOCS  # noqa: E402

OUT_ROOT = PROJECT_ROOT / "data/anonymizer/out"
FIXTURE_ROOT = PROJECT_ROOT / "data/state_fixtures"
#: Fixture file suffixes worth scanning (everything else is treated as binary).
FIXTURE_SUFFIXES = (".json", ".jsonl", ".yaml", ".md", ".txt")
#: Authoring docs scanned for the same cross-persona markers.
DOCS_ROOT = AUTHORING_DOCS
DOC_NAME_RE = re.compile(r"User_([A-Za-z])_(?:World_Design|Timeline)\.md")

#: Identity key paths allowed to differ from the named file (with their subtrees).
IDENTITY_WHITELIST = ("name", "source", "sources", "speech_style.catchphrases", "background", "life")
#: Preference key paths allowed to differ from the named file (with their subtrees).
PREFERENCE_WHITELIST = ("character", "sources", "status")
_CELL_NOTES = re.compile(r"matrix\.[^.]+\.[^.]+\.notes")
#: Shortest word from a multi-word marker still worth scanning for on its own.
MIN_TOKEN_LEN = 4


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _error(item: str, path: Path, detail: str) -> dict[str, str]:
    return {"item": item, "path": _rel(path), "detail": detail}


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Key path -> value. Recurses into mappings only; lists are leaves."""
    if isinstance(value, dict):
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def _under(key: str, whitelist: tuple[str, ...]) -> bool:
    """True if `key` is a whitelisted path or sits inside a whitelisted subtree."""
    return any(key == allowed or key.startswith(f"{allowed}.") for allowed in whitelist)


def _tokens(value: str) -> list[str]:
    # Proper-noun tokens only: a phrase substitution such as "apartment across
    # the hall from Morgan" contributes "Morgan", not "across" or "hall".
    return [
        part for part in re.split(r"[^A-Za-z0-9]+", value)
        if len(part) >= MIN_TOKEN_LEN and part[0].isupper()
    ]


def markers(named_identity: dict[str, Any] | None, record: dict[str, Any]) -> list[str]:
    """Strings that must not survive anywhere in an anonymized file."""
    found: list[str] = []
    identity = named_identity or {}
    name = identity.get("name")
    if isinstance(name, str):
        found.append(name)
        found.extend(_tokens(name))
    source = identity.get("source")
    if isinstance(source, str):
        found.append(source)
    speech = identity.get("speech_style") or {}
    found.extend(str(phrase) for phrase in speech.get("catchphrases") or [])
    life = identity.get("life") or {}
    for relationship in life.get("relationships") or []:
        name = relationship.get("name") if isinstance(relationship, dict) else None
        if name and str(name)[0].isupper():  # "father" is a role, not a name
            found.append(str(name))
    for block, key in (("occupation", "workplace"), ("living", "place")):
        value = (life.get(block) or {}).get(key)
        if value:
            found.append(str(value))
    for substitution in record.get("substitutions") or []:
        origin = substitution.get("from")
        if isinstance(origin, str):
            found.append(origin)
            found.extend(_tokens(origin))
    seen: dict[str, None] = {}
    for marker in found:
        if marker.strip():
            seen.setdefault(marker.strip(), None)
    return list(seen)


def residual_hits(text: str, needles: list[str]) -> list[tuple[str, int]]:
    """(marker, first line it appears on) for every marker present, case-insensitively.

    A marker matches only as a whole word: "Mom" is not in "momentum" and
    "Vance" is not in "grievances" (both false hits on the user_c run).
    """
    lines = [line.casefold() for line in text.splitlines()]
    hits: list[tuple[str, int]] = []
    for marker in needles:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(marker.casefold()) + r"(?![A-Za-z0-9])"
        )
        for number, line in enumerate(lines, start=1):
            if pattern.search(line):
                hits.append((marker, number))
                break
    return hits


def _load_yaml(path: Path, errors: list[dict[str, str]]) -> dict[str, Any] | None:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        errors.append(_error("schema", path, f"{type(exc).__name__}: {exc}"))
        return None
    if not isinstance(data, dict):
        errors.append(_error("schema", path, f"YAML root must be a mapping, got {type(data).__name__}"))
        return None
    return data


def _compare(
    anon: dict[str, Any],
    named: dict[str, Any],
    *,
    path: Path,
    skip: Any,
    errors: list[dict[str, str]],
) -> None:
    """Every key path outside the whitelist must be present and verbatim identical."""
    anon_flat, named_flat = _flatten(anon), _flatten(named)
    for key in sorted(set(anon_flat) | set(named_flat)):
        if skip(key):
            continue
        if key not in anon_flat:
            errors.append(_error("field_mismatch", path, f"{key} is missing (named has {named_flat[key]!r})"))
        elif key not in named_flat:
            errors.append(_error("field_mismatch", path, f"{key} was added (not in the named file)"))
        elif anon_flat[key] != named_flat[key]:
            errors.append(
                _error(
                    "field_mismatch",
                    path,
                    f"{key} differs from named: {anon_flat[key]!r} != {named_flat[key]!r}",
                )
            )


def _render_background(life: Any) -> str | None:
    """`render_background` from step 3, if that module has been built yet."""
    if not life:
        return None
    try:
        from data.extractor.apply_identity_decisions import render_background
    except ImportError:
        return None
    return render_background(life)


def check_identity(
    anon: dict[str, Any],
    named: dict[str, Any],
    *,
    label: str,
    path: Path,
    errors: list[dict[str, str]],
    warnings: list[str],
) -> None:
    if anon.get("name") != label:
        errors.append(_error("field_mismatch", path, f"name must be the label {label!r}, got {anon.get('name')!r}"))
    if anon.get("source") is not None:
        errors.append(_error("field_mismatch", path, f"source must be null, got {anon['source']!r}"))
    if "sources" in anon:
        errors.append(_error("field_mismatch", path, "sources must not be present in an anonymized identity"))
    if "catchphrases" in (anon.get("speech_style") or {}):
        errors.append(_error("field_mismatch", path, "speech_style.catchphrases must not be present"))

    expected_background = _render_background(anon.get("life"))
    if expected_background is None:
        warnings.append(
            "background == render_background(life) skipped: "
            "no `life` block or data/extractor/apply_identity_decisions.py not built yet"
        )
    elif anon.get("background") != expected_background:
        errors.append(_error("field_mismatch", path, "background is not render_background(life)"))

    _compare(
        anon,
        named,
        path=path,
        skip=lambda key: _under(key, IDENTITY_WHITELIST),
        errors=errors,
    )


def check_preferences(
    anon: dict[str, Any],
    named: dict[str, Any],
    *,
    label: str,
    path: Path,
    errors: list[dict[str, str]],
) -> None:
    if anon.get("character") != label:
        errors.append(
            _error("field_mismatch", path, f"character must be the label {label!r}, got {anon.get('character')!r}")
        )
    if "sources" in anon:
        errors.append(_error("field_mismatch", path, "sources must not be present in an anonymized matrix"))
    if "status" in anon and not anon["status"]:
        # A non-empty status is reported as `invalid_matrix_status` instead.
        errors.append(_error("field_mismatch", path, "status must not be present in an anonymized matrix"))
    for context, cells in (anon.get("matrix") or {}).items():
        for attribute, cell in (cells or {}).items():
            if isinstance(cell, dict) and "notes" in cell:
                errors.append(
                    _error("field_mismatch", path, f"matrix.{context}.{attribute}.notes must not be present")
                )

    _compare(
        anon,
        named,
        path=path,
        skip=lambda key: _under(key, PREFERENCE_WHITELIST) or _CELL_NOTES.fullmatch(key) is not None,
        errors=errors,
    )


def check_collisions(
    record: dict[str, Any], *, user: str, out_root: Path, path: Path, errors: list[dict[str, str]]
) -> None:
    # Places are exempt: every persona lives in the one benchmark town, so a
    # `type: place` substitute is shared by design (user_a and user_b both map
    # their source town to Glenmont, CA). People and institutions still may not.
    mine = {
        str(sub["to"]).casefold(): str(sub["to"])
        for sub in record.get("substitutions") or []
        if sub.get("to") and sub.get("type") != "place"
    }
    for other in sorted(out_root.glob("*/record.yaml")):
        if other.parent.name == user:
            continue
        data = yaml.safe_load(other.read_text(encoding="utf-8")) or {}
        for sub in data.get("substitutions") or []:
            key = str(sub.get("to", "")).casefold()
            if key in mine:
                errors.append(
                    _error(
                        "cross_persona_collision",
                        path,
                        f"replacement {mine[key]!r} is already used by {_rel(other)}",
                    )
                )


def check_fixture_leaks(
    record: dict[str, Any],
    *,
    user: str,
    fixture_root: Path,
    errors: list[dict[str, str]],
) -> None:
    """This persona's `from` values must not appear in any OTHER persona's fixtures."""
    needles = [
        str(sub["from"])
        for sub in record.get("substitutions") or []
        if isinstance(sub.get("from"), str) and sub["from"].strip()
    ]
    if not needles or not fixture_root.is_dir():
        return
    for persona_dir in sorted(p for p in fixture_root.iterdir() if p.is_dir()):
        if persona_dir.name == user:
            continue
        for path in sorted(persona_dir.rglob("*")):
            if not path.is_file() or path.suffix not in FIXTURE_SUFFIXES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for marker, line in residual_hits(text, needles):
                errors.append(
                    _error("cross_persona_marker", path, f"{marker!r} appears on line {line}")
                )


def check_doc_leaks(
    record: dict[str, Any],
    *,
    user: str,
    docs_root: Path,
    errors: list[dict[str, str]],
    warnings: list[str],
) -> None:
    """This persona's `from` values must not appear in any OTHER persona's
    World Design or Timeline (a rename can ride into them as a cast
    name or errand id, where the fixture scan cannot see it)."""
    needles = [
        str(sub["from"])
        for sub in record.get("substitutions") or []
        if isinstance(sub.get("from"), str) and sub["from"].strip()
    ]
    if not needles:
        return
    try:
        paths = sorted(docs_root.iterdir())
    except OSError as exc:
        warnings.append(f"authoring docs unreadable, cross-persona doc scan skipped: {docs_root} ({exc})")
        return
    for path in paths:
        match = DOC_NAME_RE.fullmatch(path.name)
        if match is None or f"user_{match.group(1).lower()}" == user:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for marker, line in residual_hits(text, needles):
            errors.append(
                _error("cross_persona_marker", path, f"{marker!r} appears on line {line}")
            )


def check_bundle(
    *,
    user: str,
    anon_identity: Path,
    anon_preferences: Path,
    record_path: Path,
    out_root: Path = OUT_ROOT,
    fixture_root: Path = FIXTURE_ROOT,
    docs_root: Path = DOCS_ROOT,
) -> tuple[dict[str, Any], list[dict[str, str]], list[str]]:
    """Run every 5a check. Returns (inputs sha map, errors, warnings)."""
    errors: list[dict[str, str]] = []
    warnings: list[str] = []
    inputs: dict[str, str] = {}

    record = _load_yaml(record_path, errors)
    if record is None:
        return inputs, errors, warnings
    label = record.get("user_label")
    named_identity_path = None
    if record.get("named_identity"):
        named_identity_path = PROJECT_ROOT / record["named_identity"]["path"]
    else:
        warnings.append("record has no named_identity: identity field comparison skipped")
    named_preferences_path = PROJECT_ROOT / record["named_preferences"]["path"]

    paths = [anon_identity, anon_preferences, record_path, named_preferences_path]
    if named_identity_path is not None:
        paths.append(named_identity_path)
    for path in paths:
        if path.exists():
            inputs[_rel(path)] = _sha256(path.read_text(encoding="utf-8"))

    anon_identity_raw = _load_yaml(anon_identity, errors)
    anon_preferences_raw = _load_yaml(anon_preferences, errors)
    named_identity_raw = (
        _load_yaml(named_identity_path, errors) if named_identity_path is not None else None
    )
    named_preferences_raw = _load_yaml(named_preferences_path, errors)

    # `status` is checked from the raw yaml so that a status refusal is never
    # reported as a schema failure.
    for raw, path in ((named_preferences_raw, named_preferences_path), (anon_preferences_raw, anon_preferences)):
        if raw is not None and raw.get("status"):
            errors.append(_error("invalid_matrix_status", path, f"status={raw['status']!r}"))

    for raw, path in ((anon_identity_raw, anon_identity), (named_identity_raw, named_identity_path)):
        if raw is not None:
            try:
                PersonaIdentity.from_yaml(path)
            except YamlModelLoadError as exc:
                errors.append(_error("schema", path, str(exc)))
    for raw, path in (
        (anon_preferences_raw, anon_preferences),
        (named_preferences_raw, named_preferences_path),
    ):
        if raw is not None and not raw.get("status"):
            try:
                PreferenceMatrix.from_yaml(path)
            except YamlModelLoadError as exc:
                errors.append(_error("schema", path, str(exc)))

    needles = markers(named_identity_raw, record)
    for path in (anon_identity, anon_preferences):
        if not path.exists():
            continue
        for marker, line in residual_hits(path.read_text(encoding="utf-8"), needles):
            errors.append(_error("residual_marker", path, f"{marker!r} appears on line {line}"))

    if anon_identity_raw is not None and named_identity_raw is not None:
        check_identity(
            anon_identity_raw,
            named_identity_raw,
            label=label,
            path=anon_identity,
            errors=errors,
            warnings=warnings,
        )
    if anon_preferences_raw is not None and named_preferences_raw is not None:
        check_preferences(
            anon_preferences_raw,
            named_preferences_raw,
            label=label,
            path=anon_preferences,
            errors=errors,
        )

    check_collisions(record, user=user, out_root=out_root, path=record_path, errors=errors)
    check_fixture_leaks(record, user=user, fixture_root=fixture_root, errors=errors)
    check_doc_leaks(record, user=user, docs_root=docs_root, errors=errors, warnings=warnings)
    return inputs, errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="persona directory under data/anonymizer/out/")
    parser.add_argument("--anon-identity", type=Path, default=None)
    parser.add_argument("--anon-preferences", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None, help="where check_<id>.json is written")
    args = parser.parse_args()

    user_dir = OUT_ROOT / args.user
    anon_identity = args.anon_identity or user_dir / "identity.yaml"
    anon_preferences = args.anon_preferences or user_dir / "preferences.yaml"
    record_path = user_dir / "record.yaml"
    out_dir = args.out_dir or user_dir

    inputs, errors, warnings = check_bundle(
        user=args.user,
        anon_identity=anon_identity,
        anon_preferences=anon_preferences,
        record_path=record_path,
    )
    label = yaml.safe_load(record_path.read_text(encoding="utf-8")).get("user_label") if record_path.exists() else None

    report = {"user": args.user, "label": label, "inputs": inputs, "errors": errors, "warnings": warnings}
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"check_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"{error['item']}: {error['path']}: {error['detail']}")
    print(f"{args.user}: {len(errors)} error(s), {len(warnings)} warning(s) -> {_rel(report_path)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
