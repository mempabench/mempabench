"""Digests the authoring validators sign accepted drafts and fixture overlays with."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    """The digest scheme `scripts/forced_review_report.py` signs artifacts with:
    sha256 over the file's bytes, hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overlay_sha256(root: Path) -> str:
    r"""One digest over a directory: sha256 of one
    ``"{relative posix path} {file_sha256}\n"`` line per file, sorted by path.

    The same label-and-file-digest scheme
    `scripts/probe_review_report.py::probe_review_input_digest` signs a set of
    drafts with, so a probe's `fixture/` overlay is signed the way its draft is
    and a file added to, removed from or edited inside the overlay moves it.
    """
    root = Path(root)
    lines = sorted(
        f"{path.relative_to(root).as_posix()} {file_sha256(path)}\n"
        for path in root.rglob("*")
        if path.is_file()
    )
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def overlay_sha256_or_none(root: Path) -> str | None:
    """`overlay_sha256` of an overlay that has files, `None` for one that has none.

    No `fixture/` directory and an empty `fixture/` directory are the same
    overlay -- the step faces the world unchanged either way, which is what
    `state_runtime._apply_fixture_overlay` does with both -- so they have to
    sign the same. They did not: git tracks no empty directory, so a digest
    stamped over one (`e3b0c442...`, the sha256 of nothing) is a digest a fresh
    checkout cannot reproduce, and the frozen plan's B24 gate read `None` and
    refused the attach. Both the stamp and the gate go through here.
    """
    root = Path(root)
    if not root.is_dir():
        return None
    if not any(path.is_file() for path in root.rglob("*")):
        return None
    return overlay_sha256(root)
