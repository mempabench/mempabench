"""Canonical locations of authoring artifacts.

The tree is organised by pipeline stage: ``outline``, ``sessions`` (``normal``
and ``forced``), and ``tool_fixture``. Every generator, validator, harness
loader, and skill reads these names from here; nothing else spells the paths.

``*_REL`` values are relative to the project root so tests and the harness can
build the same layout under another root; the bare names are absolute.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTLINE_DRAFTS_REL = Path("Authoring/outline/drafts")
OUTLINE_VALIDATION_REL = Path("Authoring/outline/validation")
OUTLINE_FAILURES_REL = Path("Authoring/outline/generation_failures")

NORMAL_DRAFTS_REL = Path("Authoring/sessions/normal/drafts")
NORMAL_VALIDATION_REL = Path("Authoring/sessions/normal/validation")
FORCED_DRAFTS_REL = Path("Authoring/sessions/forced/drafts")
FORCED_TRANSCRIPTS_REL = Path("Authoring/sessions/forced/transcripts")
FORCED_VALIDATION_REL = Path("Authoring/sessions/forced/validation")
FORCED_TRANSCRIPT_VALIDATION_REL = Path("Authoring/sessions/forced/transcript_validation")
FORCED_TRANSCRIPT_FAILURES_REL = Path("Authoring/sessions/forced/transcript_generation_failures")
SESSION_GENERATION_LOGS_REL = Path("Authoring/sessions/generation_logs")
SESSION_GENERATION_FAILURES_REL = Path("Authoring/sessions/generation_failures")

FIXTURE_DESIGNS_REL = Path("Authoring/tool_fixture/designs")
FIXTURE_VALIDATION_REL = Path("Authoring/tool_fixture/validation")

AUTHORING_REVIEW_REL = Path("Authoring/review/authoring_review.html")

OUTLINE_DRAFTS = PROJECT_ROOT / OUTLINE_DRAFTS_REL
OUTLINE_VALIDATION = PROJECT_ROOT / OUTLINE_VALIDATION_REL
OUTLINE_FAILURES = PROJECT_ROOT / OUTLINE_FAILURES_REL
NORMAL_DRAFTS = PROJECT_ROOT / NORMAL_DRAFTS_REL
NORMAL_VALIDATION = PROJECT_ROOT / NORMAL_VALIDATION_REL
FORCED_DRAFTS = PROJECT_ROOT / FORCED_DRAFTS_REL
FORCED_TRANSCRIPTS = PROJECT_ROOT / FORCED_TRANSCRIPTS_REL
FORCED_VALIDATION = PROJECT_ROOT / FORCED_VALIDATION_REL
FORCED_TRANSCRIPT_VALIDATION = PROJECT_ROOT / FORCED_TRANSCRIPT_VALIDATION_REL
FORCED_TRANSCRIPT_FAILURES = PROJECT_ROOT / FORCED_TRANSCRIPT_FAILURES_REL
SESSION_GENERATION_LOGS = PROJECT_ROOT / SESSION_GENERATION_LOGS_REL
SESSION_GENERATION_FAILURES = PROJECT_ROOT / SESSION_GENERATION_FAILURES_REL
FIXTURE_DESIGNS = PROJECT_ROOT / FIXTURE_DESIGNS_REL
FIXTURE_VALIDATION = PROJECT_ROOT / FIXTURE_VALIDATION_REL
AUTHORING_REVIEW = PROJECT_ROOT / AUTHORING_REVIEW_REL


def outline_path(persona: str) -> Path:
    return OUTLINE_DRAFTS / persona / "outline.yaml"
