#!/usr/bin/env python3
"""Validate one forced-event transcript without modifying it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.forced_event_schema import (
    ForcedEventTranscript,
    ForcedEventTranscriptLoadError,
    validate_forced_event_transcript,
)
from scripts.generate_forced_event_transcript import check_world_replay
from scripts.generate_normal_session import _load_yaml
from scripts.session_authoring_schema import ForcedEventDraft


def validate_transcript_with_replay(
    path: Path, *, project_root: Path = PROJECT_ROOT
) -> ForcedEventTranscript:
    """Schema and source-binding checks, then a replay of every tool call
    against a scratch copy of the persona's world. Raises
    ForcedEventTranscriptLoadError on any failure."""
    transcript = validate_forced_event_transcript(path, project_root=project_root)
    root = Path(project_root)
    event = transcript.event
    draft = ForcedEventDraft.model_validate(_load_yaml(root / event.source_event_path))
    errors = check_world_replay(
        _load_yaml(path),
        draft,
        outline_path=root / "Authoring/outline/drafts" / event.persona_id / "outline.yaml",
        fixture_root=root / "data/state_fixtures" / event.persona_id,
        project_root=root,
    )
    if errors:
        raise ForcedEventTranscriptLoadError(
            f"Forced-event world replay failed: path={path}\n" + "\n".join(errors)
        )
    return transcript


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a forced-event transcript, its repo sources, and its world replay."
    )
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_transcript_with_replay(
            args.transcript,
            project_root=args.project_root,
        )
    except ForcedEventTranscriptLoadError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
