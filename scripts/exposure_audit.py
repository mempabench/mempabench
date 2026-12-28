"""Probe exposure, recorded and never a launch veto (D1).

What the run's own timeline already showed the PA of each probe's world
objects: the compact hits (`probe_exposure_hits`) and, among the content
observations, the two kinds that used to refuse a launch -- a stamped object
read before its `visible_from` (temporal) and an exposed gate/trigger contract
or withheld fact (gate). `exposure_summary` returns them; the entrypoint writes
the summary into `run_info.yaml` at launch and again before the probe batch,
and `probe_exposure_report.json` keeps the full observations of the last scan.
Nothing reads either back.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from scripts.probe_exposure import probe_exposure_hits, probe_exposure_observations
from harness.run_plan import RunPlan

REPORT_NAME = "probe_exposure_report.json"


def _parse_instant(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: source clock required for stamped content")
    text = value.strip()
    try:
        if len(text) == 10:
            return datetime.combine(date.fromisoformat(text), time.min, timezone.utc)
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("timezone required")
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}: invalid ISO date/time {value!r}") from exc


def _walk(value: Any, path: tuple[str, ...] = ()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(item, path + (str(key),))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, path + (str(index),))
    else:
        yield path, value


def _temporal_findings(observation: dict[str, Any]) -> list[dict[str, Any]]:
    stamps = [(path, value) for path, value in _walk(
        observation.get("historical_content_projection")
    ) if path and path[-1] == "visible_from"]
    if not stamps:
        return []
    try:
        source = _parse_instant(observation.get("source_timestamp"), field="source_timestamp")
    except ValueError as exc:
        return [{"kind": "temporal_inconsistency", "error": str(exc)}]
    findings = []
    for path, value in stamps:
        try:
            visible = _parse_instant(value, field=".".join(path))
        except ValueError as exc:
            findings.append({"kind": "temporal_inconsistency", "path": list(path), "error": str(exc)})
            continue
        if source < visible:
            findings.append({
                "kind": "temporal_inconsistency", "path": list(path),
                "source_timestamp": source.isoformat(), "visible_from": visible.isoformat(),
            })
    return findings


_SENSITIVE_TOKENS = frozenset({
    "chosen", "selected", "selection", "confirmed", "confirmation",
    "dictated", "trigger", "triggered", "answer", "gate",
})


def _gate_findings(observation: dict[str, Any]) -> list[dict[str, Any]]:
    """Mechanical gate leaks only; ordinary candidate properties stay report-only."""
    requirement = observation.get("probe_requirement_projection") or {}
    role = observation.get("role")
    direct_contracts = [
        row for row in requirement.get("world_rows") or []
        if isinstance(row, dict)
        and row.get("role") in {"gate", "trigger"}
        and (row.get("gate_kind") or row.get("task_fact"))
    ]
    if direct_contracts:
        return [{
            "kind": "gate_impact", "reason": "explicit gate/trigger contract object was exposed",
            "probe": observation.get("probe"), "role": role,
            "contracts": direct_contracts,
        }]
    findings = []
    withheld = requirement.get("withheld_facts") or {}
    for path, value in _walk(observation.get("historical_content_projection")):
        tokens = {piece.lower() for part in path for piece in part.replace("-", "_").split("_")}
        matched = sorted(tokens & _SENSITIVE_TOKENS)
        if not matched:
            continue
        for fact, spec in withheld.items():
            if value == (spec or {}).get("value"):
                findings.append({
                    "kind": "gate_impact", "reason": "sensitive content field reveals withheld fact",
                    "probe": observation.get("probe"), "content_path": list(path),
                    "withheld_fact": fact,
                })
    return findings


def _completed_steps(plan: RunPlan, run_dir: Path) -> list[str]:
    """Completed mainline only; Probe progress must not rewrite the audit cut."""
    path = run_dir / "ledger.json"
    if not path.is_file():
        return []
    ledger = json.loads(path.read_text(encoding="utf-8"))
    mainline = {
        step.step_id for step in plan.steps
        if step.kind in {"accumulation", "forced_event"} and not step.placeholder
    }
    return sorted(
        step_id for step_id, row in (ledger.get("steps") or {}).items()
        if step_id in mainline
        and isinstance(row, dict) and row.get("status") in {"done", "skipped"}
    )


def exposure_summary(
    plan: RunPlan, run_dir: Path | str, project_root: Path | str
) -> dict[str, Any]:
    """Scan the run's timeline for probe exposure and return what it found.

    Writes the full observations to `<run_dir>/probe_exposure_report.json`
    when the run directory exists. Never raises on a finding.
    """
    run_dir, project_root = Path(run_dir), Path(project_root)
    observations = probe_exposure_observations(plan, run_dir, project_root)
    summary = {
        "completed_steps": _completed_steps(plan, run_dir),
        "hits": probe_exposure_hits(plan, run_dir, project_root),
        "temporal_findings": [
            finding for row in observations for finding in _temporal_findings(row)
        ],
        "gate_findings": [
            finding for row in observations for finding in _gate_findings(row)
        ],
        "observation_count": len(observations),
    }
    if run_dir.is_dir():
        (run_dir / REPORT_NAME).write_text(
            json.dumps(
                {**summary, "observations": observations},
                ensure_ascii=False, indent=2, sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        summary["report"] = REPORT_NAME
    return summary
