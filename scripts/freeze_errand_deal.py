"""Freeze the errand deal of one persona into ``Authoring/outline/drafts/<persona>/errand_deal.yaml``.

Without a frozen file the script deals exactly as ``build_errand_assignment`` does today
and writes the result. With one, every frozen entry is kept except the accs named by
``--redeal`` (and any acc the file is missing), which are re-dealt from what the two-use
cap leaves. A before/after diff is printed either way.

``--probe`` freezes the other deck instead: the 33 fixed probe ids (fin_01..28 +
pre_01..05) looked up in the ``## Probe errands`` section of the World Design (or of the
markdown file named by ``--source``), written to
``Authoring/probe/outline/<persona>/errand_deal.yaml`` (``scripts/probe_errand_deal.py``).
It shares nothing with the acc deal but the persona, and never touches the acc file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime
from pathlib import Path

from scripts.assign_errands import (
    ErrandAssignment,
    SessionSlot,
    build_errand_assignment,
    redeal_frozen,
    validate_frozen_deal,
)
from scripts.validate_outline import (
    _timeline_path,
    _world_design_path,
    _matrix_cells,
    _parse_timeline,
    errand_deal_path,
    load_errand_list,
    load_frozen_errand_deal,
    load_story_domain_context,
)
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.probe_errand_deal import (
    parse_probe_errands,
    persona_cells,
    write_probe_errand_deal,
)
from scripts.validate_outline import PERSONAS_DIR


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slots(persona: str) -> list[SessionSlot]:
    preferences = load_preference_matrix_yaml(PERSONAS_DIR / f"{persona}_preferences.yaml")
    rows = _parse_timeline(_timeline_path(persona), valid_cells=_matrix_cells(preferences))
    return [
        SessionSlot(
            acc_num=acc,
            target_cell=row.target_cell,
            session_type=row.session_type,
            day=date.fromisoformat(row.date),
        )
        for acc, row in sorted(rows.items())
    ]


def _write(persona: str, deal: dict[int, ErrandAssignment]) -> Path:
    path = errand_deal_path(persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"persona: {persona}",
        f"frozen_at: {datetime.now().astimezone().date().isoformat()}",
        f"timeline_sha256: {_sha256(_timeline_path(persona))}",
        f"world_design_sha256: {_sha256(_world_design_path(persona))}",
        "deal:",
    ]
    for acc in sorted(deal):
        lines.append(f"  {acc}:")
        lines.append(f"    domain: {deal[acc].domain}")
        lines.append(f"    errand_id: {deal[acc].errand_id}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True)
    parser.add_argument("--redeal", default="", help="comma-separated acc numbers to re-deal")
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help='seed the frozen mapping from a JSON dump {"acc": [domain, errand_id]}',
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="freeze the probe deck (probe_id -> errand from the World Design '## Probe errands' "
        "section) into Authoring/probe/outline/<persona>/errand_deal.yaml; --redeal and "
        "--from-json do not apply",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="--probe only: path to a markdown file containing the '## Probe errands' section "
        "(5-column table `Errand id | Probe | Cell | Task | World object`); default = the "
        "persona's World Design",
    )
    args = parser.parse_args(argv)
    persona = args.persona
    if args.source is not None and not args.probe:
        parser.error("--source applies to --probe only")
    if args.probe:
        if args.redeal or args.from_json is not None:
            parser.error("--probe takes neither --redeal nor --from-json")
        source = args.source if args.source is not None else _world_design_path(persona)
        deck = parse_probe_errands(source, valid_cells=persona_cells(persona))
        path = write_probe_errand_deal(persona, deck, source=source)
        print(f"{persona}: froze {len(deck)} probe errands, wrote {path}")
        return 0
    redeal = {int(token) for token in args.redeal.split(",") if token.strip()}

    slots = _slots(persona)
    world_design_path = _world_design_path(persona)
    domains = load_story_domain_context(world_design_path)
    errand_list = load_errand_list(world_design_path, domains=domains)

    if args.from_json is not None:
        raw = json.loads(args.from_json.read_text(encoding="utf-8"))
        before = {
            int(acc): ErrandAssignment(domain=str(value[0]), errand_id=str(value[1]))
            for acc, value in raw.items()
        }
    else:
        before = load_frozen_errand_deal(persona)

    if before is None:
        after = build_errand_assignment(slots, errand_list, domains)
        print(f"{persona}: no frozen file, dealt {len(after)} accs from scratch")
    else:
        after = redeal_frozen(before, slots, errand_list, domains, redeal)
        changed = [
            slot.acc_num
            for slot in slots
            if before.get(slot.acc_num) != after[slot.acc_num]
        ]
        print(f"{persona}: {len(changed)} acc(s) changed vs the previous deal")
        for acc in changed:
            was = before.get(acc)
            print(
                f"  acc_{acc:03d}: {was.errand_id if was else '(missing)'} -> {after[acc].errand_id}"
            )
    validate_frozen_deal(after, slots, errand_list, domains)
    path = _write(persona, after)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
