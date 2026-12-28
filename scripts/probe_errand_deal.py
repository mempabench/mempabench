"""The probe errand deck: World Design ``## Probe errands`` -> ``Authoring/probe/outline/<persona>/errand_deal.yaml``.

A probe session, like an acc session, runs on exactly one errand, but the probe deck
is its own set of 33 errands (28 final + 5 pre-event) with cycle digit ``0``
(``w0_`` / ``p0_``), so its id space never meets the acc deck. The section is the
only source: by default it is read from the persona's World Design, or from the
markdown file named by ``freeze_errand_deal.py --probe --source`` while the section
lives in the repo. The frozen file is what the probe generator and
the draft-level loader read. Freshness works as for the acc deck: the file records the
source path and its hash and ``probe_errand_for`` re-parses that same source, hard-erroring
when the file is missing or its entries no longer match the section.

Section shape (a markdown table right under the heading, 33 rows):

    ## Probe errands

    | Errand id | Probe | Cell | Task | World object |
    |---|---|---|---|---|
    | `w0_software_license_reimbursement` | fin_02 | work_verbosity | ... | documents/... |
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.validate_outline import (
    PERSONAS_DIR,
    PROJECT_ROOT,
    _load_yaml,
    _matrix_cells,
    _plain_markdown,
    _table_cells,
)

PROBE_ERRANDS_HEADING = "## Probe errands"
_PROBE_ERRAND_HEADER = ("Errand id", "Probe", "Cell", "Task", "World object")
_PROBE_ERRAND_ID_RE = re.compile(r"^[wp]0_[a-z0-9_]+$")
#: The fixed 33 probe ids: fin_01..28 (14 work then 14 personal cells) + pre_01..05.
PROBE_IDS: tuple[str, ...] = tuple(f"fin_{n:02d}" for n in range(1, 29)) + tuple(
    f"pre_{n:02d}" for n in range(1, 6)
)
FREEZE_COMMAND = "python scripts/freeze_errand_deal.py --persona <persona> --probe"


@dataclass(frozen=True)
class ProbeErrand:
    errand_id: str
    probe_id: str
    cell: str
    task: str
    world_object: str


def probe_errand_deal_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/probe/outline" / persona / "errand_deal.yaml"


def persona_cells(persona: str) -> set[str]:
    """The active ``<context>_<attribute>`` cells of the persona's preference matrix."""
    return _matrix_cells(load_preference_matrix_yaml(PERSONAS_DIR / f"{persona}_preferences.yaml"))


def parse_probe_errands(source_path: Path, *, valid_cells: set[str]) -> dict[str, ProbeErrand]:
    """Read the ``## Probe errands`` table of a markdown file into probe_id -> errand.

    Every rule is a hard error. The file is the World Design or the ``--source`` file.
    """
    lines = source_path.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.rstrip() == PROBE_ERRANDS_HEADING)
    except StopIteration:
        raise ValueError(
            f"{source_path}: missing section {PROBE_ERRANDS_HEADING!r} "
            "(the only source of the 33 probe errands)"
        ) from None
    deck: dict[str, ProbeErrand] = {}
    seen_errands: set[str] = set()
    in_table = False
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        cells = _table_cells(line)
        if cells is None:
            in_table = False
            continue
        if tuple(cells) == _PROBE_ERRAND_HEADER:
            in_table = True
            continue
        if not in_table or set(cells[0]) <= {"-", ":"}:
            continue
        if len(cells) != len(_PROBE_ERRAND_HEADER):
            raise ValueError(f"probe errand row must have five columns: {line}")
        errand_id, probe_id, cell, task, world_object = (_plain_markdown(c) for c in cells)
        if not _PROBE_ERRAND_ID_RE.match(errand_id):
            raise ValueError(f"probe errand id {errand_id!r} must match ^[wp]0_[a-z0-9_]+$")
        if errand_id in seen_errands:
            raise ValueError(f"duplicate probe errand id {errand_id!r}")
        seen_errands.add(errand_id)
        if probe_id not in PROBE_IDS:
            raise ValueError(f"probe id {probe_id!r} must be one of fin_01..fin_28 or pre_01..pre_05")
        if probe_id in deck:
            raise ValueError(f"probe {probe_id} is dealt twice")
        if cell not in valid_cells:
            raise ValueError(f"probe {probe_id}: cell {cell!r} is not an active matrix cell")
        if errand_id[0] != cell[0]:
            raise ValueError(
                f"probe {probe_id}: errand {errand_id!r} context letter must match cell {cell!r}"
            )
        if not task or not world_object:
            raise ValueError(f"probe {probe_id}: Task and World object must both be non-empty")
        deck[probe_id] = ProbeErrand(
            errand_id=errand_id, probe_id=probe_id, cell=cell, task=task, world_object=world_object
        )
    missing = [probe_id for probe_id in PROBE_IDS if probe_id not in deck]
    if missing:
        raise ValueError(
            f"{PROBE_ERRANDS_HEADING!r} must deal all {len(PROBE_IDS)} probes; missing={missing}"
        )
    return deck


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_key(source: Path) -> str:
    """How the frozen file names its source: repo-relative inside the repo, else absolute."""
    resolved = source.resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    return str(resolved)


def write_probe_errand_deal(persona: str, deck: dict[str, ProbeErrand], *, source: Path) -> Path:
    path = probe_errand_deal_path(persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "persona": persona,
        "frozen_at": datetime.now().astimezone().date().isoformat(),
        "source": _source_key(source),
        "source_sha256": _sha256(source),
    }
    deal = {
        probe_id: {
            "errand_id": deck[probe_id].errand_id,
            "cell": deck[probe_id].cell,
            "task": deck[probe_id].task,
            "world_object": deck[probe_id].world_object,
        }
        for probe_id in PROBE_IDS
    }
    path.write_text(
        yaml.safe_dump({**header, "deal": deal}, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    return path


@dataclass(frozen=True)
class FrozenProbeDeal:
    source: Path
    deal: dict[str, ProbeErrand]


def load_frozen_probe_errand_deal(persona: str) -> FrozenProbeDeal:
    """Read the frozen probe deck and its source; a missing or malformed file is a hard error."""
    path = probe_errand_deal_path(persona)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no frozen probe errand deal. Run: {FREEZE_COMMAND}")
    data = _load_yaml(path)
    source = data.get("source")
    if not isinstance(source, str) or not source:
        raise ValueError(f"{path}: 'source' must name the markdown file the deal was frozen from")
    deal = data.get("deal")
    if not isinstance(deal, dict) or set(deal) != set(PROBE_IDS):
        raise ValueError(f"{path}: 'deal' must map exactly the {len(PROBE_IDS)} fixed probe ids")
    frozen: dict[str, ProbeErrand] = {}
    for probe_id, entry in deal.items():
        if not isinstance(entry, dict) or set(entry) != {"errand_id", "cell", "task", "world_object"}:
            raise ValueError(
                f"{path}: {probe_id} must map to errand_id, cell, task and world_object only"
            )
        frozen[probe_id] = ProbeErrand(probe_id=probe_id, **{k: str(v) for k, v in entry.items()})
    return FrozenProbeDeal(source=PROJECT_ROOT / source, deal=frozen)


def probe_errand_for(persona: str, probe_id: str) -> ProbeErrand:
    """The frozen errand of one probe, refused when the deal is missing or stale.

    Stale means the ``## Probe errands`` section of the recorded source no longer says
    what the frozen file says (for any probe, not only this one); the fix is to re-freeze.
    """
    if probe_id not in PROBE_IDS:
        raise ValueError(f"probe id {probe_id!r} must be one of fin_01..fin_28 or pre_01..pre_05")
    frozen = load_frozen_probe_errand_deal(persona)
    current = parse_probe_errands(frozen.source, valid_cells=persona_cells(persona))
    changed = sorted(pid for pid in PROBE_IDS if frozen.deal[pid] != current[pid])
    if changed:
        raise ValueError(
            f"frozen probe errand deal is stale for {len(changed)} probe(s): {changed}. "
            f"Run: {FREEZE_COMMAND} --source {_source_key(frozen.source)}"
        )
    return frozen.deal[probe_id]
