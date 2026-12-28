"""Resolve one target preference from the canonical operational definitions.

This module is authoring-only. It keeps the Outline generator and authoring validators aligned with
the same sections of `docs/definitions/PA_Interaction_Preference.md` — without copying the taxonomy into each
skill.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Mapping

from pa.agent.ix.specs import IX_PASSIVE_SPECS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: World Design and Timeline documents, one pair per persona (`User_A_World_Design.md`, `User_A_Timeline.md`).
AUTHORING_DOCS = PROJECT_ROOT / "Authoring/docs"
DEFAULT_OPERATIONAL_PATH = PROJECT_ROOT / "docs/definitions/PA_Interaction_Preference.md"
DEFAULT_ACTOR_SPEC_ROOT = PROJECT_ROOT / "data/actor_skill_specs"

ContractClass = Literal[
    "output_realization",
    "interaction_sequence",
    "action_scope",
    "triggered_interaction",
]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BOLD_BLOCK_RE = re.compile(r"^\*\*([^*]+)\*\*\s*$")
_CONTRACT_NAME_RE = re.compile(
    r"`(output_realization|interaction_sequence|action_scope|triggered_interaction)`"
)


class PreferenceOperationalError(ValueError):
    """Raised when canonical operational sources are missing or inconsistent."""


@dataclass(frozen=True)
class MatrixTarget:
    """One persona-matrix cell read for a target_cell."""

    target_cell: str
    context: Literal["work", "personal"]
    attribute: str
    setting: str
    source: str


def resolve_matrix_target(
    preferences: Mapping[str, object], target_cell: str
) -> MatrixTarget:
    """Read `matrix[context][attribute]` and apply the one cell rule.

    The rule (mirrored by `simulator.schemas.PreferenceCell`, which cannot be
    imported here): every cell names a setting and its evidence source.
    """
    context, attribute = _parse_target_cell(target_cell)
    matrix = preferences.get("matrix")
    cell = None
    if isinstance(matrix, Mapping):
        attributes = matrix.get(context)
        if isinstance(attributes, Mapping):
            cell = attributes.get(attribute)
    if not isinstance(cell, Mapping):
        raise PreferenceOperationalError(
            f"preference matrix has no cell for {target_cell!r}"
        )
    if "no_preference" in cell:
        raise PreferenceOperationalError(
            f"{target_cell!r}: the `no_preference` key is retired; every cell "
            "names a setting with an evidence source"
        )
    source = cell.get("source")
    if not isinstance(source, str) or not source.strip():
        raise PreferenceOperationalError(f"{target_cell!r}: cell source is missing")
    source = source.strip()
    setting = cell.get("setting")
    if not isinstance(setting, str) or not setting.strip():
        raise PreferenceOperationalError(
            f"{target_cell!r}: setting must be a non-empty string"
        )
    setting = setting.strip()
    return MatrixTarget(
        target_cell=target_cell,
        context=context,
        attribute=attribute,
        setting=setting,
        source=source,
    )


@dataclass(frozen=True)
class MarkdownSection:
    level: int
    title: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class SettingDefinition:
    name: str
    behavior: str


@dataclass(frozen=True)
class ActorSkillSpec:
    setting: str
    path: Path
    text: str


@dataclass(frozen=True)
class AttributeDefinition:
    attribute: str
    heading: str
    operational_text: str
    settings: tuple[SettingDefinition, ...]
    contract_class: ContractClass
    contract_text: str
    constraint_text: str | None


@dataclass(frozen=True)
class PreferenceOperationalBundle:
    target_cell: str
    context: Literal["work", "personal"]
    attribute: str
    source_path: Path
    shared_probe_invariant: str
    operational_heading: str
    operational_definition: str
    setting_definitions: tuple[SettingDefinition, ...]
    selected_settings: tuple[str, ...]
    contract_class: ContractClass
    contract_definition: str
    attribute_constraints: str | None
    actor_specs: tuple[ActorSkillSpec, ...]

    def to_prompt_payload(self) -> dict[str, object]:
        """Return the exact authoring payload without unrelated taxonomy sections."""

        return {
            "target_cell": self.target_cell,
            "context": self.context,
            "attribute": self.attribute,
            "source": {
                "path": str(self.source_path),
            },
            "shared_probe_invariant": self.shared_probe_invariant,
            "operational_heading": self.operational_heading,
            "operational_definition": self.operational_definition,
            "settings": [
                {"name": item.name, "behavior": item.behavior}
                for item in self.setting_definitions
            ],
            "selected_settings": list(self.selected_settings),
            "contract_class": self.contract_class,
            "contract_definition": self.contract_definition,
            "attribute_constraints": self.attribute_constraints,
            "actor_specs": [
                {
                    "setting": spec.setting,
                    "path": str(spec.path),
                    "text": spec.text,
                }
                for spec in self.actor_specs
            ],
        }


@dataclass(frozen=True)
class PreferenceOperationalIndex:
    source_path: Path
    shared_probe_invariant: str
    attributes: Mapping[str, AttributeDefinition]

    def resolve(
        self,
        *,
        target_cell: str,
        settings: tuple[str, ...],
        actor_spec_root: Path = DEFAULT_ACTOR_SPEC_ROOT,
        expected_contract_class: ContractClass | None = None,
    ) -> PreferenceOperationalBundle:
        context, attribute = _parse_target_cell(target_cell)
        definition = self.attributes.get(attribute)
        if definition is None:
            raise PreferenceOperationalError(
                f"unknown active preference attribute {attribute!r} from {target_cell!r}"
            )
        if (
            expected_contract_class is not None
            and definition.contract_class != expected_contract_class
        ):
            raise PreferenceOperationalError(
                f"contract mismatch for {attribute}: canonical "
                f"{definition.contract_class!r}, got {expected_contract_class!r}"
            )

        canonical_settings = {
            _normalize_setting(item.name): item.name for item in definition.settings
        }
        selected: list[str] = []
        actor_specs: list[ActorSkillSpec] = []
        for requested in settings:
            canonical = canonical_settings.get(_normalize_setting(requested))
            if canonical is None:
                allowed = ", ".join(item.name for item in definition.settings)
                raise PreferenceOperationalError(
                    f"unknown setting {requested!r} for {attribute}; expected one of: {allowed}"
                )
            if canonical in selected:
                raise PreferenceOperationalError(
                    f"duplicate selected setting {canonical!r} for {attribute}"
                )
            selected.append(canonical)
            actor_specs.append(_load_actor_spec(actor_spec_root, attribute, canonical))

        return PreferenceOperationalBundle(
            target_cell=target_cell,
            context=context,
            attribute=attribute,
            source_path=self.source_path,
            shared_probe_invariant=self.shared_probe_invariant,
            operational_heading=definition.heading,
            operational_definition=definition.operational_text,
            setting_definitions=definition.settings,
            selected_settings=tuple(selected),
            contract_class=definition.contract_class,
            contract_definition=definition.contract_text,
            attribute_constraints=definition.constraint_text,
            actor_specs=tuple(actor_specs),
        )


def resolve_normal_preference(
    *,
    target_cell: str,
    setting: str,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    actor_spec_root: Path = DEFAULT_ACTOR_SPEC_ROOT,
    expected_contract_class: ContractClass | None = None,
) -> PreferenceOperationalBundle:
    return load_operational_index(operational_path).resolve(
        target_cell=target_cell,
        settings=(setting,),
        actor_spec_root=actor_spec_root,
        expected_contract_class=expected_contract_class,
    )


def resolve_session_preference(
    *,
    target_cell: str,
    setting: str,
    expected_contract_class: str,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    actor_spec_root: Path = DEFAULT_ACTOR_SPEC_ROOT,
) -> PreferenceOperationalBundle:
    """Bundle for one normal session, keyed on its target setting."""
    return resolve_normal_preference(
        target_cell=target_cell,
        setting=setting,
        operational_path=operational_path,
        actor_spec_root=actor_spec_root,
        expected_contract_class=expected_contract_class,  # type: ignore[arg-type]
    )


def resolve_attribute_bundle(
    *,
    target_cell: str,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
) -> PreferenceOperationalBundle:
    """The attribute's complete operational definition with no setting selected.

    Used wherever only the attribute's canonical contract class is needed.
    """
    return load_operational_index(operational_path).resolve(
        target_cell=target_cell,
        settings=(),
    )


def resolve_forced_preference(
    *,
    target_cell: str,
    pre_setting: str,
    post_setting: str,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    actor_spec_root: Path = DEFAULT_ACTOR_SPEC_ROOT,
    expected_contract_class: ContractClass | None = None,
) -> PreferenceOperationalBundle:
    return load_operational_index(operational_path).resolve(
        target_cell=target_cell,
        settings=(pre_setting, post_setting),
        actor_spec_root=actor_spec_root,
        expected_contract_class=expected_contract_class,
    )


def load_operational_index(
    path: Path = DEFAULT_OPERATIONAL_PATH,
) -> PreferenceOperationalIndex:
    resolved = path.expanduser().resolve()
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise PreferenceOperationalError(
            f"operational definition document is unavailable: {resolved}"
        ) from exc
    return _load_operational_index_cached(resolved, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_operational_index_cached(
    path: Path,
    _mtime_ns: int,
    _size: int,
) -> PreferenceOperationalIndex:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    sections = _index_headings(lines)

    operational_root = _unique_section(
        sections, "Operational Setting Definitions", level=2
    )
    operational_children = [
        item
        for item in sections
        if item.level == 3
        and operational_root.start_line < item.start_line < operational_root.end_line
    ]
    shared = _unique_from(
        operational_children, "Shared Probe Invariant", context=operational_root.title
    )

    operational_by_attr: dict[str, MarkdownSection] = {}
    settings_by_attr: dict[str, tuple[SettingDefinition, ...]] = {}
    for section in operational_children:
        if section == shared:
            continue
        attribute = _slug_identifier(section.title)
        if attribute in operational_by_attr:
            raise PreferenceOperationalError(
                f"duplicate operational heading for {attribute!r}"
            )
        operational_by_attr[attribute] = section
        settings_by_attr[attribute] = _parse_settings(section)
        _check_settings_match_wrapper(attribute, settings_by_attr[attribute])

    benchmark_root = _unique_section(
        sections, "Benchmark Session Design Constraints", level=2
    )
    contract_root = _unique_section(
        sections, "Interaction Probe Contract Classes", level=3
    )
    if not (
        benchmark_root.start_line
        < contract_root.start_line
        < benchmark_root.end_line
    ):
        raise PreferenceOperationalError(
            "Interaction Probe Contract Classes must be inside benchmark constraints"
        )
    contract_sections = [
        item
        for item in sections
        if item.level == 4
        and contract_root.start_line < item.start_line < contract_root.end_line
    ]
    contract_by_attr: dict[str, tuple[ContractClass, str]] = {}
    for section in contract_sections:
        match = _CONTRACT_NAME_RE.search(section.title)
        if match is None:
            continue
        contract_class = match.group(1)
        flattened = " ".join(section.text.splitlines())
        use_match = re.search(r"Use for\s+(.+?)\.\s", flattened)
        if use_match is None:
            raise PreferenceOperationalError(
                f"contract section {section.title!r} has no parseable 'Use for' list"
            )
        attributes = re.findall(r"`([a-z_]+)`", use_match.group(1))
        if not attributes:
            raise PreferenceOperationalError(
                f"contract section {section.title!r} maps no attributes"
            )
        for attribute in attributes:
            if attribute in contract_by_attr:
                raise PreferenceOperationalError(
                    f"duplicate contract mapping for {attribute!r}"
                )
            contract_by_attr[attribute] = (contract_class, section.text)

    canonical_operational: dict[str, MarkdownSection] = {}
    canonical_settings: dict[str, tuple[SettingDefinition, ...]] = {}
    for heading_slug, section in operational_by_attr.items():
        attribute = _match_canonical_attribute(heading_slug, set(contract_by_attr))
        if attribute in canonical_operational:
            raise PreferenceOperationalError(
                f"duplicate operational heading for canonical attribute {attribute!r}"
            )
        canonical_operational[attribute] = section
        canonical_settings[attribute] = settings_by_attr[heading_slug]
    operational_by_attr = canonical_operational
    settings_by_attr = canonical_settings

    constraints = _parse_attribute_constraints(benchmark_root)
    if set(operational_by_attr) != set(contract_by_attr):
        missing_contract = sorted(set(operational_by_attr) - set(contract_by_attr))
        unknown_contract = sorted(set(contract_by_attr) - set(operational_by_attr))
        raise PreferenceOperationalError(
            "operational and contract attribute sets differ: "
            f"missing_contract={missing_contract}, unknown_contract={unknown_contract}"
        )

    definitions: dict[str, AttributeDefinition] = {}
    for attribute, section in operational_by_attr.items():
        contract_class, contract_text = contract_by_attr[attribute]
        definitions[attribute] = AttributeDefinition(
            attribute=attribute,
            heading=section.title,
            operational_text=section.text,
            settings=settings_by_attr[attribute],
            contract_class=contract_class,
            contract_text=contract_text,
            constraint_text=constraints.get(attribute),
        )

    return PreferenceOperationalIndex(
        source_path=path,
        shared_probe_invariant=shared.text,
        attributes=definitions,
    )


def _index_headings(lines: list[str]) -> tuple[MarkdownSection, ...]:
    raw: list[tuple[int, str, int]] = []
    for line_number, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match:
            raw.append((len(match.group(1)), match.group(2).strip(), line_number))
    sections: list[MarkdownSection] = []
    for index, (level, title, start_line) in enumerate(raw):
        end_line = len(lines) + 1
        for next_level, _next_title, next_line in raw[index + 1 :]:
            if next_level <= level:
                end_line = next_line
                break
        sections.append(
            MarkdownSection(
                level=level,
                title=title,
                start_line=start_line,
                end_line=end_line,
                text="\n".join(lines[start_line - 1 : end_line - 1]).strip(),
            )
        )
    return tuple(sections)


def _unique_section(
    sections: tuple[MarkdownSection, ...], title: str, *, level: int
) -> MarkdownSection:
    matches = [
        item
        for item in sections
        if item.level == level and _normalize_title(item.title) == _normalize_title(title)
    ]
    if len(matches) != 1:
        raise PreferenceOperationalError(
            f"expected exactly one level-{level} heading {title!r}; got {len(matches)}"
        )
    return matches[0]


def _unique_from(
    sections: list[MarkdownSection], title: str, *, context: str
) -> MarkdownSection:
    matches = [
        item for item in sections if _normalize_title(item.title) == _normalize_title(title)
    ]
    if len(matches) != 1:
        raise PreferenceOperationalError(
            f"expected exactly one {title!r} under {context!r}; got {len(matches)}"
        )
    return matches[0]


def _parse_settings(section: MarkdownSection) -> tuple[SettingDefinition, ...]:
    settings: list[SettingDefinition] = []
    seen: set[str] = set()
    for line in section.text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 2:
            continue
        raw_name, behavior = cells
        name = raw_name.strip("`").strip()
        if name in {"Setting", "---"} or set(name) <= {"-", ":"}:
            continue
        if not name or not behavior or set(behavior) <= {"-", ":"}:
            continue
        key = _normalize_setting(name)
        if key in seen:
            raise PreferenceOperationalError(
                f"duplicate setting {name!r} in {section.title!r}"
            )
        seen.add(key)
        settings.append(SettingDefinition(name=name, behavior=behavior))
    if not settings:
        raise PreferenceOperationalError(
            f"operational section {section.title!r} has no settings table"
        )
    return tuple(settings)


def _check_settings_match_wrapper(
    attribute: str, settings: tuple[SettingDefinition, ...]
) -> None:
    """The canon's settings table must hold exactly the wrapper's settings.

    `_parse_settings` skips a table row whose behavior cell is empty, which is
    the right thing to do for a separator row and the wrong thing to do for a
    damaged one: a setting whose behavior was blanked disappears from the parse,
    and every reader downstream then sees an attribute that simply does not have
    that setting. The canon incident of 2026-09-16 presented exactly that way.

    So the shape is checked against `pa/agent/ix/specs.py`, the only source of
    setting semantics: names, count, nothing about the prose. A mismatch names
    the attribute and the settings on each side.
    """
    spec = IX_PASSIVE_SPECS.get(attribute)
    if spec is None:
        return
    expected = {_normalize_setting(name): name for name in spec.setting_descriptions}
    parsed = {_normalize_setting(item.name): item.name for item in settings}
    missing = [expected[key] for key in expected if key not in parsed]
    extra = [parsed[key] for key in parsed if key not in expected]
    if not missing and not extra:
        return
    parts = []
    if missing:
        parts.append(
            "the settings table does not define " + ", ".join(repr(x) for x in missing)
            + " (a row whose behavior cell is empty parses as no row at all)"
        )
    if extra:
        parts.append(
            "the settings table defines " + ", ".join(repr(x) for x in extra)
            + ", which the wrapper does not have"
        )
    raise PreferenceOperationalError(
        f"operational definition for {attribute!r} disagrees with "
        f"pa/agent/ix/specs.py: " + "; ".join(parts) + ". The wrapper has "
        + ", ".join(repr(name) for name in spec.setting_descriptions)
    )


def _parse_attribute_constraints(root: MarkdownSection) -> dict[str, str]:
    lines = root.text.splitlines()
    starts: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        match = _BOLD_BLOCK_RE.match(line.strip())
        if match:
            starts.append((index, _slug_identifier(match.group(1))))
    result: dict[str, str] = {}
    for position, (start, attribute) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        chunk = lines[start:end]
        # Blocks are cut at the *next* bold line, so a `### Dimension N: ...`
        # heading standing between two of them lands at the tail of the block
        # above. It introduces the dimension below and is not part of this
        # attribute's constraint, so it goes -- with the blank line before it.
        while chunk and (not chunk[-1].strip() or chunk[-1].strip().startswith("###")):
            chunk.pop()
        block = "\n".join(chunk).strip()
        if attribute in result:
            raise PreferenceOperationalError(
                f"duplicate benchmark constraint block for {attribute!r}"
            )
        result[attribute] = block
    return result


def _match_canonical_attribute(value: str, canonical: set[str]) -> str:
    if value in canonical:
        return value
    value_tokens = [token for token in value.split("_") if token != "and"]
    matches = [
        candidate
        for candidate in canonical
        if [token for token in candidate.split("_") if token != "and"] == value_tokens
    ]
    if len(matches) != 1:
        raise PreferenceOperationalError(
            f"operational heading {value!r} does not uniquely match a canonical "
            f"contract attribute; matches={sorted(matches)}"
        )
    return matches[0]


def _load_actor_spec(root: Path, attribute: str, setting: str) -> ActorSkillSpec:
    path = root / attribute / f"{_slug_filename(setting)}.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise PreferenceOperationalError(
            f"actor skill spec is unavailable for {attribute}/{setting}: {path}"
        ) from exc
    if not text:
        raise PreferenceOperationalError(f"actor skill spec is empty: {path}")
    return ActorSkillSpec(
        setting=setting,
        path=path.resolve(),
        text=text,
    )


def _parse_target_cell(target_cell: str) -> tuple[Literal["work", "personal"], str]:
    for context in ("work", "personal"):
        prefix = f"{context}_"
        if target_cell.startswith(prefix) and len(target_cell) > len(prefix):
            return context, target_cell[len(prefix) :]
    raise PreferenceOperationalError(
        f"target_cell must start with 'work_' or 'personal_': {target_cell!r}"
    )


def _normalize_title(value: str) -> str:
    return " ".join(value.casefold().split())


def _normalize_setting(value: str) -> str:
    return " ".join(value.casefold().replace("–", "-").split())


def _slug_identifier(value: str) -> str:
    value = value.casefold().replace("&", " and ").replace("'", "")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def _slug_filename(value: str) -> str:
    value = value.casefold().replace("&", " and ").replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", value).strip("-")
