#!/usr/bin/env python3
"""Copy each tool's description and parameter schema from the server into the catalog.

`data/state_tools/catalog.yaml` is the authoring-side copy of the toolbox, and
`scripts/generate_normal_session.py` feeds it — descriptions included — into the
draft-generation prompt. What the PA actually receives at runtime comes from
`state_server/server.py` (the tool docstring and each `Field(description=...)`).
When the two drift, the generator writes steps the PA cannot execute: a date
param the catalog describes as "Requested date" while the server demands
`YYYY-MM-DD`, an id param the catalog calls an "identifier" while the server
names the `addr_*` prefix and says only the user knows it.

So the server is the source of truth and this script is a projector, the same way
`generate_catalog_result_fields.py` projects real handler results into
`returns.fields`. It reads the rendered MCP tool list (`mcp.list_tools()` — what
the PA is really shown, after pydantic renders the `Annotated[..., Field]`
declarations) and writes, per tool:

  * the tool-level `description`;
  * the whole `parameters:` block — each parameter's `type`, `items`, `required`,
    `default` and `description`, plus `enum`/`pattern`/`format` when the input
    schema carries them.

An optional parameter reaches the schema as `anyOf: [<type>, null]` with
`default: null`; that is pydantic's spelling of optionality, so it is unwrapped
to the base type and recorded as `required: false` rather than as a nullable
union. A `default: null` is dropped for the same reason.

Everything else in the catalog is authoring-owned and never touched:
`domain`, `layer`, `status`, `allowed_effects`, `implementation`,
`backing_stores` and the whole `returns:` block.

`--check` never writes: it lists every difference — tool descriptions, parameter
schemas, tools served but absent from the catalog, tools in the catalog the
server no longer serves, parameters added or removed on either side — and exits
1 if there is any, for the gatekeeper test
`tests/test_catalog_params_match_server.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_catalog_result_fields import CATALOG_PATH  # noqa: E402

# Schema keys carried straight through into the catalog parameter entry, in the
# order the catalog writes them.
SCHEMA_KEYS = ("type", "items", "enum", "pattern", "format")


def _unwrap_optional(spec: dict) -> dict:
    """`anyOf: [X, null]` is pydantic's Optional; return X's own schema."""
    branches = spec.get("anyOf")
    if not branches:
        return spec
    concrete = [b for b in branches if b.get("type") != "null"]
    if len(concrete) != 1:
        return spec
    merged = dict(concrete[0])
    if "description" in spec:
        merged["description"] = spec["description"]
    if "default" in spec:
        merged["default"] = spec["default"]
    return merged


def _param(spec: dict, required: bool) -> dict:
    """One catalog parameter entry, derived from the rendered input schema."""
    spec = _unwrap_optional(spec)
    entry: dict = {}
    for key in SCHEMA_KEYS:
        if key in spec:
            entry[key] = spec[key]
    entry["required"] = required
    if spec.get("default") is not None:
        entry["default"] = spec["default"]
    entry["description"] = spec.get("description", "")
    return entry


def server_tools() -> dict[str, dict]:
    """`{tool: {"description": str, "parameters": {name: entry}}}` as the PA sees it."""
    from state_server.server import mcp

    out: dict[str, dict] = {}
    for tool in asyncio.run(mcp.list_tools()):
        schema = tool.inputSchema or {}
        properties = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        out[tool.name] = {
            "description": tool.description or "",
            "parameters": {
                name: _param(spec, name in required)
                for name, spec in properties.items()
            },
        }
    return out


def diff(catalog: dict, server: dict[str, dict]) -> list[str]:
    """Every difference between the catalog and the server. Each one is a failure."""
    out: list[str] = []
    tools = catalog.get("tools") or {}
    for tool in sorted(set(tools) - set(server)):
        out.append(f"{tool}: in the catalog, no longer served by the server")
    for tool in sorted(set(server) - set(tools)):
        out.append(f"{tool}: served by the server, missing from the catalog")
    for tool in sorted(set(tools) & set(server)):
        spec = tools[tool] or {}
        served = server[tool]
        if (spec.get("description") or "") != served["description"]:
            out.append(
                f"{tool}: tool description differs\n"
                f"    catalog: {spec.get('description')!r}\n"
                f"    server:  {served['description']!r}"
            )
        params = spec.get("parameters") or {}
        served_params = served["parameters"]
        for name in sorted(set(params) - set(served_params)):
            out.append(f"{tool}.{name}: in the catalog, not a server parameter")
        for name in sorted(set(served_params) - set(params)):
            out.append(f"{tool}.{name}: served, missing from the catalog")
        for name in served_params:
            if name not in params:
                continue
            if params[name] != served_params[name]:
                out.append(
                    f"{tool}.{name}: parameter schema differs\n"
                    f"    catalog: {params[name]!r}\n"
                    f"    server:  {served_params[name]!r}"
                )
    return out


def _scalar(key: str, value, indent: int) -> str:
    """YAML-encode one `key: value` pair onto a single line."""
    # Scalars dump in block style (an unquoted `key: text` line, as the catalog
    # has always written them); containers dump inline, as `items: {type: string}`.
    flow = not isinstance(value, (str, bool, int, float)) or value is None
    dumped = yaml.safe_dump(
        {key: value}, default_flow_style=flow, width=10**6, allow_unicode=True
    ).rstrip("\n")
    if flow and dumped.startswith("{") and dumped.endswith("}"):
        dumped = dumped[1:-1].strip()
    if "\n" in dumped:  # pragma: no cover - no current value needs a block
        raise ValueError(f"{key} does not fit one line: {value!r}")
    return " " * indent + dumped


def _render_parameters(params: dict[str, dict]) -> list[str]:
    lines = ["    parameters:"]
    if not params:
        lines[0] = "    parameters: {}"
        return lines
    for name, entry in params.items():
        lines.append(f"      {name}:")
        for key, value in entry.items():
            lines.append(_scalar(key, value, 8))
    return lines


def rewrite(text: str, server: dict[str, dict]) -> tuple[int, int, str]:
    """Replace each tool's `description:` line and `parameters:` block, line-surgically.

    Returns (tool descriptions changed, parameter blocks changed, new text).
    """
    lines = text.splitlines()
    out: list[str] = []
    tool: str | None = None
    descriptions_changed = 0
    blocks_changed = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if stripped and indent <= 2:
            tool = (
                stripped.rstrip(":")
                if indent == 2 and stripped.endswith(":") and not stripped.startswith("-")
                else None
            )
            out.append(line)
            continue
        if tool in server and indent == 4 and stripped.startswith("description:"):
            old = [line]
            while i < len(lines) and lines[i].strip() and _indent(lines[i]) > 4:
                old.append(lines[i])
                i += 1
            new = [_scalar("description", server[tool]["description"], 4)]
            if new != old:
                descriptions_changed += 1
            out.extend(new)
            continue
        if tool in server and indent == 4 and stripped.startswith("parameters:"):
            old = [line]
            while i < len(lines) and (not lines[i].strip() or _indent(lines[i]) > 4):
                old.append(lines[i])
                i += 1
            new = _render_parameters(server[tool]["parameters"])
            if new != old:
                blocks_changed += 1
            out.extend(new)
            continue
        out.append(line)
    return descriptions_changed, blocks_changed, "\n".join(out) + "\n"


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    server = server_tools()
    catalog = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    differences = diff(catalog, server)

    if args.check:
        if differences:
            print(
                f"{len(differences)} difference(s) between the catalog and the "
                "server (rerun scripts/generate_catalog_params.py to regenerate; "
                "a tool-set difference is a catalog bug for a human to resolve):"
            )
            for item in differences:
                print(" ", item)
            return 1
        print("check ok: catalog tool descriptions and parameters match the server")
        return 0

    for item in differences:
        if ": in the catalog, no longer served" in item or ": served by the server," in item:
            print("note:", item)
    text = CATALOG_PATH.read_text(encoding="utf-8")
    descriptions_changed, blocks_changed, rewritten = rewrite(text, server)
    CATALOG_PATH.write_text(rewritten, encoding="utf-8")
    print(
        f"written: {CATALOG_PATH} ({descriptions_changed} tool description(s) and "
        f"{blocks_changed} parameter block(s) changed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
