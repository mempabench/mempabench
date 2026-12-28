"""The catalog's tool descriptions and parameter schemas are the server's own.

`scripts/generate_normal_session.py` feeds `data/state_tools/catalog.yaml` —
descriptions included — into the draft-generation prompt, while the PA is shown
`state_server/server.py`'s docstrings and `Field(description=...)`. A catalog
entry that drops the server's format, vocabulary or id prefix — or that lists a
tool the server no longer serves, or misses one it does — makes the generator
write a step the PA cannot execute. This test is the gate: it turns red when the
server changes and `scripts/generate_catalog_params.py` was not rerun.
"""

import yaml

from scripts.generate_catalog_params import CATALOG_PATH, diff, server_tools


def _catalog() -> dict:
    return yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))


def test_catalog_matches_server():
    differences = diff(_catalog(), server_tools())
    assert not differences, (
        f"{len(differences)} difference(s) between the catalog and the server; "
        "rerun scripts/generate_catalog_params.py:\n" + "\n".join(differences)
    )


def test_diff_catches_a_tool_the_server_serves_but_the_catalog_lacks():
    """A newly served tool is a failure, not a silent addition."""
    server = server_tools()
    server["brand_new_tool"] = {"description": "Invented.", "parameters": {}}
    differences = diff(_catalog(), server)
    assert differences == [
        "brand_new_tool: served by the server, missing from the catalog"
    ]


def test_diff_catches_a_tool_the_catalog_keeps_but_the_server_dropped():
    server = server_tools()
    dropped = sorted(server)[0]
    del server[dropped]
    differences = diff(_catalog(), server)
    assert differences == [
        f"{dropped}: in the catalog, no longer served by the server"
    ]


def test_check_exits_1_when_the_server_serves_an_extra_tool(monkeypatch, capsys):
    """`--check` fails on a tool-set difference, not only on changed text."""
    from scripts import generate_catalog_params as gen

    real = gen.server_tools

    def extra() -> dict:
        served = real()
        served["brand_new_tool"] = {"description": "Invented.", "parameters": {}}
        return served

    monkeypatch.setattr(gen, "server_tools", extra)
    monkeypatch.setattr("sys.argv", ["generate_catalog_params.py", "--check"])
    assert gen.main() == 1
    assert "brand_new_tool" in capsys.readouterr().out


def test_check_exits_0_on_the_committed_catalog(monkeypatch):
    from scripts import generate_catalog_params as gen

    monkeypatch.setattr("sys.argv", ["generate_catalog_params.py", "--check"])
    assert gen.main() == 0
