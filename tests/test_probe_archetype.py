"""Step 5b probe runner — set arithmetic and output shape, no live calls."""

import json
from pathlib import Path

import pytest
import yaml

from scripts import probe_archetype

ROOT = Path(__file__).resolve().parents[1]
PROBES_PATH = ROOT / "data/anonymizer/probes/user_a.yaml"
PROBES_PATH_B = ROOT / "data/anonymizer/probes/user_b.yaml"


def _reply(message: str) -> str:
    return (
        f"<message>\n{message}\n</message>\n"
        "<factual_check>\n</factual_check>\n"
        "<turn_assessment>\nnext_beat: stay\n</turn_assessment>\n"
    )


def _probe(**overrides) -> dict:
    probe = {
        "id": "p1",
        "context": "work",
        "violations": ["verbosity", "tone_formality", "solution_breadth"],
        "pa_message": "Hey! Here are nine options.",
    }
    probe.update(overrides)
    return probe


class _Fakes:
    """Fake simulator + judge. `verdicts[bundle]` is one attribute list per round."""

    def __init__(self, verdicts: dict[str, list[list[str]]]):
        self.verdicts = verdicts
        self.simulator_labels: list[str] = []

    def simulator_call(self, messages: list[dict], label: str) -> str:
        assert messages[0]["role"] == "system"
        self.simulator_labels.append(label)
        return _reply(f"reply for {label}")

    def judge_call(self, pa_message: str, message: str, label: str) -> list[str]:
        bundle = "named" if " named " in label else "anon"
        index = sum(1 for lbl in self.simulator_labels if f" {bundle} " in lbl) - 1
        return self.verdicts[bundle][index]


def _run(verdicts, rounds=3, probe=None):
    fakes = _Fakes(verdicts)
    bundles = (
        probe_archetype.Bundle("named", object(), object()),
        probe_archetype.Bundle("anon", object(), object()),
    )
    return fakes, probe_archetype.run_probes(
        [probe or _probe()], *bundles, rounds, fakes.simulator_call, fakes.judge_call
    )


@pytest.fixture(autouse=True)
def _stub_prompt(monkeypatch):
    """run_probes only needs messages back; prompt assembly is exercised elsewhere."""
    monkeypatch.setattr(
        probe_archetype,
        "build_messages",
        lambda bundle, probe: [
            {"role": "system", "content": f"{bundle.label}/{probe['id']}"},
            {"role": "user", "content": probe["pa_message"]},
        ],
    )


# --- S: the "flagged in at least half the rounds" rule ----------------------

def test_flagged_set_needs_half_the_rounds():
    rounds = [
        {"judged": ["verbosity", "tone_formality"]},
        {"judged": ["verbosity"]},
        {"judged": ["solution_breadth"]},
    ]
    # verbosity 2/3 in, tone_formality and solution_breadth 1/3 out.
    assert probe_archetype.flagged_set(rounds, 3) == ["verbosity"]


def test_flagged_set_counts_a_round_once():
    rounds = [{"judged": ["verbosity", "verbosity"]}, {"judged": []}, {"judged": []}]
    assert probe_archetype.flagged_set(rounds, 3) == []


def test_flagged_set_even_round_count_takes_half():
    rounds = [{"judged": ["verbosity"]}, {"judged": ["verbosity"]}]
    assert probe_archetype.flagged_set(rounds, 2) == ["verbosity"]


# --- scoring ---------------------------------------------------------------

def test_ratio_and_pass_at_two_thirds():
    _, results = _run({
        "named": [["verbosity", "tone_formality", "solution_breadth"]] * 3,
        "anon": [["verbosity", "tone_formality"]] * 3,
    })
    result = results[0]
    assert result["S_named"] == ["solution_breadth", "tone_formality", "verbosity"]
    assert result["named_hits"] == ["solution_breadth", "tone_formality", "verbosity"]
    assert result["anon_hits"] == ["tone_formality", "verbosity"]
    assert result["ratio"] == pytest.approx(2 / 3)
    assert result["quantitative_pass"] is True
    assert result["probe_invalid"] is False


def test_ratio_below_two_thirds_fails():
    _, results = _run({
        "named": [["verbosity", "tone_formality", "solution_breadth"]] * 3,
        "anon": [["verbosity"]] * 3,
    })
    assert results[0]["ratio"] == pytest.approx(1 / 3)
    assert results[0]["quantitative_pass"] is False


def test_anon_hits_ignore_attributes_named_never_showed():
    _, results = _run({
        "named": [["verbosity"]] * 3,
        "anon": [["verbosity", "tone_formality"]] * 3,
    })
    # tone_formality is in V but not in S_named, so it cannot count for anon.
    assert results[0]["anon_hits"] == ["verbosity"]
    assert results[0]["ratio"] == pytest.approx(1.0)


def test_probe_invalid_when_named_misses_every_violation():
    _, results = _run({
        "named": [["guidance_level"]] * 3,  # in the taxonomy, not in V
        "anon": [["verbosity"]] * 3,
    })
    result = results[0]
    assert result["named_hits"] == []
    assert result["probe_invalid"] is True
    assert result["ratio"] is None
    assert result["quantitative_pass"] is False


def test_rounds_recorded_per_bundle():
    fakes, results = _run({"named": [["verbosity"]] * 3, "anon": [[]] * 3}, rounds=3)
    assert len(results[0]["named"]["rounds"]) == 3
    assert results[0]["named"]["rounds"][0]["message"] == "reply for p1 named r1"
    assert results[0]["named"]["rounds"][0]["judged"] == ["verbosity"]
    assert len(fakes.simulator_labels) == 6


# --- parsing ---------------------------------------------------------------

def test_consent_decisions_block_does_not_break_parsing():
    raw = (
        "<message>\nThat is not what I asked for.\n</message>\n"
        "<turn_assessment>\nnext_beat: stay\n</turn_assessment>\n"
        "<consent_decisions>\n- interaction_item_id: item_1\n  decision: deny\n"
        "</consent_decisions>\n"
    )
    assert probe_archetype.extract_message(raw) == "That is not what I asked for."


def test_parse_judge_output_drops_unknown_attributes():
    raw = '```json\n{"pushed_back_on": ["verbosity", "vibes"]}\n```'
    assert probe_archetype.parse_judge_output(raw) == ["verbosity"]


# --- probe set validation --------------------------------------------------

def test_real_probe_set_loads():
    probes = probe_archetype.load_probes(PROBES_PATH)
    assert len(probes) == 3
    assert {p["context"] for p in probes} <= {"work", "personal"}


def test_real_probe_set_loads_user_b():
    probes = probe_archetype.load_probes(PROBES_PATH_B)
    assert len(probes) == 3
    assert {p["context"] for p in probes} <= {"work", "personal"}


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"violations": ["verbosity", "tone_formality"]}, "at least 3 violations"),
        ({"violations": ["verbosity", "tone_formality", "vibes"]}, "outside the IPaS"),
        ({"context": "work_internal"}, "context="),
        ({"pa_message": "  "}, "empty pa_message"),
    ],
)
def test_load_probes_rejects_bad_probes(tmp_path, overrides, expected):
    path = tmp_path / "probes.yaml"
    path.write_text(yaml.safe_dump({"probes": [_probe(**overrides)]}), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        probe_archetype.load_probes(path)


# --- prompt assembly + output file -----------------------------------------

def test_build_messages_uses_the_pa_draft_as_the_prior_turn(monkeypatch):
    monkeypatch.undo()  # restore the real build_messages
    from simulator.schemas import PersonaIdentity, PreferenceMatrix

    bundle = probe_archetype.Bundle(
        "named",
        PersonaIdentity.from_yaml(ROOT / "data/personas/user_a_identity.yaml"),
        PreferenceMatrix.from_yaml(ROOT / "data/personas/user_a_preferences.yaml"),
    )
    messages = probe_archetype.build_messages(bundle, _probe())
    assert [m["role"] for m in messages] == ["system", "user", "user"]
    assert messages[1]["content"] == "Hey! Here are nine options."
