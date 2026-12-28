import json

from data.extractor import extract


class _FakeIdentityClient:
    """Returns one canned response per call, cycling the last one if exhausted."""

    def __init__(self, responses: list[dict], usage: dict | None = None):
        self.responses = responses
        self.last_usage = usage or {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cost": 0.0012,
        }
        self.calls: list[dict] = []

    def chat(self, **request: object) -> str:
        self.calls.append(request)
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return json.dumps(response)

    def close(self) -> None:
        pass


def _scene(season: int, episode: int, scene_id: int) -> dict:
    return {
        "season": season,
        "episode": episode,
        "scene_id": scene_id,
        "scene_description": "A short exchange.",
        "turns": [
            {
                "speaker": "Alex",
                "text": "That is my chair.",
                "stage_direction": None,
                "is_stage_direction": False,
            },
            {
                "speaker": "Robin",
                "text": "Fine.",
                "stage_direction": None,
                "is_stage_direction": False,
            },
        ],
    }


IDENTITY_PROMPTS = {
    "identity_obs_system": "system",
    "identity_obs_user": (
        "{character}|{season}|{episode}|{scene_id}|"
        "{scene_description}|{scene_text}"
    ),
}


def test_identity_sections_constant_holds_the_fifty_two_labels() -> None:
    assert len(extract.IDENTITY_SECTIONS) == 52
    assert len(set(extract.IDENTITY_SECTIONS)) == 52
    assert len(extract.IDENTITY_BEHAVIOR_SECTIONS) == 29
    assert len(extract.BIG_FIVE_FACETS) == 15
    assert len(extract.JUNG_FUNCTIONS) == 8
    assert "bigfive.emotional_volatility" in extract.IDENTITY_SECTIONS
    assert "jung.Ni" in extract.IDENTITY_SECTIONS
    assert "reaction.to_events.own_error_exposed" in extract.IDENTITY_SECTIONS


def test_run_identity_obs_writes_one_line_per_scene(tmp_path, monkeypatch) -> None:
    client = _FakeIdentityClient([{
        "scene_ref": "model supplied value is replaced",
        "relevant": True,
        "observations": [{
            "section": "speech.quirk",
            "note": "Announces a fixed seating rule.",
            "quote": "That is my chair.",
        }],
    }])
    output_path = tmp_path / "identity_pass1.jsonl"
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)

    obs_results = extract.run_identity_obs(
        client=client,
        model="offline-model",
        character="Alex",
        scenes=[_scene(1, 1, 1), _scene(1, 1, 2)],
        output_path=output_path,
        prompts=IDENTITY_PROMPTS,
    )

    written = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(written) == 2
    assert written == obs_results
    assert [record["scene_ref"] for record in written] == [
        "S01E01 Scene 1",
        "S01E01 Scene 2",
    ]
    assert written[0]["relevant"] is True
    assert written[0]["observations"][0]["section"] == "speech.quirk"
    assert len(client.calls) == 2


def test_run_identity_obs_drops_observations_without_quote(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    client = _FakeIdentityClient([{
        "relevant": True,
        "observations": [
            {"section": "personality_trait", "note": "Kept.", "quote": "That is my chair."},
            {"section": "personality_trait", "note": "No quote key."},
            {"section": "personality_trait", "note": "Blank quote.", "quote": "   "},
        ],
    }])
    output_path = tmp_path / "identity_pass1.jsonl"
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)

    obs_results = extract.run_identity_obs(
        client=client,
        model="offline-model",
        character="Alex",
        scenes=[_scene(1, 1, 1)],
        output_path=output_path,
        prompts=IDENTITY_PROMPTS,
    )

    assert [obs["note"] for obs in obs_results[0]["observations"]] == ["Kept."]
    assert "2 dropped (no quote)" in capsys.readouterr().out


def test_run_identity_obs_drops_unknown_sections(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    client = _FakeIdentityClient([{
        "relevant": True,
        "observations": [
            {"section": "jung.Ti", "note": "Kept.", "quote": "Define 'friend'."},
            {"section": "bigfive.not_a_facet", "note": "Bad facet.", "quote": "..."},
            {"section": "prefers_terse_replies", "note": "Bad label.", "quote": "..."},
        ],
    }])
    output_path = tmp_path / "identity_pass1.jsonl"
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)

    obs_results = extract.run_identity_obs(
        client=client,
        model="offline-model",
        character="Alex",
        scenes=[_scene(1, 1, 1)],
        output_path=output_path,
        prompts=IDENTITY_PROMPTS,
    )

    assert [obs["section"] for obs in obs_results[0]["observations"]] == ["jung.Ti"]
    assert "2 dropped (unknown section)" in capsys.readouterr().out


def test_run_identity_obs_records_parse_error(tmp_path, monkeypatch) -> None:
    class _BrokenClient(_FakeIdentityClient):
        def chat(self, **request: object) -> str:
            self.calls.append(request)
            return "not json at all"

    output_path = tmp_path / "identity_pass1.jsonl"
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)

    obs_results = extract.run_identity_obs(
        client=_BrokenClient([]),
        model="offline-model",
        character="Alex",
        scenes=[_scene(1, 1, 1)],
        output_path=output_path,
        prompts=IDENTITY_PROMPTS,
    )

    assert obs_results[0] == {
        "scene_ref": "S01E01 Scene 1",
        "relevant": False,
        "observations": [],
        "parse_error": True,
    }


def test_run_identity_obs_resumes_from_existing_output(
    tmp_path,
    monkeypatch,
) -> None:
    output_path = tmp_path / "identity_pass1.jsonl"
    already_done = {
        "scene_ref": "S01E01 Scene 1",
        "relevant": False,
        "observations": [],
    }
    output_path.write_text(
        json.dumps(already_done) + "\n",
        encoding="utf-8",
    )
    client = _FakeIdentityClient([{
        "relevant": True,
        "observations": [{
            "section": "act",
            "note": "Corrects a roommate mid-sentence.",
            "quote": "That is my chair.",
        }],
    }])
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)

    obs_results = extract.run_identity_obs(
        client=client,
        model="offline-model",
        character="Alex",
        scenes=[_scene(1, 1, 1), _scene(1, 1, 2)],
        output_path=output_path,
        prompts=IDENTITY_PROMPTS,
    )

    assert len(client.calls) == 1
    assert obs_results[0] == already_done
    assert obs_results[1]["scene_ref"] == "S01E01 Scene 2"
    written = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(written) == 2


def test_identity_cli_builds_the_identity_pass1_output_path(
    tmp_path,
    monkeypatch,
) -> None:
    client = _FakeIdentityClient([{"relevant": False, "observations": []}])
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-key")
    monkeypatch.setattr(extract.time, "sleep", lambda _: None)
    monkeypatch.setattr(extract, "OpenRouterClient", lambda api_key: client)
    monkeypatch.setattr(
        extract,
        "load_scenes",
        lambda character, seasons, transcripts_dir: [_scene(1, 1, 1), _scene(1, 1, 2)],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "extract.py",
            "--character", "Alex",
            "--seasons", "1",
            "--identity",
            "--pilot",
            "--pilot-size", "1",
            "--output-dir", str(tmp_path),
        ],
    )

    extract.main()

    output_path = tmp_path / "alex_s01_pilot1_identity_pass1.jsonl"
    assert output_path.exists()
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == extract.DEFAULT_PASS1_MODEL
