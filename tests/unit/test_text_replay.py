import json
from types import SimpleNamespace

import pytest

from sc2bench_env.recording.text_replay import (
    image_rle, _merge_states, tracker_rows, export_match, tracker_tag_from_api, validate_unit_tags,
)


def test_bitmap_rle_keeps_sc2_bit_order_and_row_boundaries():
    grid = SimpleNamespace(size=SimpleNamespace(x=4, y=2), bits_per_pixel=1, data=bytes([0b11000110]))
    assert image_rle(grid)["rows"] == [[[1, 2], [0, 2]], [[0, 1], [1, 2], [0, 1]]]


def test_merge_keeps_each_players_own_orders(tmp_path):
    paths = []
    for player in (1, 2):
        path = tmp_path / f"{player}.jsonl"
        path.write_text("\n".join(json.dumps({"game_loop": loop, "player_id": player,
                                            "orders": [f"player{player}"]}) for loop in (0, 224)), encoding="utf-8")
        paths.append(path)
    result = tmp_path / "merged.jsonl"
    _merge_states(paths, result)
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    assert [r["game_loop"] for r in rows] == [0, 0, 224, 224]
    assert {(r["player_id"], r["orders"][0]) for r in rows} == {(1, "player1"), (2, "player2")}


def test_death_event_retains_owner_and_tag_from_birth():
    events = [
        {"_event": "Tracker.SUnitBornEvent", "_gameloop": 0, "m_controlPlayerId": 2,
         "m_unitTagIndex": 7, "m_unitTagRecycle": 1, "m_unitTypeName": b"SCV"},
        {"_event": "Tracker.SUnitDiedEvent", "_gameloop": 10, "m_unitTagIndex": 7, "m_unitTagRecycle": 1},
    ]
    protocol = SimpleNamespace(decode_replay_tracker_events=lambda _: iter(events), unit_tag=lambda i, r: i * 100 + r)
    rows = list(tracker_rows(protocol, b""))
    assert rows[1]["player_id"] == 2
    assert rows[1]["unit_tag"] == "701"
    assert rows[0]["data"]["m_unitTypeName"] == "SCV"


def test_missing_replay_fails_before_creating_bundle(tmp_path):
    episode, output = tmp_path / "episode", tmp_path / "match"
    episode.mkdir()
    with pytest.raises(FileNotFoundError):
        export_match(episode, output)
    assert not output.exists()


def test_raw_api_tag_links_to_tracker_and_preserves_original(tmp_path):
    # Installed SC2 5.0.16 replay: raw API includes a high word absent in tracker.
    api_tag = "4346347521"
    tag = tracker_tag_from_api(api_tag)
    assert tag == "51380225"
    path = tmp_path / "states.jsonl"
    row = {"kind": "unit", "unit_tag": tag, "api_unit_tag": api_tag}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert validate_unit_tags(path, {tag}) == {"sampled_unit_tags": 1, "all_matched_tracker": True}
    with pytest.raises(ValueError, match="no matching tracker"):
        validate_unit_tags(path, {"1"})
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({**row, "api_unit_tag": str(int(api_tag) + 2**32)}) + "\n")
    with pytest.raises(ValueError, match="Multiple API"):
        validate_unit_tags(path, {tag})
