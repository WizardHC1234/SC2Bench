"""Expose parallel search assignments without internal unit identifiers."""
from sc2bench_env.interface.observation_text import clear_search_lines


def test_clear_search_shows_each_party_destination():
    lines = clear_search_lines({"search": {
        "visited": 5, "total": 20, "sweeps": 0,
        "parties": [{"units": 6, "zone": "zone_3"},
                    {"units": 5, "zone": "zone_9"}],
    }})
    assert "Search parties: 6 units -> zone_3; 5 units -> zone_9" in "\n".join(lines)


def test_clear_search_preserves_unknown_party_location():
    text = "\n".join(clear_search_lines({"search": {
        "parties": [{"units": 3, "zone": None}],
    }}))
    assert "3 units -> unknown" in text


def test_non_search_groups_do_not_acquire_party_feedback():
    assert clear_search_lines({"style": "attack", "alive": {"marine": 8}}) == []
