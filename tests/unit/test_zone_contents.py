"""Zone contents distinguish own state, current enemy evidence, and history."""

from types import SimpleNamespace as NS

from sc2bench_env.backends.sharpy.zone_contents import (
    ZoneEnemyTracker,
    is_currently_visible_enemy,
    normalized_unit_name,
    summarize_entities,
)
from sc2bench_env.backends.sharpy.state_reader import _place_loaded_passengers_with_transport


class Adapter:
    ALIASES = {
        "SCV": "scv",
        "MEDIVAC": "medivac",
        "SIEGETANKSIEGED": "siege_tank",
        "COMMANDCENTER": "command_center",
    }

    def normalize_unit_name(self, name):
        return self.ALIASES.get(name)


def entity(tag, raw="ZERGLING", *, name="Zergling", structure=False,
           x=0, y=0, visible=True, memory=False, snapshot=False,
           hallucination=False, health=100, passengers=None):
    point = NS(x=x, y=y)
    return NS(tag=tag, type_id=NS(name=raw), name=name,
              is_structure=structure, position=point, x=x, y=y,
              is_visible=visible, is_memory=memory, is_snapshot=snapshot,
              is_hallucination=hallucination, health=health,
              passengers=list(passengers or []))


def test_zone_living_units_exclude_warp_ins_without_changing_visible_enemies():
    ready, pending = entity(1, "STALKER", name="Stalker"), entity(2, "STALKER", name="Stalker")
    ready.build_progress, pending.build_progress = 1, .25
    assert summarize_entities([ready, pending], Adapter(), own=True)["units"] == {"stalker": 1}
    assert summarize_entities([ready, pending], Adapter())["units"] == {"stalker": 2}


def test_zone_reports_actual_gate_forms_during_and_after_conversion():
    from sc2bench_env.adapters.llm.tool_results import render_tool_result
    from sc2bench_env.backends.sharpy.races.protoss import ProtossAdapter
    from sc2bench_env.interface.observations import render_brief_observation_text
    from sc2bench_env.runtime.query_tools import query_zone_state

    adapter = ProtossAdapter()
    gateway = entity(1, "GATEWAY", name="Gateway", structure=True)
    converted = entity(2, "WARPGATE", name="WarpGate", structure=True)
    pending = entity(3, "WARPGATE", name="WarpGate", structure=True)
    pending.build_progress = .5
    own = summarize_entities([gateway, converted, pending], adapter, own=True)
    assert own["buildings"] == {"gateway": 1, "warpgate": 2}
    assert own["under_construction"] == {"warpgate": 1}
    zone = {"zone_id": "zone_0", "known_owner": "self", "own_contents": own}
    obs = {"game": {"race": "protoss"}, "zone_state": [zone],
           "building": {"gateway": {"completed": 1}, "warpgate": {"completed": 1, "under_construction": 1}}}
    text = render_brief_observation_text(obs)
    assert "Completed buildings by zone:\nzone_0: gateway 1, warpgate 1" in text
    assert "Under construction by zone:\nzone_0: warpgate 1" in text
    gateway.type_id.name = "WARPGATE"
    pending.build_progress = 1
    zone["own_contents"] = summarize_entities([gateway, converted, pending], adapter, own=True)
    obs["building"] = {"warpgate": {"completed": 3}}
    assert "zone_0: warpgate 3" in render_brief_observation_text(obs)
    assert "completed buildings=warpgate x3" in render_tool_result(
        "query_zone_state", query_zone_state(obs, ["zone_0"]))

    tracker = ZoneEnemyTracker()
    ai = NS(is_visible=lambda _: False)
    for units, key in (([converted], "visible_enemy_contents"), ([], "last_seen_enemy_contents")):
        row = tracker.observe(ai=ai, adapter=adapter, visible_by_zone={"zone_1": units})["zone_1"]
        assert row[key]["buildings"] == {"warpgate": 1}


def test_own_building_status_splits_counts_without_changing_enemy_inventory():
    from sc2bench_env.interface.observation_text import content
    complete = entity(1, "COMMANDCENTER", structure=True)
    partial = entity(2, "COMMANDCENTER", structure=True)
    complete.build_progress, partial.build_progress = 1, 0.42
    buildings = [complete, partial, partial]
    own = summarize_entities(buildings, Adapter(), own=True)
    assert own["buildings"] == {"command_center": 2}
    assert own["under_construction"] == {"command_center": 1}
    assert content(own) == "completed buildings: command_center 1; under construction: command_center 1"
    assert "under_construction" not in summarize_entities(buildings, Adapter())


def test_own_contents_include_structures_forms_and_loaded_passengers_once():
    passenger = entity(3, "SIEGETANKSIEGED", name="Siege Tank (Sieged)")
    transport = entity(2, "MEDIVAC", name="Medivac", passengers=[passenger])
    values = summarize_entities([
        entity(1, "SCV", name="SCV"),
        transport,
        passenger,  # transition frame: also still present outside cargo
        entity(4, "COMMANDCENTER", name="Command Center", structure=True),
    ], Adapter(), include_loaded_passengers=True)
    assert values == {
        "units": {"medivac": 1, "scv": 1, "siege_tank": 1},
        "buildings": {"command_center": 1},
    }


def test_loaded_passenger_follows_transport_zone_across_boundary_once():
    passenger = entity(3, "SIEGETANKSIEGED", name="Siege Tank (Sieged)")
    transport = entity(2, "MEDIVAC", name="Medivac", passengers=[passenger])
    assigned = {"zone_0": [passenger], "zone_1": [transport]}
    _place_loaded_passengers_with_transport(assigned)
    assert passenger not in assigned["zone_0"]
    assert assigned["zone_1"] == [transport, passenger]
    totals = {zone: summarize_entities(items, Adapter()) for zone, items in assigned.items()}
    assert totals["zone_0"]["units"] == {}
    assert totals["zone_1"]["units"] == {"medivac": 1, "siege_tank": 1}


def test_cross_race_name_uses_game_data_display_name():
    cannon = entity(1, "PHOTONCANNON", name="Photon Cannon", structure=True)
    assert normalized_unit_name(cannon, Adapter()) == "photon_cannon"


def test_current_enemy_filter_rejects_fog_snapshot_hallucination_and_dead():
    assert is_currently_visible_enemy(entity(1))
    assert not is_currently_visible_enemy(entity(1, visible=False))
    assert not is_currently_visible_enemy(entity(1, memory=True))
    assert not is_currently_visible_enemy(entity(1, snapshot=True))
    assert not is_currently_visible_enemy(entity(1, hallucination=True))
    assert not is_currently_visible_enemy(entity(1, health=0))


def test_visible_deaths_are_not_reported_as_missing_contacts_or_fog_history():
    from sc2bench_env.adapters.llm.tool_results import _render_zone_state
    from sc2bench_env.interface.observations import render_brief_observation_text, render_observation_text
    from sc2bench_env.runtime.query_tools import query_zone_state

    for kind in ("Marine", "Zealot", "Zergling"):
        tracker = ZoneEnemyTracker()
        ai = NS(state=NS(dead_units=set()), is_visible=lambda p: True)
        known = [entity(i, kind.upper(), name=kind) for i in (1, 2, 3)]

        def frame(units):
            return tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={"z": units})["z"]

        frame(known)
        ai.state.dead_units = {1, 999}
        frame([known[2]])
        row = frame([known[2]])  # repeated read of the decision
        assert row["observed_enemy_losses"] == {kind.lower(): 1}
        assert row["recent_enemy_contacts"][kind.lower()]["count"] == 1
        assert row["visible_enemy_contents"]["units"] == {kind.lower(): 1}
        assert not row["last_seen_enemy_contents"]["units"]
        obs = {"zone_state": [dict(zone_id="z", **row)]}
        for text in (render_brief_observation_text(obs), render_observation_text(obs),
                     _render_zone_state(query_zone_state(obs, ["z"]))):
            assert f"Observed enemy losses since last decision: {kind.lower()} 1" in text
        tracker.begin_interval()
        assert "observed_enemy_losses" not in frame([known[2]])


def test_confirmed_loss_across_decision_boundary_does_not_reveal_hidden_deaths():
    from sc2bench_env.runtime.observation_builder import relevant_zone_ids
    tracker = ZoneEnemyTracker()
    ai = NS(state=NS(dead_units=set()), is_visible=lambda p: False)

    def frame(units):
        return tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={"z": units})["z"]

    frame([entity(1), entity(2, "PYLON", name="Pylon", structure=True)])
    frame([entity(2, "PYLON", name="Pylon", structure=True)])
    tracker.begin_interval()
    ai.state.dead_units = {1, 2, 99}  # 1 had already left vision
    row = frame([])
    assert row["observed_enemy_losses"] == {"pylon": 1}
    assert not row["last_seen_enemy_contents"]["buildings"]
    assert row["last_seen_enemy_contents"]["units"] == {"zergling": 1}
    assert relevant_zone_ids({"zone_state": [{"zone_id": "z", "observed_enemy_losses": {"pylon": 1}}]}) == ["z"]
    tracker.reset()
    assert "observed_enemy_losses" not in frame([])


def _contact(tag, **raw_fields):
    unit = entity(tag, "SIEGETANKSIEGED", visible=False, snapshot=True)
    fields = dict(tag=tag, alliance=4, display_type=1, cloak=3, is_blip=False,
                  is_hallucination=False, health=175)
    unit._proto = NS(**{**fields, **raw_fields})
    return unit


def test_building_edge_sighting_is_history_only_until_the_site_is_revisited():
    tracker = ZoneEnemyTracker()
    building = _contact(11)
    building.type_id = NS(name="PYLON")
    building.name = "Pylon"
    building.is_structure = True

    def frame(t, units, visible=False):
        return tracker.observe(ai=NS(is_visible=lambda p: visible), adapter=Adapter(),
                               visible_by_zone={"zone_1": units}, now=t)["zone_1"]

    row = frame(4, [building])
    assert not is_currently_visible_enemy(building)
    assert not row["visible_enemy_contents"]["buildings"]
    assert row["last_seen_enemy_contents"]["buildings"] == {"pylon": 1}
    assert "recent_enemy_contacts" not in row
    tracker.begin_interval()
    building._proto.display_type = 2
    assert frame(8, [building])["enemy_information_age_seconds"] == 4
    assert not frame(9, [], visible=True)["last_seen_enemy_contents"]["buildings"]
    assert not frame(10, [building])["last_seen_enemy_contents"]["buildings"]
    building._proto.display_type = 1
    building.is_flying = True
    assert not frame(11, [building])["last_seen_enemy_contents"]["buildings"]


def test_brief_contacts_reach_both_observation_and_query_after_scout_loss():
    from sc2bench_env.adapters.llm.tool_results import _render_zone_state
    from sc2bench_env.interface.observations import (
        render_brief_observation_text, render_observation_text,
    )
    from sc2bench_env.runtime.observation_builder import relevant_zone_ids
    from sc2bench_env.runtime.query_tools import query_zone_state

    tracker = ZoneEnemyTracker()
    ai = NS(is_visible=lambda _: False)
    def frame(time, enemies):
        return tracker.observe(ai=ai, adapter=Adapter(), now=time,
                               visible_by_zone={"zone_11": enemies})["zone_11"]

    for time in (558.5, 559, 560.7):
        frame(time, [_contact(10001), _contact(10002)])
    row = dict(zone_id="zone_11", **frame(568.3, []))
    assert row["visible_enemy_contents"]["units"] == {}
    assert row["last_seen_enemy_contents"]["units"] == {}
    assert row["recent_enemy_contacts"] == {
        "siege_tank": {"count": 2, "last_seen_seconds_ago": 7.6}}
    obs = {"zone_state": [row]}
    assert relevant_zone_ids(obs) == ["zone_11"]
    for text in (render_brief_observation_text(obs), render_observation_text(obs),
                 _render_zone_state(query_zone_state(obs, ["zone_11"]))):
        assert "siege_tank 2 (last contact 7.6s ago)" in text
        assert "current location unknown" in text
        assert "10001" not in text
    tracker.begin_interval()
    assert "recent_enemy_contacts" not in frame(599, [])


def test_contact_filter_excludes_fog_memory_hidden_and_non_enemy_units():
    invalid = [_contact(1, display_type=2), _contact(2, display_type=3),
               _contact(3, is_hallucination=True), _contact(4, is_blip=True),
               _contact(5, health=0), _contact(6, alliance=1), _contact(7, cloak=1),
               _contact(8, cloak=0), _contact(9)]
    invalid[-1].is_memory = True
    row = ZoneEnemyTracker().observe(ai=NS(), adapter=Adapter(),
                                     visible_by_zone={"zone_0": invalid})["zone_0"]
    assert "recent_enemy_contacts" not in row
    assert not row["visible_enemy_contents"]["units"]


def test_contacts_follow_tag_without_duplicating_visible_or_last_seen_units():
    tracker = ZoneEnemyTracker()
    ai = NS(is_visible=lambda _: False)
    def frame(t, left, right):
        return tracker.observe(ai=ai, adapter=Adapter(), now=t,
                               visible_by_zone={"zone_0": left, "zone_1": right})
    frame(1, [_contact(9)], [])
    moved = frame(2, [], [_contact(9)])
    assert "recent_enemy_contacts" not in moved["zone_0"]
    assert moved["zone_1"]["recent_enemy_contacts"]["siege_tank"]["count"] == 1
    live = frame(3, [], [entity(9, "SIEGETANKSIEGED")])
    assert live["zone_1"]["visible_enemy_contents"]["units"] == {"siege_tank": 1}
    assert "recent_enemy_contacts" not in live["zone_1"]
    history = frame(4, [], [])
    assert "recent_enemy_contacts" not in history["zone_1"]
    assert history["zone_1"]["last_seen_enemy_contents"]["units"] == {"siege_tank": 1}
    tracker.begin_interval()
    relocated = frame(5, [_contact(9)], [])
    assert relocated["zone_0"]["recent_enemy_contacts"]["siege_tank"]["count"] == 1
    assert not relocated["zone_1"]["last_seen_enemy_contents"]["units"]
    tracker.reset()
    assert "recent_enemy_contacts" not in frame(6, [], [])["zone_0"]


def test_visible_enemy_moves_to_history_then_reobserved_position_clears():
    visible_positions = set()
    ai = NS(time=10.0, is_visible=lambda point: (point.x, point.y) in visible_positions)
    tracker = ZoneEnemyTracker()
    zergling = entity(7, x=4, y=5)

    current = tracker.observe(
        ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": [zergling]}, now=10
    )
    assert current["zone_0"]["visible_enemy_contents"]["units"] == {"zergling": 1}
    assert current["zone_0"]["last_seen_enemy_contents"]["units"] == {}
    assert current["zone_0"]["enemy_information_age_seconds"] is None

    zergling.is_visible = False
    zergling.is_memory = True
    history = tracker.observe(
        ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": [zergling]}, now=14.25
    )
    assert history["zone_0"]["visible_enemy_contents"]["units"] == {}
    assert history["zone_0"]["last_seen_enemy_contents"]["units"] == {"zergling": 1}
    assert history["zone_0"]["enemy_information_age_seconds"] == 4.2

    visible_positions.add((4, 5))
    cleared = tracker.observe(
        ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": []}, now=16
    )
    assert cleared["zone_0"]["last_seen_enemy_contents"]["units"] == {}
    assert cleared["zone_0"]["enemy_information_age_seconds"] is None


def test_same_tag_reappearing_in_new_zone_updates_without_stale_duplicate():
    ai = NS(time=0.0, is_visible=lambda point: False)
    tracker = ZoneEnemyTracker()
    tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={
        "zone_0": [entity(9, x=1)], "zone_1": []}, now=0)
    moved = tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={
        "zone_0": [], "zone_1": [entity(9, x=20)]}, now=3)
    assert moved["zone_0"]["last_seen_enemy_contents"]["units"] == {}
    assert moved["zone_1"]["visible_enemy_contents"]["units"] == {"zergling": 1}


def test_information_age_is_oldest_history_and_reset_forgets_episode():
    ai = NS(time=0.0, is_visible=lambda point: False)
    tracker = ZoneEnemyTracker()
    first = entity(1, x=1)
    second = entity(2, raw="PYLON", name="Pylon", structure=True, x=2)
    tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": [first]}, now=1)
    first.is_visible = False
    tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": [second]}, now=4)
    second.is_visible = False
    history = tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": []}, now=9)
    assert history["zone_0"]["last_seen_enemy_contents"] == {
        "units": {"zergling": 1}, "buildings": {"pylon": 1}}
    assert history["zone_0"]["enemy_information_age_seconds"] == 8.0
    tracker.reset()
    reset = tracker.observe(ai=ai, adapter=Adapter(), visible_by_zone={"zone_0": []}, now=10)
    assert reset["zone_0"]["last_seen_enemy_contents"] == {"units": {}, "buildings": {}}
