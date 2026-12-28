"""A mixed attack column must get through its own tanks at the natural."""
from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


def test_attack_column_clears_the_natural(monkeypatch, tmp_path):
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.position import Point2
    from sc2bench_env import Environment, EpisodeConfig

    # Preserve spawn order. The three deployed tanks at the front of this
    # list are selected for the attack, leaving six guards in the choke.
    siege, tank = U.SIEGETANKSIEGED, U.SIEGETANK
    marine, marauder = U.MARINE, U.MARAUDER
    troops = [
        (siege, 114.5205, 52.5325), (siege, 114.375, 56.3037), (siege, 112.2717, 52.0034),
        (siege, 108.9873, 54.688), (siege, 111.3191, 54.3774), (tank, 113.4402, 54.9109),
        (siege, 111.4753, 58.1875), (tank, 115.0166, 54.458), (siege, 110.6125, 55.8215),
        (marine, 112.4824, 54.4954), (marine, 113.0369, 52.9126), (marine, 111.5632, 56.5056),
        (marauder, 113.7515, 57.6831), (marine, 113.948, 51.4924), (marine, 113.3125, 51.7549),
        (marine, 112.2236, 53.5471), (marine, 112.1362, 56.125), (marine, 111.4749, 57.1875),
        (marine, 113.6782, 50.8591), (marine, 112.2175, 57.3994), (marine, 112.2661, 55.1494),
        (marine, 111.6875, 55.5659), (marine, 112.8181, 53.8948), (marauder, 112.5994, 58.282),
        (marine, 114.1396, 53.5625),
    ]
    state = {}

    async def watch(act):
        ai = act.ai
        if not state:
            state["base"] = True
            await ai.client.debug_control_enemy()
            jobs = [[U.ORBITALCOMMAND, 1, Point2((122.5, 50.5)), ai.player_id]]
            for point in (Point2((111.5, 60.5)), Point2((106.5, 65.5))):
                jobs.append([U.BUNKER, 1, point, ai.player_id])
                jobs.append([marine, 4, point.offset((1, -2)), ai.player_id])
            await ai.client.debug_create_unit(jobs)
        elif "troops" not in state and ai.time >= 2:
            state["troops"] = True
            await ai.client.debug_create_unit([[kind, 1, Point2((x, y)), ai.player_id] for kind, x, y in troops])
        elif "column" in state or getattr(ai, "bench_combat_tags", None):
            if "column" not in state:
                state["column"] = set(ai.bench_combat_tags)
                state["guards"] = ai.units.of_type({tank, siege}).tags - state["column"]
            # Keep the original tags even if a straggler leaves the mission.
            column = ai.units.tags_in(state["column"])
            state["through"] = column.further_than(49, ai.start_location).tags
            state["restored"] = ai.units(siege).closer_than(10, Point2((112, 55))).tags

    _install(monkeypatch, watch)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=3, game_time_limit_seconds=90))
        units = {"marine": 14, "marauder": 2, "siege_tank": 3}
        for _ in range(11):
            if all(obs.own_forces.free.get(k, 0) >= n for k, n in units.items()):
                break
            obs, *_ = drive(env, [_wait(1)])
        order = dict(source="group_0", units=units, order="attack", target="zone_11")
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait(20)])
        assert feedback.receipts[0].result == "accepted"
        for _ in range(2):
            drive(env, [_wait(20)])
        assert len(state["column"]) == 19 and len(state["guards"]) == 6
        assert state["through"] == state["column"]
        assert state["restored"] == state["guards"]
    finally:
        env.close()
