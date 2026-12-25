"""Real dispatch, march, engagement and reporting with mixed groups."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as requires_sc2
from tests.helpers.drive import drive


pytestmark = requires_sc2


@pytest.mark.parametrize("race,body,escort", [
    ("terran", "marine", "raven"),
    ("protoss", "stalker", "observer"),
    ("zerg", "hydralisk", "overseer"),
])
def test_escort_and_weapon_feedback(monkeypatch, tmp_path, race, body, escort):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    force = {body: 9, escort: 1}
    soldier, aircraft = U[body.upper()], U[escort.upper()]
    state = {}

    async def observe(act):
        ai = act.ai
        if not state:
            state["home"] = ai.start_location
            await ai.client.debug_control_enemy()
            if race == "zerg":
                await ai.client.debug_upgrade()
            origin = ai.start_location.towards(ai.game_info.map_center, 7)
            await ai.client.debug_create_unit([[soldier, 9, origin, 1], [aircraft, 1, origin, 1]])
            return
        members = ai.units.tags_in(getattr(ai, "bench_combat_tags", set()))
        if not members:
            return
        if "escort" not in state:
            state["escort"] = members(aircraft).first.tag
            if race == "zerg":
                state["wounded"] = members(soldier).first.tag
                await ai.client.debug_set_unit_value([state["wounded"]], 2, 20)
        ground = members.not_flying
        if not ground:
            return
        if "contact" not in state and ground.closest_distance_to(state["home"]) > 31:
            if race == "zerg":
                wounded = members(soldier).find_by_tag(state["wounded"])
                assert wounded is not None and wounded.distance_to(ground.center) <= wounded.sight_range
            state["contact"] = ai.time
            lead = ground.closest_to(ai.enemy_start_locations[0])
            spot = lead.position.towards(ai.enemy_start_locations[0], 5)
            await ai.client.debug_create_unit([[U.MARINE, 6, spot, 2]])
        # Keep the test opponents at contact instead of letting the AI recall them.
        for enemy in ai.enemy_units(U.MARINE).visible:
            if not enemy.orders:
                enemy.hold_position()
        firing = [u for u in ground if u.weapon_cooldown > 0]
        if firing and not state.get("fired"):
            state["fired"] = True
            support = members.find_by_tag(state["escort"])
            assert support is not None
            assert any(support.distance_to(u) <= support.sight_range for u in firing)

    _install(monkeypatch, observe)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=70))
        for _ in range(8):
            if all(obs.own_forces.free.get(k, 0) >= n for k, n in force.items()):
                break
            obs, *_ = drive(env, [_wait(1)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        attack = {"source": "group_0", "units": force, "order": "attack", "target": target}
        obs, feedback, *_ = drive(env, [{"name": "dispatch_group", "arguments": attack}, _wait(3)])
        assert feedback.receipts[0].result == "accepted"
        reported = False
        for _ in range(22):
            obs, *_ = drive(env, [_wait(1)])
            group = obs.combat["group_1"]
            cooling = group.get("weapon_cooldowns", {}).get("members", {})
            if cooling:
                assert set(cooling) == {body}
                assert cooling[body] == group["weapon_cooldown_active_count"]
                reported = True
        assert reported and state.get("fired"), state
    finally:
        env.close()


@pytest.mark.parametrize("race,body,escort", [
    ("terran", "marine", "raven"),
    ("protoss", "stalker", "observer"),
    ("protoss", "phoenix", "warp_prism"),  # A ground squad can board the transport.
    ("zerg", "hydralisk", "overseer"),
])
@pytest.mark.parametrize("resume", ["new_order", "reinforce"])
def test_lost_escort_waits_for_support_or_orders(monkeypatch, tmp_path, race, body, escort, resume):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    force = {body: 4, escort: 1}
    soldier, aircraft = U[body.upper()], U[escort.upper().replace("_", "")]
    state = {}
    samples = []

    async def observe(act):
        ai = act.ai
        if not state:
            origin = ai.start_location.towards(ai.game_info.map_center, 7)
            await ai.client.debug_create_unit([[soldier, 4, origin, 1], [aircraft, 1, origin, 1]])
            state["ready"] = True
            return
        group = ai.units.tags_in(getattr(ai, "bench_combat_tags", set()))
        if not group(aircraft):
            return
        plane = group(aircraft).first
        samples.append((ai.time, plane.position, plane.distance_to(ai.enemy_start_locations[0])))
        if state.pop("reinforce", False):
            origin = ai.start_location.towards(ai.game_info.map_center, 7)
            await ai.client.debug_create_unit([[soldier, 4, origin, 1]])
        if state.pop("remove", False):
            assert len(group(soldier)) == 4
            await ai.client.debug_kill_unit(list(group(soldier).tags))
        if not group(soldier):
            state.setdefault("alone", ai.time)

    _install(monkeypatch, observe)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=75))
        for _ in range(8):
            if all(obs.own_forces.free.get(k, 0) >= n for k, n in force.items()):
                break
            obs, *_ = drive(env, [_wait(1)])
        zones = {z["zone_role"]: z["zone_id"] for z in obs.zone_state}
        attack = {"source": "group_0", "units": force, "order": "attack", "target": zones["enemy_main"]}
        _, feedback, *_ = drive(env, [{"name": "dispatch_group", "arguments": attack}, _wait(12)])
        assert feedback.receipts[0].result == "accepted"
        assert samples[0][2] - samples[-1][2] > 8
        state["remove"] = True
        obs, *_ = drive(env, [_wait(9)])
        assert obs.combat["group_1"]["alive"].get(escort) == 1
        assert obs.combat["group_1"]["phase"] == "awaiting_escort"
        quiet = [p for t, p, _ in samples if t >= state["alone"] + 2]
        assert len(quiet) >= 5
        drift = max(quiet[0].distance_to(p) for p in quiet)
        before = samples[-1][2]
        if resume == "reinforce":
            state["reinforce"] = True
            for _ in range(12):
                obs, *_ = drive(env, [_wait(1)])
                assert obs.combat["group_1"]["phase"] == "awaiting_escort"
                if obs.own_forces.free.get(body) == 4:
                    break
            assert obs.own_forces.free.get(body) == 4, obs.own_forces
            add = {"source": "group_0", "destination": "group_1", "units": {body: 4}}
            obs, feedback, *_ = drive(env, [{"name": "reinforce_group", "arguments": add}, _wait(10)])
            assert feedback.receipts[0].result == "accepted"
            for _ in range(2):
                obs, *_ = drive(env, [_wait(8)])
            assert obs.combat["group_1"]["target"] == zones["enemy_main"]
            assert obs.combat["group_1"]["alive"].get(body) == 4
        else:
            order = {"group": "group_1", "target": zones["enemy_natural"]}
            obs, feedback, *_ = drive(env, [{"name": "attack_group", "arguments": order}, _wait(6)])
            assert feedback.receipts[0].result == "accepted"
            assert obs.combat["group_1"]["target"] == zones["enemy_natural"]
        assert obs.combat["group_1"]["phase"] != "awaiting_escort"
        assert obs.combat["group_1"]["alive"].get(escort) == 1
        print("ESCORT_METRIC", escort, "drift", round(drift, 2), resume, round(before - samples[-1][2], 2))
        assert before - samples[-1][2] > 5
        assert drift < 2, (escort, drift)
    finally:
        env.close()
