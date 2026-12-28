"""A wounded air attacker enters range during an attack on a Pylon."""
from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


def test_stalker_finishes_air_attacker_before_resuming_pylon_attack(monkeypatch, tmp_path):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    state = {}

    async def watch(act):
        ai = act.ai
        if not state:
            state["home"] = ai.start_location
            origin = ai.start_location.towards(ai.game_info.map_center, 6)
            await ai.client.debug_create_unit([[U.STALKER, 1, origin, 1]])
            return
        if state.get("tag") in ai.state.dead_units:
            state["killed"] = ai.state.game_loop
        if not ai.units(U.STALKER):
            return
        stalker = ai.units(U.STALKER).first
        spot = stalker.position.towards(ai.game_info.map_center, 3)
        if "pylon" not in state and stalker.distance_to(state["home"]) > 42 and ai.in_placement_grid(spot):
            state["pylon"] = True
            await ai.client.debug_create_unit([[U.PYLON, 1, spot, 2]])
        if "air" not in state and ai.enemy_structures(U.PYLON) and stalker.weapon_cooldown > 16:
            state["air"] = True
            await ai.client.debug_create_unit([[U.VOIDRAY, 1, spot, 2]])
        if "tag" not in state and ai.enemy_units(U.VOIDRAY):
            target = ai.enemy_units(U.VOIDRAY).first
            state["tag"] = target.tag
            await ai.client.debug_set_unit_value([target.tag], 2, 30)
            await ai.client.debug_set_unit_value([target.tag], 3, 1)
        if "tag" in state and ai.enemy_structures(U.PYLON):
            pylon = ai.enemy_structures(U.PYLON).first
            hp = round(pylon.health + pylon.shield)
            if hp < state.setdefault("initial_hp", hp):
                state.setdefault("resumed", ai.state.game_loop)

    _install(monkeypatch, watch)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race="protoss", enemy_race="protoss", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=90))
        for _ in range(8):
            if obs.own_forces.free.get("stalker") == 1:
                break
            obs, *_ = drive(env, [_wait(1)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        attack = {"source": "group_0", "units": {"stalker": 1}, "order": "attack", "target": target}
        _, feedback, *_ = drive(env, [{"name": "dispatch_group", "arguments": attack}, _wait(28)])
        assert feedback.receipts[0].result == "accepted"
        assert "killed" in state and "resumed" in state, state
        assert state["killed"] < state["resumed"], state
    finally:
        env.close()
