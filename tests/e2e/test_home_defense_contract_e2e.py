"""Home troops must actually fire without a model dispatching an army group."""
import json
import os
from pathlib import Path
from statistics import median
import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2bench_env import Environment, EpisodeConfig
from tests.e2e.test_expanded_micro_e2e import _install_debug_adapter
from tests.helpers.drive import drive

pytestmark = pytest.mark.skipif(os.environ.get('SC2BENCH_E2E') != '1', reason='real SC2 opt-in')


@pytest.mark.parametrize("race,base,kind,key", [
    ("terran", U.COMMANDCENTER, U.SIEGETANK, "siege_tank"),
    ("protoss", U.NEXUS, U.STALKER, "stalker"),
    ("zerg", U.HATCHERY, U.HYDRALISK, "hydralisk"),
])
def test_remote_expedition_keeps_fighting_despite_home_raid(monkeypatch, tmp_path, race, base, kind, key):
    from tests.e2e.test_base_abilities_e2e import _install

    state, progress = {}, []

    async def collect(act):
        ai = act.ai
        natural = act.zone_manager.own_natural
        goal = natural.center_location
        if not state:
            state["setup"] = ai.time
            await ai.client.debug_create_unit([
                [base, 1, goal, 1], [kind, 5, ai.start_location.towards(ai.game_info.map_center, 6), 1],
            ])
            return
        units = ai.units.of_type({kind, U.SIEGETANKSIEGED})
        if not units or not natural.is_ours:
            return
        if "raid" not in state and units.closest_distance_to(goal) > 42:
            state["raid"] = ai.time
            # Keep the raid active while the expedition has a separate target.
            await ai.client.debug_control_enemy()
            await ai.client.debug_create_unit([
                [U.MARAUDER, 8, goal.towards(ai.game_info.map_center, 6), 2],
                [U.COMMANDCENTER, 2, units.center.towards(ai.enemy_start_locations[0], 7), 2],
            ])
        if "raid" not in state:
            return
        raiders = [u for u in ai.enemy_units if u.type_id == U.MARAUDER and u.is_visible and not u.is_memory]
        for raider in raiders:
            raider.attack(goal)
        borrowed = units.tags_in(getattr(ai, "bench_emergency_defense_tags", set()))
        if not raiders:
            return
        assert not borrowed, (ai.time, borrowed.tags)
        state.setdefault("first_contact", ai.time)
        if any(u.weapon_cooldown > 0 for u in units):
            state["firing"] = ai.time
        progress.append((ai.time - state["first_contact"], median(u.distance_to(goal) for u in units)))

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    wait = {"name": "advance", "arguments": {"seconds": 2}}
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=95))
        for _ in range(8):
            if obs.own_forces.free.get(key, 0) >= 5:
                break
            obs, _, _, _ = drive(env, [wait])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        order = {"source": "group_0", "units": {key: 5}, "order": "attack", "target": target}
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, wait])
        assert feedback.receipts[0].result == "accepted"
        for _ in range(34):
            _, _, done, _ = drive(env, [wait])
            if done or (progress and progress[-1][0] >= 5 and "firing" in state):
                break
        assert progress and progress[-1][0] >= 5, state
        assert "firing" in state, state
        assert min(distance for _, distance in progress) > 35, progress
    finally:
        env.close()


@pytest.mark.parametrize("race,kind,scout", [
    ("terran", U.MARINE, U.SCV),
    ("protoss", U.ZEALOT, U.PROBE),
    ("zerg", U.ZERGLING, U.DRONE),
])
def test_released_scout_hunter_returns_to_home_pool(monkeypatch, tmp_path, race, kind, scout):
    from tests.e2e.test_base_abilities_e2e import _install
    from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe

    state = {}
    async def collect(act):
        ai = act.ai
        if not state:
            state["setup"] = ai.time
            await ai.client.debug_control_enemy()
            center, ramp = ai.start_location, ai.main_base_ramp.top_center
            await ai.client.debug_create_unit([
                [kind, 1, center.towards(ramp, 4), 1], [scout, 1, center.towards(ramp, 8), 2],
            ])
            return
        for worker in ai.enemy_units.of_type({scout}):
            if worker.is_visible and not worker.is_memory and worker.distance_to(ai.start_location) < 48:
                worker.move(ai.enemy_start_locations[0])

    original = PlanZoneDefenseSafe.execute
    async def observe(act):
        ai = act.ai
        result = await original(act)
        for unit in ai.units.of_type({kind}):
            if unit.tag in act._scout_pursuits:
                state["pursuit"] = unit.tag
            elif unit.tag == state.get("pursuit"):
                if any(cmd.unit.tag == unit.tag and cmd.ability.name.startswith("MOVE")
                       and cmd.target == ai.bench_home_gather.home_point() for cmd in ai.actions):
                    state["released"] = ai.time
                if unit.tag in ai.bench_group0_tags:
                    state["returned"] = ai.time
        return result

    monkeypatch.setattr(PlanZoneDefenseSafe, "execute", observe)
    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race=race, opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=45))
        for _ in range(10):
            _, _, done, _ = drive(env, [{"name": "advance", "arguments": {"seconds": 2}}])
            if done or "returned" in state:
                break
        assert "released" in state and "returned" in state, state
        assert state["released"] < state["returned"]
    finally:
        env.close()


@pytest.mark.parametrize("mixed", [False, True], ids=["ground", "mixed"])
def test_distant_base_defense_moves_home_tanks_with_infantry(monkeypatch, tmp_path, mixed):
    """A raid on the third should move support before the model issues any orders."""
    from sc2.ids.ability_id import AbilityId as A
    from sc2bench_env.backends.sharpy.combat_styles import MARCH_MAX_AHEAD
    from tests.e2e.test_base_abilities_e2e import _install

    state = {}

    async def collect(act):
        ai = act.ai
        if not hasattr(ai, "bench_home_gather"):
            return
        third = act.zone_manager.expansion_zones[2]
        if not state:
            state["start"] = ai.time
            await ai.client.debug_create_unit([
                [U.COMMANDCENTER, 1, act.zone_manager.own_natural.center_location, 1],
                [U.COMMANDCENTER, 1, third.center_location, 1],
            ])
            return
        if len(ai.townhalls.ready) < 3 or not third.is_ours:
            return
        if "home" not in state:
            home = ai.bench_home_gather.home_point()
            state["home"] = home
            await ai.client.debug_create_unit([
                [U.SIEGETANKSIEGED, 6, home.towards(third.center_location, -2), 1],
                [U.MARINE, 20, home.towards(third.center_location, 3), 1],
            ])
            return
        tanks = ai.units.of_type({U.SIEGETANK, U.SIEGETANKSIEGED})
        if "raid" not in state:
            home_tags = getattr(ai, "bench_group0_tags", set())
            parked = [u for u in tanks if u.type_id == U.SIEGETANKSIEGED and u.tag in home_tags]
            if len(parked) < 4 or len(ai.units(U.MARINE).tags & home_tags) < 12:
                return
            state["raid"] = ai.time
            if not mixed:
                # Otherwise VeryEasy withdraws the raiders while tanks are still packing.
                await ai.client.debug_control_enemy()
            state["initial"] = {u.tag: u.distance_to(third.center_location) for u in parked}
            contact = third.center_location.towards(ai.game_info.map_center, 5)
            attackers = [(U.CYCLONE, 2), (U.LIBERATOR, 2)] if mixed else [(U.MARAUDER, 4)]
            await ai.client.debug_create_unit([[kind, n, contact, 2] for kind, n in attackers])
            return
        if not mixed:
            for enemy in ai.enemy_units(U.MARAUDER).visible:
                enemy.attack(third.center_location)
        if mixed and "second_wave" not in state and ai.time > state["raid"] + 3:
            state["second_wave"] = ai.time
            await ai.client.debug_create_unit([
                [U.MARAUDER, 4, third.center_location.towards(ai.game_info.map_center, 5), 2],
            ])
        borrowed = getattr(ai, "bench_emergency_defense_tags", set())
        front = ai.units(U.MARINE).tags_in(borrowed)
        support = tanks.tags_in(borrowed)
        if front:
            state.setdefault("infantry", ai.time)
        if front and support:
            state.setdefault("first_support", len(support))
            state["peak_support"] = max(state.get("peak_support", 0), len(support))
            goal = third.center_location
            distance = front.closest_distance_to(goal)
            state.setdefault("front_start", distance)
            state["front_progress"] = state["front_start"] - distance
            gap = support.closest_distance_to(goal) - distance
            state["max_gap"] = max(state.get("max_gap", 0), gap)
        for tank in tanks:
            if tank.tag not in state["initial"] or tank.tag not in borrowed:
                continue
            if any(o.ability.id == A.UNSIEGE_UNSIEGE for o in tank.orders):
                state.setdefault("packing", ai.time)
            if tank.distance_to(third.center_location) < state["initial"][tank.tag] - 3:
                state.setdefault("moving", ai.time)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(opponent="veryeasy", map_name="KairosJunctionLE", seed=1,
                                game_time_limit_seconds=60))
        for _ in range(12):
            drive(env, [{"name": "advance", "arguments": {"seconds": 1}}])
            if "moving" in state and state.get("front_progress", 0) > 8:
                break
        assert "infantry" in state and "packing" in state and "moving" in state, state
        assert state["packing"] <= state["infantry"] + 1, state
        assert state["front_progress"] > 8, state
        # Allow one game update of travel between detecting a gap and stopping.
        assert state["max_gap"] <= MARCH_MAX_AHEAD + 2.5, state
        if mixed:
            assert state["peak_support"] > state["first_support"], state
    finally:
        env.close()


def test_group0_kills_attackers_without_army_orders(monkeypatch, tmp_path):
    async def setup(act):
        if (getattr(act, 'spawned_defense_units', False) or not hasattr(act.ai, 'bench_home_gather')
                or act.ai.time < 2):
            return
        act.spawned_defense_units = True
        point = act.ai.bench_home_gather.home_point()
        # Place the raid inside the defended plateau. Spawning toward the
        # enemy main can put stationary units below the ramp, out of sight.
        await act.ai.client.debug_create_unit([
            [U.MARINE, 12, point, 1],
            [U.ZERGLING, 8, point.towards(act.ai.start_location, 5), 2],
        ])

    adapter = _install_debug_adapter(monkeypatch, setup)
    env = Environment('sharpy', record_dir=tmp_path)
    enemy_counts, warnings, contact = [], [], False
    try:
        env.reset(EpisodeConfig(opponent='veryeasy', game_time_limit_seconds=90))
        for _ in range(20):
            obs, feedback, done, _ = drive(env, [{'name': 'advance', 'arguments': {'seconds': 2}}])
            ai = adapter.debug_setup.ai
            # Sharpy keeps the last known positions of retreating units.
            enemy_counts.append(sum(u.type_id == U.ZERGLING and u.is_visible
                                    and not u.is_memory and not u.is_snapshot for u in ai.enemy_units))
            contact |= bool(ai.bench_group0_engaged)
            warnings.extend(e for e in feedback.events if e['type'] == 'execution_warning')
            if done:
                break
        kills = ai.lost_units_manager.enemy_lost_type(U.ZERGLING)
        evidence = dict(enemy_counts=enemy_counts, confirmed_kills=kills, contact=contact, warnings=warnings,
                        own_marines=sum(u.type_id == U.MARINE for u in ai.units),
                        record_directory=str(env.record_path))
        report = Path('analysis/platform_audit/home_defense_contract.json')
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
        assert max(enemy_counts) > 0 and enemy_counts[-1] == 0, evidence
        assert kills > 0, evidence
        assert evidence['own_marines'] > 0, evidence
        assert not warnings, evidence
    finally:
        env.close()
