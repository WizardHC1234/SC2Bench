"""Check that a raid or a distant reinforcement does not reverse a live attack."""
from statistics import median

import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("race,key,bonus", [
    ("terran", "marine", 0), ("protoss", "stalker", 0), ("zerg", "hydralisk", 0),
    ("zerg", "hydralisk", 1), ("protoss", "phoenix", 2),
])
def test_frontline_while_home_is_attacked(monkeypatch, tmp_path, race, key, bonus):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.ids.upgrade_id import UpgradeId
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe

    kind = getattr(U, key.upper())
    foe = U.VIKINGFIGHTER if kind == U.PHOENIX else U.MARAUDER
    state = {}
    borrowed = set()
    active = set()
    original = PlanZoneDefenseSafe._settle_emergency_defenders

    def settle(self, offered, held, command_boundary=0):
        original(self, offered, held, command_boundary)
        if "raid" not in state or not any(
                e.type_id == foe and e.distance_to(self.ai.start_location) < 10
                for e in self.ai.enemy_units):
            return
        for u in self.ai.units(kind):
            if u.weapon_cooldown <= 0 or u.distance_to(self.ai.start_location) < 30:
                continue
            if bonus:
                upgrade = UpgradeId.PHOENIXRANGEUPGRADE if kind == U.PHOENIX else UpgradeId.EVOLVEGROOVEDSPINES
                assert upgrade in self.ai.state.upgrades
            # For an upgraded unit, only count shots in the additional range.
            if not any(e.is_visible and e.type_id == foe and
                       (not bonus or u.distance_to(e) > self.unit_values.real_range(u, e)) and
                       u.distance_to(e) <= self.unit_values.real_range(u, e) + bonus
                       for e in self.ai.enemy_units):
                continue
            active.add(u.tag)
            if u.tag in offered and u.tag in self.ai.bench_emergency_defense_tags:
                borrowed.add(u.tag)

    monkeypatch.setattr(PlanZoneDefenseSafe, "_settle_emergency_defenders", settle)

    async def collect(act):
        ai = act.ai
        if not state:
            state["start"] = ai.time
            if bonus:
                await ai.client.debug_upgrade()
            await ai.client.debug_create_unit([[kind, 5, ai.start_location.towards(ai.game_info.map_center, 6), 1]])
            return
        front = ai.units(kind)
        if not front:
            return
        if "battle" not in state and front.closest_distance_to(ai.start_location) > 40:
            state["battle"] = ai.time
            point = front.center.towards(ai.enemy_start_locations[0], 6 + bonus if bonus else 3)
            await ai.client.debug_create_unit([[foe, 1 if bonus else 3, point, 2]])
        if "battle" in state and "raid" not in state and any(u.weapon_cooldown > 0 for u in front):
            state["raid"] = ai.time
            await ai.client.debug_create_unit([[foe, 5, ai.start_location.towards(ai.game_info.map_center, 6), 2]])

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=90))
        for _ in range(8):
            if obs.own_forces.free.get(key) == 5:
                break
            obs, _, _, _ = drive(env, [_wait(1)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        order = {"source": "group_0", "units": {key: 5}, "order": "attack", "target": target}
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait(2)])
        assert feedback.receipts[0].result == "accepted"
        for _ in range(14):
            _, _, done, _ = drive(env, [_wait(2)])
            if done or active:
                break
        assert active, state
        assert not borrowed, (len(borrowed), len(active), state)
    finally:
        env.close()


@pytest.mark.parametrize("race,key", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "hydralisk")])
def test_distant_reinforcement_keeps_advance(monkeypatch, tmp_path, race, key):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    kind = getattr(U, key.upper())
    distances = []

    async def collect(act):
        ai = act.ai
        if not distances:
            origin = ai.start_location.towards(ai.game_info.map_center, 6)
            await ai.client.debug_create_unit([[kind, 9, origin, ai.player_id]])
        distances.append({u.tag: u.distance_to(ai.enemy_start_locations[0]) for u in ai.units(kind)})

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=90))
        for _ in range(8):
            if obs.own_forces.free.get(key) == 9:
                break
            obs, _, _, _ = drive(env, [_wait(1)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        order = {"source": "group_0", "units": {key: 6}, "order": "attack", "target": target}
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait(20)])
        assert feedback.receipts[0].result == "accepted"
        before = distances[-1]
        front = sorted(before, key=before.get)[:6]
        rear = before.keys() - set(front)
        assert min(before[u] for u in rear) > max(before[u] for u in front) + 22, before
        add = {"source": "group_0", "units": {key: 3}, "destination": "group_1"}
        _, feedback, _, _ = drive(env, [{"name": "reinforce_group", "arguments": add}, _wait(4)])
        assert feedback.receipts[0].result == "accepted"
        # The front has a clear route. Reinforcements may first have to
        # circle the ramp, so check their progress after they can clear it.
        assert median(before[u] - distances[-1][u] for u in front) > 0
        drive(env, [_wait(8)])
        for group in [front, rear]:
            assert median(before[u] - distances[-1][u] for u in group) > 0
    finally:
        env.close()


@pytest.mark.parametrize("race,key", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "roach")])
def test_return_from_raid_rejoins_without_reversing_the_attack(monkeypatch, tmp_path, race, key):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    kind = getattr(U, key.upper())
    state, escorts, after = {}, set(), []

    async def collect(act):
        ai = act.ai
        if not state:
            state["start"] = ai.time
            await ai.client.debug_control_enemy()
            await ai.client.debug_create_unit([[kind, 9, ai.start_location.towards(ai.game_info.map_center, 6), 1]])
            return
        units = ai.units.tags_in(getattr(ai, "bench_combat_tags", set()))
        if not units:
            return
        if "raid" not in state:
            state["raid"] = ai.time
            rear = ai.start_location.towards(ai.game_info.map_center, -7)
            await ai.client.debug_create_unit([[U.MARAUDER, 1 if race == "terran" else 2, rear, 2]])
        attackers = ai.enemy_units(U.MARAUDER).visible
        for enemy in attackers:
            enemy.hold_position()
        if attackers and ai.time - state["raid"] >= 7:
            await ai.client.debug_kill_unit(list(attackers.tags))
        loan = units.tags.intersection(getattr(ai, "bench_emergency_defense_tags", ()))
        if loan:
            escorts.update(loan)
        elif escorts:
            front = units.tags_not_in(escorts)
            after.append((ai.time, median(u.distance_to(ai.enemy_start_locations[0]) for u in front)))

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=70))
        for _ in range(8):
            if obs.own_forces.free.get(key) == 9:
                break
            obs, *_ = drive(env, [_wait(1)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        home = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "own_main")
        order = {"source": "group_0", "units": {key: 9}, "order": "attack", "target": target}
        obs, feedback, *_ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait(2)])
        assert feedback.receipts[0].result == "accepted"
        seen = []
        for _ in range(7):
            row = obs.combat["group_1"]
            assert row["target"] == target and row["alive"][key] == 9
            seen.append(row)
            obs, *_ = drive(env, [_wait(2)])
        assert 0 < len(escorts) < 9
        assert any(r.get("auto_defense_targets") == {home: len(escorts)}
                   and r.get("contact_only_near_defenders") for r in seen)
        assert any(r.get("regrouping") == {key: len(escorts)} and not r.get("auto_defense_units") for r in seen)
        # The column must advance while the released defenders are catching up.
        assert next(d for t, d in after if t - after[0][0] >= 4) < after[0][1]
    finally:
        env.close()


def test_raid_during_warp_in(monkeypatch, tmp_path):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe

    state = {}
    guards = []
    original = PlanZoneDefenseSafe.execute

    async def observe(self):
        result = await original(self)
        for u in self.ai.units(U.STALKER):
            orders = [command for command in self.ai.actions if command.unit.tag == u.tag]
            zones = [i for i, tags in self.defender_tags.items() if u.tag in tags]
            guards.append((u.is_ready, tuple(zones), len(orders)))
        return result

    monkeypatch.setattr(PlanZoneDefenseSafe, "execute", observe)

    async def collect(act):
        ai = act.ai
        natural = act.zone_manager.own_natural.center_location
        if not state:
            state["start"] = ai.time
            await ai.client.debug_all_resources()
            await ai.client.debug_create_unit([
                [U.NEXUS, 1, natural, 1],
                [U.PYLON, 1, natural.towards(ai.start_location, 5), 1],
                [U.WARPGATE, 1, natural.towards(ai.start_location, 8), 1],
                [U.CYBERNETICSCORE, 1, ai.start_location.offset((3, 7)), 1],
            ])
        if "first" not in state and ai.units(U.STALKER).not_ready:
            state["first"] = ai.time
            await ai.client.debug_create_unit([[U.MARAUDER, 2, natural.towards(ai.game_info.map_center, 5), 2]])
        if "second" not in state and "first" in state and ai.time - state["first"] > .8:
            state["second"] = ai.time
            await ai.client.debug_create_unit([[U.MARAUDER, 2, ai.start_location.towards(ai.game_info.map_center, 5), 2]])

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="protoss", enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=70))
        drive(env, [_wait(4)])
        drive(env, [{"name": "train", "arguments": {"target": "stalker", "count": 1}}, _wait(18)])
        assert "second" in state and any(not ready for ready, _, _ in guards)
        assert any(ready and zones and n for ready, zones, n in guards)
        assert not any(len(zones) > 1 or n > 1 for ready, zones, n in guards if ready)
        assert not any(zones for ready, zones, _ in guards if not ready)
    finally:
        env.close()
