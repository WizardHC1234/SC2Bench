"""A base that is evacuating must not countermand the workers' escape."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_attack_during_mineral_line_evacuation(monkeypatch, tmp_path, race):
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sharpy.managers.core.roles import UnitTask
    from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe

    attacked = False
    samples = []
    original = PlanZoneDefenseSafe.worker_defence

    async def check(self, defenders, required, center, zone, tags, workers):
        await original(self, defenders, required, center, zone, tags, workers)
        if attacked and zone.needs_evacuation:
            pulled = sum(self.roles.unit_role(w) == UnitTask.Defending for w in self.ai.workers)
            samples.append((self.ai.time, len(self.ai.workers), pulled))

    async def collect(act):
        nonlocal attacked
        ai = act.ai
        if ai.time > 301 and not attacked:
            attacked = True
            point = ai.start_location.towards(act.zone_manager.own_main_zone.mineral_line_center, 5)
            await ai.client.debug_create_unit([[U.MARAUDER, 10, point, 3 - ai.player_id]])

    monkeypatch.setattr(PlanZoneDefenseSafe, "worker_defence", check)
    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=340))
        for _ in range(16):
            _, _, done, _ = drive(env, [_wait(20)])
            if done or len(samples) >= 3:
                break
        assert len(samples) >= 3 and samples[0][1] > 0
        assert max(pulled for _, _, pulled in samples) == 0, samples[:5]
    finally:
        env.close()


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_opening_transfer_survives_end_of_raid(monkeypatch, tmp_path, race):
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sharpy.managers.core.roles import UnitTask
    from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe

    state = {}
    moving = set()
    recalled = set()
    arrived = set()
    original = PlanZoneDefenseSafe.worker_defence

    async def check(self, defenders, required, center, zone, tags, workers):
        await original(self, defenders, required, center, zone, tags, workers)
        if zone is not self.zone_manager.own_main_zone or "raid" not in state:
            return
        if zone.needs_evacuation:
            state["alert"] = True
        patches = {field.tag for field in self.zone_manager.expansion_zones[2].mineral_fields}
        for worker in zone.our_workers:
            if worker.orders and isinstance(worker.orders[-1].target, int) and worker.orders[-1].target in patches:
                moving.add(worker.tag)
            if (zone.needs_evacuation or worker.tag in moving) and self.roles.unit_role(worker) == UnitTask.Defending:
                recalled.add(worker.tag)

    async def collect(act):
        ai = act.ai
        # The natural shares the main's danger radius. Use a separate mineral line.
        destination = act.zone_manager.expansion_zones[2]
        if not state:
            state["expanded"] = True
            await ai.client.debug_create_unit([[ai.townhalls.first.type_id, 1, destination.center_location, ai.player_id]])
        if ai.time > 12 and "raid" not in state:
            state["raid"] = True
            point = ai.start_location.towards(act.zone_manager.own_main_zone.mineral_line_center, 5)
            await ai.client.debug_create_unit([[U.MARAUDER, 6, point, 3 - ai.player_id]])
        arrived.update(w.tag for w in ai.workers.closer_than(10, destination.center_location)
                       if w.tag in moving and w.is_gathering)

    monkeypatch.setattr(PlanZoneDefenseSafe, "worker_defence", check)
    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=60))
        for _ in range(2):
            drive(env, [_wait(20)])
        assert state.get("alert") and moving and arrived
        assert not recalled
    finally:
        env.close()
