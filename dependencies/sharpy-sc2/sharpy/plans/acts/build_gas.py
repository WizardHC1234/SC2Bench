from typing import Iterator, Optional, Tuple

import sc2
from sc2.bot_ai import BotAI
from sc2.data import Race, race_gas
from sharpy.interfaces import IUnitCache, IZoneManager
from sharpy.managers.core.roles import UnitTask
from sharpy.plans.acts import ActBase
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.ability_id import AbilityId
from sc2.constants import ALL_GAS
from sc2.unit import Unit
from sharpy.knowledges import Knowledge


class BuildGas(ActBase):
    """Builds a new gas mining facility closest to vespene geyser with closest worker"""

    def __init__(self, to_count: int):
        assert to_count is not None and isinstance(to_count, int)

        super().__init__()

        self.to_count = to_count
        self.best_gas: Unit = None
        self.knowledge: Knowledge = None
        self.ai: BotAI = None
        self.all_types = ALL_GAS
        self.unit_type: UnitTypeId = None
        self.builder_tag: Optional[int] = None

    async def start(self, knowledge: Knowledge):
        await super().start(knowledge)

        self.unit_type = race_gas.get(knowledge.my_race)

    @property
    def active_harvester_count(self):
        def harvester_is_active(harvester: Unit) -> bool:
            if harvester.vespene_contents > 100 or not harvester.is_ready:
                return True
            return False

        active_harvesters = self.ai.gas_buildings.filter(harvester_is_active)
        return len(active_harvesters)

    @staticmethod
    def candidates(
        ai: BotAI, cache: IUnitCache, zone_manager: IZoneManager, all_types=ALL_GAS
    ) -> Iterator[Tuple[Unit, float]]:
        """Yield eligible geysers and scores in placement order, before worker and cost checks."""
        harvesters: list = []
        # We need to check for all races, in case gas was stolen in order to not break here
        harvesters.extend(cache.own(all_types))
        harvesters.extend(cache.enemy(all_types))
        # A submitted order is not present in native workers/structures yet.
        # Other gas requests in this frame must use another geyser.
        gas_builds = {AbilityId.TERRANBUILD_REFINERY, AbilityId.PROTOSSBUILD_ASSIMILATOR,
                      AbilityId.ZERGBUILD_EXTRACTOR}
        submitted = {getattr(action.target, 'tag', None)
                     for action in getattr(ai, 'actions', ())
                     if getattr(action, 'ability', None) in gas_builds}

        for townhall in ai.townhalls:  # type: Unit
            if not townhall.is_ready or townhall.build_progress < 0.9:
                continue

            for geyser in ai.vespene_geyser.closer_than(15, townhall):  # type: Unit
                if geyser.tag in submitted:
                    continue
                exists = False
                for harvester in harvesters:  # type: Unit
                    if harvester.position.distance_to(geyser.position) <= 1:
                        exists = True
                        break
                if not exists:
                    score = (
                        geyser.vespene_contents
                        - 0.01 * zone_manager.own_main_zone.center_location.distance_to(geyser)
                    )
                    if score > 50:
                        yield geyser, score

    def find_best(self):
        self.best_gas = None
        best_score = float("-inf")
        for geyser, score in self.candidates(self.ai, self.cache, self.zone_manager, self.all_types):
            if score > best_score:
                self.best_gas = geyser
                best_score = score

    async def execute(self) -> bool:
        active_harvester_count = self.active_harvester_count
        pending_count = self.pending_build(self.unit_type)

        if active_harvester_count >= self.to_count:
            # All buildings have been started, we can safely exit now
            self.clear_worker()
            return True

        self.find_best()

        if self.best_gas is None:
            self.clear_worker()
            return False  # Cannot proceed

        worker = self.get_worker_builder(self.best_gas.position, self.builder_tag)

        if pending_count:
            self.set_worker(worker)
            return active_harvester_count + pending_count >= self.to_count

        if worker:
            return await self.build_gas(worker)
        return False

    def clear_worker(self):
        if self.builder_tag is not None:
            self.roles.clear_task(self.builder_tag)
            self.builder_tag = None

    async def build_gas(self, worker: Unit):
        if self.best_gas is not None and self.knowledge.can_afford(self.unit_type):
            target = self.best_gas

            if not self.set_worker(worker):
                return False

            self.builder_tag = worker.tag

            worker.build_gas(target, queue=self.has_build_order(worker))

            if self.ai.race == Race.Protoss:
                # Protoss only do something else after starting gas
                mf = self.ai.mineral_field.closest_to(worker)
                worker.gather(mf, queue=True)

            self.print(f"Building {self.unit_type.name} to {target.position}")
        return False

    def set_worker(self, worker: Optional[Unit]) -> bool:
        if worker:
            self.roles.set_task(UnitTask.Building, worker)
            self.builder_tag = worker.tag
            return True

        self.builder_tag = None
        return False
