"""Resource-responsive worker allocation; no production or building decisions."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from sc2.constants import ALL_GAS
from sc2.ids.unit_typeid import UnitTypeId
from sharpy.managers.core.unit_value import UnitValue
from sharpy.plans.tactics.distribute_workers import DistributeWorkers


@dataclass
class GasTarget:
    """Adjust one worker at a time between the conservative and gas-fill goals.

    Stocks are compared to a small reserve or 15 seconds of recent income.
    These are execution heuristics, not unit-specific resource requirements.
    """

    interval: float = 5.0
    reverse_cooldown: float = 15.0
    target: int | None = None
    last_check: float = float("-inf")
    last_change: float = float("-inf")
    direction: int = 0

    def update(self, now, workers, capacity, mineral_slots, minerals, gas,
               mineral_income=0.0, gas_income=0.0):
        workers = max(0, int(workers))
        reserve = min(workers, max(0, int(mineral_slots)), max(8, ceil(workers / 2)))
        upper = min(max(0, int(capacity)), workers - reserve)
        base = min(upper, max(0, round((workers - 8) / 2)))
        if self.target is None:
            self.target = base
        # Capacity, safety and worker losses take effect without a cooldown.
        self.target = min(upper, max(base, self.target))
        if mineral_slots <= 0:
            self.target = upper
            return self.target
        if now - self.last_check < self.interval:
            return self.target
        self.last_check = now
        mineral_cover = max(0, minerals) / max(150.0, mineral_income / 4)
        gas_cover = max(0, gas) / max(100.0, gas_income / 4)
        change = 0
        if mineral_cover >= 1 and gas_cover < 1 and mineral_cover > 1.5 * gas_cover:
            change = 1
        elif gas_cover >= 1 and mineral_cover < 1 and gas_cover > 1.5 * mineral_cover:
            change = -1
        if change and change != self.direction and now - self.last_change < self.reverse_cooldown:
            return self.target
        updated = min(upper, max(base, self.target + change))
        if updated != self.target:
            self.target = updated
            self.direction = change
            self.last_change = now
        return self.target


class DynamicDistributeWorkers(DistributeWorkers):
    """Reuse Sharpy's roles, evacuation, cargo return and gather execution."""

    def __init__(self):
        super().__init__(aggressive_gas_fill=True)
        self.gas_target = GasTarget()

    def _safe_zone(self, unit):
        zone = self.zone_manager.zone_for_unit(unit)
        if not zone or not zone.is_ours or zone.needs_evacuation or getattr(zone, "is_enemys", False):
            return False
        if not zone.is_under_attack:
            return True
        # Sharpy also reports "under attack" on an empty, unguarded expansion
        # with power_balance < 1. A lone scouting worker must not block mining.
        nearby = getattr(zone, "assaulting_enemies", None)
        local = getattr(zone, "known_enemy_units", None)
        if nearby is None or local is None:
            return False
        enemies = {enemy.tag: enemy for enemy in (*nearby, *local)}
        if not enemies:
            return True
        if len(enemies) > 1:
            return False
        scout = next(iter(enemies.values()))
        return scout.type_id in UnitValue.worker_types and not getattr(scout, "is_attacking", False)

    def _gas_usable(self, unit):
        return unit.is_ready and unit.has_vespene and self._safe_zone(unit)

    @property
    def active_gas_buildings(self):
        return self.ai.gas_buildings.filter(self._gas_usable)

    @property
    def safe_active_gas_buildings(self):
        return self.active_gas_buildings

    @property
    def safe_non_full_gas_buildings(self):
        return self.active_gas_buildings.filter(lambda gas: gas.surplus_harvesters < 0)

    def calc_gas_workers_target(self):
        score = self.ai.state.score
        slots = sum(hall.ideal_harvesters for hall in self.ai.townhalls.ready
                    if self._safe_zone(hall))
        return self.gas_target.update(
            self.ai.time, self.roles.free_workers.amount,
            sum(min(3, gas.ideal_harvesters) for gas in self.active_gas_buildings),
            slots, self.ai.minerals, self.ai.vespene,
            getattr(score, "collection_rate_minerals", 0) or 0,
            getattr(score, "collection_rate_vespene", 0) or 0,
        )

    def generate_worker_queue(self):
        super().generate_worker_queue()
        for status in self.work_queue:
            if status.unit.type_id in ALL_GAS and not self._gas_usable(status.unit):
                status.force_exit = True

    def get_new_work(self, worker, last_work_status=None):
        source_gas = bool(last_work_status and last_work_status.unit.type_id in ALL_GAS
                          and self._gas_usable(last_work_status.unit))
        gas_room = self.gas_workers_target - self.active_gas_workers + int(source_gas)
        original = self.work_queue
        # Limit actual destinations, including multiple idle workers in one frame.
        # Unsafe/empty gas may otherwise be treated as a mineral fallback by Sharpy.
        self.work_queue = [s for s in original if not s.force_exit and (
            (s.unit.type_id in ALL_GAS and self._gas_usable(s.unit)
             and worker.type_id != UnitTypeId.MULE and gas_room > 0)
            or (s.unit.type_id not in ALL_GAS and s.unit.is_ready and self._safe_zone(s.unit))
        )]
        try:
            destination = super().get_new_work(worker, last_work_status)
        finally:
            self.work_queue = original
        if destination is not None:
            destination_gas = destination.type_id in ALL_GAS
            self.active_gas_workers += int(destination_gas) - int(source_gas)
        return destination
