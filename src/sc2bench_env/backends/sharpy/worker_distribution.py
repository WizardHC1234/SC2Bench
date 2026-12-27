"""Resource-responsive worker allocation; no production or building decisions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from sc2.constants import ALL_GAS
from sc2.ids.unit_typeid import UnitTypeId
from sc2pathlib import MapType
from sharpy.managers.core.unit_value import UnitValue
from sharpy.plans.tactics.distribute_workers import DistributeWorkers

from sc2bench_env.backends.sharpy.state_reader import _visible_weapon_enemies


def worker_assignment_limits(ai) -> dict[int, str]:
    """Read last pass's rejected harvesting sites, rechecked on the observed frame."""
    allocator = getattr(ai, "bench_worker_distribution", None)
    if allocator is None or not allocator._limits:
        return {}
    # The snapshot precedes the next tactics pass. Ignore skipped or rewound frames.
    if not 0 < ai.state.game_loop - allocator._limit_loop <= ai.client.game_step:
        return {}
    result = {}
    for site in ai.townhalls + ai.gas_buildings:
        if (site.tag not in allocator._limits or not site.is_ready
                or site.assigned_harvesters >= site.ideal_harvesters
                or (site.type_id in ALL_GAS and not site.has_vespene)):
            continue
        reason, worker_tag = allocator._limits[site.tag]
        if reason == "no_workers":
            if not ai.workers or allocator.roles.free_workers or not allocator._safe_zone(site):
                continue
        elif reason == "transfer":
            if site.type_id in ALL_GAS and allocator.active_gas_workers >= allocator.gas_workers_target:
                continue  # Another worker filled the request in the same pass.
            worker = next((w for w in ai.workers if w.tag == worker_tag), None)
            if worker is None or not allocator._safe_zone(site) or allocator._safe_zone(site, worker):
                continue
        elif allocator._zone_limit(site) != reason:
            continue
        result[site.tag] = reason
    return result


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
        self._limits: dict[int, tuple[str, int | None]] = {}
        self._limit_loop = None

    async def execute(self):
        self._limits.clear()
        self._limit_loop = self.ai.state.game_loop
        self.ai.bench_worker_distribution = self
        return await super().execute()

    def _outside_gathering_range(self, zone, unit, enemy, worker):
        """Adjacent bases share a warning ring. Check the gathering area itself."""
        margin = zone.unit_values.real_range(enemy, unit) + 2
        if enemy.distance_to(unit) <= margin:
            return False
        # A safe destination alone does not establish a safe transfer.
        if worker is not None and (self.zone_manager.zone_for_unit(worker) is not zone
                                   or enemy.distance_to(worker) <= margin):
            return False
        if unit.type_id in ALL_GAS:
            return True
        fields = getattr(zone, "mineral_fields", ())
        return bool(fields) and all(enemy.distance_to(patch) > margin for patch in fields)

    def _safe_zone(self, unit, worker=None):
        if self._zone_limit(unit, worker) is not None:
            return False
        if worker is None or not getattr(self.ai, "all_enemy_units", ()):
            return True
        if self.zone_manager.zone_for_unit(worker) is self.zone_manager.zone_for_unit(unit):
            return True
        # A safe destination can still be separated from the worker by a fight.
        path = None
        for enemy in _visible_weapon_enemies(self.ai):
            if enemy.type_id in UnitValue.worker_types and not enemy.is_attacking:
                continue
            reach = self.unit_values.real_range(enemy, worker)
            if enemy.type_id == UnitTypeId.CYCLONE and enemy.ground_range > 0:
                reach = enemy.ground_range + enemy.radius + worker.radius
            if reach <= 0:
                continue
            if path is None:
                tiles, _ = self.pather.map.find_path(MapType.Ground, tuple(worker.position), tuple(unit.position))
                # Use tile centers and ignore rounding inside the starting tile.
                path = [(x + .5, y + .5) for x, y in tiles[1:]]
            # A worker already under fire may still move away from the threat.
            x, y = enemy.position
            limit_sq = min(reach, worker.position.distance_to(enemy.position)) ** 2
            if any((px - x) ** 2 + (py - y) ** 2 < limit_sq for px, py in path):
                return False
        return True

    def _zone_limit(self, unit, worker=None):
        zone = self.zone_manager.zone_for_unit(unit)
        if not zone or not zone.is_ours or getattr(zone, "is_enemys", False):
            return "no_base"
        if zone.needs_evacuation:
            return "evacuation"
        if not zone.is_under_attack:
            return None
        # Sharpy also reports "under attack" on an empty, unguarded expansion
        # with power_balance < 1. A lone scouting worker must not block mining.
        nearby = getattr(zone, "assaulting_enemies", None)
        local = getattr(zone, "known_enemy_units", None)
        if nearby is None or local is None:
            return "unsafe"
        # Sharpy keeps mobile enemies in the outer danger ring for minutes
        # after losing sight. Keep local threats and evacuation authoritative.
        enemies = {enemy.tag: enemy for enemy in local}
        for enemy in nearby:
            if enemy.tag in enemies:
                continue
            if hasattr(zone, "center_location") and enemy.distance_to(zone.center_location) > zone.radius:
                # An unarmed building at the next expansion can stay in the
                # warning ring indefinitely. It cannot intercept a transfer.
                if (getattr(enemy, "is_structure", False) and not getattr(enemy, "can_attack_ground", True)
                        and enemy.type_id != UnitTypeId.BUNKER
                        and not UnitValue.is_static_ground_defense(enemy.type_id)):
                    continue
                if getattr(enemy, "is_memory", False):
                    if not enemy.is_structure and not enemy.is_burrowed:
                        continue
                elif hasattr(zone, "unit_values") and self._outside_gathering_range(zone, unit, enemy, worker):
                    continue
            enemies[enemy.tag] = enemy
        if not enemies:
            return None
        if len(enemies) > 1:
            return "unsafe"
        scout = next(iter(enemies.values()))
        if scout.type_id in UnitValue.worker_types and not getattr(scout, "is_attacking", False):
            return None
        return "unsafe"

    def _gas_usable(self, unit, worker=None):
        # Only new assignments depend on the worker's position. Keep existing
        # miners and capacity stable while a worker returns its gas.
        return unit.is_ready and unit.has_vespene and self._safe_zone(unit, worker)

    @property
    def active_gas_buildings(self):
        return self.ai.gas_buildings.filter(self._gas_usable)

    @property
    def safe_active_gas_buildings(self):
        return self.active_gas_buildings

    @property
    def safe_non_full_gas_buildings(self):
        return self.active_gas_buildings.filter(lambda gas: gas.surplus_harvesters < 0)

    def _available_worker_count(self):
        # Workers disappear from raw units while inside a gas building. Count
        # those miners for the budget only, never as selectable worker tags.
        visible = self.ai.workers
        free = self.roles.free_workers.amount
        missing = self.ai.supply_workers - len(visible)
        if missing <= 0:
            return free
        staffed = {gas.tag: gas.assigned_harvesters for gas in self.ai.gas_buildings
                   if gas.is_ready and gas.assigned_harvesters > 0}
        outside = sum((w.is_gathering and w.order_target in staffed)
                      or (w.is_returning and w.is_carrying_vespene) for w in visible)
        inside = min(missing, len(staffed), max(0, sum(staffed.values()) - outside))
        return free + inside

    def calc_gas_workers_target(self):
        score = self.ai.state.score
        slots = sum(hall.ideal_harvesters for hall in self.ai.townhalls.ready
                    if self._safe_zone(hall))
        now, workers = self.ai.time, self._available_worker_count()
        if not workers and self.ai.workers:
            for hall in self.ai.townhalls.ready:
                if hall.assigned_harvesters < hall.ideal_harvesters and self._safe_zone(hall):
                    self._limits[hall.tag] = ("no_workers", None)
        args = (slots, self.ai.minerals, self.ai.vespene,
                getattr(score, "collection_rate_minerals", 0) or 0,
                getattr(score, "collection_rate_vespene", 0) or 0)
        capacity = excluded = 0
        blocked = {}
        for gas in self.ai.gas_buildings:
            if not gas.is_ready or not gas.has_vespene:
                continue
            limit = self._zone_limit(gas)
            if limit:
                excluded += min(3, gas.ideal_harvesters)
                blocked[gas.tag] = (limit, None)
            else:
                capacity += min(3, gas.ideal_harvesters)
        # A closed site can cap the gas target before any worker is considered.
        # Compare on a copy so the live cooldown and target advance exactly once.
        if excluded and replace(self.gas_target).update(now, workers, capacity + excluded, *args) > capacity:
            self._limits.update(blocked)
        return self.gas_target.update(now, workers, capacity, *args)

    def generate_worker_queue(self):
        super().generate_worker_queue()
        for status in self.work_queue:
            if status.unit.type_id in ALL_GAS and not self._gas_usable(status.unit):
                status.force_exit = True
        # Sharpy chooses only one source per frame. An evacuated site with
        # no selectable workers must not block redistribution elsewhere.
        self.work_queue = [s for s in self.work_queue
                           if not s.force_exit or self.worker_dict.get(s.unit.tag)]

    def _record_failed_assignment(self, worker, source):
        # A failed gas-fill swap is not a request for a different mineral line.
        # Include evacuated halls even after the empty sources have been pruned.
        sites = []
        if source is None or source.force_exit or source.available < 0:
            sites.extend(self.ai.townhalls.ready)
        if self.active_gas_workers < self.gas_workers_target:
            sites.extend(s.unit for s in self.work_queue if s.unit.type_id in ALL_GAS
                         and not s.force_exit and s.available > 0)
        for site in sites:
            if site.tag in self._limits or (source and source.unit.tag == site.tag):
                continue
            if site.assigned_harvesters >= site.ideal_harvesters:
                continue
            limit = self._zone_limit(site)
            if limit:
                self._limits[site.tag] = (limit, None)
            elif not self._safe_zone(site, worker):
                self._limits[site.tag] = ("transfer", worker.tag)

    def get_new_work(self, worker, last_work_status=None):
        source_gas = bool(last_work_status and last_work_status.unit.type_id in ALL_GAS
                          and self._gas_usable(last_work_status.unit))
        gas_room = self.gas_workers_target - self.active_gas_workers + int(source_gas)
        original = self.work_queue
        # Limit actual destinations, including multiple idle workers in one frame.
        # Unsafe/empty gas may otherwise be treated as a mineral fallback by Sharpy.
        self.work_queue = [s for s in original if not s.force_exit and (
            (s.unit.type_id in ALL_GAS and worker.type_id != UnitTypeId.MULE
             and gas_room > 0 and self._gas_usable(s.unit, worker))
            or (s.unit.type_id not in ALL_GAS and s.unit.is_ready and self._safe_zone(s.unit, worker))
        )]
        if last_work_status and not last_work_status.force_exit and not source_gas and gas_room > 0:
            # A gas-fill transfer should not bounce miners between two bases.
            vacancies = [s for s in self.work_queue if s.unit.type_id in ALL_GAS and s.available > 0]
            if vacancies:
                self.work_queue = vacancies
        try:
            destination = super().get_new_work(worker, last_work_status)
        finally:
            self.work_queue = original
        if destination is not None:
            destination_gas = destination.type_id in ALL_GAS
            self.active_gas_workers += int(destination_gas) - int(source_gas)
        elif self._limit_loop is not None and worker.type_id != UnitTypeId.MULE:
            self._record_failed_assignment(worker, last_work_status)
        return destination
