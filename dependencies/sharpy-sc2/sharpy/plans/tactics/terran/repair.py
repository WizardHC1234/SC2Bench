from math import ceil
from typing import TYPE_CHECKING
from sharpy.plans.acts import ActBase
from sharpy.managers.core.roles import UnitTask
from sharpy.general.zone import Zone
from sharpy.combat.terran.micro_battlecruisers import MicroBattleCruisers
from sc2.constants import UnitTypeId
from sc2.ids.ability_id import AbilityId
from sc2.unit import Unit

if TYPE_CHECKING:
    from sharpy.managers.core import UnitRoleManager


class Repair(ActBase):
    def __init__(self):
        super().__init__()

    async def execute(self) -> bool:
        roles: "UnitRoleManager" = self.roles
        current_repairers = []
        for zone in self.zone_manager.our_zones:
            pre_repairer = 0
            balance = zone.our_power.power - zone.assaulting_enemy_power.power
            if balance < -5:
                if balance < -10:
                    pre_repairer = 6
                else:
                    pre_repairer = 3

            repairing_zone_count = 0
            repair_targets = set()

            for worker in zone.our_workers:  # type: Unit
                if not worker.orders:
                    continue
                if worker.is_repairing:
                    target = self._target_tag(worker)
                    if target is not None:
                        repair_targets.add(target)
                    current_repairers.append(worker.tag)
                    roles.set_task(UnitTask.Building, worker)
                    repairing_zone_count += 1

            for unit in zone.our_units:
                if self.should_repair(unit) and self.can_fund_repair(unit):
                    desired_count = self.solve_scv_count(zone, unit)

                    workers = zone.our_workers
                    # A single long repair can strand other critical ships.
                    if (desired_count == 1 and repairing_zone_count >= 1
                            and unit.type_id == UnitTypeId.BATTLECRUISER
                            and unit.health_percentage < MicroBattleCruisers.CRITICAL_HP
                            and unit.tag not in repair_targets and not zone.is_under_attack
                            and zone.our_townhall and zone.our_townhall.is_ready):
                        # Keep at least two free miners per existing repairer.
                        gas = self.ai.gas_buildings.tags
                        workers = [w for w in workers if self.available_worker(w)
                                   and w.tag not in current_repairers and not w.is_repairing
                                   and not w.is_carrying_vespene
                                   and self._target_tag(w) not in gas]
                        if len(workers) > 2 * repairing_zone_count:
                            desired_count = repairing_zone_count + 1
                    if repairing_zone_count < desired_count:
                        for worker in workers:
                            if (self.available_worker(worker) and worker.tag != unit.tag and not worker.is_repairing
                                    and worker.tag not in current_repairers):
                                worker.repair(unit)
                                repair_targets.add(unit.tag)
                                current_repairers.append(worker.tag)
                                roles.set_task(UnitTask.Building, worker)
                                repairing_zone_count += 1
                                if repairing_zone_count >= desired_count:
                                    break

            if repairing_zone_count < pre_repairer:
                to_repair = zone.our_units.filter(lambda u: u.is_ready and (u.is_structure or u.is_mechanical)
                                                 and u.health < u.health_max and self.can_fund_repair(u)
                                                 and not self._tactical_jump_pending(u))
                enemies = zone.known_enemy_units
                if to_repair and enemies:
                    for worker in zone.our_workers:  # type: Unit
                        if self.available_worker(worker) and not worker.is_repairing and worker.tag not in current_repairers:
                            closest = to_repair.closest_to(enemies.center)
                            if worker.tag == closest.tag:
                                continue
                            worker.repair(closest)
                            current_repairers.append(worker.tag)
                            roles.set_task(UnitTask.Building, worker)
                            repairing_zone_count += 1
                            if repairing_zone_count >= pre_repairer:
                                break

        return True

    @staticmethod
    def _target_tag(worker):
        # A move order targets an unhashable protobuf Point, not a unit tag.
        target = worker.orders[0].target if worker.orders else None
        return target if isinstance(target, int) else None

    def available_worker(self, worker):
        return (self.roles.unit_role(worker) in {UnitTask.Idle, UnitTask.Gathering}
                and not worker.is_constructing_scv
                and worker.tag not in self.ai.unit_tags_received_action)

    def can_fund_repair(self, unit):
        cost = self.ai.calculate_unit_value(unit.type_id)
        return ((cost.minerals <= 0 or self.ai.minerals > 0)
                and (cost.vespene <= 0 or self.ai.vespene > 0))

    def should_repair(self, unit: Unit) -> bool:
        if not unit.is_ready or self._tactical_jump_pending(unit):
            return False
        if unit.health_percentage < 0.95:
            if unit.type_id == UnitTypeId.BUNKER:
                return True
            elif (
                unit.type_id == UnitTypeId.COMMANDCENTER
                or unit.type_id == UnitTypeId.ORBITALCOMMAND
                or unit.type_id == UnitTypeId.PLANETARYFORTRESS
            ):
                return True
        if unit.health_percentage < 0.3 and unit.is_structure:
            return True
        if unit.health_percentage < 0.75 and unit.is_mechanical:
            return True
        return False

    @staticmethod
    def _tactical_jump_pending(unit: Unit) -> bool:
        # A jumping Battlecruiser rejects repair even while the worker still
        # offers its repair ability. Resume when the observed jump order ends.
        jump = {AbilityId.EFFECT_TACTICALJUMP, AbilityId.EFFECT_TACTICALJUMP.value}
        return any(getattr(getattr(order, "ability", None), field, None) in jump
                   for order in getattr(unit, "orders", ()) or ()
                   for field in ("id", "exact_id"))

    def solve_scv_count(self, zone: Zone, unit: Unit) -> int:
        power_max = max(1, zone.known_enemy_power.power / 3)
        if unit.type_id == UnitTypeId.BUNKER:
            hp_max = 6
        elif (
            unit.type_id == UnitTypeId.COMMANDCENTER
            or unit.type_id == UnitTypeId.ORBITALCOMMAND
            or unit.type_id == UnitTypeId.PLANETARYFORTRESS
        ):
            hp_max = 12
        elif unit.is_structure:
            hp_max = 1
        else:
            hp_max = 2
        return ceil(min(power_max, hp_max))
