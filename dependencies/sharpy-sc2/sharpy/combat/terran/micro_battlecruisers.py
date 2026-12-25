from typing import Dict, Optional, Tuple

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.units import Units
from sharpy.combat import Action, GenericMicro
from sc2.unit import Unit


class MicroBattleCruisers(GenericMicro):
    CRITICAL_HP = 0.3

    def __init__(self):
        super().__init__()
        self._repair_progress: Dict[int, Tuple[float, int]] = {}

    def group_solve_combat(self, units: Units, current_command: Action) -> Action:
        # Micro instances are shared by split groups; prune against the whole
        # live army rather than only this group's members.
        own_units = getattr(self.ai, "units", None)
        if own_units is not None and self._repair_progress:
            live = {unit.tag for unit in own_units
                    if unit.type_id == UnitTypeId.BATTLECRUISER and unit.health_percentage < 0.9}
            self._repair_progress = {tag: progress for tag, progress in self._repair_progress.items()
                                     if tag in live}
        return current_command

    def _wait_for_repairs(self, bc: Unit) -> bool:
        if (self.cd_manager.is_ready(bc.tag, AbilityId.EFFECT_TACTICALJUMP)
                or bc.health_percentage >= 0.9):
            self._repair_progress.pop(bc.tag, None)
            return False

        return self._repair_in_progress(bc)

    def _repair_in_progress(self, bc: Unit) -> bool:
        repairs = {AbilityId.EFFECT_REPAIR, AbilityId.EFFECT_REPAIR_SCV, AbilityId.EFFECT_REPAIR_MULE}
        repairers = [*self.knowledge.unit_cache.own(UnitTypeId.SCV),
                     *self.knowledge.unit_cache.own(UnitTypeId.MULE)]
        active = False
        for worker in repairers:
            orders = getattr(worker, "orders", ()) or ()
            if not orders or worker.distance_to(bc) >= 4:
                continue
            order = orders[0]
            ability = getattr(order, "ability", None)
            if (order.target == bc.tag
                    and (getattr(ability, "id", None) in repairs
                         or getattr(ability, "exact_id", None) in repairs)):
                active = True
                break
        if not active:
            self._repair_progress.pop(bc.tag, None)
            return False

        loop = self.ai.state.game_loop
        previous = self._repair_progress.get(bc.tag)
        if previous is None or loop < previous[1] or bc.health > previous[0]:
            last_progress = loop
        else:
            last_progress = previous[1]
        self._repair_progress[bc.tag] = (bc.health, last_progress)
        # Give a real repair two controller observations to start showing HP
        # gains. Keep a stalled sample until repair ends so it cannot restart
        # the grace period forever on the following observation.
        return loop - last_progress <= 2 * self.client.game_step

    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        bc = unit
        health_to_jump = 50
        if self.engaged_power.air_power > 8:
            health_to_jump = 100

        if bc.health < health_to_jump and self.cd_manager.is_ready(bc.tag, AbilityId.EFFECT_TACTICALJUMP):
            zones = self.zone_manager.our_zones_with_minerals
            if zones:
                position = zones[0].behind_mineral_position_center
                self.cd_manager.used_ability(bc.tag, AbilityId.EFFECT_TACTICALJUMP)
                return Action(position, False, AbilityId.EFFECT_TACTICALJUMP)

        if self._wait_for_repairs(bc):
            return Action(bc.position, False)

        return self._fight(unit, current_command)

    def _fight(self, unit: Unit, current_command: Action) -> Action:
        bc = unit
        if self.cd_manager.is_ready(bc.tag, AbilityId.YAMATO_YAMATOGUN):
            shuffler = unit.tag % 10
            best_score = 100  # Let's not waste yamato on marines or zerglings
            target: Optional[Unit] = None
            enemy: Unit

            for enemy in self.enemies_near_by:
                d = enemy.distance_to(unit)
                if d < 11 and self.unit_values.power(enemy) > 1:
                    score = enemy.health
                    # TODO: Needs proper target locking in order to not fire at the same target
                    # Simple and stupid way in an attempt to not use yamato gun on same target:
                    score += enemy.tag % (shuffler + 2)

                    if score > best_score:
                        target = enemy
                        best_score = score

            if target is not None:
                return Action(target, False, AbilityId.YAMATO_YAMATOGUN)

        return super().unit_solve_combat(unit, current_command)

    def should_shoot(self):
        tick = self.ai.state.game_loop % 24
        return tick < 8
