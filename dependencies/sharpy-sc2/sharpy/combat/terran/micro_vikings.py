from sharpy.combat import GenericMicro, Action
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.ability_id import AbilityId
from sc2.unit import Unit


class MicroVikings(GenericMicro):
    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        return self.final_solve(unit, super().unit_solve_combat(unit, current_command))

    def final_solve(self, unit: Unit, command: Action) -> Action:
        is_fighter = unit.type_id == UnitTypeId.VIKINGFIGHTER
        if not self.enemies_near_by:
            if is_fighter:
                return command
            else:
                return Action(None, False, AbilityId.MORPH_VIKINGFIGHTERMODE)

        # Strategic power keeps alternate forms in their type's air category
        # (including grounded Vikings). Both morph directions need the same
        # concrete target facts, or a ground Viking causes land/lift loops.
        air_targets = any(enemy.is_flying or enemy.type_id in {
            UnitTypeId.COLOSSUS, UnitTypeId.VIKINGFIGHTER,
        } for enemy in self.enemies_near_by)
        if is_fighter:
            if (
                not air_targets
                and self.enemies_near_by.not_flying.exists
            ):
                return Action(None, False, AbilityId.MORPH_VIKINGASSAULTMODE)
        else:
            if air_targets:
                return Action(None, False, AbilityId.MORPH_VIKINGFIGHTERMODE)

        return command
