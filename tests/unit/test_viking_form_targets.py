"""Viking form changes must use the same concrete enemy flight facts."""
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, MoveType, NoAction
from sharpy.combat.terran.micro_vikings import MicroVikings
from sharpy.general.extended_power import ExtendedPower
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from sc2bench_env.backends.sharpy.terran_micro import MicroVikingSafe
from tests.unit.test_combat_execution import UnitStub


CONTROLLERS = (MicroVikings, MicroVikingSafe)


def scene(controller, enemies=()):
    micro = controller()
    micro.ai = NS()
    micro.enemies_near_by = Units(list(enemies), micro.ai)
    micro.engaged_power = ExtendedPower(UnitValue())
    for enemy in enemies:
        micro.engaged_power.add_unit(enemy.type_id)
    return micro, Action(Point2((20, 0)), True)


def own(kind):
    return UnitStub(1, kind, flying=kind == U.VIKINGFIGHTER, orders=[])


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_ground_enemy_viking_does_not_force_repeated_land_takeoff(controller):
    enemy = UnitStub(2, U.VIKINGASSAULT, position=(3, 0))
    micro, command = scene(controller, [enemy])
    # Sharpy's strategic power still classifies the alternate form as air.
    assert micro.engaged_power.air_presence > 0 and not enemy.is_flying
    assert micro.final_solve(own(U.VIKINGFIGHTER), command).ability == A.MORPH_VIKINGASSAULTMODE
    for _ in range(3):
        assert micro.final_solve(own(U.VIKINGASSAULT), command) is command


@pytest.mark.parametrize("controller", CONTROLLERS)
@pytest.mark.parametrize("kind,flying", [(U.MEDIVAC, True), (U.VIKINGFIGHTER, True),
                                         (U.VIKINGFIGHTER, False), (U.COLOSSUS, False)])
def test_current_air_target_preserves_fighter_and_lifts_ground_form(controller, kind, flying):
    enemy = UnitStub(2, kind, position=(3, 0), flying=flying)
    micro, command = scene(controller, [enemy])
    assert micro.final_solve(own(U.VIKINGFIGHTER), command) is command
    assert micro.final_solve(own(U.VIKINGASSAULT), command).ability == A.MORPH_VIKINGFIGHTERMODE


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_air_leaving_allows_landing_again_while_ground_contact_remains(controller):
    ground = UnitStub(2, U.VIKINGASSAULT, position=(3, 0))
    air = UnitStub(3, U.MEDIVAC, position=(4, 0), flying=True)
    micro, command = scene(controller, [ground, air])
    assert micro.final_solve(own(U.VIKINGFIGHTER), command) is command
    micro.enemies_near_by = Units([ground], micro.ai)
    assert micro.final_solve(own(U.VIKINGFIGHTER), command).ability == A.MORPH_VIKINGASSAULTMODE
    assert micro.final_solve(own(U.VIKINGASSAULT), command) is command


@pytest.mark.parametrize("controller", CONTROLLERS)
@pytest.mark.parametrize("kind", [U.VIKINGFIGHTER, U.VIKINGASSAULT])
def test_empty_field_keeps_the_existing_mobility_behavior(controller, kind):
    micro, command = scene(controller)
    result = micro.final_solve(own(kind), command)
    if kind == U.VIKINGFIGHTER:
        assert result is command
    else:
        assert result.ability == A.MORPH_VIKINGFIGHTERMODE


@pytest.mark.parametrize("kind,ability", [(U.VIKINGFIGHTER, A.MORPH_VIKINGASSAULTMODE),
                                         (U.VIKINGASSAULT, A.MORPH_VIKINGFIGHTERMODE)])
def test_mission_guard_preserves_a_native_transform_already_in_progress(kind, ability):
    micro, command = scene(MicroVikingSafe, [UnitStub(2, U.VIKINGASSAULT)])
    unit = own(kind)
    unit.orders = [NS(ability=NS(id=ability))]
    result = MissionMicroRules().solve_unit_action(
        micro, unit, command, lambda current, incoming: micro.final_solve(current, incoming))
    assert isinstance(result, NoAction)


@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_retreat_still_lifts_ground_form_even_with_only_ground_targets(retreat):
    micro, command = scene(MicroVikingSafe, [UnitStub(2, U.VIKINGASSAULT)])
    micro.move_type = retreat
    assert micro.unit_solve_combat(own(U.VIKINGASSAULT), command).ability == A.MORPH_VIKINGFIGHTERMODE
    result = micro.unit_solve_combat(own(U.VIKINGFIGHTER), command)
    assert not result.is_attack and result.position == command.position


def test_a_group_contact_only_lands_fighters_in_local_contact():
    building = UnitStub(5, U.ARMORY, position=(21, 0), is_structure=True)
    micro, command = scene(MicroVikingSafe, [building])
    near, far = own(U.VIKINGFIGHTER), own(U.VIKINGFIGHTER)
    near.position = Point2((14, 0))
    far.sight_range = near.sight_range = 10
    assert micro.final_solve(near, command).ability == A.MORPH_VIKINGASSAULTMODE
    assert micro.final_solve(far, command) is command
    approach = micro.final_solve(far, Action(building, True))
    assert approach.target == building.position and approach.is_attack
    building.is_memory = True
    assert micro.final_solve(near, command) is command


@pytest.mark.parametrize("kind", [U.SCV, U.PROBE, U.DRONE])
def test_edge_contact_must_persist_before_landing(kind):
    scout = UnitStub(2, kind, position=(9, 0), distance_per_step=1.7)
    fighter = own(U.VIKINGFIGHTER)
    micro, command = scene(MicroVikingSafe, [scout])
    micro.ai._enemy_units_previous_map = {}
    assert micro.final_solve(fighter, command) is command
    micro.ai._enemy_units_previous_map[2] = UnitStub(2, kind, is_memory=True)
    assert micro.final_solve(fighter, command) is command
    micro.ai._enemy_units_previous_map[2] = scout
    assert micro.final_solve(fighter, command).ability == A.MORPH_VIKINGASSAULTMODE
    micro.ai._enemy_units_previous_map.clear()
    scout.position = Point2((4, 0))
    assert micro.final_solve(fighter, command).ability == A.MORPH_VIKINGASSAULTMODE


def test_viking_clears_ledge_before_landing_unless_there_is_another_local_target():
    depot = UnitStub(2, U.SUPPLYDEPOT, position=(9, 0), is_structure=True)
    fighter = own(U.VIKINGFIGHTER)
    micro, command = scene(MicroVikingSafe, [depot])
    micro.ai.get_terrain_height = lambda p: 207 if p.x >= 6 else 191
    assert micro.final_solve(fighter, command) is command
    assert micro.final_solve(fighter, Action(depot, True)).target == depot.position
    fighter.position = Point2((6, 0))
    assert micro.final_solve(fighter, command).ability == A.MORPH_VIKINGASSAULTMODE
    fighter.position = Point2((0, 0))
    micro.enemies_near_by.append(UnitStub(3, U.MARINE, position=(4, 0)))
    assert micro.final_solve(fighter, command).ability == A.MORPH_VIKINGASSAULTMODE
