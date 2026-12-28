"""Mission support reconnects split air groups without flying ahead alone."""
from math import hypot
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.data import Attribute
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.unit_command import UnitCommand
from sc2.units import Units
from s2clientprotocol import common_pb2, raw_pb2
from sharpy.combat import Action, MoveType, NoAction

from sc2bench_env.backends.sharpy.micro import MicroMedivacsSupport, MissionMicroRules


def bot():
    ai = NS(time=0, state=NS(game_loop=1), unit_command_uses_self_do=True)
    ai._game_data = NS(unit_types={}, units={
        kind.value: NS(attributes=([Attribute.Biological.value] if kind == U.MARINE else []))
        for kind in (U.MARINE, U.MEDIVAC)
    }, abilities={A.MEDIVACHEAL_HEAL.value: NS(
        id=A.MEDIVACHEAL_HEAL, _proto=NS(cast_range=4),
    )})
    ai._distance_squared_unit_to_unit = lambda a, b: a.position.distance_to(b.position) ** 2
    ai.distance_math_hypot = lambda a, b: hypot(a[0] - b[0], a[1] - b[1])
    ai._distance_units_to_pos = lambda units, point: [u.distance_to(point) for u in units]
    ai.units = Units([], ai)
    return ai


def native_unit(ai, tag, kind=U.MARINE, position=(0, 0), *, wounded=False, healing=None):
    orders = ([] if healing is None else [raw_pb2.UnitOrder(
        ability_id=A.MEDIVACHEAL_HEAL.value, target_unit_tag=healing,
    )])
    return Unit(raw_pb2.Unit(
        tag=tag, unit_type=kind.value, pos=common_pb2.Point(x=position[0], y=position[1]),
        health=20 if wounded else 45, health_max=45, energy=100,
        radius=.75 if kind == U.MEDIVAC else .375,
        is_flying=kind == U.MEDIVAC, orders=orders,
    ), ai)


def support(ai, medivac, mission_ground=(), subgroup_ground=()):
    micro = MicroMedivacsSupport()
    micro.ai = ai
    micro.move_type = MoveType.Assault
    micro.enemies_near_by = []
    micro.rules = NS(mission_units=(medivac, *mission_ground), own_group_distance=7)
    micro.group = NS(ground_units=Units(subgroup_ground, ai), center=medivac.position)
    ai.units = Units([medivac, *mission_ground], ai)
    return micro


def test_air_only_subgroup_escorts_its_mission_ground_instead_of_remote_goal():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (40, 0))
    marine = native_unit(ai, 2, position=(10, 0))
    micro = support(ai, med, [marine])
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert action.position.x < marine.position.x
    assert action.position.distance_to(marine) < 4
    emitted = action.to_commmand(med)
    assert isinstance(emitted, UnitCommand)
    assert emitted.ability == A.MOVE_MOVE and emitted.target == action.position


def test_split_support_chooses_nearest_mission_ground_group_and_ignores_home_army():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (30, 0))
    near = [native_unit(ai, tag, position=(x, 0)) for tag, x in ((2, 10), (3, 12))]
    far = [native_unit(ai, tag, position=(x, 0)) for tag, x in ((4, 80), (5, 82))]
    home = native_unit(ai, 6, position=(30, 0), wounded=True)
    micro = support(ai, med, [*far, *near])
    ai.units.append(home)
    assert micro._escort_ground(med).tags == {2, 3}
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert action.ability is None and 7 < action.position.x < 11


def test_current_ground_subgroup_anchors_escort_without_air_center_bias():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (60, 0))
    local = native_unit(ai, 2, position=(10, 0))
    remote = native_unit(ai, 3, position=(80, 0))
    micro = support(ai, med, [local, remote], [local])
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert action.position.distance_to(local) < 4
    assert action.position.x < local.position.x


def test_air_only_mission_still_advances_with_unrelated_ground_at_home():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (10, 0))
    micro = support(ai, med)
    ai.units.append(native_unit(ai, 2, position=(0, 0), wounded=True))
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert action.ability is None and action.position.x > 95
    assert not action.is_attack


def test_split_support_can_heal_a_nearby_mission_patient():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (10, 0))
    patient = native_unit(ai, 2, position=(13, 0), wounded=True)
    micro = support(ai, med, [patient])
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert action.ability == A.MEDIVACHEAL_HEAL and action.target is patient
    emitted = action.to_commmand(med)
    assert isinstance(emitted, UnitCommand)
    assert emitted.ability == A.MEDIVACHEAL_HEAL and emitted.target is patient


@pytest.mark.parametrize("existing_heal", [False, True])
def test_out_of_range_patient_does_not_pull_support_ahead(existing_heal):
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (10, 0), healing=2 if existing_heal else None)
    patient = native_unit(ai, 2, position=(17, 0), wounded=True)
    ground = [native_unit(ai, 3, position=(12, 0)), native_unit(ai, 4, position=(13, 0)), patient]
    micro = support(ai, med, ground, ground)
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert not isinstance(action, NoAction)
    assert action.ability is None and action.position.x < micro.group.ground_units.center.x
    assert not getattr(ai, "_bench_medivac_patients", (None, {}))[1]


def test_valid_existing_heal_continues_but_a_drifting_patient_releases_it():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (10, 0), healing=2)
    patient = native_unit(ai, 2, position=(13, 0), wounded=True)
    ground = native_unit(ai, 3, position=(12, 0))
    micro = support(ai, med, [patient, ground])
    command = Action(Point2((100, 0)), True)
    assert isinstance(micro.unit_solve_combat(med, command), NoAction)
    ai.state.game_loop += 1
    patient = native_unit(ai, 2, position=(18, 0), wounded=True)
    micro.rules.mission_units = (med, patient, ground)
    action = micro.unit_solve_combat(med, command)
    assert not isinstance(action, NoAction)
    assert action.ability is None and action.position.x < 15


def test_heal_reach_uses_game_data_and_unit_radii():
    ai = bot()
    ai._game_data.abilities[A.MEDIVACHEAL_HEAL.value]._proto.cast_range = 6
    med = native_unit(ai, 1, U.MEDIVAC, (10, 0))
    patient = native_unit(ai, 2, position=(17, 0), wounded=True)
    micro = support(ai, med, [patient])
    assert micro.unit_solve_combat(med, Action(Point2((100, 0)), True)).target is patient


@pytest.mark.parametrize("safe_point, retained", [((80, 0), False), ((7, 8), True)])
def test_air_influence_adjustment_cannot_move_escort_ahead_of_ground(safe_point, retained):
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (20, 0))
    marine = native_unit(ai, 2, position=(10, 0))
    micro = support(ai, med, [marine])
    micro.enemies_near_by = [object()]
    micro.pather = NS(find_weak_influence_air=lambda point, radius: Point2(safe_point))
    action = micro.unit_solve_combat(med, Action(Point2((100, 0)), True))
    assert (action.position == Point2(safe_point)) is retained
    assert action.position.x <= marine.position.x


@pytest.mark.parametrize("move_type", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_retreat_keeps_its_target_even_with_mission_patients(move_type):
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (10, 0))
    patient = native_unit(ai, 2, position=(13, 0), wounded=True)
    micro = support(ai, med, [patient])
    micro.move_type = move_type
    target = Point2((0, 0))
    action = micro.unit_solve_combat(med, Action(target, False))
    assert action.position == target and action.ability is None


def station_support(ai, med, *defenders):
    micro = support(ai, med, defenders, defenders[:1])
    rules = micro.rules = MissionMicroRules()
    rules.ai = ai
    rules.mission_units = tuple(ai.units)
    rules.hold_position = True
    rules.return_point = Point2((10, 0))
    rules.boundary = lambda p: p.distance_to(rules.return_point) <= 20
    return micro


def station_action(micro, med):
    command = Action(micro.rules.return_point, True)
    return micro.rules.solve_unit_action(micro, med, command, micro.unit_solve_combat)


@pytest.mark.parametrize("home", [False, True])
def test_quiet_station_allows_heal_across_subgroups_and_keeps_the_order(home):
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (6, 0))
    patient = native_unit(ai, 2, position=(14, 0), wounded=True)
    micro = station_support(ai, med, native_unit(ai, 3, position=(6, 0)), patient)
    micro.rules.compact_station = home
    micro.rules.home_defense_radius = 20 if home else None
    action = station_action(micro, med)
    assert action.ability == A.MEDIVACHEAL_HEAL and action.target is patient
    ai.state.game_loop += 1
    approaching = native_unit(ai, 1, U.MEDIVAC, (7, 0), healing=2)
    assert isinstance(station_action(micro, approaching), NoAction)
    ai.state.game_loop += 1
    recovered = native_unit(ai, 2, position=(14, 0))
    assert station_action(station_support(ai, approaching, recovered), approaching).ability == A.HOLDPOSITION_HOLD


@pytest.mark.parametrize("reason", ["contact", "home_attack", "boundary", "moving", "far"])
def test_station_drops_unsafe_heal_approach(reason):
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (6, 0), healing=2)
    patient = native_unit(ai, 2, position=(21 if reason == "far" else 14, 0), wounded=True)
    micro = station_support(ai, med, patient)
    if reason == "contact":
        micro.enemies_near_by = [object()]
    elif reason == "home_attack":
        micro.rules.home_defense_radius = 20
        ai.bench_group0_engaged = True
    elif reason == "boundary":
        micro.rules.boundary = lambda p: p.x < 12
    elif reason == "moving":
        ai._game_data.abilities[A.MOVE_MOVE.value] = NS(id=A.MOVE_MOVE)
        patient._proto.orders.add(ability_id=A.MOVE_MOVE.value)
    assert not micro._healing_targets(med)


def test_station_heals_other_groups_only_in_place():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (6, 0))
    micro = station_support(ai, med)
    ai.units.append(native_unit(ai, 2, position=(14, 0), wounded=True))
    assert station_action(micro, med).ability == A.HOLDPOSITION_HOLD
    ai.units.append(native_unit(ai, 3, position=(9, 0), wounded=True))
    assert station_action(micro, med).target.tag == 3
