"""Per-Tank contact queries must not lose enemies outside a subgroup-center query."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, GenericMicro, MoveType, NoAction
from sharpy.combat.terran.micro_tanks import MicroTanks
from sharpy.managers.core.unit_cache_manager import UnitCacheManager
from tests.unit.test_combat_execution import UnitStub


TANK_POSITION = Point2((33.338134765625, 122.3310546875))
TYPE_CENTER = Point2((33.0830078125, 121.0662841796875))
ENEMY_POSITION = Point2((44.5, 131.5))


def setup(enemy_position=ENEMY_POSITION, **flags):
    unit = UnitStub(4353425409, U.SIEGETANKSIEGED, position=tuple(TANK_POSITION), orders=[])
    enemy = UnitStub(4360503297, U.SIEGETANKSIEGED, position=tuple(enemy_position),
                     can_be_attacked=True)
    enemy.__dict__.update(flags)
    ai = NS(time=10.0, state=NS(game_loop=224), all_enemy_units=Units([enemy], None),
            _distance_units_to_pos=lambda units, point: [item.distance_to(point) for item in units])
    cache = UnitCacheManager()
    cache.ai = ai
    cache.enemy_tree = cKDTree(np.array([[enemy.position.x, enemy.position.y]]))
    micro = MicroTanks()
    micro.ai, micro.cache, micro.move_type = ai, cache, MoveType.Assault
    micro.enemies_near_by = cache.enemy_in_range(TYPE_CENTER, 15.4).filter(
        lambda target: target.is_visible and not target.is_memory
        and not target.is_snapshot and not target.is_hallucination)
    return micro, unit, enemy


def test_live_target_inside_tank_radius_is_not_lost_outside_type_query():
    micro, unit, enemy = setup()
    assert unit.distance_to(enemy) == pytest.approx(14.4449569, abs=1e-6)
    assert TYPE_CENTER.distance_to(enemy.position) > 15.4
    assert not micro.enemies_near_by
    assert [target.tag for target in micro._local_ground_enemies(unit)] == [enemy.tag]


def test_nonempty_contact_keeps_existing_stagger_then_still_unsieges():
    micro, unit, enemy = setup()
    assert micro.LOCAL_UNSIEGE < unit.distance_to(enemy) < micro.LOCAL_UNSIEGE + 1
    command = Action(Point2((50, 130)), True)
    first = micro.unit_solve_combat(unit, command)
    assert isinstance(first, NoAction)
    status = micro.get_siege_status(unit)
    assert status.requested_status == A.UNSIEGE_UNSIEGE
    assert status.requested_time == 10.0
    micro.ai.time = 10 + 10 / 22.4
    assert isinstance(micro.unit_solve_combat(unit, command), NoAction)
    micro.ai.time = 10 + status.delay + .01
    assert micro.unit_solve_combat(unit, command).ability == A.UNSIEGE_UNSIEGE


@pytest.mark.parametrize("flags", [
    {"is_visible": False}, {"is_memory": True}, {"is_snapshot": True},
    {"is_hallucination": True}, {"can_be_attacked": False}, {"is_flying": True},
])
def test_hidden_memory_snapshot_untargetable_and_air_are_excluded(flags):
    micro, unit, _ = setup(TANK_POSITION.offset((10, 0)), **flags)
    assert not micro._local_ground_enemies(unit)
    assert micro.unit_solve_combat(unit, Action(Point2((50, 130)), True)).ability == A.UNSIEGE_UNSIEGE


@pytest.mark.parametrize("distance", [15.0, 15.1, 40.0])
def test_existing_strict_local_radius_is_not_expanded(distance):
    micro, unit, _ = setup(TANK_POSITION.offset((distance, 0)))
    assert not micro._local_ground_enemies(unit)
    assert micro.unit_solve_combat(unit, Action(Point2((50, 130)), True)).ability == A.UNSIEGE_UNSIEGE


def test_same_group_can_have_different_local_contacts_for_each_tank():
    micro, near, enemy = setup()
    far = UnitStub(2, U.SIEGETANKSIEGED, position=(31.4375, 120.93017578125))
    assert [target.tag for target in micro._local_ground_enemies(near)] == [enemy.tag]
    assert not micro._local_ground_enemies(far)


@pytest.mark.parametrize("ability", [A.SIEGEMODE_SIEGEMODE, A.UNSIEGE_UNSIEGE])
def test_pending_native_transform_still_locks_the_unit_before_lookup(ability):
    micro, unit, _ = setup()
    unit.orders = [NS(ability=NS(id=ability))]
    micro.cache.enemy_in_range = lambda *_: (_ for _ in ()).throw(AssertionError("pending unit should not query"))
    assert isinstance(micro.unit_solve_combat(unit, Action(Point2((50, 130)), True)), NoAction)


def test_new_siege_still_has_the_original_stagger_and_band(monkeypatch):
    micro, unit, _ = setup(TANK_POSITION.offset((10, 0)))
    unit.type_id = U.SIEGETANK
    micro.zone_manager = NS(expansion_zones=[NS(ramp=NS(bottom_center=Point2((100, 0))))])
    command = Action(Point2((50, 130)), True)
    monkeypatch.setattr(GenericMicro, "unit_solve_combat", lambda self, tank, current: current)
    assert micro.unit_solve_combat(unit, command) is command
    micro.ai.time += micro.get_siege_status(unit).delay * .25 + .01
    assert micro.unit_solve_combat(unit, command).ability == A.SIEGEMODE_SIEGEMODE
