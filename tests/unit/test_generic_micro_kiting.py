"""Generic kiting must use its longer backstep while a long cooldown remains."""
from types import SimpleNamespace

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.position import Point2
from sharpy.combat import Action
from sharpy.combat.generic_micro import CombatModel, GenericMicro


@pytest.mark.parametrize("flying", [False, True])
@pytest.mark.parametrize("cooldown, expected_distance", [(6, 5), (6.1, 6), (12, 6), (12.1, 7)])
def test_kiting_backstep_accounts_for_remaining_cooldown(flying, cooldown, expected_distance):
    unit = SimpleNamespace(tag=1, position=Point2((0, 0)), is_flying=flying,
                           weapon_cooldown=cooldown, health=45, health_max=45,
                           shield=0, shield_max=0, type_id=None)
    enemy = SimpleNamespace(position=Point2((10, 0)))
    micro = GenericMicro()
    micro.model = CombatModel.StalkerToRoach
    micro.cyclone_dodge = False
    micro.closest_units = {unit.tag: enemy}
    micro.closest_group = SimpleNamespace(center=enemy.position)
    micro.ready_to_shoot = lambda _: False
    micro.unit_values = SimpleNamespace(real_range=lambda *_: 5)

    def backstep(start, target, distance):
        return start.towards(target, -distance)

    micro.pather = SimpleNamespace(find_low_inside_ground=backstep, find_low_inside_air=backstep)
    result = micro.unit_solve_combat(unit, Action(Point2((30, 0)), True))

    assert not result.is_attack and result.ability is None
    assert result.position.x < unit.position.x
    assert result.position.distance_to(unit.position) == pytest.approx(expected_distance)
