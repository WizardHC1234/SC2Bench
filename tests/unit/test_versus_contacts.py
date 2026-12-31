"""Direct combat contact reuse must not change target selection in versus matches."""
from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U

from sc2bench_env.backends.sharpy.combat_styles import visible_combat_enemies
from tests.unit.test_combat_execution import UnitStub


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_versus_contacts_preserve_order_group_radius_and_visibility(kind):
    unit = UnitStub(1, kind, sight_range=4)
    near = UnitStub(2, kind, (7, 0), sight_range=4)
    far = UnitStub(3, kind, (10, 0), sight_range=4)
    targets = [UnitStub(i, kind, (x, 0)) for i, x in enumerate([11, 3, 12, 2, 1, 3], 10)]
    targets[3].is_memory = True
    targets[4].is_snapshot = True
    targets[5].is_visible = False
    ai = NS(state=object(), all_enemy_units=targets, bridge=NS(companions=[object()]))
    calls = []

    def real_range(a, b):
        calls.append((a.tag, b.tag))
        return 4

    values = NS(real_range=real_range)
    group = [unit, near, far]
    assert visible_combat_enemies(ai, unit, group, unit_values=values) == targets[:2]
    assert visible_combat_enemies(ai, near, group, unit_values=values) == targets[:3]
    # Reordering or splitting the group cannot extend contact through a former ally.
    n = len(calls)
    assert visible_combat_enemies(ai, unit, group[::-1], unit_values=values) == targets[:2]
    assert len(calls) == n
    assert visible_combat_enemies(ai, unit, [unit, far], unit_values=values) == [targets[1]]


def test_versus_contacts_are_local_to_the_player_frame_and_range_rules():
    a = UnitStub(1, U.SIEGETANK, sight_range=5)
    b = UnitStub(2, U.MARINE, sight_range=5)
    enemy = UnitStub(3, U.TEMPEST, (12, 0), flying=True, can_attack=True)
    units = [a, b]
    seen = [enemy]
    player = NS(bridge=NS(companions=[object()]), state=object(), all_enemy_units=seen)
    other = NS(bridge=NS(companions=[object()]), state=player.state, all_enemy_units=seen)
    values = NS(real_range=lambda src, dst: 14 if src is enemy else 0)

    def contacts(ai, rules=values):
        return visible_combat_enemies(ai, a, units, unit_values=rules)

    assert contacts(player) == seen
    assert contacts(player, NS(real_range=lambda *_: 0)) == []
    assert contacts(player) == seen
    values.real_range = lambda *_: 0
    assert contacts(other) == []
    player.state = object()
    assert contacts(player) == []
    player.all_enemy_units = [UnitStub(4, U.ZERGLING, (3, 0))]
    assert contacts(player) == player.all_enemy_units
    builtin = NS(state=player.state, all_enemy_units=seen, bridge=NS(companions=[]))
    assert contacts(builtin) == []
    assert not hasattr(builtin, "_frame_direct_contacts")
