"""A loaded carrier near home must keep moving when local ground is invalid."""
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from sc2bench_env.backends.sharpy.acts import _CARRIER_UNLOAD
from tests.unit.test_combat_execution import UnitStub, mission


def loaded_withdrawal(position=(9, 0)):
    passenger = UnitStub(2)
    carrier = UnitStub(1, UnitTypeId.MEDIVAC, position=position, flying=True,
                       cargo_used=1, passengers=[passenger])
    act = mission(own=[carrier])
    act.phase = "withdrawing"
    act._bound, act._tags = True, [1, 2]
    act.units = {"medivac": 1, "marine": 1}
    act.ai.bench_combat_tags = {1, 2}
    act.ai.bench_group0_tags = set()
    act._home_point = lambda: Point2((0, 0))
    return act, carrier


def assert_cargo_still_owned(act, carrier):
    assert act._tags == [1, 2]
    assert act.ai.bench_combat_tags == {1, 2}
    assert not act.ai.bench_group0_tags
    assert carrier.cargo_used == 1
    assert act.end_reason is None


def test_withdraw_moves_from_unload_dead_zone_to_legal_home_ground():
    act, carrier = loaded_withdrawal()
    # At x=9 the radius-8 search cannot see ground at x<=0.5, even though
    # the radius-10 withdrawal arrival check already considers this "home".
    act.ai.in_pathing_grid = lambda point: point.x <= 0.5
    assert act._unload_point(carrier.position) is None
    assert act._unload_point(Point2((0, 0))) == Point2((0, 0))
    assert act._run_withdraw(act.ai.units) is False
    assert carrier.commands == [("move", Point2((0, 0)))]
    assert_cargo_still_owned(act, carrier)

    carrier.position = Point2((0, 0))
    carrier.commands.clear()
    assert act._run_withdraw(act.ai.units) is False
    assert carrier.commands == [(_CARRIER_UNLOAD[UnitTypeId.MEDIVAC], Point2((0, 0)))]
    assert_cargo_still_owned(act, carrier)


def test_withdraw_keeps_cargo_and_retries_when_neither_unload_area_is_legal():
    act, carrier = loaded_withdrawal()
    act.ai.in_pathing_grid = lambda _point: False
    for now in (0, 10, 30, 300):
        act.ai.time = now
        carrier.commands.clear()
        assert act._run_withdraw(act.ai.units) is False
        assert carrier.commands == [("move", Point2((0, 0)))]
        assert_cargo_still_owned(act, carrier)

    # A later terrain/occupancy change can recover without rebinding units.
    carrier.position = Point2((0, 0))
    act.ai.in_pathing_grid = lambda _point: True
    carrier.commands.clear()
    assert act._run_withdraw(act.ai.units) is False
    assert carrier.commands == [(_CARRIER_UNLOAD[UnitTypeId.MEDIVAC], Point2((0, 0)))]
    assert_cargo_still_owned(act, carrier)


def test_ordinary_local_unload_keeps_its_original_target():
    act, carrier = loaded_withdrawal(position=(5, 0))
    act.ai.in_pathing_grid = lambda _point: True
    assert act._run_withdraw(act.ai.units) is False
    assert carrier.commands == [(_CARRIER_UNLOAD[UnitTypeId.MEDIVAC], Point2((5, 0)))]
    assert_cargo_still_owned(act, carrier)
