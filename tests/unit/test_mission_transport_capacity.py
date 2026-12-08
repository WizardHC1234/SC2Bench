"""Automatic airlifts must carry the whole ground cohort without splitting it."""
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.units import Units

from tests.unit.test_backend_transport import UnitStub, carrier, controller, frame


def test_full_army_over_fleet_capacity_keeps_all_members_in_ground_march():
    meds = [carrier(tag) for tag in range(1, 7)]
    marines = [UnitStub(tag, cargo_size=1) for tag in range(100, 147)]
    marauders = [UnitStub(tag, UnitTypeId.MARAUDER, cargo_size=2) for tag in range(200, 204)]
    tanks = [UnitStub(tag, UnitTypeId.SIEGETANK, cargo_size=4) for tag in range(300, 317)]
    army = [*meds, *marines, *marauders, *tanks]
    act = controller(own=army)

    frame(act)

    assert act.phase == 'fight'
    assert set(act.driven) == {unit.tag for unit in army}
    assert all(not med.commands for med in meds)
    assert not act._transport_attempted


def test_untransportable_ground_member_prevents_automatic_airlift():
    med, marine = carrier(), UnitStub(2)
    walker = UnitStub(3, UnitTypeId.THOR, cargo_size=0)
    act = controller(own=[med, marine, walker])

    frame(act)

    assert act.phase == 'fight'
    assert act.driven == [1, 2, 3]
    assert not med.commands


def test_total_capacity_cannot_substitute_for_an_individual_seat():
    meds = [carrier(1), carrier(2)]
    oversized = UnitStub(3, UnitTypeId.THOR, cargo_size=9)
    act = controller(own=[*meds, oversized])

    frame(act)

    assert act.phase == 'fight'
    assert act.driven == [1, 2, 3]


def test_load_plan_is_largest_first_and_actual_orders_keep_the_large_seat():
    meds = [carrier(1), carrier(2)]
    tanks = [UnitStub(tag, UnitTypeId.SIEGETANK, cargo_size=4) for tag in (3, 4)]
    thor = UnitStub(5, UnitTypeId.THOR, cargo_size=8)
    act = controller(own=[*meds, *tanks, thor])

    plan, complete = act._transport_load_plan(meds, [*tanks, thor])
    reverse_plan, reverse_complete = act._transport_load_plan(list(reversed(meds)), [thor, *reversed(tanks)])
    assert complete and reverse_complete
    assert [(unit.tag, med.tag) for unit, med in plan] == [(5, 1), (3, 2), (4, 2)]
    assert [(unit.tag, med.tag) for unit, med in reverse_plan] == [(5, 1), (3, 2), (4, 2)]

    frame(act)

    assert act.phase == 'load'
    assert meds[0].commands == [(AbilityId.LOAD_MEDIVAC, thor)]
    assert meds[1].commands == [(AbilityId.LOAD_MEDIVAC, tanks[0])]


def test_best_fit_uses_remaining_observed_capacity_before_distance():
    partial = carrier(1, position=(20, 0), cargo_used=4)
    empty = carrier(2)
    tank = UnitStub(3, UnitTypeId.SIEGETANK, cargo_size=4)
    act = controller(own=[partial, empty, tank])

    plan, complete = act._transport_load_plan([empty, partial], [tank])

    assert complete
    assert plan == [(tank, partial)]


def test_reinforcement_during_loading_cancels_before_a_partial_departure():
    med = carrier()
    marines = [UnitStub(tag) for tag in range(2, 10)]
    act = controller(own=[med, *marines])
    frame(act)
    newcomer = UnitStub(10)
    act._tags.append(newcomer.tag)
    act.ai.units = Units([med, *marines, newcomer], act.ai)
    med.commands.clear()

    frame(act, 1)
    assert act.phase == 'fight' and act._transport_attempted
    assert not med.commands
    frame(act, 2)
    assert set(act.driven) == set(range(1, 11))
    assert act.phase == 'fight' and not med.commands


def test_carrier_loss_during_loading_unloads_here_without_retrying():
    meds = [carrier(1), carrier(2)]
    marines = [UnitStub(tag) for tag in range(3, 15)]
    act = controller(own=[*meds, *marines])
    frame(act)
    survivor = meds[0]
    survivor.passengers, survivor.cargo_used = marines[:4], 4
    survivor.commands.clear()
    act.ai.units = Units([survivor, *marines[4:]], act.ai)

    frame(act, 1)

    assert act.phase == 'unload' and act._unload_here
    assert survivor.commands == [(AbilityId.UNLOADALLAT_MEDIVAC, survivor.position)]
    survivor.passengers, survivor.cargo_used = [], 0
    survivor.commands.clear()
    act.ai.units = Units([survivor, *marines], act.ai)
    frame(act, 2)
    frame(act, 3)
    assert act.phase == 'fight' and act._transport_attempted
    assert not survivor.commands


def test_untransportable_reinforcement_when_every_original_member_boarded_unloads_here():
    med, marine = carrier(), UnitStub(2)
    act = controller(own=[med, marine])
    frame(act)
    walker = UnitStub(3, UnitTypeId.THOR, cargo_size=0)
    act._tags.append(walker.tag)
    med.passengers, med.cargo_used = [marine], 1
    med.commands.clear()
    act.ai.units = Units([med, walker], act.ai)

    frame(act, 1)

    assert act.phase == 'unload' and act._unload_here
    assert med.commands == [(AbilityId.UNLOADALLAT_MEDIVAC, med.position)]


def test_partial_load_timeout_unloads_locally_instead_of_leaving_ground_member():
    med, first, second = carrier(), UnitStub(2), UnitStub(3, position=(20, 0))
    act = controller(own=[med, first, second])
    frame(act)
    med.passengers, med.cargo_used = [first], 1
    med.commands.clear()
    act.ai.units = Units([med, second], act.ai)

    frame(act, 10)

    assert act.phase == 'unload' and act._unload_here
    assert med.commands == [(AbilityId.UNLOADALLAT_MEDIVAC, med.position)]


def test_delayed_load_after_cancellation_is_unloaded_locally():
    med, first, second = carrier(), UnitStub(2), UnitStub(3)
    act = controller(own=[med, first, second])
    frame(act)
    frame(act, 10)
    assert act.phase == 'fight'
    med.passengers, med.cargo_used = [first], 1
    med.commands.clear()
    act.ai.units = Units([med, second], act.ai)

    frame(act, 11)

    assert act.phase == 'unload'
    assert med.commands == [(AbilityId.UNLOADALLAT_MEDIVAC, med.position)]


def test_complete_small_cohort_still_transits_after_all_members_board():
    med, marine = carrier(), UnitStub(2)
    act = controller(own=[med, marine])
    frame(act)
    med.passengers, med.cargo_used = [marine], 1
    med.commands.clear()
    act.ai.units = Units([med], act.ai)

    frame(act, 1)
    frame(act, 2)

    assert act.phase == 'transit'
    assert med.commands == [('move', act._resolve_target().towards(act.ai.start_location, 8))]
    assert act.loaded_counts == {'marine': 1}
