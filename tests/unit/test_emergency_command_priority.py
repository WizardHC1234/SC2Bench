"""A defense handoff replaces old movement in the same native action queue."""
import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.position import Point2
from sc2.unit_command import UnitCommand
from sharpy.managers.core.roles import UnitTask as R
from tests.unit.test_home_emergency_defense import scene, run


def test_new_defenders_submit_only_new_target_and_leave_unborrowed_orders_alone():
    act, _, own, _, main, _ = scene()
    act.ai.bench_combat_tags = {u.tag for u in own}
    act.ai.bench_group0_tags.clear()
    scout = own[-1]
    act.roles.set_task(R.Scouting, scout)
    original_target = Point2((180, 100))
    act.ai.actions = [UnitCommand(A.ATTACK, u, original_target) for u in own]

    def execute(target, *_args):
        for tag in act.combat.tags:
            unit = act.ai.units.find_by_tag(tag)
            act.ai.actions.append(UnitCommand(A.ATTACK, unit, target))
        act.combat.tags.clear()

    act.combat.execute = execute
    run(act)
    borrowed = act.ai.bench_emergency_defense_tags
    assert borrowed and scout.tag not in borrowed
    for unit in own:
        queued = [command for command in act.ai.actions if command.unit.tag == unit.tag]
        assert len(queued) == 1
        if unit.tag in borrowed:
            assert queued[0].target.distance_to(main.center_location) < 5
        else:
            assert queued[0].target == original_target


@pytest.mark.parametrize("ability", [A.SIEGEMODE_SIEGEMODE, A.EFFECT_STIM_MARINE])
def test_an_ability_queued_earlier_this_frame_is_preserved_and_not_borrowed(ability):
    act, _, own, _, _, _ = scene()
    act.ai.bench_combat_tags = {u.tag for u in own}
    act.ai.bench_group0_tags.clear()
    protected = own[0]
    command = UnitCommand(ability, protected)
    act.ai.actions = [command]
    run(act)
    assert protected.tag not in act.ai.bench_emergency_defense_tags
    assert act.roles.unit_role(protected) == R.Reserved
    assert act.ai.actions == [command]
