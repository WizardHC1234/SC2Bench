"""A defense handoff replaces old movement in the same native action queue."""
import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit_command import UnitCommand
from sharpy.managers.core.roles import UnitTask as R
from tests.unit.test_home_emergency_defense import scene, run


@pytest.mark.parametrize("kind", [U.MARINE, U.SIEGETANKSIEGED, U.STALKER, U.HYDRALISK])
def test_frontline_keeps_engagement_only_while_target_in_range(kind):
    act, _, own, _, _, _ = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=2)
    front, reserve = own
    act.ai.bench_combat_tags = {front.tag, reserve.tag}
    act.ai.bench_group0_tags.clear()
    act.roles.set_tasks(R.Fighting, act.ai.units)
    # A separate target at the front, far from the raid at home.
    foe = scene(enemy_kind=U.MARAUDER)[3]
    foe._proto.tag = 101
    foe._proto.cloak = 3  # NotCloaked
    foe._proto.pos.x = 140
    foe.cache.clear()
    act.ai.all_enemy_units.append(foe)
    reserve._proto.pos.x = 123
    reserve.cache.clear()
    command = UnitCommand(A.ATTACK, front, foe)
    act.ai.actions = [command]
    run(act)
    assert act.ai.bench_emergency_defense_tags == {reserve.tag}
    assert act.roles.unit_role(front) == R.Fighting
    assert act.ai.actions == [command]
    act.ai.all_enemy_units.remove(foe)
    offered, _ = act._offer_emergency_defenders()
    assert front.tag in offered


@pytest.mark.parametrize("kind,enemy,upgrade,bonus", [
    (U.HYDRALISK, U.MARAUDER, UpgradeId.EVOLVEGROOVEDSPINES, 1),
    (U.HYDRALISK, U.VIKINGFIGHTER, UpgradeId.EVOLVEGROOVEDSPINES, 1),
    (U.PHOENIX, U.VIKINGFIGHTER, UpgradeId.PHOENIXRANGEUPGRADE, 2),
])
def test_recruitment_respects_completed_range_upgrade(kind, enemy, upgrade, bonus):
    act, _, (front,), _, _, _ = scene(own_kind=kind, enemy_kind=enemy, count=1)
    act.ai.bench_combat_tags = {front.tag}
    act.ai.bench_group0_tags.clear()
    foe = scene(enemy_kind=enemy)[3]
    foe._proto.tag, foe._proto.cloak = 101, 3
    reach = act.unit_values.real_range(front, foe)
    foe._proto.pos.x = front.position.x + reach + bonus - .2
    foe.cache.clear()
    act.ai.all_enemy_units.append(foe)
    act.ai.state.upgrades = set()
    assert front.tag in act._offer_emergency_defenders()[0]
    act.ai.state.upgrades.add(upgrade)
    assert front.tag not in act._offer_emergency_defenders()[0]
    foe._proto.pos.x += .4
    foe.cache.clear()
    assert front.tag in act._offer_emergency_defenders()[0]


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
@pytest.mark.parametrize("reason", ["undetected", "dead", "spawning"])
def test_untargetable_enemies_do_not_prevent_return_to_base(kind, reason):
    act, _, (front,), _, _, _ = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=1)
    act.ai.bench_combat_tags = {front.tag}
    act.ai.bench_group0_tags.clear()
    foe = scene(enemy_kind=U.LOCUSTMP if reason == "spawning" else U.DARKTEMPLAR)[3]
    foe._proto.tag, foe._proto.pos.x = 101, 140
    foe._proto.cloak = 1 if reason == "undetected" else 3
    foe.cache.clear()
    act.ai.all_enemy_units.append(foe)
    act.ai.state.dead_units = {foe.tag} if reason == "dead" else set()
    act.ai._bench_spawning_locusts = {foe.tag} if reason == "spawning" else set()
    assert front.tag in act._offer_emergency_defenders()[0]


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
