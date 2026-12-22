"""Released scout hunters must not follow a worker to the enemy base."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from tests.unit.test_home_emergency_defense import A, R, Race, U, Unit, Units, run, scene


@pytest.fixture(params=[(Race.Terran, U.MARINE, U.SCV),
                        (Race.Protoss, U.ZEALOT, U.PROBE),
                        (Race.Zerg, U.ZERGLING, U.DRONE)])
def pursuit(request, monkeypatch):
    race, soldier, scout = request.param
    act, gather, (hunter,), worker, main, _ = scene(own_kind=soldier, enemy_kind=scout, count=1)
    ai = act.ai
    ai.race = race
    ai.bench_home_gather = gather
    ai.bench_group0_tags.clear()
    act.knowledge.my_race = act.knowledge.enemy_race = act.roles.knowledge.my_race = race
    act.worker_type = scout
    hunter._proto.pos.x = 108
    hunter.cache.clear()
    act.roles.set_tasks(R.Idle, ai.units)
    moves = []
    monkeypatch.setattr(Unit, "move", lambda unit, point: moves.append((unit.tag, point)))
    run(act)
    assert act.defender_tags[0] == [hunter.tag]
    assert not moves
    asyncio.run(act.roles.update())
    main.known_enemy_units = main.assaulting_enemies = Units([], ai)
    ai._game_data.abilities[A.ATTACK_ATTACK.value] = NS(id=A.ATTACK_ATTACK)
    hunter._proto.orders.add(ability_id=A.ATTACK_ATTACK.value, target_unit_tag=worker.tag)
    hunter._proto.pos.x = 116
    worker._proto.pos.x = 124
    worker.cache.clear()
    hunter.cache.clear()
    return act, hunter, worker, moves


@pytest.mark.parametrize("order", ["target", "point", "target_move", "target_attack"])
def test_only_released_hunter_gets_one_home_order(pursuit, order):
    act, hunter, _, moves = pursuit
    if order == "point":
        point = hunter._proto.orders[0].target_world_space_pos
        point.x, point.y = 103, 100
    elif order.startswith("target_"):
        ability = A.MOVE_MOVE if order == "target_move" else A.ATTACK_ATTACK
        act.ai._game_data.abilities[ability.value] = NS(id=ability)
        point = hunter._proto.orders.add(ability_id=ability.value).target_world_space_pos
        point.x, point.y = 110, 100
    hunter.cache.clear()
    run(act)
    assert act.defender_tags[0] == []
    assert not act.ai.bench_group0_tags
    run(act)
    assert moves == [(hunter.tag, act.ai.bench_home_gather.home_point())]


def test_keep_firing_until_scout_out_of_range(pursuit):
    act, hunter, worker, moves = pursuit
    worker._proto.pos.x = 116.75
    worker.cache.clear()
    run(act)
    assert not moves
    worker._proto.pos.x = 124
    worker.cache.clear()
    asyncio.run(act.roles.update())
    run(act)
    assert moves == [(hunter.tag, act.ai.bench_home_gather.home_point())]


@pytest.mark.parametrize("reason", ["mission", "another_target", "other_order", "new_action", "queued_target", "combat"])
def test_do_not_override_another_task_or_contact(pursuit, reason):
    act, hunter, worker, moves = pursuit
    ai = act.ai
    if reason == "mission":
        ai.bench_combat_tags.add(hunter.tag)
    elif reason == "another_target":
        hunter._proto.orders[0].target_unit_tag = 999
    elif reason == "other_order":
        ai._game_data.abilities[A.MOVE_MOVE.value] = NS(id=A.MOVE_MOVE)
        hunter._proto.orders[0].ability_id = A.MOVE_MOVE.value
    elif reason == "new_action":
        ai.unit_tags_received_action.add(hunter.tag)
    elif reason == "queued_target":
        hunter._proto.orders.add(ability_id=A.ATTACK_ATTACK.value, target_unit_tag=999)
    else:
        soldier = Unit(deepcopy(hunter._proto), ai)
        soldier._proto.tag, soldier._proto.alliance, soldier._proto.pos.x = 999, 4, 116.75
        ai.all_enemy_units = Units([worker, soldier], ai)
    hunter.cache.clear()
    run(act)
    assert not moves
