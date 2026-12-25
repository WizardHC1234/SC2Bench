"""Ranged congestion at the mission boundary, using real unit data and terrain."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from tests.unit.test_blinding_cloud import setup_cloud
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from sharpy.combat import Action, MoveType, NoAction
from sc2bench_env.backends.sharpy.acts import ActCombatMission
from sc2bench_env.backends.sharpy.combat_actions import SafetyRetreatAction
from sc2bench_env.backends.sharpy.ranged_spacing import RangedSpacing


def clone(unit, tag, x, y, bot):
    proto = type(unit._proto)()
    proto.CopyFrom(unit._proto)
    proto.tag, proto.pos.x, proto.pos.y = tag, x, y
    return Unit(proto, bot)


def blocked(monkeypatch, kind=U.HYDRALISK):
    s = setup_cloud(monkeypatch, kind)
    s.bot.state.effects = []
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    s.enemy = s.bot.enemy_units.first
    s.enemy._proto.pos.x = 20 + s.actor.ground_range + 3
    s.enemy.cache.clear()
    s.rules.spacing = RangedSpacing()
    s.micro.move_type = MoveType.Assault
    s.micro.focus_fired = {}
    s.micro.group = s.group
    for tag, y in [(7, 20), (8, 21.1)]:
        ally = clone(s.actor, tag, 22, y, s.bot)
        ally._proto.weapon_cooldown = 4
        s.group.units.append(ally)
    s.attack = Action(s.enemy, True)

    def tick(frame, action=None):
        s.bot.state.game_loop = s.enemy.game_loop = s.actor.game_loop = 224 + frame
        def solve(unit, command):
            s.micro.focus_fired[s.enemy.tag] = 5
            return action or s.attack
        return s.rules.solve_unit_action(s.micro, s.actor, s.attack, solve)

    s.tick = tick
    return s


@pytest.mark.parametrize("kind", [U.MARINE, U.MARAUDER, U.STALKER, U.IMMORTAL, U.HYDRALISK, U.ROACH])
def test_blocked_rear_steps_aside_until_it_can_shoot(monkeypatch, kind):
    s = blocked(monkeypatch, kind)
    for frame in range(0, 45, 10):
        assert s.tick(frame) is s.attack
    s.micro.focus_fired.clear()
    move = s.tick(50)
    assert not move.is_attack and move.position.y != s.actor.position.y
    assert s.actor.distance_to(move.position) <= 7
    assert move.position.y < 20
    assert s.enemy.distance_to(move.position) < s.micro.unit_values.real_range(s.actor, s.enemy)
    assert not s.micro.focus_fired
    assert s.tick(60).position == move.position
    s.enemy._proto.pos.x -= 3
    s.enemy.cache.clear()
    assert s.tick(70) is s.attack
    assert not s.rules.spacing.tracked


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK, U.ROACH])
def test_registered_micro_can_resume_a_live_shot(monkeypatch, kind):
    s = blocked(monkeypatch, kind)
    front = s.group.units[1:]
    s.group.units = Units([s.actor], s.bot)
    assert s.drive().is_attack
    s.group.units.extend(front)
    for frame in range(10, 61, 10):
        s.bot.state.game_loop = s.actor.game_loop = s.enemy.game_loop = 224 + frame
        out = s.micro.unit_solve_combat(s.actor, Action(s.enemy.position, True))
    assert not out.is_attack and out.position is not None
    s.enemy._proto.pos.x = 23
    s.enemy.cache.clear()
    s.bot.state.game_loop = s.actor.game_loop = s.enemy.game_loop = 294
    attack = s.micro.unit_solve_combat(s.actor, Action(s.enemy.position, True))
    assert attack.is_attack and attack.target == s.enemy


@pytest.mark.parametrize("kind", [U.ZERGLING, U.SIEGETANK, U.SIEGETANKSIEGED, U.LURKERMPBURROWED,
                                  U.ZEALOT, U.BANSHEE])
def test_other_roles_are_not_repositioned(monkeypatch, kind):
    s = blocked(monkeypatch, kind)
    for frame in range(0, 91, 10):
        assert s.tick(frame) is s.attack
    assert not s.rules.spacing.tracked


@pytest.mark.parametrize("case", ["cooldown", "moving", "idle_front", "no_block", "wall", "cloud",
                                  "retreat", "hold", "upgrade", "gap", "fog", "other_shot"])
def test_no_diversion(monkeypatch, case):
    s = blocked(monkeypatch)
    for frame in range(0, 45, 10):
        assert s.tick(frame) is s.attack
    if case == "cooldown":
        s.actor._proto.weapon_cooldown = 1
    elif case == "moving":
        s.actor._proto.pos.y += 2
    elif case == "idle_front":
        for ally in s.group.units[1:]:
            ally._proto.weapon_cooldown = 0
    elif case == "no_block":
        s.group.units.pop()
    elif case == "wall":
        s.bot.in_pathing_grid = lambda p: False
    elif case == "cloud":
        s.bot.state.effects = [NS(id=EffectId.PSISTORMPERSISTENT, radius=2, positions={s.actor.position})]
    elif case == "retreat":
        s.micro.move_type = MoveType.DefensiveRetreat
    elif case == "hold":
        s.rules.hold_position = True
    elif case == "upgrade":
        s.enemy._proto.pos.x -= 1
        s.bot.state.upgrades.add(UpgradeId.EVOLVEGROOVEDSPINES)
    elif case == "fog":
        s.bot.all_enemy_units.clear()
    elif case == "other_shot":
        closer = clone(s.enemy, 20, 23, 20, s.bot)
        closer.game_loop = 274
        s.bot.all_enemy_units.append(closer)
    s.actor.cache.clear()
    s.enemy.cache.clear()
    assert s.tick(80 if case == "gap" else 50) is s.attack


@pytest.mark.parametrize("action", [NoAction(), Action(Point2((21, 21)), False),
                                    SafetyRetreatAction(Point2((15, 20))),
                                    Action(Point2((23, 19)), True, A.EFFECT_BLINK_STALKER)])
def test_specialized_action_preempts_active_detour(monkeypatch, action):
    s = blocked(monkeypatch, U.STALKER)
    for frame in range(0, 51, 10):
        move = s.tick(frame)
    assert not move.is_attack
    assert s.tick(60, action) is action
    assert not s.rules.spacing.tracked


def test_occupied_destination_releases_the_move(monkeypatch):
    s = blocked(monkeypatch)
    for frame in range(0, 51, 10):
        move = s.tick(frame)
    assert not move.is_attack
    s.group.units.append(clone(s.actor, 9, *move.position, s.bot))
    assert s.tick(60) is s.attack
    assert not s.rules.spacing.tracked


def test_two_blocked_units_do_not_claim_one_firing_position(monkeypatch):
    s = blocked(monkeypatch, U.STALKER)
    other = clone(s.actor, 9, 20, 18.9, s.bot)
    s.group.units.append(other)
    for frame in range(0, 51, 10):
        first = s.tick(frame)
        other.game_loop = s.bot.state.game_loop
        second = s.rules.solve_unit_action(s.micro, other, s.attack, lambda *_: s.attack)
    assert not first.is_attack
    assert second.is_attack or first.position.distance_to(second.position) >= s.actor.radius + other.radius


def test_different_target_cancels_diversion(monkeypatch):
    s = blocked(monkeypatch, U.MARINE)
    for frame in range(0, 51, 10):
        move = s.tick(frame)
    assert not move.is_attack
    target = clone(s.enemy, 99, 20, 28, s.bot)
    target.game_loop = 284
    s.bot.all_enemy_units.append(target)
    new_attack = Action(target, True)
    assert s.tick(60, new_attack) is new_attack
    assert s.rules.spacing.tracked[s.actor.tag].point is None


def test_closed_lane_never_pushes_through_firing_front(monkeypatch):
    s = blocked(monkeypatch)
    for tag, y in enumerate([18.9, 17.8, 22.2], 9):
        ally = clone(s.actor, tag, 22, y, s.bot)
        ally._proto.weapon_cooldown = 4
        s.group.units.append(ally)
    for frame in range(0, 101, 10):
        assert s.tick(frame) is s.attack


def packed_ramp(monkeypatch, kind):
    s = setup_cloud(monkeypatch, kind, structure=True)
    s.bot.state.effects = []
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    target = s.bot.enemy_structures.first
    target._proto.pos.x = 20 + s.actor.ground_range
    target.cache.clear()
    s.bot.all_enemy_units = s.bot.enemy_structures
    s.actor._proto.orders.add(ability_id=A.ATTACK_ATTACK.value, target_unit_tag=target.tag)
    s.actor._proto.weapon_cooldown = 18
    s.actor.cache.clear()
    rear = clone(s.actor, 10, 17, 20, s.bot)
    rear._proto.weapon_cooldown = 0
    s.group.units.extend([rear, clone(s.actor, 11, 20, 21.5, s.bot)])
    s.micro.group, s.micro.move_type = s.group, MoveType.Assault
    s.attack = Action(target.position, True)
    spacing = RangedSpacing()
    monkeypatch.setattr(spacing, "_position", lambda *args: None)

    def tick(unit, frame, action=None):
        s.bot.state.game_loop = 224 + frame
        for visible in s.bot.all_enemy_units:
            visible.game_loop = s.bot.state.game_loop
        return spacing.adjust(s.rules, s.micro, unit, action or s.attack)

    s.tick, s.rear, s.target = tick, rear, target
    return s


@pytest.mark.parametrize("kind", [U.MARAUDER, U.STALKER, U.ROACH])
def test_reload_step_requires_blocked_rear_and_stops_before_next_shot(monkeypatch, kind):
    s = packed_ramp(monkeypatch, kind)
    for frame in range(0, 50, 10):
        assert s.tick(s.rear, frame) is s.attack
        assert s.tick(s.actor, frame) is s.attack
    assert s.tick(s.rear, 50) is s.attack
    move = s.tick(s.actor, 50)
    assert not move.is_attack
    assert move.position == s.actor.position.towards(s.target.position, 2 * s.actor.radius)
    for cooldown in (9, 0):
        s.actor._proto.weapon_cooldown = cooldown
        s.actor.cache.clear()
        assert s.tick(s.actor, 60) is s.attack


@pytest.mark.parametrize("case", ["contact", "station", "retreat", "focus", "hazard", "wall",
                                  "changed_order", "stale", "new_target"])
def test_front_keeps_order_when_a_reload_step_would_interfere(monkeypatch, case):
    s = packed_ramp(monkeypatch, U.STALKER)
    for frame in range(0, 51, 10):
        s.tick(s.rear, frame)
    action = s.attack
    if case == "contact":
        s.bot.all_enemy_units = s.bot.enemy_structures + s.bot.enemy_units
    elif case == "station":
        s.rules.hold_position = True
    elif case == "retreat":
        s.micro.move_type = MoveType.DefensiveRetreat
    elif case == "focus":
        action = Action(s.target, True)
    elif case == "hazard":
        s.bot.state.effects = [NS(id=EffectId.PSISTORMPERSISTENT, radius=2, positions={s.actor.position})]
    elif case == "wall":
        s.bot.in_pathing_grid = lambda _: False
    elif case == "changed_order":
        action = Action(Point2((10, 20)), True)
    elif case == "new_target":
        s.actor._proto.orders[0].target_unit_tag = 30
        s.actor.cache.clear()
    assert s.tick(s.actor, 80 if case == "stale" else 60, action) is action


@pytest.mark.parametrize("style,phase,active", [("attack", "fight", True), ("clear", "fight", True),
                                                ("defend", "fight", False), ("attack", "withdrawing", False)])
def test_spacing_belongs_only_to_active_assault(monkeypatch, style, phase, active):
    s = blocked(monkeypatch)
    s.rules.spacing = None
    mission = object.__new__(ActCombatMission)
    mission.ai, mission._micro_rules, mission._micro_started = s.bot, s.rules, True
    mission._ranged_spacing = None
    mission.style, mission.phase = style, phase
    mission._units_to_keep_with_army = lambda *_: ([], None)
    seen = []
    mission.combat = NS(add_unit=lambda _: None, execute=lambda *_: seen.append(s.rules.spacing))
    for _ in range(2):
        asyncio.run(mission._drive_combat(Units([s.actor], s.bot), s.enemy.position, MoveType.Assault))
        assert s.rules.spacing is None
    assert seen[0] is seen[1]
    assert (seen[0] is not None) == active


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.ROACH])
def test_rear_finds_a_lane_when_front_keeps_changing_targets(monkeypatch, kind):
    s = blocked(monkeypatch, kind)
    for frame in range(0, 51, 10):
        other = clone(s.enemy, 100 + frame, s.enemy.position.x, 20 + (frame % 20) / 10, s.bot)
        other.game_loop = 224 + frame
        s.bot.all_enemy_units = Units([other], s.bot)
        action = s.tick(frame, Action(other, True))
        if frame < 50:
            assert action.is_attack
    assert not action.is_attack
    assert other.distance_to(action.position) <= s.micro.unit_values.real_range(s.actor, other)


def test_ready_front_line_still_blocks_rear_route(monkeypatch):
    s = blocked(monkeypatch)
    # Only the topmost ally is reloading. The others are ready to shoot.
    s.group.units[1]._proto.weapon_cooldown = 0
    for tag, y in enumerate((18.9, 17.8, 22.2), 9):
        s.group.units.append(clone(s.actor, tag, 22, y, s.bot))
    for frame in range(0, 61, 10):
        assert s.tick(frame) is s.attack


def test_rear_uses_gap_as_soon_as_front_opens(monkeypatch):
    s = blocked(monkeypatch)
    for tag, y in enumerate([18.9, 17.8, 22.2], 9):
        s.group.units.append(clone(s.actor, tag, 22, y, s.bot))
    for frame in range(0, 51, 10):
        assert s.tick(frame) is s.attack
    del s.group.units[3:]
    assert not s.tick(60).is_attack


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_slow_advance_gets_time_to_finish_before_detour(monkeypatch, kind):
    s = blocked(monkeypatch, kind)
    s.actor._proto.pos.x -= 1
    s.actor.cache.clear()
    # Small gains add up. A pause just after advancing is not a fresh jam.
    for frame in range(0, 51, 10):
        if frame:
            s.actor._proto.pos.x += .2
            s.actor.cache.clear()
        assert s.tick(frame) is s.attack
    assert s.tick(60) is s.attack
    # The same unit still gets a firing lane once genuinely stuck.
    for frame in range(70, 111, 10):
        action = s.tick(frame)
    assert not action.is_attack
    assert s.enemy.distance_to(action.position) < s.micro.unit_values.real_range(s.actor, s.enemy)


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_following_firing_line_sideways_does_not_reset_stall(monkeypatch, kind):
    s = blocked(monkeypatch, kind)
    for frame in range(0, 51, 10):
        for u in [*s.group.units, s.enemy]:
            u._proto.pos.y += .5
            u.cache.clear()
        action = s.tick(frame)
        if frame < 50:
            assert action.is_attack
    assert not action.is_attack
    assert s.enemy.distance_to(action.position) < s.micro.unit_values.real_range(s.actor, s.enemy)
