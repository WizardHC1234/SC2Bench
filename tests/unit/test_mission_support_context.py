"""Support sees only current mission peers, even across Sharpy subgroups."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import MoveType
from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules
from tests.unit.test_combat_execution import UnitStub, mission


@pytest.mark.parametrize("style", ["attack", "clear"])
@pytest.mark.parametrize("raises", [False, True])
def test_support_context_includes_held_peers_excludes_locked_and_is_restored(style, raises):
    ground = UnitStub(1, U.MARINE)
    medivac = UnitStub(2, U.MEDIVAC, flying=True)
    locked = UnitStub(3, U.GHOST)
    unrelated = UnitStub(4, U.MARINE, position=(100, 100))
    act = mission(style, own=[ground, medivac, locked])
    act.ai.units.append(unrelated)
    act.phase = "fight"
    act._creep_locked = {locked.tag}
    act._units_to_keep_with_army = lambda *_: ([ground], Point2((0, 0)))
    rules = build_combat_micro_rules()
    sentinel = (unrelated,)
    rules.mission_units = sentinel
    rules.unit_micros.pop(U.RAVEN)
    act._micro_rules, act._micro_started = rules, True
    used = []

    def execute(target, move_type, effective):
        used.append(effective)
        assert {u.tag for u in effective.mission_units} == {ground.tag, medivac.tag}
        if raises:
            raise RuntimeError("controlled execute failure")

    act.combat = NS(add_unit=lambda _: None, execute=execute)
    # Use only mission members, as execute normally does.
    members = act.ai.units.filter(lambda u: u.tag != unrelated.tag)
    operation = act._drive_combat(members, Point2((20, 0)), MoveType.Assault)
    if raises:
        with pytest.raises(RuntimeError, match="controlled execute failure"):
            asyncio.run(operation)
    else:
        asyncio.run(operation)
    assert used and used[0].mission_units is sentinel
    assert rules.mission_units is sentinel


def test_surviving_medivac_does_not_follow_old_attack_goal_after_ground_army_dies():
    from sharpy.combat import Action
    from sc2.units import Units
    from tests.unit.test_medivac_mission_escort import bot, native_unit

    ai = bot()
    medivac = native_unit(ai, 1, U.MEDIVAC, (40, 0))
    marine = native_unit(ai, 2, position=(10, 0))
    act = mission(own=[medivac, marine])
    act.ai._distance_squared_unit_to_unit = ai._distance_squared_unit_to_unit
    act.ai._distance_units_to_pos = ai._distance_units_to_pos
    act._units_to_keep_with_army = lambda *_: ([], None)
    rules = build_combat_micro_rules()
    rules.unit_micros.pop(U.RAVEN)
    act._micro_rules, act._micro_started = rules, True
    micro = rules.unit_micros[U.MEDIVAC]
    micro.ai, micro.rules = act.ai, rules
    micro.group = NS(ground_units=Units([], act.ai))
    micro.enemies_near_by = []
    micro.move_type = MoveType.Assault
    observed = []
    act.combat = NS(add_unit=lambda _: None, execute=lambda target, mode, effective:
                    observed.append(micro.unit_solve_combat(medivac, Action(target, True))))
    asyncio.run(act._drive_combat(Units([medivac, marine], act.ai), Point2((100, 0)), MoveType.Assault))
    assert observed[-1].position.x < marine.position.x
    asyncio.run(act._drive_combat(Units([medivac], act.ai), Point2((100, 0)), MoveType.Assault))
    assert observed[-1].position == medivac.position
