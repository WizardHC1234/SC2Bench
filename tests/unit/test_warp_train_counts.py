"""Check Gateway demand against BurnySC2's native warp-in accounting."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()
from sc2.bot_ai import BotAI
from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.units import Units
from sc2bench_env.backends.sharpy.races.protoss_warp import ActGatewayTrain


def test_warping_zealot_fills_only_one_of_two_requested_slots():
    ai = BotAI()
    ai.race = Race.Protoss
    ai.state = SimpleNamespace(game_loop=12180)
    ai._game_data = SimpleNamespace(units={
        U.ZEALOT.value: SimpleNamespace(creation_ability=AbilityId.GATEWAYTRAIN_ZEALOT)
    })
    warping = SimpleNamespace(tag=1, type_id=U.ZEALOT, is_ready=False,
                              build_progress=0.25, orders=[])
    gate = SimpleNamespace(tag=2, type_id=U.GATEWAY, is_ready=True,
                           is_idle=True, orders=[], train=Mock())
    ai.units = Units([warping], ai)
    ai.structures = Units([gate], ai)
    ai.can_afford = lambda _: True
    assert ai.already_pending(U.ZEALOT) == 1

    # The same warp-in covers a single request but leaves one of two unstarted.
    act = ActGatewayTrain(U.ZEALOT, 1)
    act.ai = ai
    assert asyncio.run(act.execute()) is True
    gate.train.assert_not_called()
    act.target_count = 2
    assert asyncio.run(act.execute()) is True
    gate.train.assert_called_once_with(U.ZEALOT)
