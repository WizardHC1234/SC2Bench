"""Native order aliases must not bypass temporary morph command locks."""
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sc2.game_data import AbilityData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from s2clientprotocol import data_pb2
from sharpy.knowledges import KnowledgeBot

from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.micro import _form_change_pending


@pytest.mark.parametrize("kind,exact,generic", [
    (U.WIDOWMINE, A.BURROWDOWN_WIDOWMINE, A.BURROWDOWN),
    (U.WIDOWMINEBURROWED, A.BURROWUP_WIDOWMINE, A.BURROWUP),
])
@pytest.mark.parametrize("representation", ["client_remap", "generic_only", "exact_only"])
def test_mine_morph_alias_blocks_commands_until_observed_order_ends(monkeypatch, kind, exact, generic, representation):
    if representation == "client_remap":
        ability = AbilityData(None, data_pb2.AbilityData(
            ability_id=exact.value, remaps_to_ability_id=generic.value,
        ))
        assert ability.id == generic and ability.exact_id == exact
    else:
        ability = NS(id=generic if representation == "generic_only" else exact)
    unit = NS(type_id=kind, tag=1, buffs=[], orders=[NS(ability=ability)])
    assert _form_change_pending(unit)

    parent = MagicMock(return_value=True)
    monkeypatch.setattr(KnowledgeBot, "do", parent)
    bot = object.__new__(BenchBot)
    bot.actions = []
    bot.knowledge = NS(cooldown_manager=NS(available_dict={}))
    assert bot.do(NS(unit=unit, ability=A.MOVE_MOVE)) is False
    assert bot.do(NS(unit=unit, ability=A.ATTACK)) is False
    parent.assert_not_called()

    unit.orders = []
    assert not _form_change_pending(unit)
    assert bot.do(NS(unit=unit, ability=A.MOVE_MOVE)) is True
    parent.assert_called_once()


@pytest.mark.parametrize("kind", [U.MARINE, U.BATTLECRUISER, U.STALKER])
def test_generic_burrow_id_does_not_lock_unrelated_unit_forms(kind):
    unit = NS(type_id=kind, orders=[NS(ability=NS(id=A.BURROWDOWN))])
    assert not _form_change_pending(unit)
