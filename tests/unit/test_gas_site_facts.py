"""Economic site inventory and Sharpy's actual placement choices."""
from types import SimpleNamespace as NS

import pytest
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.plans.acts import BuildGas, Expand

from sc2bench_env.backends.sharpy.races import get_adapter
from sc2bench_env.backends.sharpy.state_reader import read_snapshot


class Geysers(list):
    def closer_than(self, radius, hall):
        return [g for g in self if g.position.distance_to(hall.position) < radius]


def structure(kind, tag, x, *, ready=True, remaining=None):
    position = Point2((x, 0))
    return NS(type_id=kind, tag=tag, position=position, distance_to=position.distance_to,
              is_structure=True, is_flying=False, is_ready=ready, build_progress=1 if ready else .99,
              orders=[], vespene_contents=remaining, assigned_harvesters=0)


def frame(halls, gas=(), enemy=()):
    ai = NS(start_location=Point2((0, 0)), minerals=0, actions=[], workers=[], vespene_geyser=Geysers())
    ai.units = Units([], ai)
    ai.townhalls = Units(halls, ai)
    ai.gas_buildings = Units(gas, ai)
    ai.structures = Units([*halls, *gas], ai)
    ai.unit_cache = NS(own=lambda types: [g for g in gas if g.type_id in types],
                       enemy=lambda types: [g for g in enemy if g.type_id in types])
    ai.zone_manager = NS(own_main_zone=NS(center_location=ai.start_location, needs_evacuation=True))
    return ai


@pytest.mark.parametrize("race,base,gas,ability", [
    ("terran", U.COMMANDCENTER, U.REFINERY, A.TERRANBUILD_REFINERY),
    ("protoss", U.NEXUS, U.ASSIMILATOR, A.PROTOSSBUILD_ASSIMILATOR),
    ("zerg", U.HATCHERY, U.EXTRACTOR, A.ZERGBUILD_EXTRACTOR),
])
def test_counts_sites_from_units_and_unique_buildgas_choices(race, base, gas, ability):
    halls = [structure(base, 1, 0), structure(base, 2, 6), structure(base, 3, 60, ready=False)]
    # No workers or minerals. Even the last unit of gas remains mineable.
    own = [structure(gas, 4, -8, remaining=1), structure(gas, 5, -5, remaining=0),
           structure(gas, 6, -2, ready=False)]
    stolen = structure(U.ASSIMILATORRICH, 7, 3)
    ai = frame(halls, own, [stolen])
    # Occupied, stolen (within one tile), submitted, low score, two free sites
    # in both base radii, at radius 15, and near an unfinished base only.
    for i, x in enumerate((-8, -5, -2, 2, 6, 9, 12, 13, 21, 61)):
        ai.vespene_geyser.append(NS(tag=100 + i, position=Point2((x, 0)),
                                    vespene_contents=50 if x == 9 else 2250))
    ai.actions.append(NS(ability=ability, target=ai.vespene_geyser[4]))
    act = BuildGas(3)
    act.ai, act.cache, act.zone_manager = ai, ai.unit_cache, ai.zone_manager
    for count, selected in [(2, 6), (1, 7), (0, None)]:
        info = read_snapshot(ai, get_adapter(race))[0].info
        assert (info["bases_ready"], info["bases_building"]) == (2, 1)
        assert (info["gas_sites_operational"], info["gas_sites_building"]) == (1, 1)
        assert info["gas_sites_buildable"] == count
        act.find_best()
        if selected is None:
            assert act.best_gas is None
        else:
            assert act.best_gas is ai.vespene_geyser[selected]
            ai.actions.append(NS(ability=ability, target=act.best_gas))


def test_placement_threshold_includes_main_distance_penalty():
    ai = frame([structure(U.NEXUS, 1, 105)])
    ai.vespene_geyser.append(NS(tag=2, position=Point2((100, 0)), vespene_contents=51))
    assert read_snapshot(ai, get_adapter("protoss"))[0].info["gas_sites_buildable"] == 0
    ai.vespene_geyser[0].vespene_contents += 1
    assert read_snapshot(ai, get_adapter("protoss"))[0].info["gas_sites_buildable"] == 1


def test_snapshot_uses_act_managers_and_incomplete_cache_is_unknown():
    gas = structure(U.REFINERYRICH, 1, 1)
    gas.has_vespene = True
    ai = frame([structure(U.COMMANDCENTER, 2, 0)], [gas])
    ai.vespene_geyser.append(NS(tag=3, position=Point2((5, 0)), vespene_contents=1000))
    ai.knowledge = NS(unit_cache=ai.unit_cache, zone_manager=ai.zone_manager)
    del ai.unit_cache, ai.zone_manager
    info = read_snapshot(ai, get_adapter("terran"))[0].info
    assert info["gas_sites_operational"] == info["gas_sites_buildable"] == 1

    def incomplete(_):
        raise KeyError("missing frame")

    ai.knowledge.unit_cache.enemy = incomplete
    info = read_snapshot(ai, get_adapter("terran"))[0].info
    assert info["gas_sites_buildable"] is None
    assert info["gas_sites_operational"] == 1


@pytest.mark.parametrize("race,source,upgrade,ability", [
    ("terran", U.COMMANDCENTER, U.ORBITALCOMMAND, A.UPGRADETOORBITAL_ORBITALCOMMAND),
    ("terran", U.COMMANDCENTER, U.PLANETARYFORTRESS, A.UPGRADETOPLANETARYFORTRESS_PLANETARYFORTRESS),
    ("zerg", U.HATCHERY, U.LAIR, A.UPGRADETOLAIR_LAIR),
    ("zerg", U.LAIR, U.HIVE, A.UPGRADETOHIVE_HIVE),
])
def test_base_upgrades_never_count_as_new_expansions(race, source, upgrade, ability):
    morphing = structure(source, 1, 0, ready=False)
    morphing.orders = [NS(ability=NS(id=ability))]
    ai = frame([morphing, structure(upgrade, 2, 40, ready=False)])
    act = Expand(3)
    act.ai = ai
    info = read_snapshot(ai, get_adapter(race))[0].info
    assert info["bases_ready"] == act.current_active_base_count == 2
    assert info["bases_building"] == 0


def test_missing_data_stays_unknown_and_does_not_hide_independent_counts():
    ai = frame([], [structure(U.REFINERY, 1, 0), structure(U.REFINERY, 2, 5, ready=False)])
    del ai.unit_cache
    info = read_snapshot(ai, get_adapter("terran"))[0].info
    assert info["gas_sites_operational"] is None
    assert info["gas_sites_building"] == 1
    assert info["gas_sites_buildable"] is None
    assert info["bases_ready"] == info["bases_building"] == 0
    del ai.townhalls, ai.gas_buildings
    info = read_snapshot(ai, get_adapter("terran"))[0].info
    assert info["gas_sites_operational"] is info["gas_sites_building"] is None
    assert info["bases_ready"] is info["bases_building"] is None
