"""Base identity and energy observation boundaries; no automatic spending."""

from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.races.base import RaceAdapter
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter
from sc2bench_env.backends.sharpy.state_reader import read_snapshot
from sc2bench_env.backends.sharpy.structures import StructureRegistry
from tests.unit.test_platform_information import building
from tests.unit.test_race_production_orders import Units, legacy_snapshot_digest


def facts_fixture():
    orbitals = [building("ORBITALCOMMAND", 2), building("ORBITALCOMMAND", 3),
                building("ORBITALCOMMAND", 4, ready=False), building("ORBITALCOMMANDFLYING", 5, flying=True)]
    for unit, energy in zip(orbitals, [49.999, 50, 200, 100]):
        unit.energy = energy
    bases = [building("COMMANDCENTER", 1), *orbitals,
             building("PLANETARYFORTRESS", 6), building("COMMANDCENTER", 7, ready=False)]
    return NS(structures=Units(bases), units=Units(), gas_buildings=Units(),
              townhalls=Units(bases), state=NS(upgrades=[]))


def test_existing_terran_base_and_energy_snapshot():
    snapshot, _train, build, _research = read_snapshot(facts_fixture(), TerranAdapter())
    assert snapshot.info["base_count"] == 7
    assert build == {"orbital_command": 1, "base": 2, "command_center": 1}
    assert snapshot.info["orbital_count"] == 3
    assert snapshot.info["orbital_energies"] == [49.999, 50.0, 100.0]
    assert snapshot.info["scan_ready"] == snapshot.info["mule_ready"] == 2
    assert snapshot.info["supply_drop_ready"] == 0
    assert snapshot.info["supply_drop_targets"] == 0
    assert len(snapshot.info["structures"]) == 5


def test_mule_target_count_matches_execution_and_is_separate_from_energy():
    from sc2bench_env.backends.base import BackendSnapshot
    from sc2bench_env.backends.sharpy.acts import ActCallMule
    from sc2bench_env.runtime.observation_builder import build_terran_view
    from sc2bench_env.interface.observation_text import section

    class Fields(list):
        exists = True
        random = object()

    def zone(ours=True, safe=True, ready=True):
        return NS(is_ours=ours, is_under_attack=not safe, our_townhall=NS(is_ready=ready),
                  mineral_fields=Fields([NS(mineral_contents=100)]))

    ai = facts_fixture()
    mine = zone()
    empty = zone()
    empty.mineral_fields.exists = False
    ai.zone_manager = NS(expansion_zones=[mine, empty, zone(False), zone(safe=False), zone(ready=False)])
    act = ActCallMule()
    act.zone_manager = ai.zone_manager
    for available in (True, False):
        mine.is_under_attack = not available
        info = TerranAdapter().read_ability_facts(ai, {})
        abilities = build_terran_view(snapshot=BackendSnapshot(info=info)).abilities
        assert abilities['mule_ready'] == 2
        assert abilities['mule_target_count'] == int(available)
        assert (act._solve_target() is not None) == available
        assert f"Eligible mineral lines for MULEs: {int(available)}" in section('abilities', abilities)


def test_energy_scene_matches_before_refactor_snapshot():
    snapshot = read_snapshot(facts_fixture(), TerranAdapter())[0]
    # Only the old snapshot rounded energies before recording them.
    snapshot.info["orbital_energies"] = [round(e, 1) for e in snapshot.info["orbital_energies"]]
    digest = legacy_snapshot_digest(snapshot)
    assert digest == "1d6eb2b9cb19e1fd46cebe64f1931a8fabf5422e8e5933bc651a3f613ff0e93a"


def test_base_hook_publishes_no_unsupported_ability_fields():
    assert RaceAdapter.townhall_targets is None
    assert RaceAdapter.read_ability_facts(NS(), object(), {}) == {}
    with pytest.raises(NotImplementedError, match="ready-target counting"):
        RaceAdapter.count_ready(NS(), object(), "barracks")


def test_terran_fallback_base_count_uses_adapter_targets():
    ai = facts_fixture()
    del ai.townhalls
    snapshot = read_snapshot(ai, TerranAdapter())[0]
    assert snapshot.info["base_count"] == 5  # ready observed variants only


def test_unknown_base_types_do_not_fall_back_to_terran():
    ai = facts_fixture()
    del ai.townhalls
    adapter = NS(normalize_unit_name=TerranAdapter().normalize_unit_name)
    snapshot, _train, build, _research = read_snapshot(ai, adapter)
    assert snapshot.info["base_count"] is None
    assert snapshot.info["structures"] == []
    assert "base" not in build
    assert "orbital_command" in snapshot.buildings  # raw facts still preserved
    assert not {"orbital_count", "orbital_energies", "scan_ready", "mule_ready"} & snapshot.info.keys()


def test_custom_adapter_base_identity_and_ability_facts_are_delegated():
    ai = NS(structures=Units([building("NEXUS", 1), building("NEXUS", 2, ready=False)]),
            units=Units(), gas_buildings=Units())
    calls = []
    def abilities(state, buildings):
        calls.append((state, dict(buildings)))
        return {"test_energy": None}
    adapter = NS(normalize_unit_name=lambda name: name.lower(), townhall_targets=("nexus",),
                 read_ability_facts=abilities)
    snapshot, _train, build, _research = read_snapshot(ai, adapter)
    assert snapshot.info["base_count"] == 1
    assert build == {"nexus": 1, "base": 1}
    assert snapshot.info["structures"] == [{"id": "townhall_0", "type": "nexus"}]
    assert snapshot.info["test_energy"] is None
    assert calls == [(ai, {"nexus": 1})]


def test_townhall_object_id_survives_morph_and_is_not_reused_after_death():
    registry = StructureRegistry()
    cc = building("COMMANDCENTER", 1)
    ai = NS(structures=Units([cc]), units=Units(), townhalls=Units([cc]), gas_buildings=Units())
    adapter = TerranAdapter()
    assert read_snapshot(ai, adapter, structure_registry=registry)[0].info["structures"] == [{"id": "townhall_0", "type": "command_center"}]
    cc.type_id.name = "ORBITALCOMMAND"
    assert read_snapshot(ai, adapter, structure_registry=registry)[0].info["structures"] == [{"id": "townhall_0", "type": "orbital_command"}]
    ai.structures = ai.townhalls = Units()
    read_snapshot(ai, adapter, structure_registry=registry)
    assert registry.tag_for_id("townhall_0") is None
    ai.structures = ai.townhalls = Units([building("COMMANDCENTER", 9)])
    assert read_snapshot(ai, adapter, structure_registry=registry)[0].info["structures"] == [{"id": "townhall_1", "type": "command_center"}]


def test_ability_hook_errors_are_not_masked():
    adapter = TerranAdapter()
    def broken(*args):
        raise RuntimeError("controlled ability observation error")
    adapter.read_ability_facts = broken
    with pytest.raises(RuntimeError, match="controlled ability observation error"):
        read_snapshot(facts_fixture(), adapter)
