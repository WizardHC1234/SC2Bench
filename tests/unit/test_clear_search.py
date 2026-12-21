"""Parallel search remains group-owned and reconverges on observed enemies."""
import asyncio
from types import SimpleNamespace

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.units import Units

from sc2bench_env.backends.sharpy.clear_search import SearchTarget
from tests.unit.test_clear_mode import fixture, update, building
from tests.unit.test_combat_execution import UnitStub


def searching(units):
    act, registry = fixture(units)
    act.clear_search._initialized = True
    act.clear_search.route = [SearchTarget(name, Point2(position), "search_point", f"zone_{i}")
                              for i, (name, position) in enumerate([
                                  ("east", (40, 0)), ("north", (0, 40)),
                                  ("south", (0, -40)), ("west", (-40, 0)),
                                  ("far_east", (80, 0)), ("far_west", (-80, 0)),
                              ])]
    return act, registry


def commands(act):
    return [(frozenset(unit.tag for unit in units), point)
            for units, point in act.clear_search.search_parties(act.ai.units)]


def test_search_splits_into_stable_disjoint_destinations_without_changing_group_members():
    act, registry = searching([UnitStub(i) for i in range(1, 19)])
    act._tags = list(range(1, 19))
    update(act, registry)
    before = commands(act)
    assert len(before) == 3
    assert set().union(*(tags for tags, _ in before)) == set(act._tags)
    assert sum(len(tags) for tags, _ in before) == 18
    assert len(set(point for _, point in before)) == 3
    assert all(a.distance_to(b) >= 12 for _, a in before for _, b in before if a != b)
    act.ai.time = 1
    update(act, registry)
    assert commands(act) == before
    assert act._tags == list(range(1, 19))
    assert act.clear_search.observation()["parties"] == [
        {"units": 6, "zone": party.current.zone_id} for party in act.clear_search._parties]


def test_deaths_and_reinforcements_remove_old_tags_and_fill_parties_once():
    act, registry = searching([UnitStub(i) for i in range(1, 9)])
    update(act, registry)
    before = {unit.tag: point for units, point in act.clear_search.search_parties(act.ai.units)
              for unit in units}
    act.ai.units = Units([unit for unit in act.ai.units if unit.tag not in {1, 2}]
                         + [UnitStub(9), UnitStub(10)], act.ai)
    act.ai.time = 1
    update(act, registry)
    after = commands(act)
    assert set().union(*(tags for tags, _ in after)) == set(range(3, 11))
    assert sum(len(tags) for tags, _ in after) == 8
    assert all(point == before[tag] for tags, point in after for tag in tags if tag in before)
    assert all(len(tags) == 4 for tags, _ in after)


def test_building_preempts_search_and_visible_unit_then_disappearance_resumes_search():
    act, registry = searching([UnitStub(1), UnitStub(2)])
    update(act, registry)
    before = commands(act)
    enemy = UnitStub(101, position=(18, 18))
    structure = building(102, (70, 0))
    act.ai.enemy_units = Units([enemy], act.ai)
    act.ai.enemy_structures = Units([structure], act.ai)
    assert update(act, registry, in_contact=True) == structure.position
    assert act.clear_search.current.kind == "visible_structure"
    act.ai.enemy_structures = Units([], act.ai)
    act.ai.is_visible = lambda point: point == structure.position
    assert update(act, registry, in_contact=True) == enemy.position
    assert act.clear_search.current.kind == "visible_unit"
    # A mobile enemy vanishing into fog is not a fresh global hidden target.
    enemy.is_memory = True
    act.ai.time = 60
    update(act, registry)
    assert act.clear_search.current.kind == "search_point"
    assert commands(act) == before
    assert act.style == "clear" and not act.failure_reason


def test_search_prefers_visible_army_over_old_structure_memory_without_reading_hidden_units():
    remembered = building(101, (70, 0))
    act, registry = searching([UnitStub(1), UnitStub(2)])
    act.ai.enemy_structures = Units([remembered], act.ai)
    update(act, registry)
    act.ai.enemy_structures = Units([building(102, (80, 80), is_snapshot=True)], act.ai)
    visible = UnitStub(103, position=(15, 20))
    act.ai.enemy_units = Units([visible, UnitStub(104, position=(90, 90), is_visible=False)], act.ai)
    assert update(act, registry) == visible.position
    assert 102 not in act.clear_search._known and 104 not in act.clear_search._known
    act.ai.enemy_units = Units([], act.ai)
    assert update(act, registry) == remembered.position
    assert act.clear_search.current.kind == "last_seen_structure"


def test_remote_worker_does_not_preempt_a_known_building_but_local_contact_does():
    act, registry = searching([UnitStub(1)])
    base = building(101, (70, 0))
    act.ai.enemy_structures = Units([base], act.ai)
    update(act, registry)
    act.ai.enemy_structures = Units([], act.ai)
    worker = UnitStub(102, UnitTypeId.SCV, position=(50, 50))
    act.ai.enemy_units = Units([worker], act.ai)
    assert update(act, registry) == base.position
    worker.position = Point2((1, 1))
    assert update(act, registry, in_contact=True) == worker.position


def test_fighting_visible_building_is_not_misclassified_as_stalled_search():
    act, registry = searching([UnitStub(1)])
    enemy = building(100, (10, 0))
    act.ai.enemy_structures = Units([enemy], act.ai)
    assert update(act, registry, in_contact=True) == enemy.position
    act.ai.time = 60
    assert update(act, registry, in_contact=True) == enemy.position
    assert act.clear_search.phase == "engaging"
    assert "blocked" not in act.clear_search.observation()


def test_air_search_can_inspect_ground_inaccessible_points_and_keeps_ground_local():
    act, registry = searching([UnitStub(1), UnitStub(2, UnitTypeId.VIKINGFIGHTER, flying=True)])
    act.clear_search.route = [SearchTarget("island", Point2((40, 0)), "search_point", "zone_2")]
    act.ai.in_pathing_grid = lambda point: point.x < 20
    update(act, registry)
    assert commands(act) == [(frozenset({1}), None),
                             (frozenset({2}), Point2((40, 0)))]
    assert not act.clear_search._skipped
    assert act.clear_search.current.key == "island"


def test_air_reinforcement_can_retry_a_point_skipped_by_ground_and_other_groups_stay_independent():
    act, registry = searching([UnitStub(1)])
    act.clear_search.route = [SearchTarget("island", Point2((40, 0)), "search_point", "zone_2")]
    act.ai.in_pathing_grid = lambda point: point.x < 20
    assert update(act, registry) is None
    assert act.clear_search._skipped == {"island"}
    act.ai.units.append(UnitStub(2, UnitTypeId.MEDIVAC, flying=True))
    assert update(act, registry) == Point2((40, 0))
    other, other_registry = searching([UnitStub(3), UnitStub(4)])
    update(other, other_registry)
    other.clear_search.visited.add("east")
    assert "east" not in act.clear_search.visited
    assert not (set().union(*(tags for tags, _ in commands(act)))
                & set().union(*(tags for tags, _ in commands(other))))


def test_mixed_group_can_focus_air_reachable_structure_without_ground_path():
    act, registry = searching([UnitStub(1), UnitStub(2, UnitTypeId.VIKINGFIGHTER,
                                                    flying=True, air_weapon=True)])
    floating = building(100, (40, 0), flying=True)
    act.ai.enemy_structures = Units([floating], act.ai)
    act.ai.in_pathing_grid = lambda point: point.x < 20
    assert update(act, registry) == floating.position
    assert act.clear_search.phase == "engaging"
    assert "blocked" not in act.clear_search.observation()


def test_search_reuses_reachable_goals_instead_of_querying_paths_every_frame():
    act, registry = searching([UnitStub(1), UnitStub(2)])
    queried = []

    async def path(origin, target):
        queried.append((origin, target))
        return origin.distance_to(target)

    act.ai.client = SimpleNamespace(query_pathing=path)
    update(act, registry)
    assert len(queried) == 2
    act.ai.time = 1
    update(act, registry)
    assert len(queried) == 2


def test_stalled_ground_point_passes_to_air_instead_of_another_ground_party():
    ground = [UnitStub(i, position=(89, 25)) for i in range(1, 37)]
    air = [UnitStub(i, UnitTypeId.MEDIVAC, flying=True) for i in range(37, 46)]
    act, registry = searching(ground + air)
    last = Point2((91, 19))
    act.clear_search.route = [SearchTarget("edge", last, "search_point")]
    act.ai.in_pathing_grid = lambda p: p.y >= 25
    update(act, registry)
    assert commands(act)[0][1] == Point2((91, 25))
    act.ai.time += 21
    update(act, registry)
    assert [(len(tags), p) for tags, p in commands(act) if p] == [(9, last)]
    assert not act.clear_search._skipped
    assert act.clear_search.observation()["blocked"] == {"movement_stalled": 1}


def test_ground_parties_can_restart_sweep_when_last_point_stalls():
    act, registry = searching([UnitStub(i, position=(20, 0)) for i in range(1, 19)])
    search = act.clear_search
    search.route = search.route[:2]
    search.visited.add("north")
    update(act, registry)
    act.ai.time += 21
    update(act, registry)
    assert search._skipped == {"east"} and "east" not in search.visited
    act.ai.time += 1
    assert update(act, registry) == Point2((0, 40))
    assert search.sweeps == 1


def test_fogged_expansion_can_be_rechecked_before_last_grid_point():
    act, registry = fixture([UnitStub(1), UnitStub(2)])
    search = act.clear_search
    search._make_route(act.ai, registry)
    base = Point2((80, 0))
    edge = Point2((10, 50))
    search.route.append(SearchTarget("edge", edge, "search_point"))
    act.ai.is_visible = lambda p: p != edge
    update(act, registry)
    assert {p for _, p in commands(act)} == {edge, None}
    act.ai.is_visible = lambda p: p not in (edge, base)
    act.ai.time += 61
    act.ai.units[0].position = Point2((9, 45))
    update(act, registry)
    assert {p for _, p in commands(act)} == {edge, base}
    assert "edge" not in search.visited and search.sweeps == 0
    # Seeing a structure interrupts the patrol, even while a revisit is due.
    enemy = building(101, (33, 15))
    act.ai.enemy_structures = Units([enemy], act.ai)
    assert update(act, registry) == enemy.position
    assert search.phase == "engaging"


def test_one_party_stalling_does_not_reset_the_other_partys_progress():
    act, registry = searching([UnitStub(1), UnitStub(2)])
    update(act, registry)
    before = {next(iter(tags)): point for tags, point in commands(act)}
    moving = act.ai.units[1]
    moving.position = moving.position.towards(before[moving.tag], 10)
    act.ai.time = 21
    update(act, registry)
    after = {next(iter(tags)): point for tags, point in commands(act)}
    assert after[1] != before[1]
    assert after[2] == before[2]
    assert "movement_stalled" in act.clear_search.observation()["blocked"]


def test_native_execute_uses_separate_micro_subsets_then_whole_group_on_contact():
    units = [UnitStub(i) for i in range(1, 9)]
    act, registry = searching(units)
    act._bound, act._tags = True, [unit.tag for unit in units]
    act._resolve_zone = lambda: (registry, None)
    act._collect_mission_units = lambda: (act.ai.units, set())
    act._refresh_alive_counts = lambda *args: None
    added, driven = [], []

    def execute(point, move_type, rules):
        driven.append((frozenset(added), point))
        added.clear()  # The real Sharpy CombatManager clears this each execute.

    act.combat = SimpleNamespace(add_unit=lambda unit: added.append(unit.tag), execute=execute)
    act._maybe_start_transport = lambda *args: (_ for _ in ()).throw(AssertionError("search must not regroup for loading"))
    assert asyncio.run(act.execute()) is False
    assert len(driven) == 2
    assert driven[0][0].isdisjoint(driven[1][0])
    assert set().union(*(tags for tags, _ in driven)) == set(act._tags)
    assert driven[0][1] != driven[1][1]
    act.ai.enemy_structures = Units([building(100, (15, 15))], act.ai)
    act._maybe_start_transport = lambda *args: False
    driven.clear()
    assert asyncio.run(act.execute()) is False
    assert driven == [(frozenset(act._tags), Point2((15, 15)))]
    assert act._tags == list(range(1, 9)) and act.style == "clear"


def test_fully_visible_map_keeps_patrolling_and_immediately_restarts_sweeps():
    act, registry = searching([UnitStub(1), UnitStub(2)])
    act.ai.is_visible = lambda point: True
    goals = []
    for step in range(12):
        act.ai.time = step
        update(act, registry)
        assert act.clear_search.phase == "searching"
        assigned = commands(act)
        assert all(point is not None for _, point in assigned)
        goals.append(assigned)
        for tags, point in assigned:
            for unit in act.ai.units:
                if unit.tag in tags:
                    unit.position = point
    assert act.clear_search.sweeps >= 3
    assert all(a != b for a, b in zip(goals, goals[1:]))
    # No 30-second sweep gate: all these cycles completed within 12 seconds.
    assert act.ai.time < 30


def test_returning_fog_is_inspected_instead_of_continuing_a_visible_patrol():
    act, registry = searching([UnitStub(1), UnitStub(2)])
    act.ai.is_visible = lambda point: True
    update(act, registry)
    fogged = Point2((-80, 0))
    act.ai.is_visible = lambda point: point != fogged
    act.ai.time = 1
    update(act, registry)
    assert any(point == fogged for _, point in commands(act))


def test_no_reachable_points_leaves_each_unit_in_place_without_group_center_fallback():
    units = [UnitStub(1, position=(0, 0)), UnitStub(2, position=(20, 0))]
    act, registry = searching(units)
    act.ai.in_pathing_grid = lambda point: False
    act._bound, act._tags = True, [1, 2]
    act._resolve_zone = lambda: (registry, None)
    act._collect_mission_units = lambda: (act.ai.units, set())
    act._refresh_alive_counts = lambda *args: None
    act.combat = SimpleNamespace(add_unit=lambda unit: (_ for _ in ()).throw(
        AssertionError("unreachable search must not gather the army")))
    for tick in range(3):
        act.ai.time = tick
        assert asyncio.run(act.execute()) is False
    assert act.clear_search.phase == "waiting"
    assert "unreachable" in act.clear_search.observation()["blocked"]
    for unit in units:
        assert unit.commands == [("move", unit.position)] * 3


def _native_combat(act, monkeypatch):
    """Run real grouping/regroup/path dispatch down to unit attack/move calls.

    The only substituted facts are the engine Unit power/shape and pass-through
    unit micro. GroupCombatManager and its default group handler are unmodified.
    """
    from sharpy.combat.combat_units import CombatUnits
    from sharpy.combat.group_combat_manager import GroupCombatManager
    from sharpy.combat.micro_rules import MicroRules
    from sharpy.general.extended_power import ExtendedPower

    def add_unit(power, unit, count=1):
        value = unit.power * count
        power.power += value
        power.ground_presence += value
        power.ground_power += value

    monkeypatch.setattr(ExtendedPower, "add_unit", add_unit)
    for unit in list(act.ai.units) + list(act.ai.enemy_units) + list(act.ai.enemy_structures):
        unit._proto = SimpleNamespace(pos=SimpleNamespace(x=unit.position.x, y=unit.position.y))
        unit.radius = .5
        unit.attack = lambda target, u=unit: u.commands.append(("attack", target))
    values = act.unit_values
    values.real_type = lambda kind: kind
    values.real_speed = lambda unit: 3
    values.combat_ignore = set()
    act.ai._distance_units_to_pos = lambda units, point: [
        (unit.position.x - point.x) ** 2 + (unit.position.y - point.y) ** 2 for unit in units]
    knowledge = SimpleNamespace(unit_values=values, debug=False)
    manager = GroupCombatManager()
    manager.ai, manager.unit_values, manager.knowledge = act.ai, values, knowledge
    manager._tags, manager._debug = [], False
    by_tag = {unit.tag: unit for unit in act.ai.units}
    manager.cache = SimpleNamespace(by_tag=by_tag.get)
    manager.pather = SimpleNamespace(find_path=lambda start, goal, distance: goal)
    enemies = list(act.ai.enemy_units) + list(act.ai.enemy_structures)
    manager.enemy_groups = [CombatUnits(Units(enemies, act.ai), knowledge)] if enemies else []
    manager.all_enemy_power = ExtendedPower(values)
    manager.all_enemy_power.add_units(enemies)
    micro = SimpleNamespace(init_group=lambda *args: None,
                            group_solve_combat=lambda units, command: command,
                            unit_solve_combat=lambda unit, command: command)
    rules = MicroRules()
    rules.load_default_methods()
    rules.generic_micro = micro
    rules.unit_micros = {}
    manager.default_rules = rules
    act.combat, act._micro_rules, act._micro_started = manager, rules, True
    return rules


def test_clear_native_commands_go_to_contact_not_native_regroup_center_and_restore_rules(monkeypatch):
    from sharpy.interfaces.combat_manager import MoveType

    units = [UnitStub(i + 1, position=(i * 6, 0), sight_range=10) for i in range(5)]
    enemy = UnitStub(100, position=(32, 0), power=10)
    act, registry = searching(units)
    act.ai.enemy_units = Units([enemy], act.ai)
    original = _native_combat(act, monkeypatch)
    target = update(act, registry, in_contact=True)
    assert target == enemy.position
    asyncio.run(act._drive_combat(act.ai.units, target, MoveType.Assault))
    assert all(unit.commands == [("attack", enemy.position)] for unit in units)
    assert original.regroup is True
    assert act.combat.rules.regroup is False
    # Same real native pipeline with ordinary attack still regroups a stretched
    # body before a strong enemy. Clear's temporary rule must not leak into it.
    for unit in units:
        unit.commands.clear()
    act.style = "attack"
    asyncio.run(act._drive_combat(act.ai.units, target, MoveType.Assault))
    center = Point2((12, 0))
    assert all(unit.commands == [("move", center)] for unit in units)
    assert act.combat.rules is original and original.regroup is True


def test_native_clear_search_parties_issue_distinct_unit_commands_without_march_wait(monkeypatch):
    units = [UnitStub(i, position=(0, 0), sight_range=10) for i in range(1, 9)]
    act, registry = searching(units)
    _native_combat(act, monkeypatch)
    act._bound, act._tags = True, list(range(1, 9))
    act._resolve_zone = lambda: (registry, None)
    act._collect_mission_units = lambda: (act.ai.units, set())
    act._refresh_alive_counts = lambda *args: None
    act._units_to_keep_with_army = lambda *args: (_ for _ in ()).throw(
        AssertionError("clear must not wait at the marching army center"))
    assert asyncio.run(act.execute()) is False
    for tags, point in commands(act):
        for unit in units:
            if unit.tag in tags:
                assert unit.commands == [("attack", point)]
    assert len({unit.commands[-1][1] for unit in units}) == 2
