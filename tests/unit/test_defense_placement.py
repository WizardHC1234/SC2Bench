"""Defensive building spots stay off the ramp and off the production grid."""

from types import SimpleNamespace

from sc2.position import Point2
from sharpy.managers.core.grids import BuildArea

from sc2bench_env.backends.sharpy.defense_placement import _natural_bunker, choose_defense_position


def test_bunker_uses_natural_downhill_flank_before_expansion():
    center = Point2((20.5, 20.5))
    zone = SimpleNamespace(center_location=center, ramp=None, our_townhall=None)
    top = Point2((20.5, 36.5))
    ramp = SimpleNamespace(top_center=top, bottom_center=top.offset((0, 5)))
    main = SimpleNamespace(top_center=center.offset((0, -8)), bottom_center=center.offset((0, -5)))
    flank, lane = top.offset((4, -2)), top.offset((0, -2))
    low, uphill = top.offset((-4, 2)), main.top_center.offset((4, 2))
    ai = SimpleNamespace(
        game_info=SimpleNamespace(map_ramps=[main, ramp]), structures=[],
        get_terrain_height=lambda p: 5 if p == ramp.bottom_center else 20,
        bench_holding_exits={tuple(center): [main, ramp]},
        bench_holding_regions={tuple(center): [uphill, low, lane, flank]},
    )
    assert _natural_bunker(ai, zone, [uphill, low, lane, flank]) == flank
    assert _natural_bunker(ai, zone, [uphill, low, lane]) is None
    grid = SimpleNamespace(query_area=lambda p, size, check: check(SimpleNamespace(Area=BuildArea.Empty)))
    assert _natural_bunker(ai, zone, [], grid) == flank
    assert _natural_bunker(ai, zone, [], grid, [flank.offset((2, 0))]) is None
    grid.query_area = lambda p, size, check: check(SimpleNamespace(Area=BuildArea.BuildingPadding))
    assert _natural_bunker(ai, zone, [], grid) is None
    ai.structures = [SimpleNamespace(position=flank, radius=1.5, is_flying=False)]
    assert _natural_bunker(ai, zone, [flank]) is None
    ai.structures.clear()
    zone.is_enemys = True
    assert _natural_bunker(ai, zone, [flank]) is None


def test_bunker_uses_threatened_entrance_without_blocking_the_ramp() -> None:
    ramp_bottom = (10, 10)
    behind = (10, 16)
    on_ramp = (10, 12)
    chosen = choose_defense_position(
        "bunker",
        [on_ramp, behind, (30, 30)],
        ramp_tops=[(10, 14)],
        threatened_ramps=[(10, 14)],
        ramp_bottoms=[ramp_bottom],
    )
    assert chosen == behind


def test_bunker_prefers_ground_behind_the_ramp() -> None:
    chosen = choose_defense_position(
        "bunker",
        [(4, 4), (10, 18), (40, 40)],
        ramp_tops=[(10, 14)],
        production=[(4, 8)],
    )
    assert chosen == (10, 18)


def test_turret_covers_an_open_mineral_line() -> None:
    chosen = choose_defense_position(
        "missile_turret",
        [(0, 6), (30, 30)],
        minerals=[(0, 0)],
        production=[(12, 0)],
    )
    assert chosen == (0, 6)


def test_second_turret_does_not_stack_on_the_first() -> None:
    chosen = choose_defense_position(
        "missile_turret",
        [(0, 6), (10, 0)],
        minerals=[(0, 0)],
        production=[(12, 0)],
        existing=[(0, 5)],
    )
    assert chosen == (10, 0)


def test_sensor_tower_faces_out_from_the_base() -> None:
    chosen = choose_defense_position(
        "sensor_tower",
        [(8, 10), (18, 10), (2, 10)],
        townhalls=[(10, 10)],
        map_center=(40, 10),
    )
    assert chosen == (18, 10)


def test_missing_defensive_spot_falls_back() -> None:
    assert choose_defense_position("bunker", []) is None
    assert choose_defense_position("sensor_tower", [(10, 10)]) is None


def test_defensive_act_is_a_grid_build_that_avoids_the_wall() -> None:
    from sc2.ids.unit_typeid import UnitTypeId
    from sharpy.plans.acts import GridBuilding

    from sc2bench_env.backends.sharpy.defense_placement import DefensiveGridBuilding

    act = DefensiveGridBuilding(UnitTypeId.BUNKER, 1, "bunker")
    assert isinstance(act, GridBuilding)
    assert act.allow_wall is False
    assert act.kind == "bunker"


def test_bunker_retry_uses_occupied_side_only_while_unsettled_natural_is_blocked(monkeypatch):
    from types import SimpleNamespace as NS
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.position import Point2
    import sc2bench_env.backends.sharpy.defense_placement as placement

    class Structures(list):
        def closer_than(self, distance, point):
            return []

    home = NS(center_location=Point2((0, 0)), is_ours=True, our_townhall=object(),
              ramp=NS(top_center=Point2((5, 4))))
    natural = NS(center_location=Point2((18, 6)), is_ours=False, our_townhall=None)
    site, backup = Point2((25, 7)), Point2((4, 7))
    act = placement.DefensiveGridBuilding(U.BUNKER, 1, 'bunker')
    act.zone_manager = NS(own_main_zone=home, own_natural=natural, expansion_zones=[home, natural])
    act.building_solver = NS(buildings3x3=[backup, site])
    act.ai = NS(structures=Structures(), time=0)
    monkeypatch.setattr(placement, '_natural_bunker', lambda *args: site)
    assert act._defensive_position() == site
    act.ai.bench_rejected_build_locations = {(U.BUNKER.value, tuple(site)): 10}
    assert act._defensive_position() == backup
    natural.our_townhall = object()
    assert act._defensive_position() == site
    natural.our_townhall = None
    act.ai.time = 11
    assert act._defensive_position() == site


def test_zerg_defensive_act_disables_the_pylon_fallback(monkeypatch) -> None:
    import asyncio

    from sc2.ids.unit_typeid import UnitTypeId

    from sc2bench_env.backends.sharpy.defense_placement import (
        DefensiveGridBuilding,
        ZergDefensiveGridBuilding,
    )

    async def generic_start(self, knowledge):
        self.make_pylon = object()

    monkeypatch.setattr(DefensiveGridBuilding, "start", generic_start)
    act = ZergDefensiveGridBuilding(UnitTypeId.SPINECRAWLER, 1, "spine_crawler")
    asyncio.run(act.start(None))

    assert act.make_pylon is None
