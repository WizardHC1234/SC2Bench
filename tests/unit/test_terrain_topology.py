from types import SimpleNamespace
import base64
import zlib

import pytest

from sc2bench_env.backends.sharpy import terrain_topology
from sc2bench_env.backends.sharpy.terrain_topology import read_terrain_facts


class Grid:
    def __init__(self, rows):
        self.rows = rows
        self.height, self.width = len(rows), len(rows[0])

    def __getitem__(self, point):
        return self.rows[point[1]][point[0]]


class Registry:
    def __init__(self, centers):
        self.centers = centers
        self.zone_ids = list(centers)

    def center_for(self, zone_id):
        return self.centers[zone_id]


def scene():
    # An upper plateau at x>=5, connected to the low plateau through a ramp.
    heights = [[10 if x < 5 else 20 for x in range(11)] for _ in range(7)]
    pathing = [[1] * 11 for _ in range(7)]
    ramp = SimpleNamespace(lower={(4, 2), (4, 3)}, upper={(5, 2), (5, 3)})
    info = SimpleNamespace(map_name="test", terrain_height=Grid(heights),
                           pathing_grid=Grid(pathing), map_ramps=[ramp])
    ai = SimpleNamespace(game_info=info, visible=set(), is_visible=lambda p: tuple(p) in ai.visible)
    registry = Registry({"low": (1, 3), "high": (9, 3)})
    return ai, registry


def test_physical_sides_and_public_fields():
    ai, registry = scene()
    data = read_terrain_facts(ai, registry)
    ramp = data["ramps"][0]
    assert ramp["lower_zone_ids"] == ["low"]
    assert ramp["upper_zone_ids"] == ["high"]
    assert set(ramp) == {"ramp_id", "lower_zone_ids", "upper_zone_ids", "association_basis"}
    assert data["zone_ramps"]["low"][0]["upper_vision"] == "none"
    assert data["zone_ramps"]["high"][0]["upper_total_points"] == 2


def test_wall_prevents_euclidean_nearest_zone_association():
    ai, registry = scene()
    registry.centers = {"low": (1, 3), "near_but_separated": (7, 3), "reachable": (5, 6)}
    registry.zone_ids = list(registry.centers)
    for row in ai.game_info.pathing_grid.rows:
        row[6] = 0
    ramp = read_terrain_facts(ai, registry)["ramps"][0]
    assert ramp["upper_zone_ids"] == ["reachable"]


def test_disconnected_side_remains_unknown():
    ai, registry = scene()
    for row in ai.game_info.pathing_grid.rows:
        row[6] = 0
    assert read_terrain_facts(ai, registry)["ramps"][0]["upper_zone_ids"] == []


def test_tied_ground_distances_preserve_multiple_candidates():
    ai, registry = scene()
    ai.game_info.map_ramps[0].upper = {(5, 3)}
    registry.centers = {"low": (1, 3), "high_a": (8, 2), "high_b": (8, 4)}
    registry.zone_ids = list(registry.centers)
    assert read_terrain_facts(ai, registry)["ramps"][0]["upper_zone_ids"] == ["high_a", "high_b"]


def test_townhall_footprint_uses_walkable_perimeter():
    ai, registry = scene()
    for y in range(1, 6):
        for x in range(7, 11):
            ai.game_info.pathing_grid.rows[y][x] = 0
    assert read_terrain_facts(ai, registry)["ramps"][0]["upper_zone_ids"] == ["high"]


def test_visibility_is_dynamic_and_old_snapshots_are_immutable():
    ai, registry = scene()
    old = read_terrain_facts(ai, registry)
    ai.visible = {(5, 2)}
    partial = read_terrain_facts(ai, registry)
    row = partial["zone_ramps"]["high"][0]
    assert (row["upper_vision"], row["upper_visible_points"], row["upper_total_points"]) == ("partial", 1, 2)
    ai.visible.add((5, 3))
    assert read_terrain_facts(ai, registry)["zone_ramps"]["high"][0]["upper_vision"] == "full"
    assert old["zone_ramps"]["high"][0]["upper_vision"] == "none"
    assert partial["zone_ramps"]["high"][0]["upper_vision"] == "partial"
    row["upper_zone_ids"].append("tampered")
    partial["ramps"][0]["lower_zone_ids"].clear()
    assert read_terrain_facts(ai, registry)["ramps"][0]["upper_zone_ids"] == ["high"]
    assert old["ramps"][0]["lower_zone_ids"] == ["low"]


@pytest.mark.parametrize("missing", [True, False, None])
def test_unknown_visibility_is_not_false_safety(missing):
    ai, registry = scene()
    if missing:
        del ai.is_visible
    elif missing is None:
        ai.is_visible = lambda point: None
    else:
        def fail(point):
            raise RuntimeError("snapshot visibility unavailable")
        ai.is_visible = fail
    row = read_terrain_facts(ai, registry)["zone_ramps"]["high"][0]
    assert row["upper_vision"] == "unknown"
    assert row["upper_visible_points"] is None
    assert row["upper_total_points"] == 2


def test_cache_reuses_static_work_and_invalidates_map_and_centers(monkeypatch):
    ai, registry = scene()
    build = terrain_topology._build_static
    calls = []
    def counted(*args):
        calls.append(1)
        return build(*args)
    monkeypatch.setattr(terrain_topology, "_build_static", counted)
    read_terrain_facts(ai, registry)
    read_terrain_facts(ai, registry)
    assert len(calls) == 1
    registry.centers["high"] = (8, 3)
    read_terrain_facts(ai, registry)
    assert len(calls) == 2
    ai.game_info.map_name = "another_map"
    read_terrain_facts(ai, registry)
    assert len(calls) == 3
    ai.game_info = SimpleNamespace(**vars(ai.game_info))
    read_terrain_facts(ai, registry)
    assert len(calls) == 4


def test_map_ramp_input_order_does_not_change_ids():
    ai, registry = scene()
    second = SimpleNamespace(lower={(4, 5)}, upper={(5, 5)})
    ai.game_info.map_ramps.append(second)
    before = read_terrain_facts(ai, registry)["ramps"]
    ai.game_info.map_ramps.reverse()
    assert read_terrain_facts(ai, registry)["ramps"] == before


def test_inconsistent_physical_upper_and_lower_are_not_reported():
    ai, registry = scene()
    ramp = ai.game_info.map_ramps[0]
    ramp.upper, ramp.lower = ramp.lower, ramp.upper
    assert read_terrain_facts(ai, registry)["ramps"] == []


def test_edge_height_allowance_cannot_accumulate_across_a_full_level():
    # Every successive tile differs by only two, but the far plateau is a
    # whole level above the ramp top. A per-step tolerance would cross it.
    heights = [[10, 10, 12, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 36]]
    info = SimpleNamespace(
        map_name="graduated", terrain_height=Grid(heights),
        pathing_grid=Grid([[1] * 14]),
        map_ramps=[SimpleNamespace(lower={(1, 0)}, upper={(4, 0)})],
    )
    ai = SimpleNamespace(game_info=info)
    registry = Registry({"low": (0, 0), "different_plateau": (13, 0)})
    row = read_terrain_facts(ai, registry)["ramps"][0]
    assert row["lower_zone_ids"] == ["low"]
    assert row["upper_zone_ids"] == []


# Lossless local crops from the 2026-12-02 native Kairos Junction capture:
# terrain_native_fixture.json in the terrain/clear experiment's preflight.
# Each payload is [terrain bytes, pathing bytes], zlib-compressed/base85.
# Keeping these small crops makes the regression independent of records/.
@pytest.mark.parametrize("width,height,payload,upper,lower,centers,expected", [
    (
        27, 41,
        'c%1E%VG6?_429$U59JZU7-N)Da+Ou9Mr~ey$XF@sLmK1P#8^}2M#8tw(c>AO60{?)cOpGo$u!%DSF$7`o_)sADiQB<XtJV6ZvC}lZy*GjYeeKOB3vmEVnmSr2$9N;*e31z#?+}p`UGI}>>Ha0ColHMJlVJo@_ik->Z6Sy{06!`gi1aXbyN+gV2lMAN7puLcZkfnv;MNuz8`vlsag',
        {(18, 17), (17, 18)}, {(13, 14), (14, 13), (14, 14)},
        {"zone_0": (10.5, 31.5), "zone_1": (8.5, 8.5)},
        (["zone_1"], ["zone_0"]),
    ),
    (
        28, 41,
        'c%1E&Z3=)O3_$h%huRTFL_|b*l{CfX#|$Jf!uMy>M{~kVDFy)Gl##p}ybUyP4WP%N#sw4Uyd3+ri53M2L~SdE_<~w3b6z59HDOMgBvpehsAw%2gobmn<o-|T?$xeI(Sob{ENIh?h!8$T&W(^yLPv7;gnQ{q<+@2qgdOB0v)#o#y);&RlJZX@k|$b4%nA',
        {(8, 22), (9, 21), (10, 21), (8, 23), (9, 22)}, {(12, 26), (13, 25)},
        {"zone_14": (18.5, 31.5), "zone_15": (16.5, 8.5)},
        (["zone_14"], ["zone_15"]),
    ),
])
def test_native_kairos_main_natural_ramp_crops(
    width, height, payload, upper, lower, centers, expected,
):
    data = zlib.decompress(base64.b85decode(payload))
    count = width * height
    assert len(data) == count * 2
    terrain = [list(data[y * width:(y + 1) * width]) for y in range(height)]
    pathing = [list(data[count + y * width:count + (y + 1) * width]) for y in range(height)]
    info = SimpleNamespace(
        map_name="native_kairos_crop", terrain_height=Grid(terrain),
        pathing_grid=Grid(pathing), map_ramps=[SimpleNamespace(upper=upper, lower=lower)],
    )
    ai = SimpleNamespace(game_info=info, is_visible=lambda p: False)
    row = read_terrain_facts(ai, Registry(centers))["ramps"][0]
    assert (row["lower_zone_ids"], row["upper_zone_ids"]) == expected


@pytest.mark.parametrize("missing", ["game_info", "terrain_height", "pathing_grid", "map_ramps"])
def test_missing_backend_metadata_returns_empty(missing):
    ai, registry = scene()
    delattr(ai if missing == "game_info" else ai.game_info, missing)
    assert read_terrain_facts(ai, registry) == {"ramps": [], "zone_ramps": {}}
