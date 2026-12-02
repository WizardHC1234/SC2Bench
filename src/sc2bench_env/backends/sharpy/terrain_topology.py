"""Static ramp-side associations and current own vision at actual ramp tops.

Associations describe the nearest expansion perimeter reached on the same
walkable terrain level. They are not tactical recommendations or live routes.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any


_NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_ANCHOR_RADIUS = 4
# SC2's ramp-edge raster can differ by two height units from the adjoining
# flat plateau (for example 221 at the upper edge versus 223 on the plateau).
# This is an absolute band around the original side, never a cumulative
# per-step allowance that could walk all the way up or down another ramp.
_EDGE_HEIGHT_TOLERANCE = 2
_BASIS = "nearest_expansion_perimeter_by_same_height_ground_path"


def _tile(point):
    return int(round(float(point[0]))), int(round(float(point[1])))


def _size(grid):
    try:
        width, height = int(grid.width), int(grid.height)
        return (width, height) if width > 0 and height > 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def _value(grid, tile, dimensions):
    x, y = tile
    if not (0 <= x < dimensions[0] and 0 <= y < dimensions[1]):
        return None
    try:
        return int(grid[tile])
    except (AttributeError, AssertionError, IndexError, KeyError, TypeError, ValueError):
        return None


def _ramp_points(ramp):
    """Keep original upper points for vision, and deterministic geometry for IDs."""
    try:
        upper = {_tile(point): point for point in ramp.upper}
        lower = {_tile(point): point for point in ramp.lower}
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
        return None
    if not upper or not lower:
        return None
    return tuple(sorted(lower)), tuple(sorted(upper)), upper


def _zone_anchors(centers, terrain, pathing, dimensions):
    """Use the nearest walkable ring when a town hall occupies its center tile."""
    anchors = {}
    for zone_id, center in centers:
        if center is None:
            continue
        tile = _tile(center)
        level = _value(terrain, tile, dimensions)
        if level is None:
            continue
        for radius in range(_ANCHOR_RADIUS + 1):
            ring = [
                (tile[0] + dx, tile[1] + dy)
                for dx in range(-radius, radius + 1)
                for dy in range(-radius, radius + 1)
                if max(abs(dx), abs(dy)) == radius
            ]
            candidates = [p for p in ring if _value(pathing, p, dimensions) == 1
                          and _value(terrain, p, dimensions) == level]
            if candidates:
                for point in candidates:
                    anchors.setdefault(point, set()).add(zone_id)
                break
    return anchors


def _associate_side(points, level, anchors, terrain, pathing, dimensions):
    """Find all tied nearest zones by a verified four-neighbor ground path."""
    def on_level(point):
        value = _value(terrain, point, dimensions)
        return value is not None and abs(value - level) <= _EDGE_HEIGHT_TOLERANCE

    seeds = [p for p in points if _value(pathing, p, dimensions) == 1
             and on_level(p)]
    pending = deque((point, 0) for point in seeds)
    seen = set(seeds)
    found, found_distance = set(), None
    while pending:
        point, distance = pending.popleft()
        if found_distance is not None and distance > found_distance:
            break
        if point in anchors:
            found.update(anchors[point])
            found_distance = distance
            continue
        if found_distance is not None:
            continue
        for dx, dy in _NEIGHBORS:
            adjacent = point[0] + dx, point[1] + dy
            if (adjacent not in seen and _value(pathing, adjacent, dimensions) == 1
                    and on_level(adjacent)):
                seen.add(adjacent)
                pending.append((adjacent, distance + 1))
    return sorted(found)


def _build_static(ramp_rows, centers, terrain, pathing, dimensions):
    anchors = _zone_anchors(centers, terrain, pathing, dimensions)
    rows, upper_points = [], {}
    for lower, upper, original_upper in ramp_rows:
        lower_levels = {_value(terrain, p, dimensions) for p in lower}
        upper_levels = {_value(terrain, p, dimensions) for p in upper}
        # Missing or contradictory metadata cannot establish a physical ramp.
        if (None in lower_levels or None in upper_levels
                or len(lower_levels) != 1 or len(upper_levels) != 1):
            continue
        low, high = next(iter(lower_levels)), next(iter(upper_levels))
        if low >= high:
            continue
        ramp_id = f"ramp_{len(rows)}"
        rows.append({
            "ramp_id": ramp_id,
            "lower_zone_ids": _associate_side(
                lower, low, anchors, terrain, pathing, dimensions,
            ),
            "upper_zone_ids": _associate_side(
                upper, high, anchors, terrain, pathing, dimensions,
            ),
            "association_basis": _BASIS,
        })
        upper_points[ramp_id] = tuple(original_upper[p] for p in upper)
    return rows, upper_points


def _upper_vision(ai, points):
    total = len(points)
    visible = getattr(ai, "is_visible", None)
    if not callable(visible) or not total:
        return "unknown", None, total
    try:
        samples = [visible(point) for point in points]
        if any(sample is None for sample in samples):
            return "unknown", None, total
        count = sum(bool(sample) for sample in samples)
    except Exception:
        # An unavailable visibility sample is unknown, not evidence of fog.
        return "unknown", None, total
    return ("none" if count == 0 else "full" if count == total else "partial"), count, total


def read_terrain_facts(ai: Any, registry: Any) -> dict[str, Any]:
    """Return fresh primitive values; later snapshots never mutate prior results.

    Visibility covers only the original Ramp.upper sample points, not the
    whole high-ground area. Static associations use initial available pathing;
    dynamic blockers and threat assessment are outside this fact interface.
    """
    empty = {"ramps": [], "zone_ramps": {}}
    info = getattr(ai, "game_info", None)
    terrain = getattr(info, "terrain_height", None)
    pathing = getattr(info, "pathing_grid", None)
    dimensions = _size(terrain)
    center_for = getattr(registry, "center_for", None)
    if (dimensions is None or _size(pathing) != dimensions
            or not callable(center_for) or getattr(info, "map_ramps", None) is None):
        return empty
    try:
        zone_ids = tuple(str(zone_id) for zone_id in registry.zone_ids)
        centers = tuple((zone_id, tuple(center) if center is not None else None)
                        for zone_id in zone_ids for center in [center_for(zone_id)])
        geometries = {}
        for ramp in info.map_ramps:
            points = _ramp_points(ramp)
            if points is not None:
                geometries[points[:2]] = points
        ramp_rows = [geometries[key] for key in sorted(geometries)]
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
        return empty
    signature = (id(info), getattr(info, "map_name", None), dimensions,
                 centers, tuple(sorted(geometries)))
    cached = getattr(registry, "_terrain_facts_cache", None)
    if cached is None or cached[0] != signature:
        static, upper_points = _build_static(ramp_rows, centers, terrain, pathing, dimensions)
        cached = signature, static, upper_points
        try:
            registry._terrain_facts_cache = cached
        except (AttributeError, TypeError):
            pass
    _, static, upper_points = cached
    zone_ramps = {zone_id: [] for zone_id in zone_ids}
    for ramp in static:
        state, count, total = _upper_vision(ai, upper_points[ramp["ramp_id"]])
        row = {
            **deepcopy(ramp), "upper_vision": state,
            "upper_visible_points": count, "upper_total_points": total,
        }
        for zone_id in set(ramp["lower_zone_ids"]) | set(ramp["upper_zone_ids"]):
            if zone_id in zone_ramps:
                zone_ramps[zone_id].append(deepcopy(row))
    return {"ramps": deepcopy(static), "zone_ramps": zone_ramps}
