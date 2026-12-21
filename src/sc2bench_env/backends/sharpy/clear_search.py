"""Group-scoped map search using public terrain and own enemy sightings only.

Like Sharpy's PlanFinishEnemy, visible buildings take priority over expansion
search. Unit ownership and combat commands remain with ActCombatMission.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import ceil, cos, pi, sin
from typing import Optional

from sc2.position import Point2

from sc2bench_env.backends.sharpy.zone_contents import is_currently_visible_enemy

_REVISIT_AFTER = 60.0  # game seconds out of sight during a sweep


@dataclass(frozen=True)
class SearchTarget:
    key: str
    position: Point2
    kind: str
    zone_id: Optional[str] = None
    tag: Optional[int] = None


@dataclass
class SearchParty:
    """Virtual search membership; never changes the public combat group."""

    flying: bool
    tags: set[int] = field(default_factory=set)
    current: Optional[SearchTarget] = None
    approach: Optional[Point2] = None
    best_distance: float = float("inf")
    progress_at: float = 0.0


class ClearMapSearch:
    """Keep a stable shared objective; search progress survives local combat."""

    def __init__(self):
        self.current: Optional[SearchTarget] = None
        self.route: list[SearchTarget] = []
        self.visited: set[str] = set()
        self._skipped: set[str] = set()
        self.sweeps = 0
        self.phase = "searching"
        self._known: dict[int, SearchTarget] = {}
        self._retry: dict[str, tuple[float, str]] = {}
        self._best_distance = float("inf")
        self._progress_at = 0.0
        self._patrolling = False
        self._initialized = False
        self._approach: Optional[Point2] = None
        self._parties: list[SearchParty] = []
        self._centers: set[str] = set()
        self._last_visible: dict[str, float] = {}
        # A stalled ground approach should not cycle through every ground party.
        # Air parties can still inspect the original point.
        self._point_retry: dict[bool, dict[str, tuple[float, str]]] = {False: {}, True: {}}

    def pause(self):
        """Drop transient assignments while preserving this group's map coverage."""
        self.current = self._approach = None
        self._parties.clear()
        self._best_distance = float("inf")
        self.phase = "searching"

    def _sync_parties(self, members):
        """Preserve survivors and fill gaps without changing mission ownership."""
        pools = {flying: {int(unit.tag): unit for unit in members
                          if bool(unit.is_flying) == flying} for flying in (False, True)}
        pools = {flying: units for flying, units in pools.items() if units}
        count = min(len(members), 4, max(2, ceil(len(members) / 6)))
        wanted = {flying: 1 for flying in pools}
        while sum(wanted.values()) < count:
            available = [kind for kind in pools if wanted[kind] < len(pools[kind])]
            if not available:
                break
            kind = max(available, key=lambda kind: len(pools[kind]) / wanted[kind])
            wanted[kind] += 1
        parties = []
        for flying, pool in pools.items():
            existing = [party for party in self._parties if party.flying == flying][:wanted[flying]]
            for party in existing:
                party.tags.intersection_update(pool)
            while len(existing) < wanted[flying]:
                existing.append(SearchParty(flying))
            assigned = set().union(*(party.tags for party in existing))
            for tag in sorted(set(pool) - assigned):
                min(existing, key=lambda party: len(party.tags)).tags.add(tag)
            for party in existing:
                if not party.tags:
                    donor = max(existing, key=lambda candidate: len(candidate.tags))
                    tag = max(donor.tags)
                    donor.tags.remove(tag)
                    party.tags.add(tag)
                    party.current, party.approach = None, None
            parties.extend(existing)
        self._parties = parties

    def search_parties(self, members):
        """Disjoint owned subsets, with distinct reachable search objectives."""
        by_tag = {int(unit.tag): unit for unit in members}
        return [([by_tag[tag] for tag in sorted(party.tags) if tag in by_tag], party.approach)
                for party in self._parties]

    async def _search(self, ai, members, now):
        by_tag = {int(unit.tag): unit for unit in members}
        layers = {party.flying for party in self._parties}
        for flying, retry in self._point_retry.items():
            self._point_retry[flying] = {key: row for key, row in retry.items() if row[0] > now}
        self._skipped = set.intersection(*(set(self._point_retry[k]) for k in layers))
        if self.route and self.visited and len(self.visited | self._skipped) == len(self.route):
            self.sweeps += 1
            self.visited.clear()
            self._skipped.clear()
            # Fully visible terrain still needs a continuous patrol. Merely
            # re-adding every visible point would instantly finish that sweep
            # and leave the whole mission without any movement objective.
            self._patrolling = all(ai.is_visible(point.position) for point in self.route)
            if not self._patrolling:
                self.visited.update(point.key for point in self.route if ai.is_visible(point.position))
        if self._patrolling:
            self.visited.update(point.key for point in self.route
                                if any(unit.distance_to(point.position) <= 2 for unit in members))
        # Keep sweep coverage separate from rechecking fogged expansions.
        # At most one party prioritizes revisits over uninspected grid points.
        due = {key for key in self._centers & self.visited
               if not self._patrolling and now - self._last_visible.get(key, now) >= _REVISIT_AFTER}
        reserved = {id(party): party.current.position for party in self._parties
                    if party.current is not None
                    and (party.current.key not in self.visited or party.current.key in due)
                    and party.current.key not in self._point_retry[party.flying]}
        for index, party in enumerate(self._parties):
            retry = self._point_retry[party.flying]
            reserved.pop(id(party), None)
            units = [by_tag[tag] for tag in party.tags if tag in by_tag]
            origin = Point2((sum(unit.position.x for unit in units) / len(units),
                             sum(unit.position.y for unit in units) / len(units)))
            points = [point for point in self.route if (point.key not in self.visited or point.key in due)
                      and point.key not in retry
                      and all(point.position.distance_to(other) >= 12 for other in reserved.values())]
            revisit_first = index == 0 and len(self._parties) > 1
            points.sort(key=lambda point: (
                not (party.current and party.current.key == point.key),
                not (party.flying and point.key in self._point_retry[False]),
                point.key in due and not revisit_first,
                point.key not in self._centers,
                self._last_visible.get(point.key, -1) if point.key in due else -1,
                origin.distance_to(point.position), point.key,
            ))
            previous = party.current
            previous_approach = party.approach
            party.current, party.approach = None, None
            for target in points:
                same = previous is not None and previous.key == target.key
                distance = min(unit.distance_to(target.position) for unit in units)
                if same:
                    if distance < party.best_distance - 1:
                        party.best_distance, party.progress_at = distance, now
                    if now - party.progress_at >= 20:
                        retry[target.key] = (now + 30, "movement_stalled")
                        continue
                approach = (previous_approach if same and previous_approach is not None
                            else await self._reachable(ai, target, units, False, 7))
                if approach is None:
                    retry[target.key] = (now + 30, "unreachable")
                    continue
                if not same:
                    party.best_distance, party.progress_at = distance, now
                party.current, party.approach = target, approach
                reserved[id(party)] = target.position
                break
        self._skipped = set.intersection(*(set(self._point_retry[k]) for k in layers))
        active = next((party for party in self._parties if party.current is not None), None)
        self.current = active.current if active else None
        self._approach = active.approach if active else None
        self.phase = "searching" if active else "waiting"
        return self._approach

    @staticmethod
    def _zone(registry, point):
        centers = [(z, registry.center_for(z)) for z in registry.zone_ids] if registry else []
        return min(centers, key=lambda row: point.distance_to(Point2(row[1])))[0] if centers else None

    def _make_route(self, ai, registry):
        """Expansion centers/surroundings plus a regular public-map search grid.

        The grid also covers non-expansion locations and map edges. Ground
        search projects unwalkable points onto nearby walkable terrain; an air
        group can visit the original points, including space over cliffs.
        """
        points = []
        centers = set()
        if registry:
            for zone_id in registry.zone_ids:
                center = registry.center_for(zone_id)
                if center is not None:
                    center = Point2(center)
                    centers.add((center.x, center.y))
                    points.extend((center.offset(offset), zone_id) for offset in
                                  ((0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)))
        area = getattr(getattr(ai, "game_info", None), "playable_area", None)
        if area is not None:
            nx, ny = max(1, ceil(area.width / 10)), max(1, ceil(area.height / 10))
            for ix in range(nx):
                for iy in range(ny):
                    point = Point2((area.x + (ix + .5) * area.width / nx,
                                    area.y + (iy + .5) * area.height / ny))
                    points.append((point, self._zone(registry, point)))
        seen = set()
        for point, zone_id in points:
            tile = point.rounded
            if area is not None and not (area.x <= tile.x < area.x + area.width
                                         and area.y <= tile.y < area.y + area.height):
                continue
            key = f"point:{point.x:.1f}:{point.y:.1f}"
            if (point.x, point.y) in centers:
                self._centers.add(key)
            if key not in seen:
                self.route.append(SearchTarget(key, point, "search_point", zone_id))
                seen.add(key)
        self._initialized = True

    def _observe(self, ai, registry):
        visible = {int(unit.tag): unit for unit in getattr(ai, "enemy_structures", ())
                   if is_currently_visible_enemy(unit)}
        # Shared last-sighting records are populated only from own vision.
        tracker = getattr(registry, "enemies", None)
        if tracker is not None:
            for record in tracker.structure_sightings():
                self._known.setdefault(record.tag, SearchTarget(
                    f"structure:{record.tag}", Point2(record.position),
                    "last_seen_structure", record.zone_id, record.tag,
                ))
        for tag, unit in visible.items():
            self._known[tag] = SearchTarget(
                f"structure:{tag}", unit.position, "visible_structure",
                self._zone(registry, unit.position), tag,
            )
        for tag, target in list(self._known.items()):
            if tag not in visible:
                if ai.is_visible(target.position):
                    del self._known[tag]
                else:
                    self._known[tag] = replace(target, kind="last_seen_structure")
        return visible

    def _block(self, target, now, reason):
        self._retry[target.key] = (now + 30, reason)
        if target.kind == "search_point":
            self._skipped.add(target.key)
        if self.current and self.current.key == target.key:
            self.current = None
            self._approach = None

    async def _reachable(self, ai, target, members, can_transport, attack_range):
        ground = [unit for unit in members if not unit.is_flying]
        if not ground:
            return target.position
        pathable = getattr(ai, "in_pathing_grid", None)
        origin = min(ground, key=lambda unit: unit.distance_to(target.position)).position
        max_offset = attack_range if target.tag is not None else 7.0
        points = [target.position]
        for radius in (2, 4, 6, max_offset):
            if radius <= 0 or radius > max_offset:
                continue
            points.extend(target.position.offset((radius * cos(i * pi / 4), radius * sin(i * pi / 4)))
                          for i in range(8))
        area = getattr(getattr(ai, "game_info", None), "playable_area", None)
        if area is not None:
            # BurnySC2 rounds coordinates before indexing its pixel maps.
            points = [point for point in points if area.x <= point.rounded.x < area.x + area.width
                      and area.y <= point.rounded.y < area.y + area.height]
        points = [point for point in points if not callable(pathable) or pathable(point)]
        points.sort(key=lambda point: (point.distance_to(target.position), point.distance_to(origin)))
        query = getattr(getattr(ai, "client", None), "query_pathing", None)
        for point in points:
            if can_transport or origin.distance_to(point) < 1 or not callable(query):
                return point
            distance = await query(origin, point)
            if distance is not None and float(distance) > 0:
                return point
        return None

    async def update(self, ai, registry, members, can_hit, attack_range, *,
                     in_contact=False, can_transport=False, check_weapons=True):
        now = float(ai.time)
        was_engaging = self.phase == "engaging"
        members = list(members)
        visible = self._observe(ai, registry)
        visible.update({int(unit.tag): unit for unit in getattr(ai, "enemy_units", ())
                        if is_currently_visible_enemy(unit)})
        if not self._initialized:
            self._make_route(ai, registry)
        self._retry = {key: row for key, row in self._retry.items() if row[0] > now}
        self._sync_parties(members)
        if not members:
            return self._approach
        origin = Point2((sum(unit.position.x for unit in members) / len(members),
                         sum(unit.position.y for unit in members) / len(members)))
        # Seeing a search point counts as inspecting it, not clearing the map.
        visible_points = {point.key for point in self.route if ai.is_visible(point.position)}
        for key in visible_points & self._centers:
            self._last_visible[key] = now
        if self._patrolling and len(visible_points) < len(self.route):
            # Fog returning is a new reason to inspect those places first.
            self._patrolling = False
            self.visited = visible_points
        if not self._patrolling:
            self.visited.update(visible_points)
        else:
            by_tag = {int(unit.tag): unit for unit in members}
            for party in self._parties:
                if party.current is not None and party.approach is not None and any(
                    by_tag[tag].distance_to(party.approach) <= 2 for tag in party.tags if tag in by_tag
                ):
                    self.visited.add(party.current.key)
        candidates = []
        objectives = list(self._known.values()) + [SearchTarget(
            f"unit:{tag}", unit.position, "visible_unit", self._zone(registry, unit.position), tag,
        ) for tag, unit in visible.items() if not getattr(unit, "is_structure", False)]
        for target in objectives:
            unit = visible.get(target.tag)
            if unit is not None:
                reason = None
                if getattr(unit, "can_be_attacked", True) is False:
                    reason = "detection_required" if getattr(unit, "is_cloaked", False) or getattr(unit, "is_burrowed", False) else "target_not_attackable"
                elif check_weapons and not any(can_hit(member, unit) for member in members):
                    reason = "cannot_attack_air" if unit.is_flying else "cannot_attack_ground"
                if reason:
                    self._block(target, now, reason)
                    continue
                # Capability/detection changes should take effect immediately.
                if self._retry.get(target.key, (0, ""))[1] in {
                    "cannot_attack_air", "cannot_attack_ground", "detection_required", "target_not_attackable",
                }:
                    self._retry.pop(target.key, None)
            if target.key not in self._retry:
                candidates.append(target)
        def priority(target):
            if target.kind == "visible_structure":
                return 0
            if target.kind == "last_seen_structure":
                return 2
            # Remote vision of a lone worker should not divert a sweep from
            # a known building. Local combat still takes precedence.
            enemy = visible[target.tag]
            worker = enemy.type_id.name in {"SCV", "PROBE", "DRONE", "MULE"}
            if worker and not in_contact and all(u.distance_to(target.position) > 15 for u in members):
                return 3
            return 1

        candidates.sort(key=lambda target: (
            priority(target),
            not (self.current and target.key == self.current.key),
            origin.distance_to(target.position), target.key,
        ))
        if in_contact and not candidates and self.current is not None and self.current.key not in self._retry:
            self.phase = "engaging"
            self._progress_at = now
            for party in self._parties:
                party.progress_at = now
            return self._approach or self.current.position
        previous = self.current
        for target in candidates:
            same = previous is not None and previous.key == target.key
            if same:
                distance = min(unit.distance_to(target.position) for unit in members)
                if in_contact:
                    self._progress_at = now
                if distance < self._best_distance - 1:
                    self._best_distance, self._progress_at = distance, now
                if now - self._progress_at >= 20:
                    self._block(target, now, "movement_stalled")
                    continue
            if same and target.position == previous.position and self._approach is not None:
                approach = self._approach
            else:
                enemy = visible.get(target.tag)
                reach = max((attack_range(unit, enemy) for unit in members), default=0) if enemy else 7
                approach = await self._reachable(ai, target, members, can_transport, max(0, reach - .5))
                if (approach is None and enemy is not None
                        and any(unit.is_flying and can_hit(unit, enemy) for unit in members)):
                    # Ground path failure must not hide a target that this
                    # mission's airborne attackers can actually destroy.
                    approach = target.position
            if approach is None:
                self._block(target, now, "unreachable")
                continue
            if not same or target.position != previous.position:
                self._best_distance = min(unit.distance_to(target.position) for unit in members)
                self._progress_at = now
            self.current, self._approach = target, approach
            self.phase = "engaging"
            for party in self._parties:
                party.progress_at = now
            return approach
        if was_engaging:
            # Combat travel is not a stalled search. Resume each previous
            # assignment with a fresh movement-progress grace period.
            for party in self._parties:
                party.progress_at = now
        return await self._search(ai, members, now)

    def observation(self):
        row = {"visited": len(self.visited), "total": len(self.route), "sweeps": self.sweeps}
        if self._skipped - self.visited:
            row["skipped"] = len(self._skipped - self.visited)
        if self.current:
            row.update(target_kind=self.current.kind,
                       position=[round(self.current.position.x, 1), round(self.current.position.y, 1)])
        if self.phase == "searching":
            row["parties"] = [{"units": len(party.tags), "zone": party.current.zone_id}
                              for party in self._parties if party.current is not None]
        blocked = {(key, reason) for key, (_, reason) in self._retry.items()}
        blocked.update((key, reason) for layer in {party.flying for party in self._parties}
                       for key, (_, reason) in self._point_retry[layer].items())
        if blocked:
            row["blocked"] = dict(Counter(reason for _, reason in blocked))
        return row
