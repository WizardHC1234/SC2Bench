"""Local ground scouting shared by SCVs, Probes and Drones."""
from math import cos, pi, sin

from sc2.ids.unit_typeid import UnitTypeId
from sharpy.managers.core.unit_value import UnitValue

from .zone_contents import is_currently_visible_enemy


def _walkable(ai, point):
    area = ai.game_info.playable_area
    x, y = point.rounded
    return (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height
            and ai.in_pathing_grid(point))


def _hazards(ai, worker):
    """Use only the player's visible ground threats, including static defenses."""
    for enemy in ai.all_enemy_units:
        if not is_currently_visible_enemy(enemy) or not enemy.is_ready:
            continue
        if enemy.type_id in UnitValue.worker_types and not enemy.is_attacking:
            continue
        if enemy.type_id == UnitTypeId.BUNKER:
            reach = 6  # Occupants are unknown.
        elif enemy.can_attack_ground:
            reach = enemy.ground_range
        else:
            continue
        radius = reach + enemy.radius + worker.radius + 1.5
        if worker.distance_to(enemy.position) <= radius + 4:
            yield enemy.position, radius


def _detour(ai, origin, destination, hazards):
    """Try a short forward or lateral step without cutting across a danger area."""
    heading = origin.towards(destination, min(4, origin.distance_to(destination))) - origin
    for angle in (0, pi / 4, -pi / 4, pi / 2, -pi / 2):
        dx = heading.x * cos(angle) - heading.y * sin(angle)
        dy = heading.x * sin(angle) + heading.y * cos(angle)
        steps = [origin.offset((dx * i / 4, dy * i / 4)) for i in range(1, 5)]
        if all(_walkable(ai, p) and all(p.distance_to(pos) > r for pos, r in hazards)
               for p in steps):
            return steps[-1]
    return None


async def _vantage(ai, worker, center, radius):
    """Choose a reachable viewing point on the target plateau in one client query."""
    height = ai.get_terrain_height(center)
    candidates = []
    for i in range(12):
        angle = i * pi / 6
        point = center.offset((radius * cos(angle), radius * sin(angle)))
        if (_walkable(ai, point) and ai.get_terrain_height(point) == height
                and worker.distance_to(point) > 1):
            candidates.append(point)
    if not candidates:
        return None
    lengths = await ai.client.query_pathings([[worker, p] for p in candidates])
    reachable = [(distance, p) for distance, p in zip(lengths, candidates) if distance > 0]
    return min(reachable, key=lambda item: item[0]) if reachable else None


class ScoutApproach:
    """A bounded approach to one waypoint. Never infer visibility from distance alone."""

    def __init__(self):
        self.destination = None
        self.attempts = 0
        self.deadline = None
        self.last_position = None
        self.last_move = None
        self.detour_since = None
        self.last_health = None
        self.crossing_until = None

    @staticmethod
    def observed(ai, worker, center):
        if worker.distance_to(center) > worker.sight_range or not ai.is_visible(center):
            return False
        # Even-sized buildings can snap half a tile away from a base center.
        # Recheck that known site before reporting the waypoint as observed.
        tracker = getattr(getattr(ai, "zone_registry", None), "enemies", None)
        if tracker is not None:
            for record in tracker.structure_sightings():
                pos = record.position
                if abs(pos.x - center.x) <= 0.5 and abs(pos.y - center.y) <= 0.5 and not ai.is_visible(pos):
                    return False
        return True

    async def move(self, ai, worker, center):
        now = ai.time
        # A hit can precede vision of the attacker. Do not infer its position.
        health = worker.health + worker.shield
        if self.last_health is not None and health < self.last_health:
            return "scout_withdrew"
        self.last_health = health
        if self.last_position is None or worker.distance_to(self.last_position) >= 1:
            self.last_position, self.last_move = worker.position, now
        if self.deadline is not None and now >= self.deadline:
            return "scout_path_blocked"
        if self.destination is None or worker.distance_to(self.destination) <= 1 or now - self.last_move >= 4:
            # If the first view is obstructed, try closer to the center once.
            choice = None
            while self.attempts < 2 and choice is None:
                radius = min(worker.sight_range - 1, 8) if self.attempts == 0 else 4
                self.attempts += 1
                choice = await _vantage(ai, worker, center, radius)
            if choice is None:
                return "scout_path_blocked"
            length, self.destination = choice
            self.last_move = now
            if self.deadline is None:
                self.deadline = now + 20 + length / 2

        hazards = list(_hazards(ai, worker))
        target = self.destination
        if hazards:
            target = _detour(ai, worker.position, target, hazards)
            if target is None:
                return "scout_withdrew"
            if self.detour_since is None:
                self.detour_since = now
            if now - self.detour_since >= 5:
                return "scout_withdrew"
        else:
            self.detour_since = None
            # A short mineral walk gets a stuck scout through a friendly
            # formation without moving the defenders. Try once per waypoint.
            if self.crossing_until is not None:
                if now < self.crossing_until and worker.is_gathering:
                    return None
            elif now - self.last_move >= 1.5 and worker.distance_to(center) > worker.sight_range:
                if any(not unit.is_flying and unit.type_id not in UnitValue.worker_types
                       and worker.distance_to(unit.position) <= worker.radius + unit.radius + .3
                       for unit in ai.units):
                    patch = min(ai.mineral_field, key=lambda m: m.distance_to(center), default=None)
                    if patch and patch.distance_to(center) <= 10 and worker.distance_to(patch.position) > 8:
                        self.crossing_until = now + 2
                        worker.gather(patch)
                        return None
        worker.move(target)
        return None
