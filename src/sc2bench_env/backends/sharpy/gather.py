"""Home group_0 gathering/defense, without automatic offensive reinforcement.

Adapted from Commander's production rallies and Sharpy's idle gathering.
The completed natural is the forward home point; the main is the fallback.
"""

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sharpy.plans.acts import ActBase

from sc2bench_env.backends.sharpy.combat_styles import available_for_mission, visible_combat_enemies
from sc2bench_env.catalog.registry import get_target
from sc2bench_env.interface.observations import WORKER_UNIT_NAMES
from sc2bench_env.backends.sharpy.holding import high_ground_side, stable_ramp_station

HOME_GATHER_RADIUS = 6.5
HOME_CENTER_RADIUS = 2.0
# Limit contact with a packed formation to its immediate surroundings.
# Otherwise a line of arrivals can settle all the way up the ramp.
HOME_GATHER_EDGE = 1.5 * HOME_GATHER_RADIUS
TERRAN_RALLY_UNITS = {UnitTypeId.MARINE, UnitTypeId.MARAUDER, UnitTypeId.SIEGETANK}
# Allow a blocked arrival to pass the outer rows, with a bounded wait at full stations.
HOME_APPROACH_SECONDS = 10
HOME_DEFEND_RADIUS = 20.0
RALLY_RETRY_LOOPS = 22  # Allow about one game second for the native order to appear.
MOBILE_FORM_ABILITIES = {
    UnitTypeId.SIEGETANKSIEGED: AbilityId.UNSIEGE_UNSIEGE,
    UnitTypeId.WIDOWMINEBURROWED: AbilityId.BURROWUP_WIDOWMINE,
    UnitTypeId.LIBERATORAG: AbilityId.MORPH_LIBERATORAAMODE,
    UnitTypeId.OBSERVERSIEGEMODE: AbilityId.MORPH_OBSERVERMODE,
    UnitTypeId.OVERSEERSIEGEMODE: AbilityId.MORPH_OVERSEERMODE,
    UnitTypeId.WARPPRISMPHASING: AbilityId.MORPH_WARPPRISMTRANSPORTMODE,
    UnitTypeId.HYDRALISKBURROWED: AbilityId.BURROWUP_HYDRALISK,
    UnitTypeId.LURKERMPBURROWED: AbilityId.BURROWUP_LURKER,
    UnitTypeId.INFESTORBURROWED: AbilityId.BURROWUP_INFESTOR,
    UnitTypeId.RAVAGERBURROWED: AbilityId.BURROWUP_RAVAGER,
    UnitTypeId.ROACHBURROWED: AbilityId.BURROWUP_ROACH,
    UnitTypeId.BANELINGBURROWED: AbilityId.BURROWUP_BANELING,
    UnitTypeId.SWARMHOSTBURROWEDMP: AbilityId.BURROWUP_SWARMHOST,
    UnitTypeId.ULTRALISKBURROWED: AbilityId.BURROWUP_ULTRALISK,
    UnitTypeId.ZERGLINGBURROWED: AbilityId.BURROWUP_ZERGLING,
}
# Economy casts are explicit orders. Home gathering must not replace them.
_KEEP_ORDER = {
    AbilityId.EFFECT_INJECTLARVA,
    AbilityId.BUILD_CREEPTUMOR,
    AbilityId.BUILD_CREEPTUMOR_QUEEN,
    AbilityId.BUILD_CREEPTUMOR_TUMOR,
    AbilityId.ZERGBUILD_CREEPTUMOR,
    AbilityId.MORPHZERGLINGTOBANELING_BANELING,
    AbilityId.MORPHTORAVAGER_RAVAGER,
    AbilityId.MORPH_LURKER,
    AbilityId.MORPH_OVERSEER,
    AbilityId.MORPH_OVERLORDTRANSPORT,
    AbilityId.MORPHTOBROODLORD_BROODLORD,
}


def _kept_order(unit) -> bool:
    for order in getattr(unit, "orders", ()) or ():
        ability = getattr(order, "ability", None)
        if getattr(ability, "id", None) in _KEEP_ORDER:
            return True
    return False


def _rally_order(unit, point):
    """Only a position order already headed to this home gather point."""
    orders = getattr(unit, "orders", ()) or ()
    if not orders:
        return False
    for order in orders:
        ability = getattr(getattr(order, "ability", None), "id", None)
        if str(getattr(ability, "name", "")).split("_")[0] not in {"MOVE", "ATTACK"}:
            return False
        target = getattr(order, "target", None)
        if target is None or not hasattr(target, "x") or not hasattr(target, "y"):
            return False
        if (target.x-point.x)**2 + (target.y-point.y)**2 > 1:
            return False
    return True


def _mineral_rally_order(unit, ai):
    """Combat units born at a worker producer may inherit its mineral rally."""
    orders = getattr(unit, 'orders', ()) or ()
    minerals = {mineral.tag for mineral in getattr(ai, 'mineral_field', ())}
    return bool(orders) and all(
        str(getattr(getattr(getattr(order, 'ability', None), 'id', None), 'name', '')).startswith('MOVE')
        and isinstance(getattr(order, 'target', None), int) and order.target in minerals
        for order in orders
    )


def _producer_rally_ready(building, ai):
    """Defer optional rallies when native state or another command owns this frame."""
    if building.tag in getattr(ai, "unit_tags_received_action", set()):
        return False
    raw_orders = getattr(getattr(building, "_proto", None), "orders", None)
    if raw_orders is not None:
        # Native free conversion4115 exists in98745 but has no installed enum.
        if any(order.ability_id in {AbilityId.MORPH_WARPGATE.value,
                                    AbilityId.MORPH_GATEWAY.value, 4115} for order in raw_orders):
            return False
    else:
        for order in getattr(building, "orders", ()) or ():
            ability = getattr(order, "ability", None)
            if any(getattr(ability, field, None) in {AbilityId.MORPH_WARPGATE, AbilityId.MORPH_GATEWAY}
                   for field in ("id", "exact_id")):
                return False
    cooldowns = getattr(getattr(ai, "knowledge", None), "cooldown_manager", None)
    available = getattr(cooldowns, "available_dict", {})
    if building.tag not in available:
        return True  # Missing/failed query is unknown, preserving the old fallback.
    abilities = getattr(getattr(ai, "_game_data", None), "abilities", {})
    rally_ids = {AbilityId.RALLY_BUILDING.value, AbilityId.RALLY_UNITS.value}
    return any(
        getattr(offered, "value", offered) in rally_ids
        or getattr(getattr(abilities.get(getattr(offered, "value", offered)), "_proto", None),
                   "remaps_to_ability_id", 0) in rally_ids
        for offered in available[building.tag]
    )


def _observed_rally_matches(building, point):
    """None means this backend does not expose native rally targets."""
    targets = getattr(getattr(building, "_proto", None), "rally_targets", None)
    if targets is None:
        return None
    if len(targets) != 1 or targets[0].tag:
        return False
    target = targets[0].point
    return (target.x - point.x)**2 + (target.y - point.y)**2 <= 1


class PlanHomeGather(ActBase):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self._rallied_tags = set()
        self._rally_retry_after = {}
        self._last_point = None
        self._previous_rally = None
        self._approach_since = {}
        self._micro_started = False

    async def start(self, knowledge):
        await super().start(knowledge)
        from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules
        self._micro_rules = build_combat_micro_rules()
        await self._micro_rules.start(knowledge)
        self._micro_started = True
        self.ai.bench_group0_tags = set()
        self.ai.bench_home_gather = self

    def _bunker_tags(self):
        return set(getattr(self.ai, "bench_bunker_tags", set()) or ())

    def pool_units(self):
        tags = getattr(self.ai, "bench_group0_tags", set())
        reserved = getattr(self.ai, "bench_combat_tags", set())
        bunker = self._bunker_tags()
        emergency = getattr(self.ai, "bench_emergency_defense_tags", set())
        return [u for u in self.ai.units if u.tag in tags and u.tag not in reserved and u.tag not in bunker
                and u.tag not in emergency
                and u.is_ready and not u.is_structure and not getattr(u, "is_hallucination", False)
                and not _kept_order(u)]

    def home_zone(self):
        natural = getattr(self.zone_manager, "own_natural", None)
        townhall = getattr(natural, "our_townhall", None)
        if (natural is not None and townhall is not None
                and bool(getattr(townhall, "is_ready", False))
                and not bool(getattr(townhall, "is_flying", False))):
            return natural
        return getattr(self.zone_manager, "own_main_zone", None)

    def home_point(self):
        """Completed natural gather point, else own-main side of the ramp."""
        start = self.ai.start_location
        natural = getattr(self.zone_manager, "own_natural", None)
        if natural is not None and self.home_zone() is natural:
            townhall = natural.our_townhall
            point = (getattr(natural, "gather_point", None)
                     or getattr(natural, "center_location", None)
                     or getattr(townhall, "position", None))
            station = stable_ramp_station(self.ai, natural, point)
            if station is not None:
                return station
            pathable = getattr(self.ai, "in_pathing_grid", None)
            if point is not None and (pathable is None or pathable(point)):
                return point
        main = getattr(self.zone_manager, "own_main_zone", None)
        ramp = getattr(main, "ramp", None)
        if ramp is not None:
            station = stable_ramp_station(self.ai, main, start)
            if station is not None:
                return station
            point = ramp.top_center.towards(ramp.bottom_center, -4)
        else:
            center = getattr(getattr(self.ai, "game_info", None), "map_center", None)
            point = start.towards(center, min(8, start.distance_to(center))) if center is not None else start
        pathable = getattr(self.ai, "in_pathing_grid", None)
        return point if pathable is None or pathable(point) else start

    def eligible(self, unit, rally_point=None):
        name = self.adapter.normalize_unit_name(unit.type_id.name)
        spec = get_target(name, race=self.adapter.race_name) if name is not None else None
        return (
            spec is not None and spec.action == "train" and name not in WORKER_UNIT_NAMES
            and name not in self.adapter.home_gather_excluded()
            and available_for_mission(unit, self.roles, getattr(self.ai, "bench_combat_tags", set()))
            and unit.tag not in self._bunker_tags()
            and unit.tag not in getattr(self.ai, "bench_emergency_defense_tags", set())
            and not getattr(unit, "cargo_used", 0)
            and (bool(getattr(unit, "is_idle", False))
                 or _mineral_rally_order(unit, self.ai)
                 or (rally_point is not None and _rally_order(unit, rally_point)))
        )

    def _pack_home_reserves(self, members, point, in_contact):
        """Joining the reserve at its edge need not mean parking on the approach."""
        rules = self._micro_rules
        rules.ramp_returns = {}
        if in_contact:
            rules.approaching_home = set()
            return
        now = self.ai.time
        mobile = [u for u in members if u.type_id in TERRAN_RALLY_UNITS]
        # At the natural, a tank deploying on the incoming edge can be out
        # of range when the infantry screen first makes contact.
        natural = getattr(self.zone_manager, "own_natural", None)
        at_natural = natural is not None and self.home_zone() is natural
        tank_radius = HOME_CENTER_RADIUS if at_natural else HOME_GATHER_RADIUS
        self._approach_since = {
            u.tag: self._approach_since.get(u.tag, now) for u in mobile
            if u.distance_to(point) > (tank_radius if u.type_id == UnitTypeId.SIEGETANK else HOME_GATHER_RADIUS)
        }
        rules.approaching_home = {tag for tag, since in self._approach_since.items()
                                  if now - since < HOME_APPROACH_SECONDS}
        # The rally point may be just across a cliff. Approach via the inside
        # of the main ramp until the tank is back on the station's plateau.
        main = getattr(self.zone_manager, "own_main_zone", None)
        ramp = getattr(main, "ramp", None)
        if ramp is not None and not at_natural:
            for unit in mobile:
                if (unit.type_id == UnitTypeId.SIEGETANK and unit.distance_to(point) <= HOME_DEFEND_RADIUS
                        and not rules.boundary(unit.position)):
                    for depth in (4, 3, 2):
                        entry = ramp.top_center.towards(self.ai.start_location, depth)
                        if rules.boundary(entry) and self.ai.in_pathing_grid(entry):
                            rules.ramp_returns[unit.tag] = entry
                            break
        # After a departure, let one idle infantryman fill a vacant center.
        # Keep deployed defenders in position and avoid shuffling whole ranks.
        if mobile and not any(not u.is_flying and u.distance_to(point) < HOME_CENTER_RADIUS for u in members):
            nearest = min(mobile, key=lambda u: u.distance_to(point))
            if nearest.type_id != UnitTypeId.SIEGETANK and nearest.distance_to(point) <= HOME_GATHER_RADIUS:
                rules.approaching_home.add(nearest.tag)

    async def execute(self):
        point = self.home_point()
        self.ai.bench_group0_home_point = point
        self.ai.bench_group0_home_zone = self.home_zone()
        tags = getattr(self.ai, "bench_group0_tags", None)
        if tags is None:
            tags = set()
            self.ai.bench_group0_tags = tags
        tags.intersection_update(u.tag for u in self.ai.units if u.is_ready)
        tags.difference_update(getattr(self.ai, "bench_combat_tags", set()))
        tags.difference_update(self._bunker_tags())
        tags.difference_update(getattr(self.ai, "bench_emergency_defense_tags", set()))
        rules = getattr(self, "_micro_rules", None)
        station = []
        if getattr(rules, "return_point", None) == point and rules.boundary:
            station = [u for u in self.ai.units if u.tag in tags]
        changed = self._last_point is None or self._last_point.distance_to(point) > 1
        if changed:
            self._previous_rally = self._last_point if self._rallied_tags else None
        # Changing a producer's rally does not retarget units already in transit.
        # A recruit may also spawn with that order before SC2 applies the change.
        retired = set()
        previous = getattr(self.ai, "_units_previous_map", {})
        used = getattr(self.ai, "unit_tags_received_action", ())
        for unit in self.ai.units:
            if unit.tag in tags:
                continue
            if not self.eligible(unit, rally_point=point):
                if (self._previous_rally is None or unit.tag in used
                        or (not changed and unit.tag in previous)):
                    continue
                orders = getattr(unit, "orders", ()) or ()
                if (len(orders) != 1 or not _rally_order(unit, self._previous_rally)
                        or orders[0].ability.id not in {AbilityId.MOVE, AbilityId.MOVE_MOVE}
                        or not self.eligible(unit, rally_point=self._previous_rally)):
                    continue
                retired.add(unit.tag)
            distance = unit.distance_to(point)
            if (distance <= HOME_GATHER_RADIUS
                    or (self._micro_started and visible_combat_enemies(self.ai, unit))
                    or (station and distance <= HOME_GATHER_EDGE and not unit.is_flying
                        and rules.boundary(unit.position)
                        and rules.at_station(unit, group_units=station))):
                tags.add(unit.tag)
        if changed:
            self._approach_since.clear()
            self._rallied_tags.clear()
            self._rally_retry_after.clear()
            self._last_point = point
        production_types = self.adapter.home_production_types()
        producers = [b for b in self.ai.structures
                     if b.type_id in production_types and b.is_ready and not b.is_flying]
        self._rallied_tags.intersection_update(b.tag for b in producers)
        loop = getattr(getattr(self.ai, "state", None), "game_loop", 0)
        self._rally_retry_after = {tag: until for tag, until in self._rally_retry_after.items()
                                   if tag in self._rallied_tags and loop < until}
        for building in producers:
            matches = _observed_rally_matches(building, point)
            if matches:
                self._rallied_tags.add(building.tag)
                self._rally_retry_after.pop(building.tag, None)
                continue
            if building.tag in self._rallied_tags and (
                    matches is None or building.tag in self._rally_retry_after):
                continue
            if _producer_rally_ready(building, self.ai):
                if building(AbilityId.RALLY_BUILDING, point) is not False:
                    self._rallied_tags.add(building.tag)
                    self._rally_retry_after[building.tag] = loop + RALLY_RETRY_LOOPS
        used = set(getattr(self.ai, "unit_tags_received_action", ()) or ())
        for unit in self.ai.units:
            if unit.tag in tags or unit.tag in used or _kept_order(unit):
                continue
            if (unit.tag not in retired and not self.eligible(unit)) or unit.distance_to(point) <= HOME_GATHER_RADIUS:
                continue
            mobile = MOBILE_FORM_ABILITIES.get(unit.type_id)
            if mobile is not None:
                unit(mobile)
            else:
                # New troops can fire during the trip; local contact admits
                # them to combat micro on the next controller update.
                if getattr(unit, "can_attack", True) or unit.type_id == UnitTypeId.CARRIER:
                    unit.attack(point)
                else:
                    unit.move(point)
        if self._micro_started:
            from sc2.units import Units
            from sharpy.managers.core.roles import UnitTask
            from sharpy.interfaces.combat_manager import MoveType
            members = Units(
                [unit for unit in self.pool_units() if unit.tag not in used],
                self.ai,
            )
            if members.exists:
                # Reserved from unrelated auto-defense, but explicitly assignable
                # through group_0. Never register them as outbound mission tags.
                self.roles.set_tasks(UnitTask.Reserved, members)
                enemies = [u for u in self.ai.all_enemy_units
                           if u.distance_to(point) <= HOME_DEFEND_RADIUS
                           and getattr(u, "is_visible", False)
                           and not getattr(u, "is_memory", False)
                           and not getattr(u, "is_snapshot", False)]
                local_enemies = {u.tag: u for member in members
                                 for u in visible_combat_enemies(self.ai, member)}
                local_enemies.update({u.tag: u for u in enemies})
                natural = getattr(self.zone_manager, "own_natural", None)
                townhall = getattr(natural, "our_townhall", None)
                zone = natural if townhall is not None and getattr(townhall,"is_ready",False) and not getattr(townhall,"is_flying",False) else getattr(self.zone_manager,"own_main_zone",None)
                self._micro_rules.hold_position = True
                self._micro_rules.compact_station = True
                self._micro_rules.station_before_deploy = True
                # A detached defender may still fight its local contact. That
                # contact must not become a rally target for troops at home.
                target = min(enemies, key=lambda u: u.distance_to(point)).position if enemies else point
                self._micro_rules.home_defense_radius = HOME_DEFEND_RADIUS
                self._micro_rules.home_scout_hunters = None
                if len(local_enemies) == 1:
                    scout = next(iter(local_enemies.values()))
                    if scout.type_id in {UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE}:
                        from sharpy.plans.tactics.zone_defense import PlanZoneDefense
                        melee = members.of_type({UnitTypeId.ZEALOT, UnitTypeId.ZERGLING})
                        hunters = melee.sorted_by_distance_to(scout)[:PlanZoneDefense.LOCAL_SCOUT_HUNTERS]
                        self._micro_rules.home_scout_hunters = {u.tag for u in hunters}
                self._micro_rules.boundary = lambda p: p.distance_to(point) <= HOME_DEFEND_RADIUS and high_ground_side(self.ai,zone,point,p)
                self._micro_rules.return_point = point
                self.ai.bench_group0_engaged = bool(local_enemies)
                self._pack_home_reserves(members, point, self.ai.bench_group0_engaged)
                if local_enemies and hasattr(self._micro_rules, "prepare_combat"):
                    await self._micro_rules.prepare_combat(members, self.ai)
                for unit in members:
                    self.combat.add_unit(unit)
                self.combat.execute(target, MoveType.Assault, self._micro_rules)
            else:
                self.ai.bench_group0_engaged = False
        return True
