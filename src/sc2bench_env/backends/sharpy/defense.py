"""Automatic base defense with temporary control of home and mission troops."""
from __future__ import annotations

from typing import List, Optional

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sharpy.combat.attack_targets import ground_target_blocked, invalid_target, tag_on_cooldown
from sharpy.combat.move_type import MoveType
from sharpy.managers.core.roles import UnitTask
from sharpy.plans.tactics.zone_defense import PlanZoneDefense

_TANKS = {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}
_INFANTRY = {UnitTypeId.MARINE, UnitTypeId.MARAUDER}
# Melee defenders must close to weapon range. Never park them for spacing.
_FRONT = _INFANTRY | {UnitTypeId.STALKER, UnitTypeId.ADEPT, UnitTypeId.ROACH}
_SUPPORT = _TANKS | {UnitTypeId.IMMORTAL, UnitTypeId.COLOSSUS,
                     UnitTypeId.HYDRALISK, UnitTypeId.RAVAGER, UnitTypeId.LURKERMP, UnitTypeId.LURKERMPBURROWED}
_MAX_ESCORT_WAIT = 3.0  # game seconds; a blocked support unit must not stall a rescue

_MOVEMENT_ORDERS = {
    AbilityId.ATTACK, AbilityId.ATTACK_ATTACK, AbilityId.MOVE, AbilityId.MOVE_MOVE,
    AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD, AbilityId.STOP, AbilityId.STOP_STOP,
}


def _scout_attack(orders, targets, point):
    """SC2 can prepend a live target attack to the original point order."""
    if not orders or orders[0].ability.id not in {AbilityId.ATTACK, AbilityId.ATTACK_ATTACK}:
        return False
    target = orders[0].target
    if isinstance(target, int):
        if target not in targets:
            return False
        if len(orders) == 1:
            return True
        return (len(orders) == 2 and hasattr(orders[1].target, "x")
                and orders[1].ability.id in {AbilityId.MOVE, AbilityId.MOVE_MOVE,
                                             AbilityId.ATTACK, AbilityId.ATTACK_ATTACK})
    return (len(orders) == 1 and hasattr(target, "x")
            and point.distance_to_point2((target.x, target.y)) <= 1)


class PlanZoneDefenseSafe(PlanZoneDefense):
    """Borrow home and mission troops for owned bases, then release them."""

    def __init__(self):
        super().__init__()
        self._wait_since = {}
        self._waited = {}
        self._scout_pursuits = {}
        self._withdraw_posts = {}

    async def start(self, knowledge):
        await super().start(knowledge)
        from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules
        # Unassigned local defenders use the manager's default rules, before
        # joining group_0. They need the same form/spell safety as named groups.
        rules = build_combat_micro_rules()
        await rules.start(knowledge)
        self.combat.default_rules = rules

    async def execute(self):
        command_boundary = len(getattr(self.ai, "actions", ()))
        self.ai.bench_defense_targets = {}
        # Charge only the time spent holding. A brief change in spacing is not progress.
        for key, (start, elapsed, front, rear) in self._wait_since.items():
            self._waited[key] = elapsed + (self.ai.time - start), front, rear
        self._wait_since.clear()
        previous_pursuits, self._scout_pursuits = self._scout_pursuits, {}
        offered, held = self._offer_emergency_defenders()
        try:
            result = await self._execute_zone_defense()
        finally:
            self._settle_emergency_defenders(offered, held, command_boundary)
            if self._waited:
                self._waited = {key: spent for key, spent in self._waited.items()
                                if key[0] in self.defender_tags.get(key[1], ())}
        if previous_pursuits:
            self._release_scout_hunters(previous_pursuits)
        return result

    def _can_support(self, unit, zone):
        post = self._withdraw_posts.get(unit.tag)
        if post is not None and zone.center_location != post:
            return False
        if unit.distance_to(zone.center_location) <= zone.radius * 1.25:
            return True
        # Only idle home reserves at the rally base can answer a distant raid.
        if (unit.tag not in getattr(self.ai, "bench_group0_tags", ())
                or unit.tag in getattr(self.ai, "bench_combat_tags", ())):
            return False
        gather = getattr(self.ai, "bench_home_gather", None)
        home = gather.home_zone() if gather else None
        if home is None or unit.distance_to(home.center_location) > home.radius * 1.25:
            return False
        return not self.defense_required(self._current_enemies(home.known_enemy_units))

    def _recruit_defenders(self, zone, needed):
        return self.roles.get_defenders(needed, zone.center_location,
                                        eligible=lambda unit: self._can_support(unit, zone))

    def _worker_transfer_targets(self, zone):
        allocator = getattr(self.ai, "bench_worker_distribution", None)
        targets = set()
        if allocator is None or not zone.our_workers:
            return targets
        for hall in self.ai.townhalls.ready:
            if not hall.ideal_harvesters:
                continue
            destination = self.zone_manager.zone_for_unit(hall)
            if destination is None or destination is zone:
                continue
            # A nearby mineral line may be safe for its own miners but unsafe
            # for workers crossing from the threatened base.
            if any(allocator._safe_zone(hall, worker) for worker in zone.our_workers):
                targets.update(field.tag for field in destination.mineral_fields)
        return targets

    def _release_lost_zone(self, defenders, zone_tags):
        enemies = [e for e in self.combat_enemies(self.ai.all_enemy_units)
                   if not invalid_target(self.ai, e) and not e.is_hallucination]
        missions = getattr(self.ai, "bench_combat_tags", ())
        zone_tags.clear()
        for unit in defenders:
            if unit.type_id != self.worker_type and any(
                (reach := self.unit_values.real_range(unit, enemy)) > 0
                and unit.distance_to(enemy) <= reach for enemy in enemies
            ):
                # Keep shooting in place without chasing or drawing reinforcements.
                zone_tags.append(unit.tag)
                self.combat.add_unit(unit)
            elif unit.tag in missions:
                self.roles.set_task(UnitTask.Reserved, unit)
            else:
                self.roles.clear_task(unit)
        if zone_tags:
            self.roles.refresh_tags(zone_tags)
            self.combat.execute(defenders.tags_in(set(zone_tags)).center, MoveType.Assault)

    def _dispatch_defenders(self, zone, zone_tags, defense_target):
        if self.combat.tags and zone.is_ours:
            group = self.ai.units.tags_in(set(self.combat.tags))
            raiders = self.combat_enemies(self._current_enemies(zone.known_enemy_units))
            if raiders and all(e.is_flying for e in raiders):
                self._release_ground_screen(group, zone_tags)
            else:
                front = group.of_type(_FRONT)
                support = group.of_type(_SUPPORT)
                if front.of_type(_INFANTRY):
                    self._escort_infantry(zone, zone_tags, defense_target, front, support)
                if front and support:
                    self._pace_front(front, support, zone)
            registry = getattr(self.ai, "zone_registry", None)
            if registry and (zone_id := registry.id_for_center(zone.center_location)):
                self.ai.bench_defense_targets.update(dict.fromkeys(zone_tags, zone_id))
        rules = getattr(self.combat, "default_rules", None)
        if rules is None or not zone.is_ours:
            return super()._dispatch_defenders(zone, zone_tags, defense_target)
        # Only this response shares a destination. Enemy positions can flicker.
        rules.defense_goal = zone.center_location
        try:
            super()._dispatch_defenders(zone, zone_tags, defense_target)
        finally:
            rules.defense_goal = None

    def _release_ground_screen(self, group, zone_tags):
        """Return borrowed ground fighters when only air raiders remain."""
        from sc2bench_env.backends.sharpy.combat_styles import visible_combat_enemies

        borrowed = getattr(self.ai, "bench_emergency_defense_tags", ())
        missions = getattr(self.ai, "bench_combat_tags", ())
        for unit in group.of_type(_FRONT | _SUPPORT):
            if unit.tag not in borrowed or self.unit_values.can_shoot_air(unit):
                continue
            if unit.weapon_cooldown > 0 or any(o.ability.id not in _MOVEMENT_ORDERS for o in unit.orders):
                continue
            if any(not e.is_flying for e in visible_combat_enemies(self.ai, unit, unit_values=self.unit_values)):
                continue
            self.combat.tags.remove(unit.tag)
            zone_tags.remove(unit.tag)
            if unit.tag in missions:
                self.roles.set_task(UnitTask.Reserved, unit)
            else:
                self.roles.clear_task(unit)

    def _escort_infantry(self, zone, zone_tags, target, infantry, tanks):
        """Include nearby home support even when distance-first recruitment filled up on infantry."""
        from sc2bench_env.backends.sharpy.combat_styles import MARCH_STRAGGLER_GAP, visible_combat_enemies

        pressure = sum(self.unit_values.power(enemy)
                       for enemy in self.combat_enemies(zone.assaulting_enemies)
                       if not enemy.is_flying and enemy.is_visible and not enemy.is_memory
                       and not enemy.is_snapshot and not enemy.is_hallucination
                       and self.unit_values.can_shoot_ground(enemy))
        # Already assigned tanks, including those still transforming, count on every tick.
        tank_power = self.unit_values.power_by_type(UnitTypeId.SIEGETANK)
        home = getattr(self.ai, "bench_group0_tags", set()) - set(getattr(self.ai, "bench_combat_tags", ()))
        available = self.roles.units(UnitTask.Idle).of_type(_TANKS).tags_in(home)
        for tank in available.sorted_by_distance_to(target):
            if len(tanks) * tank_power >= pressure:
                break
            if not self._can_support(tank, zone):
                continue
            if infantry.closest_distance_to(tank) > MARCH_STRAGGLER_GAP:
                continue
            if any(not e.is_flying for e in visible_combat_enemies(self.ai, tank, unit_values=self.unit_values)):
                continue
            self.roles.set_task(UnitTask.Defending, tank)
            self.combat.add_unit(tank)
            zone_tags.append(tank.tag)
            tanks.append(tank)

    def _pace_front(self, front, support, zone):
        from sc2bench_env.backends.sharpy.combat_styles import MARCH_MAX_AHEAD, march_formation, visible_combat_enemies
        from sc2bench_env.backends.sharpy.micro import _form_change_pending

        target = zone.center_location
        ahead, _, rear = march_formation([*front, *support], target)
        if not ahead or not any(u.type_id in _SUPPORT for u in rear):
            return
        # Spacing is for a shared ground fight. The raid can change while en route.
        threats = [e for e in self.combat_enemies(zone.known_enemy_units)
                   if not invalid_target(self.ai, e) and not e.is_hallucination
                   and not ground_target_blocked(self.ai, e)]
        if not threats:
            return
        for ally in support:
            if ally.type_id == UnitTypeId.LURKERMP or _form_change_pending(ally):
                continue
            if any((reach := self.unit_values.real_range(ally, enemy)) > 0
                   and ally.distance_to(enemy) <= reach
                   and not tag_on_cooldown(self.ai, ally, enemy) for enemy in threats):
                return
        # A late tail must not hold a front that already has fire support.
        lead = support.closest_distance_to(target)
        zone_id = self.zone_manager.expansion_zones.index(zone)
        waiting = set()
        for unit in ahead:
            if unit.type_id not in _FRONT or unit.tag in self.ai.unit_tags_received_action:
                continue
            # Stalkers and Immortals fight at similar ranges. A Colossus adds reach.
            if unit.type_id == UnitTypeId.STALKER and not support(UnitTypeId.COLOSSUS):
                continue
            distance = unit.distance_to(target)
            if lead - distance <= MARCH_MAX_AHEAD or unit.weapon_cooldown > 0:
                continue
            if visible_combat_enemies(self.ai, unit, unit_values=self.unit_values):
                continue
            if any(order.ability.id not in _MOVEMENT_ORDERS for order in unit.orders):
                continue
            key = (unit.tag, zone_id)
            elapsed, last_front, last_rear = self._waited.get(key, (0, distance, lead))
            # Regroup again only after both ranks have advanced by a body length.
            if min(last_front - distance, last_rear - lead) >= 2 * unit.radius:
                elapsed = 0
            if elapsed >= _MAX_ESCORT_WAIT:
                continue
            self._wait_since[key] = self.ai.time, elapsed, min(last_front, distance), min(last_rear, lead)
            # A stopped front rank can still be pushed ahead by the column.
            if unit.orders and unit.orders[0].ability.id not in {AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD}:
                unit.hold_position()
            waiting.add(unit.tag)
        self.roles.refresh_tags(waiting)
        self.combat.tags[:] = [tag for tag in self.combat.tags if tag not in waiting]

    def _closing_on_tank(self, tank, enemy, distance, reach):
        # Recheck a ground contact that can enter range in the next two
        # controller updates. A stationary or receding target cannot pin us.
        if enemy.is_flying or distance > reach + 2 * enemy.distance_per_step:
            return False
        previous = self.ai._enemy_units_previous_map.get(enemy.tag)
        return previous is None or tank.distance_to(previous.position) > distance

    def _offer_emergency_defenders(self):
        from sc2bench_env.backends.sharpy.gather import _kept_order
        from sc2bench_env.backends.sharpy.micro import _form_change_pending
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

        self._withdraw_posts.clear()
        zones = getattr(getattr(self, "zone_manager", None), "expansion_zones", ())
        main = getattr(getattr(self, "zone_manager", None), "own_main_zone", None)
        threatened = any(
            (getattr(zone, "is_ours", False) or zone is main)
            and any(enemy.is_visible and not enemy.is_memory and not enemy.is_snapshot
                    and not enemy.is_hallucination
                    for enemy in self.combat_enemies(zone.known_enemy_units))
            for zone in zones
        )
        if not threatened:
            return {}, {}
        home = getattr(self.ai, "bench_group0_tags", set())
        missions = set(getattr(self.ai, "bench_combat_tags", ()) or ())
        # Leave a live firefight to mission micro. Sight alone, worker scouts
        # and unarmed buildings must not tie up troops during a base raid.
        hostiles = []
        if missions:
            hostiles = [enemy for enemy in self.combat_enemies(self.ai.all_enemy_units)
                        if not invalid_target(self.ai, enemy)
                        and not enemy.is_hallucination and has_active_weapon(enemy)]
        protected = set(getattr(self.ai, "bench_bunker_tags", ()) or ())
        protected.update(
            command.unit.tag for command in getattr(self.ai, "actions", ())
            if getattr(command, "unit", None) is not None
            and command.ability not in _MOVEMENT_ORDERS
        )
        used = set(getattr(self.ai, "unit_tags_received_action", ()) or ())
        guarding = set()
        for task in getattr(self.ai, "_macro_tasks", ()):
            act = task.get("_act")
            if getattr(act, "style", None) == "defend":
                guarding.update(getattr(act, "_tags", ()))
            if (getattr(act, "phase", None) in {"load", "transit", "unload"}
                    or getattr(act, "retreat_active", False)):
                protected.update(getattr(act, "_tags", ()))
            elif getattr(act, "withdraw_arrival", None) is not None:
                # A completed withdrawal defends its destination only. An
                # overlapping perimeter must not pull it back to the old fight.
                registry = getattr(self.ai, "zone_registry", None)
                post = registry.center_for(act.zone_id) if registry else act._resolve_target()
                if post is None:
                    protected.update(act._tags)
                else:
                    self._withdraw_posts.update(dict.fromkeys(act._tags, post))
            protected.update(getattr(act, "_recalled_tags", ()))
        emergency = getattr(self.ai, "bench_emergency_defense_tags", ())
        offered, held = {}, {}
        for unit in self.ai.units:
            if unit.tag in emergency or unit.tag not in home | missions:
                continue
            role = self.roles.unit_role(unit)
            allowed = {UnitTask.Idle, UnitTask.Moving, UnitTask.Reserved}
            if unit.tag in missions:
                allowed.update({UnitTask.Attacking, UnitTask.Fighting, UnitTask.Defending})
            if role not in allowed:
                continue
            if unit.tag in missions and hostiles and has_active_weapon(unit):
                for enemy in hostiles:
                    reach = self.unit_values.real_range(unit, enemy)
                    if reach <= 0:
                        continue
                    distance = unit.distance_to(enemy)
                    if (distance <= reach or
                            (unit.type_id == UnitTypeId.SIEGETANKSIEGED and unit.tag in guarding
                             and self._closing_on_tank(unit, enemy, distance, reach))):
                        protected.add(unit.tag)
                        break
            if (unit.tag in protected or (unit.tag in used and unit.tag not in missions)
                    or not unit.is_ready or unit.is_structure
                    or getattr(unit, "is_hallucination", False)
                    or getattr(unit, "cargo_used", 0)
                    or _kept_order(unit) or _form_change_pending(unit)):
                if role != UnitTask.Reserved:
                    # The upstream recruiter also sees Attacking/Fighting.
                    # Keep an in-progress cast or transport out of that pool.
                    held[unit.tag] = role
                    self.roles.set_task(UnitTask.Reserved, unit)
                continue
            offered[unit.tag] = role
            if role != UnitTask.Idle:
                # Let the existing role manager choose only the air/ground
                # defenders it needs; do not change global Reserved semantics.
                self.roles.set_task(UnitTask.Idle, unit)
        return offered, held

    def _release_sieged_tank(self, tank):
        from sc2bench_env.backends.sharpy.gather import HOME_GATHER_RADIUS

        # Home micro takes over immediately. Avoid packing up between waves
        # when the tank is already at the station it will defend.
        gather = getattr(self.ai, "bench_home_gather", None)
        if (gather is not None and tank.tag in getattr(self.ai, "bench_emergency_defense_tags", ())
                and tank.tag not in getattr(self.ai, "bench_combat_tags", ())
                and tank.distance_to(gather.home_point()) <= HOME_GATHER_RADIUS):
            return
        # The original defend order resumes here and can keep firing in place.
        if tank.tag in getattr(self.ai, "bench_combat_tags", ()):
            for task in self.ai._macro_tasks:
                act = task.get("_act")
                if (task.get("_disabled") or task.get("_act_done") or task.get("withdrawing")
                        or getattr(act, "style", None) != "defend" or tank.tag not in act._tags):
                    continue
                rules = getattr(act, "_micro_rules", None)
                if (rules and rules.hold_position and rules.boundary and rules.boundary(tank.position)
                        and rules.at_station(tank)):
                    return
        super()._release_sieged_tank(tank)

    def _settle_emergency_defenders(self, offered, held, command_boundary=0):
        home = getattr(self.ai, "bench_group0_tags", None)
        if home is None:
            home = self.ai.bench_group0_tags = set()
        emergency = getattr(self.ai, "bench_emergency_defense_tags", None)
        if emergency is None:
            emergency = self.ai.bench_emergency_defense_tags = set()
        units = {unit.tag: unit for unit in self.ai.units}
        missions = set(getattr(self.ai, "bench_combat_tags", ()) or ())
        protected = set(getattr(self.ai, "bench_bunker_tags", ()) or ())
        for tag, previous_role in held.items():
            unit = units.get(tag)
            if unit is not None and self.roles.unit_role(unit) == UnitTask.Reserved:
                self.roles.set_task(previous_role, unit)
        for tag, previous_role in offered.items():
            unit = units.get(tag)
            if unit is None or tag in protected:
                continue
            role = self.roles.unit_role(unit)
            if role == UnitTask.Defending:
                # Home gathering must not reclaim these troops on its turn.
                home.discard(tag)
                emergency.add(tag)
            elif role == UnitTask.Idle and previous_role != UnitTask.Idle:
                self.roles.set_task(previous_role, unit)

        actions = getattr(self.ai, "actions", None)
        if actions is not None:
            newly_borrowed = set(offered) & emergency
            # The mission ran earlier this frame. Submit only the new defense
            # order for borrowed troops, while preserving everyone else's queue.
            actions[:] = [command for index, command in enumerate(actions)
                          if not (index < command_boundary
                                  and getattr(getattr(command, "unit", None), "tag", None) in newly_borrowed
                                  and command.ability in _MOVEMENT_ORDERS)]

        for tag in tuple(emergency):
            unit = units.get(tag)
            if unit is None or tag in protected:
                emergency.discard(tag)
                continue
            role = self.roles.unit_role(unit)
            if role == UnitTask.Defending:
                home.discard(tag)
                continue
            emergency.discard(tag)
            if role == UnitTask.Idle and tag not in missions:
                # ZoneDefense releases cleared defenders as Idle. Returning
                # their home membership also handles a stale attack order.
                home.add(tag)
                self.roles.set_task(UnitTask.Reserved, unit)

    async def _execute_zone_defense(self):
        from sc2bench_env.backends.sharpy.combat_styles import visible_combat_enemies

        pending = {cast['caster']: cast for task in getattr(self.ai, '_macro_tasks', ())
                   if task.get('action') in {'inject_larva', 'spawn_creep_tumor'}
                   for cast in [getattr(task.get('_act'), '_pending_cast', None)] if cast}
        if not pending:
            return await super().execute()
        held = []
        for unit in self.ai.units:
            if unit.type_id != UnitTypeId.QUEEN or unit.tag not in pending:
                continue
            role = self.roles.unit_role(unit)
            if role not in {UnitTask.Idle, UnitTask.Moving}:
                continue
            nearby = [ally for ally in self.ai.units if ally.tag != unit.tag and unit.distance_to(ally) <= 7]
            contact = visible_combat_enemies(self.ai, unit, nearby, unit_values=self.unit_values)
            threatened = any(enemy.is_visible and not enemy.is_memory and not enemy.is_snapshot
                and self.unit_values.real_range(enemy, unit) >= unit.distance_to(enemy)
                for enemy in self.ai.all_enemy_units)
            if not contact and not threatened:
                self.roles.set_task(UnitTask.Reserved, unit)
                held.append((unit, role))
        try:
            return await super().execute()
        finally:
            for unit, role in held:
                if self.roles.unit_role(unit) == UnitTask.Reserved:
                    self.roles.set_task(role, unit)

    def _mission_reserved_tags(self) -> set:
        return (set(getattr(self.ai, "bench_combat_tags", None) or ())
                | set(getattr(self.ai, "bench_group0_tags", None) or ())
                | set(getattr(self.ai, "bench_bunker_tags", None) or ()))

    def _pick_local_scout_hunters(
        self,
        zone,
        scout_position,
        prefer_tags: Optional[List[int]] = None,
    ):
        hunters = super()._pick_local_scout_hunters(zone, scout_position, prefer_tags)
        hunters = hunters.tags_not_in(self._mission_reserved_tags())
        if hunters:
            scouts = self.worker_enemies(self._current_enemies(zone.known_enemy_units))
            targets = scouts.tags
            for unit in hunters:
                self._scout_pursuits[unit.tag] = (targets, scout_position)
        return hunters

    def _release_scout_hunters(self, previous):
        """Clearing a Sharpy role leaves SC2's native attack order running."""
        from sc2bench_env.backends.sharpy.combat_styles import visible_combat_enemies

        gather = getattr(self.ai, "bench_home_gather", None)
        released = previous.keys() - self._scout_pursuits.keys()
        if not released or gather is None:
            return
        released.difference_update(self._mission_reserved_tags())
        released.difference_update(getattr(self.ai, "unit_tags_received_action", ()))
        for unit in self.ai.units.tags_in(released):
            targets, point = previous[unit.tag]
            if self.roles.unit_role(unit) != UnitTask.Idle or not _scout_attack(unit.orders, targets, point):
                continue

            # Let an ongoing fight finish before returning to normal home gathering.
            nearby = visible_combat_enemies(self.ai, unit, unit_values=self.unit_values)
            if any(enemy.tag not in targets or unit.distance_to(enemy) <= max(
                    self.unit_values.real_range(unit, enemy),
                    self.unit_values.real_range(enemy, unit)) for enemy in nearby):
                self._scout_pursuits[unit.tag] = previous[unit.tag]
                continue
            unit.move(gather.home_point())
