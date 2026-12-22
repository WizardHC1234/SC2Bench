"""Automatic base defense with temporary control of home and mission troops."""
from __future__ import annotations

from typing import List, Optional

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sharpy.combat.attack_targets import invalid_target
from sharpy.combat.move_type import MoveType
from sharpy.managers.core.roles import UnitTask
from sharpy.plans.tactics.zone_defense import PlanZoneDefense

_TANKS = {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}
_INFANTRY = {UnitTypeId.MARINE, UnitTypeId.MARAUDER}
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
        self._emergency_defender_tags = set()
        self._wait_since = {}
        self._scout_pursuits = {}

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
        self._ahead_this_tick = set()
        previous_pursuits, self._scout_pursuits = self._scout_pursuits, {}
        offered, held = self._offer_emergency_defenders()
        try:
            result = await self._execute_zone_defense()
        finally:
            self._settle_emergency_defenders(offered, held, command_boundary)
            self._wait_since = {tag: start for tag, start in self._wait_since.items()
                                if tag in self._ahead_this_tick}
        if previous_pursuits:
            self._release_scout_hunters(previous_pursuits)
        return result

    def _dispatch_defenders(self, zone, zone_tags, defense_target):
        if self.combat.tags and zone.is_ours:
            group = self.ai.units.tags_in(set(self.combat.tags))
            infantry = group.of_type(_INFANTRY)
            if infantry:
                self._escort_infantry(zone, zone_tags, defense_target, infantry, group.of_type(_TANKS))
            # A borrowed expedition can still be in contact at the enemy base.
            # Move it out of that fight before applying local defense micro.
            missions = getattr(self.ai, "bench_combat_tags", set())
            leash = zone.radius * 1.25
            returning = {u.tag for u in group if u.tag in missions
                         and u.distance_to(zone.center_location) > leash
                         and u.distance_to(defense_target) > leash}
            if returning:
                tags = self.combat.tags
                local = [tag for tag in tags if tag not in returning]
                tags[:] = [tag for tag in tags if tag in returning]
                if tags:
                    self.roles.refresh_tags(tags)
                    self.combat.execute(defense_target, MoveType.PanicRetreat)
                tags[:] = local
                if not local:
                    return
        super()._dispatch_defenders(zone, zone_tags, defense_target)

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
            if infantry.closest_distance_to(tank) > MARCH_STRAGGLER_GAP:
                continue
            if any(not e.is_flying for e in visible_combat_enemies(self.ai, tank, unit_values=self.unit_values)):
                continue
            self.roles.set_task(UnitTask.Defending, tank)
            self.combat.add_unit(tank)
            zone_tags.append(tank.tag)
            tanks.append(tank)

        if tanks:
            # The closest enemy may switch every frame or disappear into fog.
            # Measure progress toward the same base throughout the approach.
            self._pace_infantry(infantry, tanks, zone.center_location)

    def _pace_infantry(self, infantry, tanks, target):
        from sc2bench_env.backends.sharpy.combat_styles import march_formation, visible_combat_enemies

        # Use the attack march spacing, but never send a defender back from a fight.
        ahead, _, rear = march_formation([*infantry, *tanks], target)
        if not ahead or not any(u.type_id in _TANKS for u in rear):
            return
        waiting = set()
        for unit in ahead:
            if unit.type_id not in _INFANTRY or unit.tag in self.ai.unit_tags_received_action:
                continue
            if visible_combat_enemies(self.ai, unit, unit_values=self.unit_values):
                continue
            if any(order.ability.id not in _MOVEMENT_ORDERS for order in unit.orders):
                continue
            self._ahead_this_tick.add(unit.tag)
            start = self._wait_since.setdefault(unit.tag, self.ai.time)
            if self.ai.time - start >= _MAX_ESCORT_WAIT:
                continue
            # A stopped front rank can still be pushed ahead by the column.
            if unit.orders and unit.orders[0].ability.id not in {AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD}:
                unit.hold_position()
            waiting.add(unit.tag)
        self.roles.refresh_tags(waiting)
        self.combat.tags[:] = [tag for tag in self.combat.tags if tag not in waiting]

    def _offer_emergency_defenders(self):
        from sc2bench_env.backends.sharpy.gather import _kept_order
        from sc2bench_env.backends.sharpy.micro import _form_change_pending
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon, own_range_bonus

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
        for task in getattr(self.ai, "_macro_tasks", ()):
            act = task.get("_act")
            if getattr(act, "phase", None) in {"load", "transit", "unload"}:
                protected.update(getattr(act, "_tags", ()))
            protected.update(getattr(act, "_recalled_tags", ()))
        offered, held = {}, {}
        for unit in self.ai.units:
            if unit.tag in self._emergency_defender_tags or unit.tag not in home | missions:
                continue
            role = self.roles.unit_role(unit)
            allowed = {UnitTask.Idle, UnitTask.Moving, UnitTask.Reserved}
            if unit.tag in missions:
                allowed.update({UnitTask.Attacking, UnitTask.Fighting, UnitTask.Defending})
            if role not in allowed:
                continue
            if unit.tag in missions and hostiles and has_active_weapon(unit):
                bonus = own_range_bonus(unit, getattr(self.ai.state, "upgrades", ()))
                for enemy in hostiles:
                    reach = self.unit_values.real_range(unit, enemy)
                    if reach > 0 and unit.distance_to(enemy) <= reach + bonus:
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
                self._emergency_defender_tags.add(tag)
                emergency.add(tag)
            elif role == UnitTask.Idle and previous_role != UnitTask.Idle:
                self.roles.set_task(previous_role, unit)

        actions = getattr(self.ai, "actions", None)
        if actions is not None:
            newly_borrowed = set(offered) & self._emergency_defender_tags
            # The mission ran earlier this frame. Submit only the new defense
            # order for borrowed troops, while preserving everyone else's queue.
            actions[:] = [command for index, command in enumerate(actions)
                          if not (index < command_boundary
                                  and getattr(getattr(command, "unit", None), "tag", None) in newly_borrowed
                                  and command.ability in _MOVEMENT_ORDERS)]

        for tag in tuple(self._emergency_defender_tags):
            unit = units.get(tag)
            if unit is None or tag in protected:
                self._emergency_defender_tags.discard(tag)
                emergency.discard(tag)
                continue
            role = self.roles.unit_role(unit)
            if role == UnitTask.Defending:
                home.discard(tag)
                continue
            self._emergency_defender_tags.discard(tag)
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
        from sc2bench_env.backends.sharpy.weapon_facts import own_range_bonus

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
            bonus = own_range_bonus(unit, getattr(self.ai.state, "upgrades", ()))
            if any(enemy.tag not in targets or unit.distance_to(enemy) <= max(
                    self.unit_values.real_range(unit, enemy) + bonus,
                    self.unit_values.real_range(enemy, unit)) for enemy in nearby):
                self._scout_pursuits[unit.tag] = previous[unit.tag]
                continue
            unit.move(gather.home_point())
