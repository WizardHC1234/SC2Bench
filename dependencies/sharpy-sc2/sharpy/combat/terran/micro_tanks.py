from typing import Optional, Dict

from sharpy.combat import Action, MoveType, GenericMicro, NoAction
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.ability_id import AbilityId
from sc2.position import Point2
from sc2.unit import Unit


class SiegingStatus:
    def __init__(self, tank: Unit):
        self.requested_time = 0
        self.status = 0
        self.requested_status: Optional[AbilityId] = None
        self.delay = (tank.tag % 10) * 0.4
        self.shot_wait_until = 0.0
        self.cover_until = 0.0
        self.empty_site = None
        self.empty_time = 0.0
        self.empty_during_clear = False
        self.confirm_contact = False
        self.contact_since = None

    def repeated_empty_deployment(self, tank, now, order, enemies, *, worker_contact=False, clearing=False):
        """Break transform loops when contact vanishes during deployment."""
        fired_deployed = tank.type_id == UnitTypeId.SIEGETANKSIEGED and tank.weapon_cooldown > 0
        if (self.empty_site is not None and
                (fired_deployed or clearing != self.empty_during_clear or now - self.empty_time >= 12
                 or (not worker_contact and tank.distance_to(self.empty_site) >= 2))):
            self.empty_site = None
            self.confirm_contact = False
        if (tank.type_id == UnitTypeId.SIEGETANKSIEGED and not enemies.exists
                and self.requested_status == AbilityId.SIEGEMODE_SIEGEMODE
                and order == AbilityId.UNSIEGE_UNSIEGE and tank.weapon_cooldown <= 0):
            # In clear mode only passing workers get the retry guard. Never
            # delay a fresh fight or carry a search miss into the next attack.
            self.confirm_contact = not clearing and self.empty_site is not None
            self.empty_during_clear = clearing
            self.empty_site = tank.position
            self.empty_time = now
        # Moving into gun range of passing workers should not restart an empty siege.
        if self.empty_site is not None and worker_contact:
            self.contact_since = None
            return True
        if not self.confirm_contact or order != AbilityId.SIEGEMODE_SIEGEMODE:
            self.contact_since = None
            return False
        if self.contact_since is None:
            self.contact_since = now
        if now - self.contact_since < 1 and all(getattr(e, "movement_speed", 0) > 0 for e in enemies):
            return True
        self.confirm_contact = False
        self.empty_site = None
        return False

    def clear_order(self):
        self.requested_status = None
        self.requested_time = 0
        self.shot_wait_until = 0.0

    def relay_order(
        self,
        tank: Unit,
        order: AbilityId,
        time: float,
        *,
        immediate: bool = False,
    ) -> Optional[Action]:
        if order is None:
            self.clear_order()
            return None

        if self.requested_status == order:
            delay = 0.0 if immediate else self.delay
            if not immediate and order == AbilityId.SIEGEMODE_SIEGEMODE:
                delay = delay * 0.25

            if time > self.requested_time + delay:
                return Action(None, False, self.requested_status)
        else:
            self.requested_status = order
            self.requested_time = time
            if immediate:
                return Action(None, False, self.requested_status)
        return None


class MicroTanks(GenericMicro):
    """Siege Tank micro.

    Siege / unsiege is decided from enemies near *this tank*, not the whole
    combat group's wide ``enemies_near_by`` radius (which grows with army size
    and can leave tanks sieged far from any real fight).
    """

    LOCAL_SIEGE_MIN = 5.0
    LOCAL_SIEGE_MAX = 13.0
    LOCAL_UNSIEGE = 14.0
    MOVE_UNSIEGE = 17.0
    SND_UNSIEGE = 23.0

    def __init__(self):
        super().__init__()
        self.siege_status: Dict[int, SiegingStatus] = {}

    def get_siege_status(self, tank: Unit) -> SiegingStatus:
        status = self.siege_status.get(tank.tag)
        if status is None:
            status = SiegingStatus(tank)
            self.siege_status[tank.tag] = status
        return status

    def _local_ground_enemies(self, unit: Unit):
        # A target near this tank may lie outside the type-group center query.
        nearby = self.cache.enemy_in_range(
            unit.position, self.LOCAL_UNSIEGE + 1.0
        ).not_flying.visible.filter(self.is_target)
        if not nearby.exists:
            return nearby
        # Per-tank radius so a distant unit near the army center cannot keep
        # every tank sieged (or trigger "Must target unit" attack spam).
        return nearby.closer_than(self.LOCAL_UNSIEGE + 1.0, unit)

    def _has_mobile_weapon_contact(self, unit: Unit, local_enemies) -> bool:
        """Keep the mobile gun available during a close exchange of fire."""
        for enemy in local_enemies:
            if (getattr(enemy, "movement_speed", 0) <= 0
                    or not getattr(enemy, "can_attack", False)
                    or not self.unit_values.can_shoot_ground(enemy)):
                continue
            distance = unit.distance_to(enemy)
            if (distance <= self.unit_values.real_range(unit, enemy)
                    and distance <= self.unit_values.real_range(enemy, unit)):
                # Only current, mutual weapon reach blocks a new transform.
                # Long-range siege fire still needs our own siege deployment.
                return True
        return False

    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        if any(getattr(getattr(order, "ability", None), "id", None) in {
                AbilityId.SIEGEMODE_SIEGEMODE, AbilityId.UNSIEGE_UNSIEGE}
                for order in getattr(unit, "orders", ()) or ()):
            return NoAction()
        local_enemies = self._local_ground_enemies(unit)
        siege_mode: Optional[AbilityId] = None
        force_immediate_unsiege = False

        if self.move_type in {MoveType.PanicRetreat, MoveType.DefensiveRetreat}:
            if unit.type_id == UnitTypeId.SIEGETANKSIEGED:
                siege_mode = AbilityId.UNSIEGE_UNSIEGE
                force_immediate_unsiege = not local_enemies.exists
        else:
            if local_enemies.exists:
                distance = local_enemies.closest_distance_to(unit)
            else:
                distance = 100.0

            unsiege_threshold = self.MOVE_UNSIEGE
            if self.move_type == MoveType.SearchAndDestroy:
                unsiege_threshold = self.SND_UNSIEGE

            # Only siege when a visible ground enemy is in the tank's own
            # effective siege band — never from empty-field / army-center noise.
            if (
                unit.type_id == UnitTypeId.SIEGETANK
                and local_enemies.exists
                and self.LOCAL_SIEGE_MIN < distance < self.LOCAL_SIEGE_MAX
                and not self._has_mobile_weapon_contact(unit, local_enemies)
            ):
                if (
                    len(self.zone_manager.expansion_zones) > 0
                    and unit.distance_to(
                        self.zone_manager.expansion_zones[0].ramp.bottom_center
                    )
                    > 7
                ):
                    siege_mode = AbilityId.SIEGEMODE_SIEGEMODE

            if unit.type_id == UnitTypeId.SIEGETANKSIEGED:
                if not local_enemies.exists:
                    # Empty field: always unsiege so army control can move again.
                    siege_mode = AbilityId.UNSIEGE_UNSIEGE
                    force_immediate_unsiege = True
                elif distance > unsiege_threshold:
                    siege_mode = AbilityId.UNSIEGE_UNSIEGE
                elif self.move_type in {
                    MoveType.Push,
                    MoveType.Assault,
                    MoveType.Harass,
                    MoveType.ReGroup,
                }:
                    # Follow the group when the fight is no longer local.
                    if distance > self.LOCAL_UNSIEGE:
                        siege_mode = AbilityId.UNSIEGE_UNSIEGE

        status = self.get_siege_status(unit)
        rules = getattr(self, "rules", None)
        attacking = self.move_type == MoveType.Assault and getattr(rules, "immediate_attack_siege", False)
        defending = self.move_type == MoveType.Assault and getattr(rules, "defense_goal", None) is not None
        if defending and unit.type_id == UnitTypeId.SIEGETANKSIEGED:
            if local_enemies.exists and distance <= self.LOCAL_UNSIEGE:
                # Stagger departures only for guns that had local contact.
                status.cover_until = self.ai.time + 1.25 + status.delay * .5
            elif siege_mode == AbilityId.UNSIEGE_UNSIEGE and (
                    unit.weapon_cooldown > 0 or self.ai.time < status.cover_until):
                return NoAction()
        else:
            status.cover_until = 0.0
        immediate_siege = attacking and siege_mode == AbilityId.SIEGEMODE_SIEGEMODE
        # The front line can briefly lose vision just as deployment completes.
        # Allow one bounded wait for the first shot while nearby allies fire.
        if ((attacking or defending) and force_immediate_unsiege and status.requested_status == AbilityId.SIEGEMODE_SIEGEMODE
                and unit.weapon_cooldown <= 0):
            if not status.shot_wait_until and any(
                    not ally.is_flying and ally.weapon_cooldown > 0
                    and unit.distance_to(ally) <= self.LOCAL_SIEGE_MAX
                    for ally in getattr(rules, "mission_units", ())):
                status.shot_wait_until = self.ai.time + 1.25
            if self.ai.time < status.shot_wait_until:
                return NoAction()
        status.shot_wait_until = 0.0
        clearing = self.move_type == MoveType.Assault and getattr(rules, "clearing_objectives", False)
        worker_contact = ((attacking or clearing) and not defending and siege_mode == AbilityId.SIEGEMODE_SIEGEMODE
                          and all(e.type_id in self.unit_values.worker_types for e in local_enemies))
        if clearing and worker_contact:
            # Enemy orders aren't observable. Require actual movement by every
            # worker, preserving deployment against stationary or new contacts.
            previous = getattr(self.ai, "_enemy_units_previous_map", {})
            worker_contact = all(e.tag in previous and e.distance_to(previous[e.tag].position) > e.radius
                                 and e.weapon_cooldown <= 0 for e in local_enemies)
        if (attacking or defending or clearing) and status.repeated_empty_deployment(
                unit, self.ai.time, siege_mode, local_enemies, worker_contact=worker_contact, clearing=clearing):
            status.clear_order()
            return super().unit_solve_combat(unit, current_command)
        order = status.relay_order(
            unit,
            siege_mode,
            self.ai.time,
            immediate=force_immediate_unsiege or immediate_siege,
        )
        if order:
            return order

        if unit.type_id == UnitTypeId.SIEGETANKSIEGED:
            # While still sieged, never re-issue attack commands that need a
            # live unit target (causes "Must target unit" spam and stalls).
            if not local_enemies.exists:
                return NoAction()
            if current_command is not None and current_command.is_attack:
                target = current_command.target
                if target is None:
                    return NoAction()
                if isinstance(target, Point2):
                    return NoAction()
                if isinstance(target, Unit):
                    if target.is_flying:
                        return NoAction()
                    try:
                        if unit.distance_to(target) > self.LOCAL_UNSIEGE + 2:
                            return NoAction()
                    except Exception:
                        return NoAction()
                    return current_command
                return NoAction()
            return NoAction()

        return super().unit_solve_combat(unit, current_command)
