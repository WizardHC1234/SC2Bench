"""Platform-owned combat micro extensions used by combat missions.

Sharpy supplies the general combat behavior. These handlers add missing form
control and support behavior while mission boundaries remain platform-owned.
"""
from __future__ import annotations

from math import cos, sin, tau

from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from sharpy.combat import Action, GenericMicro, MicroRules, MicroStep
from sharpy.combat.action import NoAction
from sharpy.combat.move_type import MoveType
from sharpy.combat.terran import MicroTanks
from sharpy.combat.zerg import MicroLurkers

from sc2bench_env.backends.sharpy.combat_styles import at_defend_station, DEFEND_DEPLOY_RADIUS, visible_combat_enemies
from sc2bench_env.backends.sharpy.combat_actions import NativeChannelNoAction, SafetyRetreatAction
from sc2bench_env.backends.sharpy.passage import can_yield_station

_HOLD_ORDERS = {AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD, AbilityId.HOLDPOSITION_BATTLECRUISER}
_ZERG_LINE = {UnitTypeId.ROACH, UnitTypeId.HYDRALISK}
# On the benchmark build the warning disappears about 17 loops before impact.
_BILE_IMPACT_LOOPS = 49


class MicroBanshee(GenericMicro):
    """Cloak when energy allows; decloak before energy collapses."""

    CLOAK_ON_ENERGY = 50.0
    CLOAK_OFF_ENERGY = 15.0

    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        if unit.type_id != UnitTypeId.BANSHEE:
            return super().unit_solve_combat(unit, current_command)

        cloaked = bool(getattr(unit, "is_cloaked", False))
        energy = float(getattr(unit, "energy", 0.0) or 0.0)

        if cloaked and energy <= self.CLOAK_OFF_ENERGY:
            if (self.cd_manager.is_ready(unit.tag, AbilityId.BEHAVIOR_CLOAKOFF_BANSHEE)
                    or self.cd_manager.is_ready(unit.tag, AbilityId.BEHAVIOR_CLOAKOFF)):
                return Action(None, False, AbilityId.BEHAVIOR_CLOAKOFF_BANSHEE)

        if (not cloaked) and energy >= self.CLOAK_ON_ENERGY:
            # A failed cast would overwrite movement every frame. Check cached
            # availability (including research) before issuing the ability.
            if (self.cd_manager.is_ready(unit.tag, AbilityId.BEHAVIOR_CLOAKON_BANSHEE)
                    or self.cd_manager.is_ready(unit.tag, AbilityId.BEHAVIOR_CLOAKON)):
                return Action(None, False, AbilityId.BEHAVIOR_CLOAKON_BANSHEE)

        return super().unit_solve_combat(unit, current_command)


class MicroMedivacsSupport(MicroStep):
    """Heal concrete bio targets and escort ground; no Point2 'attack' heal spam."""

    HEAL_ENERGY_FLOOR = 5
    HEAL_RANGE = 4.0
    ESCORT_OFFSET = 2.5

    def group_solve_combat(self, units: Units, current_command: Action) -> Action:
        return current_command

    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        if self.move_type in {MoveType.DefensiveRetreat, MoveType.PanicRetreat}:
            # Boost away from anti-air. Healing would walk back into that fire.
            threats = [
                enemy for enemy in getattr(self, "enemies_near_by", ()) or ()
                if getattr(enemy, "can_attack_air", False) and enemy.distance_to(unit) <= 10
            ]
            ability = AbilityId.EFFECT_MEDIVACIGNITEAFTERBURNERS
            if threats and self.cd_manager.is_ready(unit.tag, ability):
                return Action(None, False, ability)
            return Action(current_command.position if current_command.position is not None else self.original_target, False)
        healable = self._healing_targets(unit) if unit.energy >= self.HEAL_ENERGY_FLOOR else None
        if healable:
            frame = getattr(getattr(self.ai, "state", None), "game_loop", self.ai.time)
            claims = getattr(self.ai, "_bench_medivac_patients", None)
            if claims is None or claims[0] != frame:
                claims = self.ai._bench_medivac_patients = (frame, {})
            claims = claims[1]
            patients = {patient.tag: patient for patient in healable}
            own_target = self._patient_tag(self._healing_target(unit))
            if own_target in patients:
                claims[unit.tag] = own_target
                return NoAction()
            if claims.get(unit.tag) in patients:
                return NoAction()
            occupied = {target for caster, target in claims.items()
                        if caster != unit.tag and isinstance(target, int)}
            for other in getattr(self.ai, "units", ()):
                if other.type_id == UnitTypeId.MEDIVAC and other.tag != unit.tag:
                    other_target = self._patient_tag(self._healing_target(other))
                    if other_target is not None:
                        occupied.add(other_target)
            available = healable.filter(lambda patient: patient.tag not in occupied)
            if available:
                patient = available.closest_to(unit)
                claims[unit.tag] = patient.tag
                return Action(patient, False, AbilityId.MEDIVACHEAL_HEAL)

        ramp = getattr(getattr(self, "rules", None), "ramp_cover", None)
        if ramp and unit.tag in ramp.aircraft:
            return Action(ramp.aircraft[unit.tag], False)
        escort = self._escort_point(unit, current_command)
        if self.enemies_near_by:
            safe = self.pather.find_weak_influence_air(escort, 8)
            ground = self._escort_ground(unit)
            target = current_command.position
            if (not ground or target is None
                    or self._behind_ground(safe, ground.center, target)):
                escort = safe
        return Action(escort, False)

    def _heal_in_range(self, unit: Unit, patient: Unit) -> bool:
        abilities = getattr(getattr(self.ai, "_game_data", None), "abilities", {})
        ability = abilities.get(AbilityId.MEDIVACHEAL_HEAL.value)
        reach = float(getattr(getattr(ability, "_proto", None), "cast_range", 0) or self.HEAL_RANGE)
        reach += float(getattr(unit, "radius", 0)) + float(getattr(patient, "radius", 0))
        return unit.distance_to(patient) <= reach

    def _healing_targets(self, unit: Unit) -> Units:
        ground = self._escort_ground(unit)
        targets = ground.filter(lambda p: self._is_healable(p) and self._heal_in_range(unit, p))
        if not at_defend_station(self, unit) or self.enemies_near_by:
            return targets
        rules = self.rules
        if rules.home_defense_radius and getattr(self.ai, "bench_group0_engaged", False):
            return targets

        # Heal walks the caster into range. Only approach settled defenders
        # from this mission, even when Sharpy split them into subgroups.
        mission = {peer.tag for peer in rules.mission_units}
        covered = targets.tags
        for patient in self.ai.units:
            if (patient.tag in covered or patient.type_id == UnitTypeId.SCV
                    or not self._is_healable(patient) or not rules._stationary(patient)):
                continue
            if (patient.distance_to(rules.return_point) > DEFEND_DEPLOY_RADIUS + self.HEAL_RANGE
                    or unit.distance_to(patient) > 2 * DEFEND_DEPLOY_RADIUS
                    or not rules.boundary(patient.position)):
                continue
            if patient.tag not in mission and not self._heal_in_range(unit, patient):
                continue
            if not visible_combat_enemies(self.ai, patient, unit_values=getattr(self, "unit_values", None)):
                targets.append(patient)
        return targets

    def _escort_ground(self, unit: Unit) -> Units:
        ground = self.group.ground_units
        if ground:
            return ground
        # Sharpy may split faster aircraft away from their ground subgroup.
        # Only peers in this execute call's mission may reconnect the escort;
        # the global army can contain unrelated defenders and reinforcements.
        rules = getattr(self, "rules", None)
        ground = Units([peer for peer in getattr(rules, "mission_units", ())
                        if not peer.is_flying and not getattr(peer, "is_structure", False)
                        and getattr(peer, "health", 1) > 0], self.ai)
        if not ground:
            return ground
        nearest = ground.closest_to(unit)
        radius = float(getattr(rules, "own_group_distance", 7))
        return ground.filter(lambda peer: peer.distance_to(nearest) <= radius)

    @staticmethod
    def _behind_ground(point: Point2, anchor: Point2, target: Point2) -> bool:
        return sum((point[i] - anchor[i]) * (target[i] - anchor[i]) for i in (0, 1)) <= 0

    @staticmethod
    def _healing_target(unit):
        return next((order.target for order in getattr(unit, "orders", ())
                     if "HEAL" in str(getattr(getattr(order, "ability", None), "id", "")).upper()), None)

    @staticmethod
    def _patient_tag(target):
        """Heal orders may target a unit tag or a map point. Only a tag is a patient."""
        if type(target) is int:
            return target
        tag = getattr(target, "tag", None)
        if type(tag) is int:
            return tag
        return None

    @staticmethod
    def _is_healable(target: Unit) -> bool:
        return (
            target.health_percentage < 1
            and not target.is_flying
            and (target.is_biological or target.type_id == UnitTypeId.HELLIONTANK)
        )

    def _escort_point(self, unit: Unit, current_command: Action) -> Point2:
        ground = self._escort_ground(unit)
        if ground:
            anchor = ground.center
        elif (getattr(getattr(self, "rules", None), "support_scope_implicit", False)
              or getattr(getattr(self, "rules", None), "support_ground_expected", False)):
            # Automatic defense is not a transport/scouting order. With no
            # ground peers left, do not send a lone healer to the enemy center.
            return unit.position
        else:
            # Air and ground can be split into different combat groups. Do not
            # abandon this mission to escort unrelated troops from all_own.
            if current_command.position is not None:
                anchor = current_command.position
            else:
                anchor = unit.position

        target = current_command.position
        if target is not None and anchor.distance_to(target) > 0.1:
            anchor = anchor.towards(target, -self.ESCORT_OFFSET)

        x_offset = (unit.tag % 5 - 2) * 0.55
        y_offset = (unit.tag % 7 - 3) * 0.45
        return anchor + Point2((x_offset, y_offset))


class MicroDefendTanks(MicroTanks):
    """Deploy at a reached defend station and remain deployed there."""

    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        if _tank_transform_pending(unit):
            return NoAction()
        # A group withdrawal already commits the gun to leaving. The
        # stagger used to preserve fire during local repositioning can
        # otherwise consume the entire retreat window.
        if (unit.type_id == UnitTypeId.SIEGETANKSIEGED
                and self.move_type == MoveType.DefensiveRetreat
                and getattr(self.rules, "withdrawing", False)):
            return self.get_siege_status(unit).relay_order(
                unit, AbilityId.UNSIEGE_UNSIEGE, self.ai.time, immediate=True) or NoAction()
        local = self._local_ground_enemies(unit)
        if (unit.type_id == UnitTypeId.SIEGETANK and local.exists
                and (local.closest_distance_to(unit) <= self.LOCAL_SIEGE_MIN
                     or self._has_mobile_weapon_contact(unit, local))):
            return super().unit_solve_combat(unit, current_command)
        if at_defend_station(self, unit) or (not local.exists and self._behind_defenders(unit)):
            status = self.get_siege_status(unit)
            if unit.type_id == UnitTypeId.SIEGETANK:
                order = status.relay_order(
                    unit, AbilityId.SIEGEMODE_SIEGEMODE, self.ai.time, immediate=True,
                )
                return order or NoAction()
            if unit.type_id == UnitTypeId.SIEGETANKSIEGED:
                status.relay_order(unit, None, self.ai.time)
                return NoAction()
        rules = getattr(self,"rules",None)
        station = getattr(rules,"return_point",None)
        if (getattr(rules,"station_before_deploy",False) and station is not None
                and self.move_type not in {MoveType.DefensiveRetreat,MoveType.PanicRetreat}):
            if local.exists:
                distance = local.closest_distance_to(unit)
                if unit.type_id == UnitTypeId.SIEGETANKSIEGED and distance <= self.LOCAL_UNSIEGE:
                    self.get_siege_status(unit).relay_order(unit,None,self.ai.time)
                    return NoAction()
                if unit.type_id == UnitTypeId.SIEGETANK and self.LOCAL_SIEGE_MIN < distance < self.LOCAL_SIEGE_MAX:
                    return self.get_siege_status(unit).relay_order(
                        unit,AbilityId.SIEGEMODE_SIEGEMODE,self.ai.time,immediate=True) or NoAction()
                if distance <= self.LOCAL_SIEGE_MIN:
                    return super().unit_solve_combat(unit,current_command)
                # Contact outside the siege band still belongs to combat micro,
                # rather than a move back to the station.
                return super().unit_solve_combat(unit,current_command)
            if unit.type_id == UnitTypeId.SIEGETANKSIEGED:
                return Action(None,False,AbilityId.UNSIEGE_UNSIEGE)
            return Action(station,False)
        return super().unit_solve_combat(unit, current_command)

    def _behind_defenders(self, unit: Unit) -> bool:
        """Allow two tank rows behind a stationary screen at a field hold."""
        from sc2bench_env.backends.sharpy.holding import overlaps_townhall_site

        rules = getattr(self, "rules", None)
        center = getattr(rules, "reserved_base_center", None)
        if center is None or getattr(rules, "compact_station", False):
            return False
        depth = 4 * unit.radius
        if not at_defend_station(self, unit, DEFEND_DEPLOY_RADIUS + depth):
            return False
        if overlaps_townhall_site(unit.position, center, unit.radius):
            return False
        return any(
            not ally.is_flying and ally.distance_to(rules.return_point) <= DEFEND_DEPLOY_RADIUS
            and unit.distance_to(ally) <= depth + ally.radius and rules._stationary(ally)
            for ally in self.group.units
        )


class MicroDefendLurkers(MicroLurkers):
    """Burrow at a reached defend station and remain able to fire there."""

    def unit_solve_combat(self, unit: Unit, current_command: Action) -> Action:
        if (unit.type_id == UnitTypeId.LURKERMPBURROWED and self.move_type == MoveType.Assault
                and getattr(self.rules, "defense_goal", None) is not None and unit.weapon_cooldown > 0):
            # A burrowed Lurker acquires targets natively while the line holds.
            return NoAction()
        if at_defend_station(self, unit):
            status = self.get_siege_status(unit)
            if unit.type_id == UnitTypeId.LURKERMP:
                order = status.relay_order(
                    unit, AbilityId.BURROWDOWN_LURKER, self.ai.time,
                )
                return order or NoAction()
            if unit.type_id == UnitTypeId.LURKERMPBURROWED:
                status.relay_order(unit, None, self.ai.time)
                return NoAction()
        return super().unit_solve_combat(unit, current_command)


class MissionMicroRules(MicroRules):
    """Apply mission boundaries AFTER specialized micro chooses its command.

    Changing only the group destination does not stop focus-fire chasing.
    Rules are per mission, so the guard never changes global Sharpy defaults.
    """

    def __init__(self, *, terran_formation: str = "legacy"):
        super().__init__()
        if terran_formation not in {"legacy", "roles"}:
            raise ValueError("terran_formation must be legacy or roles")
        self.terran_formation = terran_formation
        self.formation_context = None
        self.spacing = None
        self.immediate_attack_siege = False
        self.ramp_cover = None
        self.withdrawing = False
        self.attack_zone = None
        self.defense_goal = None
        self.mission_units = ()
        self.support_ground_expected = False
        self.escorting_attack = False
        self.waiting_escorts = set()
        self.boundary = None
        self.return_point = None
        self.home_defense_radius = None
        self.home_scout_hunters = None
        self._returning_from = {}
        self.hold_position = False
        self.station_before_deploy = False
        self.reserved_base_center = None
        self._builder_yields = {}
        self._cloud_exits = {}
        self._cloud_frame = None
        self._bile_impacts = {}
        self.compact_station = False
        self.approaching_home = set()
        self.ramp_returns = {}
        self._station_origin = None
        self._settled_at = {}

    async def prepare_combat(self, units, ai):
        """Query spell placement for this dispatch before synchronous micro."""
        self.waiting_escorts.clear()
        ravens = [unit for unit in units if unit.type_id == UnitTypeId.RAVEN]
        if ravens:
            await self.unit_micros[UnitTypeId.RAVEN].prepare(ravens, ai)

    @staticmethod
    def _stationary(unit):
        if unit.type_id in {UnitTypeId.SIEGETANKSIEGED, UnitTypeId.LURKERMPBURROWED,
                            UnitTypeId.WIDOWMINEBURROWED, UnitTypeId.LIBERATORAG}:
            return True
        return all(str(getattr(getattr(getattr(o, 'ability', None), 'id', None), 'name', '')).
                   startswith(('HOLDPOSITION', 'STOP')) for o in getattr(unit, 'orders', ()) or ())

    def at_station(self, unit, *, group_units=()):
        point = self.return_point
        if point is None:
            return False
        distance = unit.distance_to(point)
        if not self.compact_station or getattr(unit, 'is_flying', False):
            return distance <= DEFEND_DEPLOY_RADIUS
        if unit.tag in self.approaching_home:
            return False
        if self._station_origin is None or self._station_origin.distance_to(point) > .5:
            self._settled_at.clear()
            self._station_origin = point
        previous = self._settled_at.get(unit.tag)
        if previous is not None and unit.distance_to(previous) <= .5:
            return True
        self._settled_at.pop(unit.tag, None)
        radius = float(getattr(unit, 'radius', .5))
        arrived = distance <= max(1.0, radius)
        # Keep already deployed defenders stable; incoming mobile units pack
        # toward the center before deploying.
        if self._stationary(unit) and unit.type_id in {
                UnitTypeId.SIEGETANKSIEGED, UnitTypeId.LURKERMPBURROWED,
                UnitTypeId.WIDOWMINEBURROWED, UnitTypeId.LIBERATORAG}:
            arrived = distance <= DEFEND_DEPLOY_RADIUS
        if not arrived:
            for ally in group_units:
                parked = self._settled_at.get(ally.tag)
                if (ally.tag == unit.tag or parked is None or getattr(ally, 'is_flying', False)
                        or ally.distance_to(parked) > .5 or not self._stationary(ally)
                        or ally.distance_to(point) >= distance - .25):
                    continue
                if unit.distance_to(ally) <= radius + float(getattr(ally, 'radius', .5)) + .3:
                    arrived = True
                    break
        if arrived:
            self._settled_at[unit.tag] = unit.position
        return arrived

    async def start(self, knowledge):
        await super().start(knowledge)
        seen = set()
        for micro in [self.generic_micro, *self.unit_micros.values()]:
            if id(micro) in seen:
                continue
            seen.add(id(micro))
            solve = micro.unit_solve_combat

            def guarded(unit, command, solve=solve, micro=micro):
                return self.solve_unit_action(micro, unit, command, solve)

            micro.unit_solve_combat = guarded

    def solve_unit_action(self, micro, unit, command, solve):
        """Keep specialized micro first and mission boundaries last."""
        # Focus fire reserves damage during solve, before the command is sent.
        if native_command_locked(unit):
            return NoAction()
        state = getattr(getattr(micro, "ai", None), "state", None)
        clouds = [(center, effect.radius + unit.radius)
                  for effect in getattr(state, "effects", ()) if effect.id == EffectId.BLINDINGCLOUDCP
                  for center in effect.positions]
        if (self.ramp_cover and unit.tag in self.ramp_cover.screen
                and micro.move_type == MoveType.Assault and not clouds):
            return NoAction() if unit.is_using_ability(_HOLD_ORDERS) else Action(None, False, AbilityId.HOLDPOSITION_HOLD)
        bile = self._pending_bile(state, unit) if unit.type_id in _ZERG_LINE else []
        formation = self.terran_formation == "roles" and self.formation_context is not None
        spacing = self.spacing
        tracked = spacing is not None and unit.tag in spacing.tracked
        claims = dict(micro.focus_fired) if clouds or bile or formation or tracked else None
        result = solve(unit, command)
        adjusted = self.formation_action(micro, unit, command, result)
        if clouds:
            adjusted = self._avoid_ground_effect(micro, unit, adjusted, clouds)
        if spacing is not None:
            adjusted = spacing.adjust(self, micro, unit, adjusted)
        guarded = self.guard_action(
            unit, adjusted,
            group_units=getattr(getattr(micro, "group", None), "units", ()),
        )
        if bile:
            # A return-to-station order can also cross a marked impact.
            guarded = self._avoid_ground_effect(micro, unit, guarded, clouds, bile=bile)
        if claims is not None and (adjusted is not result or (bile and guarded is not result)):
            # A discarded focus-fire action must not reserve imaginary damage.
            micro.focus_fired.clear()
            micro.focus_fired.update(claims)
        # When vision flickers after a shot, recheck contact during the
        # existing reload instead of starting an irreversible transform.
        if (unit.type_id == UnitTypeId.SIEGETANKSIEGED
                and guarded.ability == AbilityId.UNSIEGE_UNSIEGE
                and micro.move_type == MoveType.Assault
                and (self.hold_position or self.immediate_attack_siege)
                and (unit.weapon_cooldown > 0 or (self.ramp_cover and unit.tag in self.ramp_cover.guns))):
            return NoAction()
        return guarded

    def _pending_bile(self, state, unit):
        if state is None or not (self._bile_impacts or getattr(state, "effects", ())):
            return []
        now = state.game_loop
        for effect in getattr(state, "effects", ()):
            if effect.id == EffectId.RAVAGERCORROSIVEBILECP and effect.is_enemy:
                for point in effect.positions:
                    self._bile_impacts.setdefault(point, (now + _BILE_IMPACT_LOOPS, effect.radius))
        danger = []
        for point, (impact, radius) in list(self._bile_impacts.items()):
            if now >= impact:
                del self._bile_impacts[point]
            elif unit.distance_to(point) <= unit.sight_range:
                danger.append((point, radius + unit.radius))
        return danger

    def _avoid_ground_effect(self, micro, unit, action, clouds, *, bile=()):
        """Keep pursuit out of the hazard and leave via a reachable edge."""
        holding = unit.type_id in _ZERG_LINE and (action.ability in _HOLD_ORDERS or (
            isinstance(action, NoAction) and any(o.ability.id in _HOLD_ORDERS for o in unit.orders)))
        if (micro.move_type in {MoveType.DefensiveRetreat, MoveType.PanicRetreat}
                or isinstance(action, (NativeChannelNoAction, SafetyRetreatAction)) or action.is_final
                or (not holding and (action.ability is not None or action.position is None))
                or unit.is_flying or unit.is_structure or unit.is_burrowed
                or unit.movement_speed <= 0 or max(unit.ground_range, unit.air_range) <= 1
                or not self._formation_movement_orders_only(unit, allow_hold=True)):
            return action

        hazards = bile or clouds
        if any(unit.distance_to(center) <= radius for center, radius in hazards):
            if bile or BuffId.BLINDINGCLOUD in unit.buffs:
                exit_point = self._cloud_exit(micro, unit, clouds + list(bile))
                if exit_point is not None:
                    return SafetyRetreatAction(exit_point) if holding else Action(exit_point, False)
            return action
        if holding or (bile and action.is_attack and isinstance(action.target, Unit)
                       and unit.target_in_range(action.target)):
            return action

        # A unit target can move after this tick. Hold allows native fire
        # without automatically following it back into the cloud.
        origin = unit.position
        distance = origin.distance_to(action.position)
        if not distance:
            return action
        dx, dy = ((b - a) / distance for a, b in zip(origin, action.position))
        lookahead = min(distance, unit.movement_speed * micro.client.game_step / 16 + .5)
        for center, radius in hazards:
            along = dx * (center.x - origin.x) + dy * (center.y - origin.y)
            if along <= 0:
                continue
            step = min(along, lookahead)
            if origin.offset((dx * step, dy * step)).distance_to(center) <= radius + .15:
                if any(order.ability.id in {AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD}
                       for order in unit.orders):
                    return NoAction()
                return Action(None, False, AbilityId.HOLDPOSITION_HOLD)
        return action

    def _cloud_exit(self, micro, unit, clouds):
        """Take a short, reachable step outside all active clouds."""
        origin = unit.position
        enemies = visible_combat_enemies(micro.ai, unit)
        current_clearance = min((unit.distance_to(e) for e in enemies), default=0)
        # A pathable tile at the edge of the cloud can already be occupied
        # by the rear rank, or chosen by another member of the same volley.
        spread = unit.type_id in _ZERG_LINE
        occupied = []
        if spread:
            frame = micro.ai.state.game_loop
            if frame != self._cloud_frame:
                self._cloud_exits.clear()
                self._cloud_frame = frame
            occupied = [(a.position, a.radius) for a in micro.ai.units
                        if a.tag != unit.tag and not a.is_flying and not a.is_burrowed
                        and a.distance_to(unit) <= 4.25 + a.radius + unit.radius]
            occupied.extend(seat for tag, seat in self._cloud_exits.items() if tag != unit.tag)
        candidates = []
        for i in range(16):
            angle = tau * i / 16
            dx, dy = cos(angle), sin(angle)
            for distance in (.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25):
                point = origin.offset((dx * distance, dy * distance))
                if self.boundary is not None and not self.boundary(point):
                    continue
                if any(point.distance_to(center) < radius + .25 for center, radius in clouds):
                    continue
                clearance = min((point.distance_to(e.position) for e in enemies), default=0)
                # Leave by the nearest safe edge instead of crossing the pack
                # to regroup. Prefer more clearance between equally short exits.
                cost = distance
                if clearance < current_clearance:
                    cost += 1 + (current_clearance - clearance)
                blocked = any(point.distance_to(p) < unit.radius + r for p, r in occupied)
                # Look beyond a crowded edge only while heading out of the
                # cloud and staying at least as far from the nearest enemy.
                safe = not spread or (clearance >= current_clearance and all(
                    (origin.x - center.x) * dx + (origin.y - center.y) * dy >= 0
                    for center, radius in clouds if unit.distance_to(center) <= radius))
                candidates.append(((blocked or not safe, cost, -clearance), point))
                if not blocked or not safe:
                    break
        for _, point in sorted(candidates, key=lambda item: item[0]):
            if self._formation_point_is_reachable(micro, unit, point):
                if spread:
                    self._cloud_exits[unit.tag] = point, unit.radius
                return point
        return None

    @staticmethod
    def _formation_unit(unit):
        return {
            "type": unit.type_id.name,
            "hp": unit.health,
            "hp_max": unit.health_max,
            "shield": getattr(unit, "shield", 0),
            "shield_max": getattr(unit, "shield_max", 0),
            "is_flying": unit.is_flying,
            "is_structure": getattr(unit, "is_structure", False),
        }

    def formation_action(self, micro, unit, command, result):
        """Optional shallow approach pacing; never replace a specialized cast."""
        context = self.formation_context
        if (self.terran_formation != "roles" or not context
                or unit.tag not in context["tags"]
                or micro.move_type != MoveType.Assault
                or not command.is_attack or command.ability is not None
                or isinstance(result, NoAction) or result.ability is not None
                or result.is_final or result.position is None
                or _form_change_pending(unit)):
            return result
        from sc2bench_env.backends.sharpy.formation import (
            PROTOSS_FORMS, ZERG_FORMS,
            approach_waypoint, cooldown_waypoint, may_adjust_approach,
            role_depth, role_summary,
        )
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

        plan = role_depth(self._formation_unit(unit))
        if not plan["slot_eligible"]:
            return result
        if (unit.type_id.name in ZERG_FORMS or unit.type_id.name in PROTOSS_FORMS):
            if not self._formation_movement_orders_only(unit):
                return result
        group = [member for member in micro.group.units
                 if member.tag in context["tags"] and member.health > 0
                 and not member.is_flying]
        if not group:
            return result
        summary = role_summary([self._formation_unit(member) for member in group])
        live = [enemy for enemy in list(micro.ai.enemy_units) + list(micro.ai.enemy_structures)
                if enemy.is_visible and not enemy.is_memory and not enemy.is_snapshot
                and not enemy.is_hallucination]
        if (not result.is_attack
                and not self._formation_plain_follow(unit, command, result, live)):
            return self._formation_cooldown_move(
                micro, unit, result, context, group, summary, live, cooldown_waypoint,
            )
        if not summary["ground_available"]:
            return result
        if not isinstance(result.target, Point2):
            return result  # A unit-target attack is not a ground-route waypoint.
        if (not result.is_attack
                and sum((result.position[i] - unit.position[i])
                        * (context["goal"][i] - unit.position[i]) for i in (0, 1)) <= 0):
            return result  # Preserve the existing plain-follow backstep guard.
        placed = [member for member in group
                  if role_depth(self._formation_unit(member))["slot_eligible"]]
        center = tuple(sum(member.position[i] for member in placed) / len(placed)
                       for i in (0, 1))
        proposed = approach_waypoint(
            tuple(unit.position), center, context["goal"], plan["depth"],
            route_point=tuple(result.position),
        )
        if proposed is None:
            return result
        axis = proposed["axis"]
        if sum((result.position[i] - unit.position[i]) * axis[i] for i in (0, 1)) <= 0:
            return result
        for enemy in live:
            distance = unit.distance_to(enemy)
            own_range = micro.unit_values.real_range(unit, enemy)
            if micro.is_target(enemy) and own_range > 0 and distance <= own_range:
                return result  # Keep the existing shot even during its cooldown.
            enemy_range = micro.unit_values.real_range(enemy, unit)
            if has_active_weapon(enemy) and enemy_range > 0 and distance <= enemy_range + .5:
                return result  # Do not slow an exposed unit to maintain a rank.
        if not may_adjust_approach(
                plan, move_type=micro.move_type.name, has_firing_opportunity=False,
                distance_to_slot=proposed["forward_step"]):
            return result
        point = Point2(proposed["point"])
        return (Action(point, result.is_attack)
                if self._formation_point_is_reachable(micro, unit, point) else result)

    @staticmethod
    def _formation_plain_follow(unit, command, result, live):
        """Pace a new race's plain follow command only before enemy contact.

        Some specialized handlers follow an assault destination with MOVE.
        Keep that command's movement semantics and leave safety movement,
        observed abilities, and the existing Terran cooldown policy alone.
        """
        from sc2bench_env.backends.sharpy.formation import PROTOSS_FORMS, ZERG_FORMS

        kind = unit.type_id.name
        if (kind not in ZERG_FORMS and kind not in PROTOSS_FORMS
                or getattr(unit, "is_burrowed", False)
                or not isinstance(command.target, Point2)
                or not isinstance(result.target, Point2)
                or result.position != command.position
                or any(unit.distance_to(enemy) <= 12 for enemy in live)):
            return False
        return True

    @staticmethod
    def _formation_movement_orders_only(unit, *, allow_hold=False):
        """Never add a role correction during an observed non-movement order."""
        for order in getattr(unit, "orders", ()) or ():
            ability = getattr(order, "ability", None)
            names = [getattr(getattr(ability, field, None), "name", "")
                     for field in ("id", "exact_id")]
            if allow_hold and any(name.startswith("HOLDPOSITION") for name in names):
                continue
            if not any(name.startswith(("MOVE", "ATTACK")) for name in names):
                return False
        return True

    @staticmethod
    def _formation_cooldown_move(micro, unit, result, context, group, summary, live, waypoint):
        """The tested MM-only exception: healthy Marauder cooldown backsteps."""
        from sharpy.combat.generic_micro import CombatModel
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

        if (unit.type_id != UnitTypeId.MARAUDER or not summary["mm_available"]
                or any(member.type_id not in {UnitTypeId.MARINE, UnitTypeId.MARAUDER}
                       for member in group)
                or unit.health_max <= 0 or unit.health < .5 * unit.health_max
                or micro.model not in {CombatModel.StalkerToRoach, CombatModel.StalkerToStalker}
                or micro.ready_to_shoot(unit) or micro.is_locked_on(unit)):
            return result
        mm = [member for member in group
              if member.type_id in {UnitTypeId.MARINE, UnitTypeId.MARAUDER}]
        center = tuple(sum(member.position[i] for member in mm) / len(mm) for i in (0, 1))
        proposed = waypoint(tuple(unit.position), center, context["goal"],
                            [tuple(member.position) for member in mm
                             if member.type_id == UnitTypeId.MARINE])
        if proposed is None:
            return result
        if sum((result.position[i] - unit.position[i]) * proposed["axis"][i]
               for i in (0, 1)) > 0:
            return result
        combat = [enemy for enemy in live if has_active_weapon(enemy)]
        if not combat or any(enemy.type_id not in {UnitTypeId.MARINE, UnitTypeId.MARAUDER}
                             for enemy in combat):
            return result
        enemy_center = tuple(sum(enemy.position[i] for enemy in combat) / len(combat)
                             for i in (0, 1))
        if sum((proposed["point"][i] - unit.position[i]) * (enemy_center[i] - unit.position[i])
               for i in (0, 1)) <= 0:
            return result
        closest = micro.closest_units.get(unit.tag)
        if closest is None or closest.tag not in {enemy.tag for enemy in combat}:
            return result
        if min(unit.distance_to(enemy) for enemy in combat) <= 3:
            return result
        point = Point2(proposed["point"])
        return Action(point, False) if MissionMicroRules._formation_point_is_reachable(micro, unit, point) else result

    @staticmethod
    def _formation_point_is_reachable(micro, unit, point):
        """A local role adjustment must not bypass the original ground route."""
        from math import ceil, floor
        from sc2pathlib.mappings import MapType

        try:
            if not micro.ai.in_pathing_grid(point):
                return False
            current_map = micro.pather.map
            height, width = current_map.height_map.shape
            start, end = tuple(unit.position), tuple(point)
            if not all(0 <= x < width and 0 <= y < height for x, y in (start, end)):
                return False
            # Sc2Map uses nearest cells with half-up rounding, not Python's
            # ties-to-even round(). A same-cell path can have distance zero.
            first = tuple(floor(value + .5) for value in start)
            last = tuple(floor(value + .5) for value in end)
            if not all(0 <= x < width and 0 <= y < height for x, y in (first, last)):
                return False
            # Keep local movement checks within one cell of the route's bounds.
            window = (
                (max(0, floor(min(start[0], end[0])) - 1), max(0, floor(min(start[1], end[1])) - 1)),
                (min(width, ceil(max(start[0], end[0])) + 1), min(height, ceil(max(start[1], end[1])) + 1)),
            )
            path = current_map.find_path(MapType.Ground, start, end, window=window)[0]
            # The API can snap a blocked endpoint to a nearby reachable cell.
            return bool(path) and tuple(path[0]) == first and tuple(path[-1]) == last
        except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OverflowError):
            return False

    def _attack_at_objective(self, unit, command):
        """Give an arrived attack-move a destination when the center is empty."""
        from sharpy.combat.attack_targets import invalid_target
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

        zone = self.attack_zone
        if (not command.is_attack or command.ability is not None or command.is_final
                or not isinstance(command.target, Point2) or command.target != zone.center_location
                or unit.distance_to(zone.center_location) > zone.radius
                or unit.weapon_cooldown > 0 or not has_active_weapon(unit)):
            return command
        buildings = (enemy for enemy in zone.known_enemy_units
                     if enemy.is_structure and enemy.is_ready and not enemy.is_hallucination
                     and not invalid_target(self.ai, enemy) and self.unit_values.real_range(unit, enemy) > 0)
        nearest = min(buildings, key=unit.distance_to, default=None)
        if nearest is None:
            return command
        nearby = visible_combat_enemies(self.ai, unit, unit_values=self.unit_values)
        if self._weapon_contact(unit, nearby):
            return command
        return Action(nearest.position, True)

    def guard_action(self, unit, command, *, group_units=()):
        if _form_change_pending(unit):
            return NoAction()
        if isinstance(command, (SafetyRetreatAction, NativeChannelNoAction)):
            # The specialized micro owns this safety decision or observed
            # channel. Ordinary final actions and NoAction still obey stations.
            return command
        if unit.type_id == UnitTypeId.LIBERATORAG and isinstance(command, NoAction):
            # The micro deliberately leaves Defender-mode auto-fire running.
            # Station packing must not replace that with an illegal move/hold
            # or a repeated unsiege/siege cycle before the first shot.
            return command
        passage = getattr(getattr(self, "ai", None), "bench_passage", None)
        if (self.defense_goal is not None and passage and isinstance(command.target, Point2)
                and command.ability is None and not command.is_final and not unit.is_flying
                and not visible_combat_enemies(self.ai, unit, group_units, unit_values=self.unit_values)):
            passage.approach(unit, self.defense_goal)
            return command
        if self.attack_zone is not None:
            return self._attack_at_objective(unit, command)
        if self.boundary is None or self.return_point is None:
            return command
        # Local combat can cross the station edge. Sight alone must not keep
        # pulling a defending group after a fleeing enemy across the map.
        enemies = visible_combat_enemies(getattr(self, "ai", None), unit, group_units,
                                        unit_values=getattr(self,"unit_values",None))
        if self.home_defense_radius and unit.type_id in {UnitTypeId.ZERGLING, UnitTypeId.ZEALOT}:
            if self._returning_from_scout(unit, enemies):
                enemies = []
        if enemies and (
                not self.hold_position or self.boundary(unit.position)
                or any(self.boundary(enemy.position) for enemy in enemies)
                or self._weapon_contact(unit, enemies)
                or self._home_melee_attack(unit, command, enemies)):
            return command
        if (passage and self.hold_position and not enemies and self.boundary(unit.position)
                and unit.type_id in {UnitTypeId.SIEGETANK, UnitTypeId.SIEGETANKSIEGED}):
            opening = passage.open_lane(unit)
            if opening is not None:
                return opening
        if (self.hold_position and not enemies and not getattr(unit, 'is_flying', False)
                and command.ability is None and not command.is_final):
            yield_point = self._builder_passage(unit)
            if yield_point is not None:
                return self._return_to_station(unit, yield_point) if unit.distance_to(yield_point) > .35 else NoAction()
        center = self.reserved_base_center
        if self.hold_position and center is not None and not getattr(unit, 'is_flying', False):
            from sc2bench_env.backends.sharpy.holding import overlaps_townhall_site
            if overlaps_townhall_site(unit.position, center, float(getattr(unit, 'radius', .75))):
                return self._return_to_station(unit)
        # A spell already in range is not a chase. Defend used to replace EMP,
        # Lock On, Matrix and Yamato with a move back to the hold point.
        if self._keep_local_cast(unit, command):
            return command
        if self.hold_position:
            # An in-range shot does not move across the boundary, even when
            # the enemy is on the far side of a ramp or defense leash.
            target = getattr(command,"target",None)
            if (command.is_attack and target is not None and hasattr(target,"type_id")
                    and not bool(getattr(target,"is_structure",False))):
                try:
                    attack_range=float(self.unit_values.real_range(unit,target))
                    if attack_range>0 and unit.distance_to(target)<=attack_range:
                        return command
                except (AttributeError,TypeError,ValueError):
                    pass
            if (passage and unit.tag in passage.yielding and not enemies
                    and self.boundary(unit.position) and command.ability is None
                    and not command.is_final and self._stationary(unit)):
                action = passage.yield_station(self.ai, unit)
                if action is not None:
                    return action
            if (isinstance(command, NoAction) and self.boundary(unit.position)
                    and not (passage and unit.tag in passage.released)):
                if (not self.compact_station or getattr(unit, 'is_flying', False)
                        or (self.at_station(unit, group_units=group_units) and self._stationary(unit))):
                    return command
        outside = not self.boundary(unit.position)
        target_outside = command.position is not None and not self.boundary(command.position)
        if outside or target_outside:
            waypoint = self.ramp_returns.get(unit.tag) if outside and not enemies else None
            action = self._return_to_station(unit, waypoint)
            if (outside and self.hold_position and passage and not enemies and waypoint is None
                    and action.ability is None and not getattr(unit, "is_flying", False)):
                passage.approach(unit, self.return_point)
            return action
        if self.hold_position:
            if self.at_station(unit, group_units=group_units):
                if any(getattr(getattr(order,"ability",None),"id",None) in {
                           AbilityId.HOLDPOSITION_HOLD,AbilityId.HOLDPOSITION,AbilityId.HOLDPOSITION_BATTLECRUISER}
                       for order in getattr(unit,"orders",()) or ()):
                    return NoAction()
                return Action(None,False,AbilityId.HOLDPOSITION_HOLD)
            return Action(self.return_point, False)
        return command

    def _returning_from_scout(self, unit, enemies):
        """A retreating scout crossing the perimeter must not keep pulling the same guards out."""
        previous = self._returning_from.pop(unit.tag, None)
        if len(enemies) != 1 or self._weapon_contact(unit, enemies):
            return False
        scout = enemies[0]
        if self.home_scout_hunters is not None and unit.tag not in self.home_scout_hunters:
            return True
        distance = scout.distance_to(self.return_point)
        key = scout.tag, self.return_point
        # Once a chase is broken, require a meaningful re-entry, about one
        # Zergling stride, before setting off after the same contact again.
        if distance > self.home_defense_radius or (
                previous == key and distance > self.home_defense_radius - 2):
            self._returning_from[unit.tag] = key
            return True
        return False

    def _home_melee_attack(self, unit, command, enemies):
        """Allow home melee guards to follow a contact below the ramp."""
        from sharpy.combat.attack_targets import ground_target_blocked, invalid_target, tag_on_cooldown

        radius = self.home_defense_radius
        scout_guard = unit.type_id == UnitTypeId.ZEALOT and unit.tag in (self.home_scout_hunters or ())
        if (radius is None or (unit.type_id != UnitTypeId.ZERGLING and not scout_guard)
                or not command.is_attack or command.ability is not None or command.position is None
                or unit.distance_to(self.return_point) > radius
                or command.position.distance_to(self.return_point) > radius):
            return False
        # The high-ground edge is a parking constraint. Keep the home radius
        # for both the target and the attack-move waypoint chosen by pathing.
        target = getattr(command.target, "tag", None)
        return any((target is None or target == enemy.tag)
                   and not enemy.is_structure and not enemy.is_hallucination
                   and enemy.distance_to(self.return_point) <= radius
                   and not invalid_target(self.ai, enemy) and not ground_target_blocked(self.ai, enemy)
                   and not tag_on_cooldown(self.ai, unit, enemy) for enemy in enemies)

    def _weapon_contact(self, unit, enemies):
        """Keep firing and evasive micro when either side can already shoot."""
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

        values = getattr(self, "unit_values", None)
        for enemy in enemies:
            for attacker, target in ((unit, enemy), (enemy, unit)):
                if not has_active_weapon(attacker):
                    continue
                if values is not None:
                    reach = float(values.real_range(attacker, target))
                    if reach > 0 and attacker.distance_to(target) <= reach:
                        return True
                elif callable(getattr(attacker, "target_in_range", None)) and attacker.target_in_range(target):
                    return True
        return False

    def _builder_passage(self, unit):
        """Let a builder or an explicitly casting Queen pass resting defenders."""
        ai = getattr(self, 'ai', None)
        workers = {w.tag:w for w in getattr(ai, 'workers', ())}
        queens = {u.tag:u for u in getattr(ai, 'units', ()) if u.type_id == UnitTypeId.QUEEN}
        builders = {}
        for task in getattr(ai, '_macro_tasks', ()):
            act = task.get('_act')
            if task.get('action') in {'inject_larva', 'spawn_creep_tumor'}:
                pending = getattr(act, '_pending_cast', None)
                queen = queens.get(pending.get('caster')) if pending else None
                point = pending.get('point') if pending else None
                if queen is not None and point is not None:
                    builders[queen.tag] = (queen, point)
            if task.get('action') != 'build':
                continue
            worker = workers.get(getattr(act, 'builder_tag', None))
            order = getattr(act, '_last_build_order', None)
            if worker is not None and order and not getattr(worker, 'is_constructing_scv', False):
                builders[worker.tag] = (worker, order['point'])
        if not builders:
            self._builder_yields.clear()
            return None
        if not can_yield_station(ai, unit):
            self._builder_yields.pop(unit.tag, None)
            return None
        ground = {other.tag: other for other in
                  [*getattr(ai, 'units', ()), *getattr(ai, 'structures', ())]
                  if not getattr(other, 'is_flying', False)}
        for tag, (actor, _) in list(self._builder_yields.items()):
            if actor not in builders or tag not in ground:
                self._builder_yields.pop(tag, None)
        held = self._builder_yields.get(unit.tag)
        if held is not None:
            worker = builders.get(held[0])
            if worker is not None:
                actor, goal = worker
                if actor.type_id == UnitTypeId.QUEEN:
                    dx, dy = goal.x-actor.position.x, goal.y-actor.position.y
                    length = (dx*dx+dy*dy)**.5
                    radius = float(getattr(unit, 'radius', .5)) + float(getattr(actor, 'radius', .875))
                    # Clear the next rows before the caster reaches them, then
                    # keep them aside until she has passed, rather than letting
                    # them return to the rally point while she is approaching.
                    if length >= 3 and (-radius-.5 < (
                            dx*(unit.position.x-actor.position.x)
                            + dy*(unit.position.y-actor.position.y))/length < 8+radius):
                        return held[1]
                elif unit.distance_to(actor) < 3:
                    return held[1]
            self._builder_yields.pop(unit.tag, None)
        for worker, goal in builders.values():
            if worker.tag == unit.tag:
                continue
            radius = float(getattr(unit, 'radius', .5)) + float(getattr(worker, 'radius', .375))
            queen = worker.type_id == UnitTypeId.QUEEN
            if not queen and unit.distance_to(worker) > radius + 1:
                continue
            dx, dy = goal.x-worker.position.x, goal.y-worker.position.y
            length = (dx*dx+dy*dy)**.5
            if length < 3:
                continue
            dx, dy = dx/length, dy/length
            ux, uy = unit.position.x-worker.position.x, unit.position.y-worker.position.y
            lateral = -dy*ux+dx*uy
            ahead = dx*ux+dy*uy
            limit = min(length, 8) if queen else radius+1
            if not (-.5 < ahead < limit) or abs(lateral) > radius+.2:
                continue
            side = 1 if lateral >= 0 else -1
            for direction in (side, -side):
                for distance in ((1.5, 2.5, 3.5, 4.5, 5.5, 6.5) if queen else (1.5, 2.5, 3.5, 4.5)):
                    if queen and direction*lateral+distance < radius+.3:
                        continue
                    point = unit.position.offset((-dy*direction*distance, dx*direction*distance))
                    pathable = getattr(ai, 'in_pathing_grid', None)
                    occupied = any(other.tag != unit.tag
                        and other.position.distance_to(point) < float(getattr(other, 'radius', .5)) + float(getattr(unit, 'radius', .5)) + .1
                        for other in ground.values())
                    # Multiple defenders can be processed against the same
                    # frozen positions. Their destinations must stay distinct.
                    occupied = occupied or any(tag != unit.tag and point.distance_to(destination)
                        < float(getattr(unit, 'radius', .5)) + float(getattr(other, 'radius', .5)) + .1
                        for tag, (_, destination) in self._builder_yields.items()
                        for other in [ground[tag]])
                    if self.boundary(point) and (not callable(pathable) or pathable(point)) and not occupied:
                        self._builder_yields[unit.tag] = (worker.tag, point)
                        return point
        return None

    def _return_to_station(self, unit, point=None):
        from sc2bench_env.backends.sharpy.protoss_micro import IMMOBILE_RELEASE as protoss_release
        from sc2bench_env.backends.sharpy.terran_micro import IMMOBILE_RELEASE as terran_release
        from sc2bench_env.backends.sharpy.zerg_micro import IMMOBILE_RELEASE as zerg_release
        release = terran_release.get(unit.type_id, protoss_release.get(unit.type_id, zerg_release.get(unit.type_id)))
        return Action(None, False, release) if release is not None else Action(self.return_point if point is None else point, False)

    def _local_enemy_present(self,unit):
        return bool(visible_combat_enemies(getattr(self,"ai",None),unit,
                                          unit_values=getattr(self,"unit_values",None)))

    def _keep_local_cast(self, unit, command) -> bool:
        ability = getattr(command, "ability", None)
        if ability is None:
            return False
        if "TACTICALJUMP" in str(ability).upper():
            return True
        position = command.position
        if position is None:
            return bool(self.boundary(unit.position)) or (self.hold_position and self._local_enemy_present(unit))
        try:
            return float(unit.distance_to(position)) <= 12
        except (AttributeError, TypeError, ValueError):
            return False


def _tank_transform_pending(unit):
    if unit.type_id not in {UnitTypeId.SIEGETANK,UnitTypeId.SIEGETANKSIEGED}:
        return False
    return any(getattr(getattr(order,"ability",None),"id",None) in {
        AbilityId.SIEGEMODE_SIEGEMODE,AbilityId.UNSIEGE_UNSIEGE,
    } for order in getattr(unit,"orders",()) or ())


def _form_change_orders():
    changes = {
        UnitTypeId.OBSERVER: {
            AbilityId.MORPH_OBSERVERMODE, AbilityId.MORPH_SURVEILLANCEMODE,
        },
        UnitTypeId.WARPPRISM: {
            AbilityId.MORPH_WARPPRISMPHASINGMODE, AbilityId.MORPH_WARPPRISMTRANSPORTMODE,
        },
        UnitTypeId.VIKINGFIGHTER: {
            AbilityId.MORPH_VIKINGASSAULTMODE, AbilityId.MORPH_VIKINGFIGHTERMODE,
        },
        UnitTypeId.HELLION: {AbilityId.MORPH_HELLBAT, AbilityId.MORPH_HELLION},
        UnitTypeId.THOR: {AbilityId.MORPH_THORHIGHIMPACTMODE, AbilityId.MORPH_THOREXPLOSIVEMODE},
        UnitTypeId.LIBERATOR: {
            AbilityId.MORPH_LIBERATORAGMODE, AbilityId.LIBERATORMORPHTOAG_LIBERATORAGMODE,
            AbilityId.MORPH_LIBERATORAAMODE, AbilityId.LIBERATORMORPHTOAA_LIBERATORAAMODE,
        },
        UnitTypeId.WIDOWMINE: {
            AbilityId.BURROWDOWN_WIDOWMINE, AbilityId.BURROWUP_WIDOWMINE,
            AbilityId.BURROWDOWN, AbilityId.BURROWUP,
        },
        UnitTypeId.LURKERMP: {AbilityId.BURROWDOWN_LURKER, AbilityId.BURROWUP_LURKER,
                             AbilityId.BURROWDOWN, AbilityId.BURROWUP},
    }
    changes[UnitTypeId.OBSERVERSIEGEMODE] = changes[UnitTypeId.OBSERVER]
    changes[UnitTypeId.WARPPRISMPHASING] = changes[UnitTypeId.WARPPRISM]
    changes[UnitTypeId.VIKINGASSAULT] = changes[UnitTypeId.VIKINGFIGHTER]
    changes[UnitTypeId.HELLIONTANK] = changes[UnitTypeId.HELLION]
    changes[UnitTypeId.THORAP] = changes[UnitTypeId.THOR]
    # SC2 changes the unit type before the transformation order finishes.
    changes[UnitTypeId.LIBERATORAG] = changes[UnitTypeId.LIBERATOR]
    changes[UnitTypeId.WIDOWMINEBURROWED] = changes[UnitTypeId.WIDOWMINE]
    changes[UnitTypeId.LURKERMPBURROWED] = changes[UnitTypeId.LURKERMP]
    changes[UnitTypeId.OVERSEER] = changes[UnitTypeId.OVERSEERSIEGEMODE] = {
        AbilityId.MORPH_OVERSIGHTMODE, AbilityId.MORPH_OVERSEERMODE,
    }
    return changes


_FORM_CHANGE_ORDERS = _form_change_orders()


def native_command_locked(unit):
    """SC2 temporarily prevents the unit from carrying out a new order."""
    return BuffId.GRAVITONBEAM in getattr(unit, "buffs", ()) or _form_change_pending(unit)


def _form_change_pending(unit):
    if _tank_transform_pending(unit):
        return True
    abilities = _FORM_CHANGE_ORDERS.get(unit.type_id)
    if not abilities:
        return False
    # AbilityData.id may be the generic remap (e.g. Widow Mine burrow),
    # while exact_id retains the native command that started the transition.
    return any(
        getattr(getattr(order, 'ability', None), 'id', None) in abilities
        or getattr(getattr(order, 'ability', None), 'exact_id', None) in abilities
        for order in getattr(unit, 'orders', ()) or ()
    )


def build_combat_micro_rules(*, terran_formation: str = "legacy") -> MicroRules:
    """Sharpy micro plus platform handlers for the supported races."""
    rules = MissionMicroRules(terran_formation=terran_formation)
    rules.load_default_methods()
    rules.load_default_micro()
    tanks = MicroDefendTanks()
    rules.unit_micros[UnitTypeId.SIEGETANK] = tanks
    rules.unit_micros[UnitTypeId.SIEGETANKSIEGED] = tanks
    rules.unit_micros[UnitTypeId.BANSHEE] = MicroBanshee()
    rules.unit_micros[UnitTypeId.MEDIVAC] = MicroMedivacsSupport()
    from sc2bench_env.backends.sharpy.terran_micro import (
        MicroGhost, MicroCyclone, MicroHellionSafe, MicroThor, MicroWidowMine, MicroLiberatorSafe,
        MicroVikingSafe, MicroRavenSupport, MicroBattlecruiserSafe,
    )
    for types, micro in (
        ((UnitTypeId.GHOST,), MicroGhost()), ((UnitTypeId.CYCLONE,), MicroCyclone()),
        ((UnitTypeId.HELLION, UnitTypeId.HELLIONTANK), MicroHellionSafe()),
        ((UnitTypeId.THOR, UnitTypeId.THORAP), MicroThor()),
        ((UnitTypeId.WIDOWMINE, UnitTypeId.WIDOWMINEBURROWED), MicroWidowMine()),
        ((UnitTypeId.LIBERATOR, UnitTypeId.LIBERATORAG), MicroLiberatorSafe()),
        ((UnitTypeId.VIKINGFIGHTER, UnitTypeId.VIKINGASSAULT), MicroVikingSafe()),
        ((UnitTypeId.RAVEN,), MicroRavenSupport()),
        ((UnitTypeId.BATTLECRUISER,), MicroBattlecruiserSafe()),
    ):
        for unit_type in types:
            rules.unit_micros[unit_type] = micro
    from sc2bench_env.backends.sharpy.protoss_micro import (
        MicroCarrierSafe, MicroDarkTemplarSafe, MicroMothership, MicroObserverSafe,
        MicroOracleSafe, MicroWarpPrismSafe, MicroPhoenixSafe,
    )
    observer = MicroObserverSafe()
    prism = MicroWarpPrismSafe()
    rules.unit_micros[UnitTypeId.OBSERVER] = observer
    rules.unit_micros[UnitTypeId.OBSERVERSIEGEMODE] = observer
    rules.unit_micros[UnitTypeId.WARPPRISM] = prism
    rules.unit_micros[UnitTypeId.WARPPRISMPHASING] = prism
    rules.unit_micros[UnitTypeId.ORACLE] = MicroOracleSafe()
    rules.unit_micros[UnitTypeId.PHOENIX] = MicroPhoenixSafe()
    rules.unit_micros[UnitTypeId.DARKTEMPLAR] = MicroDarkTemplarSafe()
    rules.unit_micros[UnitTypeId.CARRIER] = MicroCarrierSafe()
    rules.unit_micros[UnitTypeId.MOTHERSHIP] = MicroMothership()
    from sc2bench_env.backends.sharpy.zerg_micro import (
        MicroBanelingSafe, MicroEscapeBurrow, MicroInfestorSafe, MicroOverseerSafe, MicroRoachSafe, MicroViperSafe,
        guard_retreat_unburrow,
    )
    roach = MicroRoachSafe()
    baneling = MicroBanelingSafe()
    rules.unit_micros[UnitTypeId.ROACH] = roach
    rules.unit_micros[UnitTypeId.ROACHBURROWED] = roach
    rules.unit_micros[UnitTypeId.BANELING] = baneling
    rules.unit_micros[UnitTypeId.BANELINGBURROWED] = baneling
    rules.unit_micros[UnitTypeId.VIPER] = MicroViperSafe()
    rules.unit_micros[UnitTypeId.INFESTOR] = MicroInfestorSafe()
    overseer = MicroOverseerSafe()
    rules.unit_micros[UnitTypeId.OVERSEER] = overseer
    rules.unit_micros[UnitTypeId.OVERSEERSIEGEMODE] = overseer
    lurkers = MicroDefendLurkers()
    rules.unit_micros[UnitTypeId.LURKERMP] = lurkers
    rules.unit_micros[UnitTypeId.LURKERMPBURROWED] = lurkers
    for normal, burrowed, down, up in (
        (UnitTypeId.ZERGLING, UnitTypeId.ZERGLINGBURROWED, AbilityId.BURROWDOWN_ZERGLING, AbilityId.BURROWUP_ZERGLING),
        (UnitTypeId.HYDRALISK, UnitTypeId.HYDRALISKBURROWED, AbilityId.BURROWDOWN_HYDRALISK, AbilityId.BURROWUP_HYDRALISK),
        (UnitTypeId.ULTRALISK, UnitTypeId.ULTRALISKBURROWED, AbilityId.BURROWDOWN_ULTRALISK, AbilityId.BURROWUP_ULTRALISK),
    ):
        handler = MicroEscapeBurrow()
        handler.burrowed_type = burrowed
        handler.down_ability = down
        handler.up_ability = up
        rules.unit_micros[normal] = handler
        rules.unit_micros[burrowed] = handler
    for source, forms in (
        (UnitTypeId.LURKERMP, (UnitTypeId.LURKERMPBURROWED,)),
        (UnitTypeId.INFESTOR, (UnitTypeId.INFESTORBURROWED,)),
        (UnitTypeId.RAVAGER, (UnitTypeId.RAVAGERBURROWED,)),
        (UnitTypeId.QUEEN, (UnitTypeId.QUEENBURROWED,)),
        (UnitTypeId.SWARMHOSTMP, (UnitTypeId.SWARMHOSTBURROWEDMP,)),
    ):
        handler = rules.unit_micros.get(source)
        if handler is None:
            continue
        for form in forms:
            rules.unit_micros[form] = handler
    for form, up in (
        (UnitTypeId.LURKERMPBURROWED, AbilityId.BURROWUP_LURKER),
        (UnitTypeId.INFESTORBURROWED, AbilityId.BURROWUP_INFESTOR),
        (UnitTypeId.RAVAGERBURROWED, AbilityId.BURROWUP_RAVAGER),
        (UnitTypeId.QUEENBURROWED, AbilityId.BURROWUP_QUEEN),
        (UnitTypeId.SWARMHOSTBURROWEDMP, AbilityId.BURROWUP_SWARMHOST),
    ):
        handler = rules.unit_micros.get(form)
        if handler is not None:
            guard_retreat_unburrow(handler, up, form)
    return rules
