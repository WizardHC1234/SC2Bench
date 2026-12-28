from typing import List, Optional, Dict

from sc2.data import Race
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from sharpy.general.extended_power import ExtendedPower
from sharpy.combat import CombatUnits, MoveType, MicroStep, Action
from .attack_targets import ground_target_blocked, invalid_target, tag_on_cooldown
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sharpy.combat.group_combat_manager import GroupCombatManager

ignored_types = {UnitTypeId.LARVA, UnitTypeId.EGG}

changelings = {
    UnitTypeId.CHANGELING,
    UnitTypeId.CHANGELINGMARINE,
    UnitTypeId.CHANGELINGMARINESHIELD,
    UnitTypeId.CHANGELINGZEALOT,
    UnitTypeId.CHANGELINGZERGLING,
    UnitTypeId.CHANGELINGZERGLINGWINGS,
}


def _shot_priority(step, enemy, in_range, score):
    """Prefer a shot now. A previous target can be a wall rather than a defender."""
    passive = (getattr(enemy, "is_structure", False) and enemy.type_id != UnitTypeId.BUNKER
               and not getattr(enemy, "can_attack", False))
    remaining = enemy.health + getattr(enemy, "shield", 0)
    covered = step.focus_fired.get(enemy.tag, 0) >= remaining > 0
    # A last-target bonus must not consume another shot on an already
    # covered enemy when another combatant can be hit immediately.
    return in_range, in_range and not passive, not covered, score


def _claim_shot(step, unit, target, in_range):
    # Credit at most one in-range shot before the next micro update. Short
    # cooldowns can finish between observations, especially for melee units.
    window = getattr(getattr(step, "client", None), "game_step", 0)
    if in_range and 0 <= getattr(unit, "weapon_cooldown", 0) <= window:
        damage = getattr(unit, "calculate_damage_vs_target", None)
        if damage:
            step.focus_fired[target.tag] = step.focus_fired.get(target.tag, 0) + damage(target)[0]


class DefaultMicroMethods:
    @staticmethod
    def local_contact(group, enemy, unit_values):
        """Global allied vision is not a local engagement for this army."""
        if (not enemy.is_visible or enemy.is_memory or enemy.is_snapshot
                or enemy.is_hallucination):
            return False
        return any(unit.distance_to(enemy) <= max(
            float(getattr(unit, 'sight_range', 10)),
            float(unit_values.real_range(unit, enemy)),
            float(unit_values.real_range(enemy, unit)),
        ) for unit in group.units)

    @staticmethod
    def local_enemy_groups(group, enemy_groups, unit_values):
        return [enemies for enemies in enemy_groups if any(
            DefaultMicroMethods.local_contact(group, enemy, unit_values)
            for enemy in enemies.units)]

    @staticmethod
    def handle_groups(combat: "GroupCombatManager", target: Point2, move_type=MoveType.Assault):
        total_power = ExtendedPower(combat.unit_values)

        for group in combat.own_groups:
            total_power.add_power(group.power)

        for group in combat.own_groups:
            if not combat.rules.regroup or combat.regroup_threshold <= 0:
                # Skip all regroup logic
                if move_type in {MoveType.DefensiveRetreat, MoveType.PanicRetreat}:
                    combat.move_to(group, target, move_type)
                else:
                    combat.attack_to(group, target, move_type)
                continue

            center = group.center
            local_groups = DefaultMicroMethods.local_enemy_groups(group, combat.enemy_groups, combat.unit_values)
            closest_enemies = group.closest_target_group(local_groups)
            own_closest_group = combat.closest_group(center, combat.own_groups)

            if closest_enemies is None:
                if move_type in {MoveType.DefensiveRetreat, MoveType.PanicRetreat}:
                    combat.move_to(group, target, move_type)
                else:
                    combat.attack_to(group, target, move_type)
            else:
                power = group.power
                enemy_power = ExtendedPower(combat.unit_values)
                enemy_power.add_units(closest_enemies.units)

                is_in_combat = group.is_in_combat(closest_enemies)

                if move_type == MoveType.DefensiveRetreat or move_type == MoveType.PanicRetreat:
                    combat.move_to(group, target, move_type)
                    continue

                if power.power > combat.regroup_threshold * total_power.power:
                    # Most of the army is here
                    if group.is_too_spread_out() and not is_in_combat and enemy_power.power > 5:
                        combat.regroup(group, group.center)
                    else:
                        combat.attack_to(group, target, move_type)

                elif move_type == MoveType.Push:
                    # Don't worry about closest enemies if we are pushing
                    combat.attack_to(group, target, move_type)

                elif is_in_combat:
                    if not power.is_enough_for(enemy_power, 0.75):
                        # Regroup if possible

                        if own_closest_group:
                            combat.move_to(group, own_closest_group.center, MoveType.ReGroup)
                        else:
                            # fight to bitter end
                            combat.attack_to(group, closest_enemies.center, move_type)
                    else:
                        combat.attack_to(group, closest_enemies.center, move_type)
                else:
                    # if self.faster_group_should_regroup(group, own_closest_group):
                    #     self.move_to(group, own_closest_group.center, MoveType.ReGroup)

                    if group.power.is_enough_for(combat.all_enemy_power, 0.85):
                        # We have enough units here to crush everything the enemy has
                        combat.attack_to(group, closest_enemies.center, move_type)
                    else:
                        # Regroup if possible
                        if move_type == MoveType.Assault:
                            # Group towards attack target
                            own_closest_group = combat.closest_group(target, combat.own_groups)
                        else:
                            # Group up with closest group
                            own_closest_group = combat.closest_group(center, combat.own_groups)

                        if own_closest_group:
                            combat.move_to(group, own_closest_group.center, MoveType.ReGroup)
                        else:
                            # fight to bitter end
                            combat.attack_to(group, closest_enemies.center, move_type)

    @staticmethod
    def init_micro_group(
        step: MicroStep, group: CombatUnits, units: Units, enemy_groups: List[CombatUnits], move_type: MoveType
    ):
        ready_to_attack = 0

        enemy_groups = DefaultMicroMethods.local_enemy_groups(group, enemy_groups, step.unit_values)
        step.closest_group = group.closest_target_group(enemy_groups)
        if step.closest_group:
            step.closest_group_distance = group.center.distance_to(step.closest_group.center)
        else:
            step.closest_group_distance = 100000
        step.enemy_groups = enemy_groups
        step.center = units.center
        step.enemies_near_by = step.knowledge.unit_cache.enemy_in_range(
            step.center, 15 + len(group.units) * 0.1).filter(
                lambda enemy: enemy.is_visible and not enemy.is_memory
                and not enemy.is_snapshot and not enemy.is_hallucination
                and DefaultMicroMethods.local_contact(group, enemy, step.unit_values))

        step.engaged_power.add_units(step.enemies_near_by)

        engage_count = 0
        can_engage_count = 0
        step.attack_range = 0
        step.enemy_attack_range = 0
        attack_range_count = 0
        enemy_attack_range_count = 0

        for unit in units:
            closest_distance = 1000
            if step.ready_to_shoot(unit):
                ready_to_attack += 1

            engage_added = False
            can_engage_added = False
            for enemy_near in step.enemies_near_by:  # type: Unit
                d = enemy_near.distance_to(unit)
                if d < closest_distance:
                    step.closest_units[unit.tag] = enemy_near
                    closest_distance = d

                att_range = step.unit_values.real_range(enemy_near, unit)
                step.enemy_attack_range += att_range
                enemy_attack_range_count += 1
                if not engage_added and d < att_range:
                    engage_count += 1
                    engage_added = True

                att_range = step.unit_values.real_range(unit, enemy_near)
                step.attack_range += att_range
                attack_range_count += 1

                if not can_engage_added and d < att_range:
                    can_engage_count += 1
                    can_engage_added = True

        if attack_range_count > 0:
            step.attack_range = step.attack_range / attack_range_count

        if enemy_attack_range_count > 0:
            step.enemy_attack_range = step.enemy_attack_range / enemy_attack_range_count

        step.ready_to_attack_ratio = ready_to_attack / len(units)
        step.engage_ratio = engage_count / len(units)
        step.can_engage_ratio = can_engage_count / len(units)

    @staticmethod
    def focus_fire(
        step: MicroStep, unit: Unit, current_command: Action, prio: Optional[Dict[UnitTypeId, int]]
    ) -> Action:
        shoot_air = step.unit_values.can_shoot_air(unit)
        shoot_ground = step.unit_values.can_shoot_ground(unit)

        lookup = step.max_range(unit) + 3 if hasattr(step, "max_range") else step.min_range(unit) + 3
        enemies = step.cache.enemy_in_range(unit.position, lookup)

        last_target = step.last_targeted(unit)

        if step.move_type == MoveType.Push:
            # If MoveType.Push don't attack anything behind us unless it's in range.
            distance_to_target = unit.distance_to(current_command.target)

            def valid_push_target(enemy):
                reach = step.unit_values.real_range(unit, enemy)
                behind = enemy.distance_to(current_command.target) > distance_to_target
                return not behind or (reach > 0 and enemy.distance_to(unit) <= reach)

            # If we're in range of the target we can attack behind
            if distance_to_target > lookup - 3:
                enemies = enemies.filter(valid_push_target)

        if not enemies:
            # No enemies to shoot at
            return current_command

        best_target: Optional[Unit] = None
        best = (False, False, False, 0.0)
        for enemy in enemies:  # type: Unit
            if enemy.type_id in ignored_types:
                continue

            ai = getattr(step, 'ai', None)
            if not step.is_target(enemy) or invalid_target(ai, enemy) or tag_on_cooldown(ai, unit, enemy):
                continue

            reach = step.unit_values.real_range(unit, enemy)
            in_range = reach > 0 and unit.distance_to(enemy) <= reach
            if (step.move_type == MoveType.ReGroup and not current_command.is_attack
                    and not in_range):
                continue  # A local shot may interrupt regrouping; a chase may not.

            air_target = enemy.is_flying or enemy.type_id == UnitTypeId.VIKINGFIGHTER
            if enemy.type_id == UnitTypeId.COLOSSUS:
                if not (shoot_air or (shoot_ground and not ground_target_blocked(ai, enemy))):
                    continue
            else:
                if not shoot_air and ground_target_blocked(ai, enemy):
                    continue
                if not shoot_ground and not air_target:
                    continue

            if enemy.type_id in changelings:
                value = 1
            elif prio:
                # A missing entry must not make a wounded unit in range
                # ineligible for a shot. Preserve explicit penalties and pursuit.
                default = 0 if in_range and not enemy.is_structure else -1
                value = prio.get(enemy.type_id, default) * (1 - enemy.shield_health_percentage)
            else:
                value = 2 * step.unit_values.power_by_type(enemy.type_id, 1 - enemy.shield_health_percentage)
            score = value + (1 - enemy.position.distance_to(unit) / lookup)
            if enemy.tag == last_target:
                score += 3

            priority = _shot_priority(step, enemy, in_range, score)
            if score > 0 and priority > best:
                best_target = enemy
                best = priority

        if best_target:
            _claim_shot(step, unit, best_target, best[0])
            return Action(best_target, True)

        return current_command

    @staticmethod
    def melee_focus_fire(
        step: MicroStep, unit: Unit, current_command: Action, prio: Optional[Dict[UnitTypeId, int]]
    ) -> Action:
        ground_range = step.unit_values.ground_range(unit)
        lookup = ground_range + 3
        enemies = step.cache.enemy_in_range(unit.position, lookup)

        last_target = step.last_targeted(unit)

        if not enemies:
            # No enemies to shoot at
            return current_command

        def melee_value(u: Unit, in_range: bool):
            val = 1 - u.shield_health_percentage
            if in_range:
                val += 2
            if step.knowledge.enemy_race == Race.Terran and u.is_structure and u.build_progress < 1:
                # if building isn't finished, focus on the possible scv instead
                val -= 2
            return val

        close_enemies = enemies

        if step.move_type == MoveType.Push:
            # If Push, ignore targets behind us, unless we can hit them right now.
            distance_to_target = unit.distance_to(current_command.target)

            def valid_push_target(enemy):
                if enemy.is_flying:
                    return False
                r = step.unit_values.ground_range(unit) + unit.radius + enemy.radius
                behind = enemy.distance_to(current_command.target) > distance_to_target
                return not behind or enemy.distance_to(unit) <= r

            if distance_to_target > 3:
                close_enemies = close_enemies.filter(valid_push_target)

        best_target: Optional[Unit] = None
        best = (False, False, False, 0.0)

        for enemy in close_enemies:  # type: Unit
            if enemy.type_id in ignored_types:
                continue

            ai = getattr(step, 'ai', None)
            if (not step.is_target(enemy) or invalid_target(ai, enemy)
                    or tag_on_cooldown(ai, unit, enemy) or ground_target_blocked(ai, enemy)):
                continue

            reach = step.unit_values.real_range(unit, enemy)
            distance = unit.distance_to(enemy)
            in_range = reach > 0 and distance <= reach
            if step.move_type == MoveType.ReGroup and not current_command.is_attack and not in_range:
                continue
            score = melee_value(enemy, in_range) + (1 - distance / lookup)
            if enemy.tag == last_target:
                score += 1

            priority = _shot_priority(step, enemy, in_range, score)
            if score > 0 and priority > best:
                best_target = enemy
                best = priority

        if best_target:
            _claim_shot(step, unit, best_target, best[0])
            return Action(best_target, True)

        return current_command

    @staticmethod
    def ready_to_shoot(step: MicroStep, unit: Unit) -> bool:
        if step.ai.realtime:
            delay_to_shoot = 4.5  # 3 + 1.5 to be on the safe side of things
        else:
            delay_to_shoot = step.client.game_step + 1.5

        if unit.type_id == UnitTypeId.CYCLONE:
            if step.cd_manager.is_ready(unit.tag, AbilityId.CANCEL_LOCKON):
                return False

        if unit.type_id == UnitTypeId.DISRUPTOR:
            return step.cd_manager.is_ready(unit.tag, AbilityId.EFFECT_PURIFICATIONNOVA)

        if unit.type_id == UnitTypeId.ORACLE:
            tick = step.ai.state.game_loop % 16
            return tick < 8

        if unit.type_id == UnitTypeId.CARRIER:
            tick = step.ai.state.game_loop % 32
            return tick < 8

        return unit.weapon_cooldown <= delay_to_shoot
