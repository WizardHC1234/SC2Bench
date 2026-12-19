from typing import TYPE_CHECKING, NamedTuple, Optional

from sc2.data import ActionResult, Race
from sc2.ids.ability_id import AbilityId
from sharpy.general.zone import Zone
from sharpy.managers.core.roles import UnitTask
from sharpy.managers.core import ZoneManager, UnitRoleManager
from sharpy.interfaces import IIncomeCalculator, IGatherPointSolver
from sc2.ids.unit_typeid import UnitTypeId
from sc2.unit import Unit, UnitOrder
from .act_base import ActBase
from .build_location_recovery import BuildLocationRecovery
from sharpy.sc2math import to_new_ticks

if TYPE_CHECKING:
    from sharpy.knowledges import *


def get_new_townhall_type(race: Race):
    if race == Race.Zerg:
        return UnitTypeId.HATCHERY
    elif race == Race.Protoss:
        return UnitTypeId.NEXUS
    elif race == Race.Terran:
        return UnitTypeId.COMMANDCENTER


train_worker_abilitites = {AbilityId.NEXUSTRAIN_PROBE, AbilityId.COMMANDCENTERTRAIN_SCV}
_SITE_RETRY_SECONDS = 10.0


class _SiteRetry(NamedTuple):
    until: float
    worker_tag: int
    paused: bool


class Expand(BuildLocationRecovery, ActBase):
    gather_manager: IGatherPointSolver
    zone_manager: ZoneManager
    income_calculator: IIncomeCalculator
    roles: UnitRoleManager

    def __init__(
        self,
        to_count: int,
        priority: bool = False,
        consider_worker_production: bool = True,
        priority_base_index: Optional[int] = None,
    ):
        assert isinstance(to_count, int)
        self.priority_base_index = priority_base_index
        self.to_count: int = to_count
        self.builder_tag: Optional[int] = None
        self.priority = priority
        self.consider_worker_production = consider_worker_production
        self.waiting_reason: Optional[str] = None
        self._last_build_order = None
        self._crossing = None

        super().__init__()

    @property
    def townhall_type(self) -> UnitTypeId:
        return get_new_townhall_type(self.knowledge.my_race)

    @property
    def unit_type(self) -> UnitTypeId:
        return self.townhall_type

    @property
    def current_active_base_count(self) -> int:
        # Keep the absolute target independent of remaining minerals and base
        # upgrades. An unfinished base is committed but not active yet.
        upgraded = {UnitTypeId.LAIR, UnitTypeId.HIVE,
                    UnitTypeId.ORBITALCOMMAND, UnitTypeId.ORBITALCOMMANDFLYING,
                    UnitTypeId.PLANETARYFORTRESS}
        upgrades = {AbilityId.UPGRADETOLAIR_LAIR, AbilityId.UPGRADETOHIVE_HIVE,
                    AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND,
                    AbilityId.UPGRADETOPLANETARYFORTRESS_PLANETARYFORTRESS}
        return sum(
            hall.is_ready or hall.type_id in upgraded
            or any(order.ability.id in upgrades for order in hall.orders)
            for hall in self.ai.townhalls
        )

    async def start(self, knowledge: "Knowledge"):
        await super().start(knowledge)
        self.gather_manager = knowledge.get_required_manager(IGatherPointSolver)
        self.zone_manager = knowledge.get_required_manager(ZoneManager)
        self.income_calculator = knowledge.get_required_manager(IIncomeCalculator)
        self.roles = knowledge.get_required_manager(UnitRoleManager)

    def _retry_state(self, center) -> Optional[_SiteRetry]:
        # Keep failures local to this game and site, even across a cancelled
        # and resubmitted expansion. The exact rejected footprint is tracked
        # separately by BuildLocationRecovery.
        retries = getattr(self.ai, "bench_expansion_retries", {})
        state = retries.get(center)
        if state and state.until > self.ai.time:
            return state
        return None

    def _observe_build_rejection(self):
        order = self._last_build_order
        if not super()._observe_build_rejection():
            return False
        if order and self.waiting_reason == "build_location_rejected":
            center = order.get("site", order["point"])
            previous = self._retry_state(center)
            if not hasattr(self.ai, "bench_expansion_retries"):
                self.ai.bench_expansion_retries = {}
            # First try a different worker and footprint. Two failures at
            # the same mineral line temporarily exclude the entire site.
            self.ai.bench_expansion_retries[center] = _SiteRetry(
                self.ai.time + _SITE_RETRY_SECONDS, order["worker"], previous is not None
            )
        return True

    def _expansion_target(self):
        expand_here: Optional["Zone"] = None
        zone_currently_expanding: Optional["Zone"] = None
        expand_now = False
        zones = self.zone_manager.expansion_zones

        if self.priority_base_index is not None:
            zones = sorted(zones, key=lambda z: z.zone_index == self.priority_base_index, reverse=True)

        retry_site = None
        for zone in zones:  # type: "Zone"
            expanding = self.expanding_in(zone)
            if expand_here is None and zone.should_expand_here and not expanding:
                retry = self._retry_state(zone.center_location)
                if retry and retry.paused:
                    retry_site = retry_site or zone
                elif retry_site is None or zone.safe_expand_here:
                    expand_here = zone
                    expand_now = zone.safe_expand_here
            if expanding:
                zone_currently_expanding = zone
        return expand_here or retry_site, zone_currently_expanding, expand_now

    def execution_blocker(self) -> Optional[str]:
        """Expose the same site gate used by execute, without issuing orders."""
        if self._target_covered():
            return None
        zone, _, safe = self._expansion_target()
        if zone is None:
            return "no_available_expansion"
        if not safe:
            retry = self._retry_state(zone.center_location)
            if retry and retry.paused:
                return "build_location_rejected"
            return "expansion_unsafe"
        return None

    def _target_covered(self) -> bool:
        # The platform counts all physical bases, including construction.
        # ActBase.pending_build only adds workers still travelling to a site.
        needed = self.to_count - len(self.ai.townhalls)
        return needed <= 0 or self.pending_build(self.townhall_type) >= needed

    async def execute(self) -> bool:
        self.waiting_reason = None
        if self._cross_friendly_line() or self._observe_build_rejection():
            return False
        expand_here, zone_currently_expanding, expand_now = self._expansion_target()
        if len(self.ai.townhalls) >= self.to_count:
            # We have expanded enough
            self.clear_worker()
            return True

        if expand_here is None or not self.ai.workers.exists:
            # Cannot expand
            if expand_here is None:
                self.waiting_reason = "no_available_expansion"
            self.clear_worker()
            return False

        if not expand_now:
            retry = self._retry_state(expand_here.center_location)
            if retry and retry.paused:
                self.waiting_reason = "build_location_rejected"
                return False
            self.waiting_reason = "expansion_unsafe"

        worker = self.get_worker_builder(expand_here.center_location, self.builder_tag)

        if worker is None:
            return False

        # Inform our logic that we're looking to expand
        if zone_currently_expanding:
            self.gather_manager.set_expanding_to(zone_currently_expanding.center_location)
        else:
            self.gather_manager.set_expanding_to(expand_here.center_location)

        if self._target_covered():
            if self.has_build_order(worker):
                self.set_worker(worker)
            else:
                self.clear_worker()

            return True

        if expand_now:
            if self.ai.can_afford(self.townhall_type):
                if await self.build_expansion(expand_here):
                    return False
            else:
                self.possibly_move_worker(expand_here)

            cost = self.ai.calculate_cost(self.townhall_type)
            self.knowledge.reserve(cost.minerals, cost.vespene)

        return False

    def possibly_move_worker(self, zone: Zone):
        if not self.priority:
            return
        position = zone.center_location
        worker = self.get_worker_builder(position, self.builder_tag)
        if worker is None:
            return

        d = worker.distance_to(position)
        time = d / to_new_ticks(worker.movement_speed)
        available_minerals = self.ai.minerals - self.knowledge.reserved_minerals

        unit = self.ai._game_data.units[self.townhall_type.value]
        cost = self.ai._game_data.calculate_ability_cost(unit.creation_ability)

        if self.income_calculator.mineral_income > 0 and self.consider_worker_production:
            for town_hall in self.ai.townhalls:  # type: Unit
                # TODO: Zerg(?)
                if town_hall.orders:
                    starting_next_worker_in = -50 / self.income_calculator.mineral_income
                    for order in town_hall.orders:  # type: UnitOrder
                        if order.ability.id in train_worker_abilitites:
                            starting_next_worker_in += 12 * (1 - order.progress)

                    if starting_next_worker_in < time:
                        available_minerals -= 50  # should start producing workers soon now
                else:
                    available_minerals -= 50  # should start producing workers soon now

        if available_minerals + time * self.income_calculator.mineral_income >= cost.minerals:
            # Go wait
            self.set_worker(worker)

            worker.move(position)

    def set_worker(self, worker: Optional[Unit]) -> bool:
        if worker:
            self.roles.set_task(UnitTask.Building, worker)
            self.builder_tag = worker.tag
            return True

        self.builder_tag = None
        return False

    def clear_worker(self):
        if self.builder_tag is not None:
            self.roles.clear_task(self.builder_tag)
            self.builder_tag = None

    def _cross_friendly_line(self):
        """Let a stalled builder pass a friendly line without moving the defenders."""
        order = self._last_build_order
        if not order or "site" not in order or not getattr(self.ai, "units", None):
            return False
        # SCVs already count as constructing while walking to the site;
        # the native order outlives the temporary builder reservation.
        worker = self.cache.by_tag(order["worker"])
        if not worker or worker.tag in self.ai.unit_tags_received_action:
            return False
        rejected = any(e.unit_tag == worker.tag and e.ability_id in order["abilities"]
                       and e.result == ActionResult.CouldntReachTarget.value
                       for e in self.ai.state.action_errors)
        if worker.orders:
            current = worker.orders[0]
            target = current.target
            if (current.ability.id.value not in order["abilities"] or not hasattr(target, "x")
                    or abs(target.x - order["point"].x) > .1 or abs(target.y - order["point"].y) > .1):
                return False
        elif not rejected:
            return False
        center = order["site"]
        distance = worker.distance_to(center)
        best, since = order.get("progress", (float("inf"), 0))
        if not rejected and distance < best - 1:
            order["progress"] = distance, self.ai.time
            return False
        if distance <= 6 or worker.distance_to(order["point"]) <= 5 or (not rejected and self.ai.time - since < 3):
            return False
        if not any(zone.center_location == center and zone.safe_expand_here
                   for zone in self.zone_manager.expansion_zones):
            return False
        if not any(not u.is_flying and u.type_id not in {UnitTypeId.SCV, UnitTypeId.PROBE, UnitTypeId.DRONE}
                   and u.distance_to(worker) <= 3 for u in self.ai.units):
            return False
        field = self.ai.mineral_field.closer_than(10, center)
        if not field:
            return False
        if worker.gather(field.closest_to(center)) is False:
            return False
        self._crossing = (center, worker.tag, self.ai.time + _SITE_RETRY_SECONDS)
        self._last_build_order = None
        self.set_worker(worker)
        return True

    async def build_expansion(self, expand_here: "Zone") -> bool:
        center = expand_here.center_location
        retry = self._retry_state(center)
        if retry and retry.paused:
            self.waiting_reason = "build_location_rejected"
            return False
        worker = self.get_worker_builder(center, self.builder_tag, None, retry.worker_tag) if retry else None
        if worker is None:
            worker = self.get_worker_builder(center, self.builder_tag)

        if worker is not None and self.has_build_order(worker) and not (
            retry and retry.worker_tag == worker.tag
        ):
            # A second expansion must not retarget an en-route builder.
            worker = self.get_worker_builder(center, None, None, worker.tag)
            if worker is not None and self.has_build_order(worker):
                return False

        if worker is not None:
            if self._crossing:
                site, tag, until = self._crossing
                if (worker.tag == tag and site == center and self.ai.time < until
                        and worker.distance_to(center) > 6 and worker.is_gathering):
                    self.set_worker(worker)
                    return False
                self._crossing = None
            position = await self.checked_position(expand_here.center_location, max_distance=4)
            if position is None:
                if retry:
                    self.ai.bench_expansion_retries[center] = retry._replace(paused=True)
                    self.waiting_reason = "build_location_rejected"
                return False
            self.print(f"Expanding to {position}")
            self.set_worker(worker)
            self._remember_build(worker, position)
            self._last_build_order["site"] = center
            worker.build(self.townhall_type, position)
            return True
        return False

    async def debug_actions(self):
        if self.builder_tag is not None:
            worker: Unit = self.cache.by_tag(self.builder_tag)

            if worker and worker.orders:
                moving_status = ""
                for order in worker.orders:
                    if moving_status != "":
                        moving_status += ", "
                    moving_status += order.ability.id.name
                self.client.debug_text_world(moving_status, worker.position3d)

    def expanding_in(self, zone: "Zone") -> bool:
        """Are we already expanding to this location?"""
        creation_ability: AbilityId = self.ai._game_data.units[self.townhall_type.value].creation_ability
        for worker in self.ai.workers:
            for order in worker.orders:
                if order.ability.id == creation_ability.id:
                    if (hasattr(order.target, "x") and hasattr(order.target, "y")
                            and (order.target.x - zone.center_location.x) ** 2
                            + (order.target.y - zone.center_location.y) ** 2 <= 16):
                        return True

        return False
