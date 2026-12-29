"""Human-readable model input; canonical Observation remains structured.

Inspired by Commander's summaries and zone/production tables, with no runtime
dependency on Commander or derived intel.
"""
from collections import Counter
from itertools import groupby
from math import ceil
from typing import Any

from sc2bench_env.catalog.aliases import formatting_only
from sc2bench_env.catalog.prerequisites import prerequisite_keys
from sc2bench_env.catalog import races as catalogs
from sc2bench_env.interface.feedback import CAST_ACTIONS, orbital_cast_budget
from sc2bench_env.interface.observations import LONG_PRODUCTION_QUEUE
from sc2bench_env.interface.races import SUPPORTED_OWN_RACES


def value(item: Any) -> str:
    if item is None:
        return "unknown"
    if isinstance(item, bool):
        return "yes" if item else "no"
    if isinstance(item, float):
        return f"{item:.2f}".rstrip("0").rstrip(".")
    return str(item).replace("\n", " ").replace("|", "/")


def energy_value(energy):
    """Keep the display below a cast threshold until it is actually reached."""
    return value(int(energy * 10) / 10) if isinstance(energy, float) else value(energy)


def combat_phase_text(phase):
    """Contact flags do not establish weapon fire or successful defense."""
    return {"engaging": "enemy contact", "guarding": "no enemy contact reported"}.get(phase, value(phase))


def home_contact_text(row):
    """The home pool's contact flag only describes its own members."""
    if not row.get("alive", row.get("free")):
        return ""
    phase = row.get("phase")
    return {"engaging": "enemy contact near group_0 or its rally point",
            "guarding": "no enemy contact reported by group_0"}.get(phase, "")


def label(key):
    ability_labels = {
        "scan_ready": "Orbitals with scan energy",
        "mule_ready": "Orbitals with MULE energy",
        "mule_target_count": "Eligible mineral lines for MULEs",
        "supply_drop_targets": "Supply depots eligible for supply drop",
        "chrono_ready": "Nexuses with Chrono energy",
        "chrono_targets": "Eligible Chrono Boost targets",
        "inject_queens": "Available Queens for Inject",
        "inject_targets": "Eligible town halls for Inject",
        "inject_pending": "Unconfirmed inject casts",
        "pending_casts": "Submitted casts awaiting confirmation",
        "recall_ready": "Main Nexus with Recall energy",
        "spawn_creep_tumor_ready": "Available creep tumor casters",
    }
    if key in ability_labels:
        return ability_labels[key]
    return str(key).replace("_", " ").capitalize()


def counts(items):
    if items is None:
        return "unknown"
    return ", ".join(f"{name} {value(count)}" for name, count in sorted(items.items())) or "none"


def completed_buildings(items):
    """Zone building counts include structures still under construction."""
    pending = items.get("under_construction") or {}
    return {name: n - pending.get(name, 0) for name, n in (items.get("buildings") or {}).items()
            if n > pending.get(name, 0)}


def content(items):
    if items is None:
        return "unknown"
    if "under_construction" in items:
        parts = []
        if items.get("units"):
            parts.append("units in this zone: " + counts(items["units"]))
        ready = completed_buildings(items)
        if ready:
            parts.append("completed buildings: " + counts(ready))
        if items["under_construction"]:
            parts.append("under construction: " + counts(items["under_construction"]))
        return "; ".join(parts) or "none"
    parts = [f"{key}: {counts(items.get(key))}" for key in ("units", "buildings")
             if items.get(key) is None or items.get(key)]
    if items.get("deployed"):
        parts.append("of these, " + counts(items["deployed"]))
    return "; ".join(parts) or "none"


def fields(items, indent=""):
    """Readable fallback preserves extra/race-specific fields without JSON."""
    lines = []
    for key, item in items.items():
        title = label(key)
        if isinstance(item, dict):
            if key in {"requested", "available", "missing", "units", "alive", "chrono_targets", "pending_casts"} and all(
                    isinstance(number, (int, float)) for number in item.values()):
                lines.append(f"{indent}{title}: {counts(item)}")
                continue
            lines.append(f"{indent}{title}:")
            lines.extend(fields(item, indent + "  ") if item else [indent + "  none"])
        elif isinstance(item, list):
            if all(not isinstance(entry, (dict, list)) for entry in item):
                display = energy_value if key.endswith("_energies") else value
                lines.append(f"{indent}{title}: {', '.join(display(entry) for entry in item) or 'none'}")
            else:
                lines.append(f"{indent}{title}:")
                for index, entry in enumerate(item, 1):
                    lines.extend(fields({str(index): entry}, indent + "  "))
        else:
            lines.append(f"{indent}{title}: {value(item)}")
    return lines


def extras(row, known, prefix="  "):
    return fields({key: item for key, item in row.items() if key not in known}, prefix)


def table(rows, columns):
    """Each column is (label, source key, optional renderer)."""
    if not rows:
        return ["none"]
    lines = [" | ".join(column[0] for column in columns)]
    for row in rows:
        lines.append(" | ".join((column[2] if len(column) > 2 else value)(row.get(column[1]))
                                for column in columns))
        lines.extend(extras(row, {column[1] for column in columns}))
    return lines


def time_clock(seconds):
    """mm:ss clock used by the Brief Game line."""
    if seconds is None:
        return "unknown"
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def resource_amount(item):
    """Make confirmed exhaustion explicit while preserving unknown values."""
    if resource_depleted(item):
        return "depleted"
    return value(item)


def resource_depleted(item):
    return isinstance(item, (int, float)) and not isinstance(item, bool) and item == 0


def resource_lines(rows):
    if not rows:
        return ["none"]
    compact = all(
        "minerals_initial" not in row and "vespene_initial" not in row
        for row in rows
    )
    if compact:
        lines = ["Base resources:"]
        for row in rows:
            lines.append(
                f"- {value(row.get('zone_id'))}: "
                f"minerals {resource_amount(row.get('minerals_remaining'))}; "
                f"vespene {resource_amount(row.get('vespene_remaining'))}; "
                f"own gas structures {value(row.get('owned_gas_structure_count'))}; "
                f"unoccupied geysers {value(row.get('available_geyser_slots'))}"
            )
            lines.extend(extras(row, {
                "zone_id", "minerals_remaining", "vespene_remaining",
                "owned_gas_structure_count", "available_geyser_slots",
            }))
        return lines
    def ratio(row, prefix):
        remaining = row.get(f"{prefix}_remaining")
        initial = row.get(f"{prefix}_initial")
        rendered = "/".join("?" if item is None else value(item)
                            for item in (remaining, initial))
        return f"depleted ({rendered})" if resource_depleted(remaining) else rendered
    lines = ["Base resources (remaining/initial; ? = unknown):",
             "Zone | Minerals | Vespene gas | Geyser slots | Owned gas structures | Unoccupied geysers | Resource visibility"]
    known = {"zone_id", "minerals_remaining", "minerals_initial", "vespene_remaining",
             "vespene_initial", "geyser_slots", "owned_gas_structure_count",
             "available_geyser_slots", "resource_visibility"}
    for row in rows:
        lines.append(" | ".join([value(row.get("zone_id")), ratio(row, "minerals"), ratio(row, "vespene"),
                                 *[value(row.get(key)) for key in ("geyser_slots", "owned_gas_structure_count",
                                                                  "available_geyser_slots", "resource_visibility")]]))
        lines.extend(extras(row, known))
    return lines


def _group_sort_key(item):
    name = item[0]
    suffix = name.removeprefix("group_")
    return (int(suffix) if suffix.isdigit() else float("inf"), name)


def army_order_text(style, target):
    if style == "clear":
        return "clear" + (f" -> {target}" if target else "")
    return f"{value(style)} {value(target)}"


def paused_order_text(row):
    """Show why a group has paused while retaining its current order."""
    if row.get("phase") == "awaiting_escort":
        return f"attack {value(row.get('target'))}; paused for lack of armed support"
    defenders = row.get("auto_defense_units")
    if defenders and defenders == row.get("alive"):
        if (row.get("style") == "defend" and row.get("target")
                and row.get("auto_defense_targets") == {row["target"]: sum(defenders.values())}):
            return f"defend {row['target']}; automatic defense of the same zone"
        return f"{army_order_text(row.get('style'), row.get('target'))}; paused for automatic defense"
    return None


def order_activity(row):
    phase = row.get("phase") or row.get("status")
    if row.get("auto_defense_units") and not paused_order_text(row):
        return "partial automatic defense"
    recovery = row.get("battlecruiser_recovery") or {}
    if recovery and phase not in {"withdrawing", "recall_pending"}:
        if recovery.get("jumping") == sum((row.get("alive") or {}).values()):
            return "using Tactical Jump"
        if recovery.get("repair_target") == sum((row.get("alive") or {}).values()):
            return "targeted for repair"
        if (recovery.get("critical") == sum((row.get("alive") or {}).values())
                and row.get("style") in {"attack", "clear"}):
            return "critical HP, automatic recovery takes priority"
        if phase == "executing":
            return "order active"
    return combat_phase_text(phase)


def clear_search_lines(row):
    search = row.get("search")
    if not isinstance(search, dict) or row.get("phase") in {"withdrawing", "recall_pending"} or paused_order_text(row):
        return []
    detail = []
    if search.get("target_kind"):
        detail.append(str(search["target_kind"]).replace("_", " "))
    if search.get("position") is not None:
        detail.append(f"at {value(search['position'])}")
    detail.append(f"points inspected {search.get('visited', 0)}/{search.get('total', 0)}")
    if search.get("skipped"):
        detail.append(f"points skipped {search['skipped']}")
    detail.append(f"sweeps {search.get('sweeps', 0)}")
    lines = ["  Search: " + "; ".join(detail)]
    parties = search.get("parties")
    if isinstance(parties, (list, tuple)) and parties:
        lines.append("  Search parties: " + "; ".join(
            f"{value(party.get('units'))} units -> {value(party.get('zone'))}"
            for party in parties if isinstance(party, dict)
        ))
    if search.get("blocked"):
        lines.append("  Search obstacles: " + "; ".join(
            f"{reason.replace('_', ' ')} {count}" for reason, count in search["blocked"].items()
        ))
    return lines


def automatic_defense_detail(row, render_counts=counts):
    detail = render_counts(row["auto_defense_units"])
    targets = row.get("auto_defense_targets")
    if targets:
        detail += " | Defense targets: " + ", ".join(f"{zone} ({n})" for zone, n in sorted(targets.items()))
    return detail


def group_position_lines(row, *, brief=False):
    lines = []
    alive = {unit for unit, n in (row.get("alive") or {}).items() if n}
    if row.get("phase") != "awaiting_escort" and row.get("style") in {"attack", "clear"} and alive and alive <= {
        "medivac", "raven", "observer", "warp_prism", "overseer", "transport_overlord", "viper"
    }:
        lines.append("  No basic attacks among remaining group members")
    if row.get("auto_defense_units"):
        borrowed = row["auto_defense_units"]
        lines.append(f"  Of these, assigned to automatic defense: {automatic_defense_detail(row)}")
        remaining = {k: n - borrowed.get(k, 0) for k, n in (row.get("alive") or {}).items()
                     if n > borrowed.get(k, 0)}
        if remaining:
            lines.append(f"  Other members: {counts(remaining)}")
    if row.get("below_half_health"):
        lines.append(f"  Below 50% health including shields: {row['below_half_health']}")
    if row.get("target_in_range"):
        scope = " (automatic defenders only)" if row.get("only_defenders_in_range") else ""
        lines.append(f"  Visible enemy in weapon range{scope}")
    cooling = {} if brief else row.get("weapon_cooldowns") or {}
    if cooling.get("members"):
        lines.append(f"  Active weapon cooldowns now: {counts(cooling['members'])}")
    if cooling.get("auto_defense"):
        lines.append(f"  Active weapon cooldowns (automatic defenders): {counts(cooling['auto_defense'])}")
    recall = row.get("recall") or {}
    if recall.get("status") == "pending" and recall.get("waiting_for"):
        reason = {"automatic_defense": "members assigned to automatic defense",
                  "combat": "members in weapon contact",
                  "clear_recall_area": "other units in the recall area",
                  "nexus_busy": "main Nexus busy"}.get(recall["waiting_for"], recall["waiting_for"])
        lines.append(f"  Recall delayed by {reason}")
    elif recall.get("status") == "submitted":
        lines.append("  Nexus Recall submitted, arrival unconfirmed")
    elif recall.get("status") == "failed":
        lines.append(f"  Nexus Recall failed ({value(recall.get('failure'))})")
    elif recall.get("status") == "confirmed":
        lines.append(f"  Nexus Recall confirmed, {value(recall.get('arrived'))} arrived")
    zones = row.get("members_by_zone")
    if zones:
        distribution = ", ".join(f"{z} {n}" for z, n in zones.items())
        lines.append(f"  On-map members by zone: {distribution}")
    elif not brief:
        lines.append(f"  Current zone: {value(row.get('nearest_zone'))}")
    recovery = row.get("battlecruiser_recovery")
    if recovery:
        states = (("jumping", "using Tactical Jump"), ("repair_target", "targeted for repair"),
                  ("critical_no_crew", "below 30% HP, no repair crew"),
                  ("critical", "others below 30% HP" if len(recovery) > 1 else "below 30% HP"))
        details = ", ".join(f"{recovery[key]} {text}" for key, text in states if recovery.get(key))
        lines.append(f"  Battlecruisers in this group: {details}")
    if row.get("regrouping"):
        lines.append(f"  Of these living units, still regrouping: {counts(row['regrouping'])}")
    return lines


def combat_lines(groups):
    if not groups:
        return ["none"]
    lines = []
    for group, row in sorted(groups.items(), key=_group_sort_key):
        transition = row.get("order_transition")
        holding_after_attack = (
            isinstance(transition, dict)
            and transition.get("from") == "attack"
            and transition.get("to") == "defend"
            and transition.get("reason") == "target_confirmed_clear"
        )
        members = counts(row.get("alive")) if "alive" in row else None
        lines.append(f"{group}: {members}" if members is not None else f"{group}:")
        lines.extend(group_position_lines(row))
        if group == "group_0":
            lines.append(f"  Home rally target: {value(row.get('target'))}; not an observed unit location")
            if contact := home_contact_text(row):
                lines.append(f"  Contact: {contact}")
        elif row.get("phase") == "recall_pending":
            lines.append("  Return requested, Nexus Recall pending")
        elif row.get("phase") == "withdrawing":
            lines.append(f"  Current activity: withdrawing to {row.get('withdraw_target') or 'home'}")
        elif paused := paused_order_text(row):
            lines.append(f"  Current order: {paused}")
        elif holding_after_attack:
            lines.append(f"  Follow-up order: defend {value(row.get('target'))}")
            if "holding_seconds" in row:
                lines.append(f"  Defend order age: {value(row.get('holding_seconds'))} s")
            lines.append(
                f"  Previous order: attack {value(row.get('target'))} — completed"
            )
        else:
            lines.append(
                f"  Current order: {army_order_text(row.get('style'), row.get('target'))} — {value(row.get('status'))}"
            )
            if row.get("phase") and (row.get("style") == "clear" or row.get("auto_defense_units")
                                     or row.get("battlecruiser_recovery")):
                lines.append(f"  Phase: {order_activity(row)}")
            if "order_seconds" in row:
                lines.append(f"  Current order duration: {value(row.get('order_seconds'))} s")
        if "requested" in row:
            lines.append(f"  Originally requested: {counts(row['requested'])}")
        lines.extend(clear_search_lines(row))
        if "assigned" in row:
            lines.append(f"  Assigned to outbound order: {value(row['assigned'])}")
        if isinstance(transition, dict):
            if not holding_after_attack:
                lines.append(
                    f"  Order transition: {value(transition.get('from'))} -> "
                    f"{value(transition.get('to'))}; reason {value(transition.get('reason'))}"
                )
        if "visible_enemy_nearby" in row:
            nearby = row["visible_enemy_nearby"]
            lines.append("  Visible enemies within 15 of on-map members: " + (
                f"units {value(nearby.get('units'))}; buildings {value(nearby.get('buildings'))}"
                if nearby is not None else "unknown"))
            if row.get("contact_only_near_defenders"):
                lines[-1] += " (only near automatic defenders)"
        if "weapon_cooldown_active_count" in row and not row.get("weapon_cooldowns"):
            lines.append(f"  Members with active weapon cooldown: {value(row['weapon_cooldown_active_count'])}")
        for key in ("cloaked", "forms", "skill_evidence"):
            if key in row:
                lines.append(f"  {label(key)}: {counts(row[key])}")
        if "transport" in row:
            transport = row["transport"]
            lines.append(f"  Transport activity: {value(transport.get('activity'))}; "
                         f"currently loaded: {counts(transport.get('loaded_units'))}")
            lines.extend(extras(transport, {"activity", "loaded_units"}, "    "))
        lines.extend(extras(row, {"status", "style", "target", "phase", "alive", "requested",
                                 "nearest_zone", "members_by_zone", "regrouping", "battlecruiser_recovery",
                                 "below_half_health", "target_in_range", "only_defenders_in_range",
                                 "assigned", "visible_enemy_nearby",
                                 "weapon_cooldown_active_count", "weapon_cooldowns", "cloaked", "forms", "skill_evidence",
                                 "transport", "order_transition", "attack_result", "holding_seconds", "withdraw_target",
                                 "order_seconds", "search", "auto_defense_units", "auto_defense_targets",
                                 "contact_only_near_defenders", "recall"}))
    return lines


def _supply_status(economy):
    cap, left = economy.get("supply_cap"), economy.get("supply_left")
    if cap == 200:
        status = "Maximum supply reached" if left == 0 else "Cap at maximum"
        return f" | {status}. Supply providers cannot raise the cap above 200."
    return "; SUPPLY BLOCKED" if type(left) is int and left <= 0 else ""


def _worker_limit_lines(economy):
    limits = economy.get("worker_assignment_limits")
    if not limits:
        return []
    if limits[0]["reason"] == "no_dropoff":
        return ["Resource delivery: no completed base on the ground"]
    labels = {"no_base": "zone not controlled", "evacuation": "evacuation",
              "unsafe": "site unsafe", "transfer": "transfer unsafe",
              "no_workers": "no available workers for reassignment"}
    parts = [f"{row['zone_id']} {row['resource']} ({labels.get(row['reason'], row['reason'])})"
             for row in limits]
    return ["Worker assignment limited: " + "; ".join(parts)]


def brief_economy_lines(economy, *, race="terran"):
    """Account balances and harvesting rates. Unmined deposits belong to zones."""
    if not isinstance(economy, dict):
        return ["unknown"]
    worker_name = {
        "terran": "SCVs", "protoss": "Probes", "zerg": "Drones",
    }.get(race, "workers")
    bases, gas = [], []
    if any(economy.get(k) is not None for k in ("bases_ready", "bases_building")):
        bases.append(f"Bases: {value(economy.get('bases_ready'))} completed | "
                     f"{value(economy.get('bases_building'))} under construction")
    if any(economy.get(k) is not None for k in ("gas_sites_operational", "gas_sites_building", "gas_sites_buildable")):
        gas.append(f"Gas sites: {value(economy.get('gas_sites_operational'))} operational | "
                   f"{value(economy.get('gas_sites_building'))} under construction | "
                   f"{value(economy.get('gas_sites_buildable'))} available to build")
    return [
        *bases,
        f"Workers: {value(economy.get('worker_count'))} {worker_name} | "
        f"Not gathering: {value(economy.get('workers_other'))}",
        "Resource | Stockpile | Est. income/min | Current workers | Ideal workers",
        f"Minerals | {value(economy.get('minerals'))} | {value(economy.get('mineral_income_per_minute'))} | "
        f"{value(economy.get('workers_on_minerals'))} | {value(economy.get('mineral_worker_saturation'))}",
        f"Gas | {value(economy.get('vespene'))} | {value(economy.get('vespene_income_per_minute'))} | "
        f"{value(economy.get('workers_on_vespene'))} | {value(economy.get('vespene_worker_saturation'))}",
        *gas,
        *_worker_limit_lines(economy),
        f"Supply: {value(economy.get('supply_used'))}/{value(economy.get('supply_cap'))} | "
        f"Available: {value(economy.get('supply_left'))}"
        + _supply_status(economy),
        f"Army supply (including production): {value(economy.get('army_supply'))}",
    ]


def brief_combat_lines(groups):
    """Group core summary used by Brief OBS (plan section 4.5)."""
    if not groups:
        return ["none"]
    outbound_count = sum(
        name != "group_0" and isinstance(row, dict)
        for name, row in groups.items()
    )
    lines = [f"Outbound groups: {outbound_count}"]
    for group, row in sorted(groups.items(), key=_group_sort_key):
        if not isinstance(row, dict):
            lines.append(f"{group}: {value(row)}")
            continue
        transition = row.get("order_transition")
        holding_after_attack = (
            isinstance(transition, dict)
            and transition.get("from") == "attack"
            and transition.get("to") == "defend"
            and transition.get("reason") == "target_confirmed_clear"
        )
        style = value(row.get("style"))
        target = value(row.get("target"))
        phase = order_activity(row)
        header = f"{group}: {army_order_text(row.get('style'), row.get('target'))}; {phase}"
        if group == "group_0":
            header = f"{group}: home pool; rally target {target}"
            if row.get("phase") == "engaging" and (contact := home_contact_text(row)):
                header += f"; {contact}"
        nearest = None if row.get("members_by_zone") else row.get("nearest_zone")
        withdrawing = row.get("phase") == "withdrawing"
        pending = row.get("phase") == "recall_pending"
        paused = paused_order_text(row) if group != "group_0" else None
        if pending:
            header = f"{group}: return requested, Nexus Recall pending"
        elif withdrawing:
            header = f"{group}: withdrawing to {row.get('withdraw_target') or 'home'}"
        elif paused:
            header = f"{group}: {paused}"
        elif holding_after_attack:
            header = f"{group}: defend {target} after attack"
        if nearest and (withdrawing or nearest != row.get("target")):
            header += f"; near {value(nearest)}"
        if not withdrawing and not pending and not paused:
            if holding_after_attack and "holding_seconds" in row:
                header += f"; defend order age {value(row.get('holding_seconds'))} s"
            elif not holding_after_attack and group != "group_0" and "order_seconds" in row:
                timer = "order age" if row.get("battlecruiser_recovery") else "order active"
                header += f"; {timer} {value(row.get('order_seconds'))} s"
        lines.append(header)
        lines.extend(clear_search_lines(row))
        if group == "group_0":
            free = row.get("alive") if "alive" in row else row.get("free")
            from sc2bench_env.interface.races import deployment_counts
            general, restricted = deployment_counts(free)
            lines.append(f"  Available for deployment: {counts(general)}")
            if restricted:
                lines.append(f"  Defense only: {counts(restricted)}")
            if row.get("unavailable"):
                lines.append(f"  Unavailable: {counts(row.get('unavailable'))}")
        elif "alive" in row:
            lines.append(f"  Group members: {counts(row.get('alive'))}")
        lines.extend(group_position_lines(row, brief=True))
        if row.get("pending_transfers"):
            for transfer in row["pending_transfers"]:
                lines.append(
                    f"  Transfer pending from {value(transfer.get('source'))}: "
                    f"{counts(transfer.get('units'))}"
                )
        nearby = row.get("visible_enemy_nearby")
        if group != "group_0" and "visible_enemy_nearby" in row:
            if nearby is None:
                lines.append("  Visible enemies nearby now: unknown")
            elif not nearby or (
                int(nearby.get("units") or 0) == 0 and int(nearby.get("buildings") or 0) == 0
            ):
                lines.append("  Visible enemies nearby now: none")
            else:
                lines.append(
                    f"  Visible enemies nearby now: units {value(nearby.get('units'))}, "
                    f"buildings {value(nearby.get('buildings'))}"
                )
                if row.get("contact_only_near_defenders"):
                    lines[-1] += " (only near automatic defenders)"
    return lines


def enemy_loss_text(losses):
    return "Observed enemy losses since last decision: " + counts(losses) if losses else ""


def recent_contact_text(contacts):
    """Distinct sightings during the last advance, not a live force estimate."""
    if not contacts:
        return ""
    items = [
        f"{name} {item['count']} (last contact {value(item['last_seen_seconds_ago'])}s ago)"
        for name, item in sorted(contacts.items())
    ]
    return "Brief enemy contacts since last decision, current location unknown: " + ", ".join(items)


def brief_zone_lines(zones, base_resources=(), *, located=()):
    """Bullet Relevant Zones for Brief OBS (plan section 4.6)."""
    if not zones:
        return ["none"]
    deposits = {item["zone_id"]: item for item in base_resources or ()
                if isinstance(item, dict) and item.get("zone_id")}
    lines = []
    for row in zones:
        if not isinstance(row, dict):
            continue
        zone_id = value(row.get("zone_id"))
        role = value(row.get("zone_role"))
        owner = value(row.get("known_owner"))
        vision = value(row.get("vision_state"))
        threat = row.get("visible_enemy_weapon_in_range") is True
        ownership = {
            "self": "owned by self",
            "enemy": "owned by enemy",
            "unconfirmed": "owner unconfirmed",
        }.get(str(row.get("known_owner")), f"owner {owner}")
        if vision == "visible":
            vision_text = f"{ownership}; center visible"
        elif vision == "fogged":
            vision_text = f"{ownership}; center fogged"
        else:
            vision_text = f"{ownership}; vision {vision}"
        head = f"- {zone_id} ({role}): {vision_text}"
        if threat:
            head = f"- ENEMY WEAPON IN RANGE - {zone_id} ({role}): {vision_text}"
        lines.append(head)
        own_data = row.get("own_contents")
        if located and isinstance(own_data, dict) and isinstance(own_data.get("buildings"), dict):
            own_data = dict(own_data)
            for key in ("buildings", "under_construction"):
                if isinstance(own_data.get(key), dict):
                    own_data[key] = {name: n for name, n in own_data[key].items() if name not in located}
        own = content(own_data)
        if own != "none":
            lines.append(f"  own {own}")
        visible = content(row.get("visible_enemy_contents"))
        if visible != "none":
            lines.append(f"  visible enemy {visible}")
        last_seen = content(row.get("last_seen_enemy_contents"))
        if last_seen != "none":
            age = row.get("enemy_information_age_seconds")
            age_text = f" (oldest sighting {int(age)}s ago)" if type(age) in (int, float) else ""
            lines.append(f"  last seen {last_seen}{age_text}")
        if row.get("recent_enemy_contacts"):
            lines.append("  " + recent_contact_text(row["recent_enemy_contacts"]))
        if row.get("observed_enemy_losses"):
            lines.append("  " + enemy_loss_text(row["observed_enemy_losses"]))
        site = deposits.get(row.get("zone_id"))
        if site is not None and site.get("resource_visibility") in (None, "visible"):
            lines.append(
                f"  Remaining resource deposits: minerals {resource_amount(site.get('minerals_remaining'))}, "
                f"gas {resource_amount(site.get('vespene_remaining'))}"
            )
            lines[-1] += f" | Unoccupied geysers: {value(site.get('available_geyser_slots'))}"
        elif owner == "self":
            lines.append("  Remaining resource deposits: unknown")
    return lines


def facility_label(name):
    """Town hall variants share worker or Queen training capacity."""
    return {"command_center": "town_halls", "hatchery": "queen_training"}.get(name, name)


def addon_slot_details(row):
    """Subsets of training capacity, separate from research and waiting queues."""
    if row.get("facility") not in {"barracks", "factory", "starport"}:
        return []
    labs, reactors = row.get("techlab_hosts"), row.get("reactor_hosts")
    lab_free, reactor_free = row.get("free_techlab_slots"), row.get("free_reactor_slots")
    capacity, free = row.get("capacity"), row.get("free_slots")
    parts = []
    if all(type(v) is int for v in (labs, reactors, lab_free, reactor_free, capacity, free)):
        standard = capacity - labs - 2 * reactors
        if standard:
            parts.append(f"standard {free - lab_free - reactor_free}/{standard}")
    for name, hosts, available, slots in (
        ("Tech Lab", labs, lab_free, 1), ("Reactor", reactors, reactor_free, 2)
    ):
        if hosts:
            parts.append(f"{name} {value(available)}/{hosts * slots}")
    return parts


def brief_facility_lines(data, *, race="terran"):
    """Compact facility capacity lines without unknown placeholder columns."""
    if data is None:
        return ['unknown']
    if not data:
        return ["none"]
    lines = []
    for row in data:
        if not isinstance(row, dict):
            continue
        facility = facility_label(value(row.get("facility")))
        ready = row.get("ready_grounded")
        capacity = row.get("capacity")
        free = row.get("free_slots")
        bits = [facility]
        if ready is not None:
            bits[0] = f"{facility} {value(ready)}"
        detail = []
        if type(row.get('unpowered')) is int and row['unpowered'] > 0:
            detail.append(f"unpowered {row['unpowered']}")
        if row.get("reserved_for_morph"):
            detail.append(f"{row['reserved_for_morph']} reserved for conversion")
        if free is not None and capacity is not None:
            detail.append(f"free slots {value(free)}/{value(capacity)}")
        elif free is not None:
            detail.append(f"free slots {value(free)}")
        elif capacity is not None:
            detail.append(f"capacity {value(capacity)}")
        detail.extend(addon_slot_details(row))
        for key, label_text in (
            ("ready_to_warp", "warp ready"),
            ("warp_ready", "warp ready"),
            ("cooling", "cooling down"),
            ("cooling_down", "cooling down"),
            ("larva", "larva"),
        ):
            if key in row and row.get(key) is not None:
                detail.append(f"{label_text} {value(row.get(key))}")
        lines.append(f"{bits[0]}" + (f" ({', '.join(detail)})" if detail else ""))
    return lines


def brief_infrastructure(buildings, zones):
    """Move both ready and pending counts when zone inventories agree with the totals."""
    buildings = buildings or {}
    by_zone = {row["zone_id"]: row.get("own_contents") or {}
               for row in zones or () if isinstance(row, dict) and row.get("zone_id")}
    ready = {zone: completed_buildings(group) for zone, group in by_zone.items()}
    pending = {zone: group.get("under_construction") or {} for zone, group in by_zone.items()}
    located = {name for name, item in buildings.items()
               if isinstance(item, dict) and (item.get("completed") or item.get("under_construction"))
               and sum(row.get(name, 0) for row in ready.values()) == item.get("completed", 0)
               and sum(row.get(name, 0) for row in pending.values()) == item.get("under_construction", 0)}
    lines = []
    for title, groups in (("Completed buildings by zone", ready), ("Under construction by zone", pending)):
        rows = []
        for zone, group in groups.items():
            items = {name: n for name, n in group.items() if name in located and n}
            if items:
                rows.append(f"{zone}: {counts(items)}")
        if rows:
            lines.extend([title + ":", *rows])
    remaining = brief_building_lines({k: v for k, v in buildings.items() if k not in located})
    if not located or remaining != ["none"]:
        lines.extend(["Other buildings:" if located else "Buildings:", *remaining])
    return lines, located


def _cast_status(casters, targets):
    if casters == 0 or targets == 0:
        return "unavailable"
    if casters is None or targets is None:
        return "unknown"
    return "available"


def brief_ability_lines(abilities, race):
    if not abilities:
        return section("abilities", abilities, race=race)
    data = dict(abilities)
    lines = []
    if "orbital_energies" in data:
        energies = data.pop("orbital_energies")
        lines.append("Orbital energies: " + (
            (", ".join(map(energy_value, energies)) or "none") if isinstance(energies, (list, tuple))
            else value(energies)))
    if race == "terran" and "mule_ready" in data:
        from sc2bench_env.catalog.registry import get_target
        costs = {get_target(name, race=race).energy for name in ("scan", "call_mule", "supply_drop")}
        budget = orbital_cast_budget(abilities, costs.pop()) if len(costs) == 1 else None
        if budget is not None and data.get("scan_ready") == data["mule_ready"] and "supply_drop_targets" in data:
            for key in ("scan_ready", "mule_ready", "supply_drop_ready"):
                data.pop(key, None)
            lines.append(f"Shared energy budget: {budget} total casts across scan, call_mule, supply_drop")
            lines.append(f"Eligible targets: {value(data.pop('mule_target_count', None))} mineral lines for MULEs, "
                         f"{value(data.pop('supply_drop_targets'))} depots for supply drops")
        else:
            ready = data.pop("mule_ready")
            targets = data.pop("mule_target_count", None)
            lines.append(f"call_mule: {_cast_status(ready, targets)} | Orbitals with enough energy: "
                         f"{value(ready)} | Eligible mineral lines: {value(targets)}")
    elif race == "protoss" and "chrono_ready" in data:
        ready = data.pop("chrono_ready")
        targets = data.pop("chrono_targets", None)
        total = sum(targets.values()) if targets is not None else None
        lines.append(f"chrono_boost: {_cast_status(ready, total)} | Nexuses with enough energy: "
                     f"{value(ready)} | Targeting: automatic (no target argument) | Candidates: {counts(targets)}")
    elif race == "zerg" and "inject_queens" in data and "inject_targets" in data:
        queens = data.pop("inject_queens")
        targets = data.pop("inject_targets")
        data.pop("inject_ready", None)
        lines.append(f"inject_larva: {_cast_status(queens, targets)} | Targeting: automatic | "
                     f"Available Queens: {value(queens)} | Eligible town halls: {value(targets)}")
        if data.get("inject_pending") == 0:
            data.pop("inject_pending")
        if (data.get("pending_casts") or {}).get("inject_larva") and "inject_pending" in data:
            # Native casts in flight are a subset of submitted requests.
            lines[-1] += f" | Casts in flight: {value(data.pop('inject_pending'))}"
    if data:
        lines.extend(section("abilities", data, race=race))
    return lines or ["none"]


def brief_building_lines(data):
    if not data:
        return ["none"]
    parts = []
    for name, row in data.items():
        if not isinstance(row, dict):
            continue
        ready = int(row.get("completed") or 0)
        building = int(row.get("under_construction") or 0)
        if ready <= 0 and building <= 0:
            continue
        text = f"{name}: ready {ready}"
        if building > 0:
            text += f"; under construction {building}"
        parts.append(text)
    return ["; ".join(parts)] if parts else ["none"]


def brief_training_lines(data):
    if not data:
        return ["none"]
    parts = []
    for name, row in data.items():
        if not isinstance(row, dict):
            continue
        paid = int(row.get("in_production") or 0)
        if paid > 0:
            parts.append(f"{name} {paid}")
    return ["; ".join(parts)] if parts else ["none"]


def brief_available_target_lines(data, *, production=None):
    if not isinstance(data, dict):
        return ["none"]
    labels = {
        "build": "Build",
        "train": "Train",
        "research": "Research",
        "morph_townhall": "Townhall morph",
    }
    lines = []
    for key, title in labels.items():
        names = data.get(key) or []
        if not names and key == "morph_townhall":
            continue
        lines.append(f"{title}: {', '.join(value(name) for name in names) or 'none'}")
    # An idle training lane is not a vacant add-on slot. Keep pre-orders possible.
    builds = set(data.get("build") or ())
    occupied = []
    for row in production or ():
        facility = row.get("facility")
        if not builds.intersection((f"{facility}_techlab", f"{facility}_reactor")):
            continue
        ready, labs, reactors = (row.get(k) for k in ("ready_grounded", "techlab_hosts", "reactor_hosts"))
        if all(type(n) is int for n in (ready, labs, reactors)) and ready > 0 and labs + reactors == ready:
            occupied.append(facility)
    if occupied:
        lines.append("All current add-on slots occupied: " + ", ".join(occupied))
    return lines or ["none"]


def dispatch_status(data, assigned, render_counts=counts):
    home = data.get("home_defense")
    outside = data.get("outside_pool")
    if home and home == assigned:
        return f"Unavailable from group_0 (assigned to automatic defense): {render_counts(assigned)}"
    if outside and outside == assigned:
        return f"Unavailable from group_0 (ungrouped): {render_counts(assigned)}"
    line = f"Unavailable from group_0: {render_counts(assigned)}"
    if home:
        line += f" | Of these, assigned to automatic defense outside groups: {render_counts(home)}"
    if outside:
        label = "Other ungrouped" if home else "Of these, ungrouped"
        line += f" | {label}: {render_counts(outside)}"
    return line


def brief_forces_lines(data, *, race="terran", combat=None):
    if not isinstance(data, dict) or not data:
        return ["none"]
    lines = []
    army = dict(data.get("army") or {})
    non_dispatchable = set()
    catalog = _production_catalog(race)
    if catalog is not None:
        non_dispatchable = {
            spec.name for spec in catalog.targets
            if spec.action == "train" and not spec.dispatchable
        }
    support = {
        name: int(count) for name, count in dict(data.get("support") or {}).items()
        if int(count) > 0
    }
    support.update({
        name: int(count) for name, count in army.items()
        if name in non_dispatchable and int(count) > 0
    })
    army = {
        name: int(count) for name, count in army.items()
        if name not in non_dispatchable and int(count) > 0
    }
    if army:
        lines.append(f"Total across all locations: {counts(army)}")
    assigned = {
        name: int(count) for name, count in dict(data.get("assigned") or {}).items()
        if name not in non_dispatchable and int(count) > 0
    }
    grouped = Counter()
    for label, group in (combat or {}).items():
        if label != "group_0" and isinstance(group, dict) and isinstance(group.get("alive"), dict):
            grouped.update(group["alive"])
    if assigned and (assigned != grouped or data.get("home_defense") or data.get("outside_pool")):
        lines.append(dispatch_status(data, assigned))
    if support:
        lines.append(f"Non-combat support: {counts(support)}")
    garrison = data.get("bunker_garrison")
    if garrison:
        lines.append(f"Bunker garrison: {counts(garrison)}")
    return lines or ["none"]


def production_wait(row, economy=None, *, queue_edited=False):
    """Explain each missing input without displaying a projected budget as game stock."""
    reason = row.get("waiting_for")
    limits = row.get("shortfall")
    if not limits:
        return "Blocked: " + blocker_text(reason, target=row.get("target"))
    fields = {"minerals": "minerals", "gas": "vespene", "supply": "supply_left"}
    basis = ""
    if row.get("action") == "train":
        basis = " per batch" if (row.get("production_batch_size") or 1) > 1 else " per unit"
    parts = []
    for name, (available, required) in limits.items():
        stock = (economy or {}).get(fields[name])
        if isinstance(stock, (int, float)) and available < required <= stock:
            if queue_edited:
                parts.append(f"{name} (higher-priority requests at decision start, queue since edited)")
            else:
                parts.append(f"{name} due to higher-priority requests")
        else:
            parts.append(f"{name} ({required:g} required{basis})")
    wait = "Waiting for " + " and ".join(parts)
    if reason and reason not in {"minerals", "vespene", "minerals_and_vespene", "resources", "supply"}:
        return f"Blocked: {blocker_text(reason, target=row.get('target'))} | {wait}"
    return wait


def _request_parts(index, row, *, detail=False, added=None):
    """Use remaining work for xN. Never derive counts from the original request."""
    target = value(row.get("target"))
    if row.get("to"):
        target += " -> " + value(row["to"])
    remaining = row.get("remaining")
    quantity = f" x{remaining}" if type(remaining) is int else ""
    parts = [f"{index}. {value(row.get('action'))} {target}{quantity}"]
    if detail and type(remaining) is not int:
        parts.append(f"Remaining: {value(remaining)}")
    if row.get("submission") == "staged":
        parts.append(f"Staged (+{added})" if added else "Staged")
    elif row.get("action") == "train":
        for key, label in (("in_production", "In production"), ("waiting_to_produce", "Unstarted")):
            count = row.get(key)
            if detail or count != 0:
                parts.append(f"{label}: {value(count)}")
    if (row.get("request_count") or 1) > 1:
        parts.append(f"Requests: {row['request_count']}")
    return parts


def production_queue_line(index, row, *, economy=None, detail=False, added=None, queue_edited=False):
    """Format one row in its caller-supplied queue position, without regrouping."""
    parts = _request_parts(index, row, detail=detail, added=added)
    state = row.get("state")
    training = row.get("action") == "train"
    unstarted = row.get("waiting_to_produce") if training else None
    staged = row.get("submission") == "staged"
    if not staged and not training and state == "waiting_to_start":
        unstarted = row.get("remaining")
        parts.append(f"Unstarted: {value(unstarted)}")
    elif not staged and state not in {None, "", "unknown", "failed"}:
        # The counts already express ordinary training states.
        if not training or state not in {"waiting_to_start", "in_production"} or unstarted is None:
            parts.append(execution_state_text(state))
    cancellable = row.get("cancellable_count")
    # Staged work has not started. Keep counts for exceptions and detailed queries.
    outstanding = row.get("remaining") if staged else unstarted
    show_count = cancellable and cancellable != outstanding
    if "cancellable_count" in row and (detail or cancellable is None or show_count):
        parts.append(f"Cancellable: {value(cancellable)}")
    elif cancellable == 0 and outstanding:
        parts.append("Not cancellable")
    reason = row.get("waiting_for")
    if state == "failed":
        parts.append(f"Failed: {blocker_text(reason, target=row.get('target'))}")
    elif reason not in {None, "", "unknown"} and unstarted != 0:
        parts.append(production_wait(row, economy, queue_edited=queue_edited))
    return " | ".join(parts)


def production_queue_lines(rows, *, economy=None, last_added=None, queue_edited=False, brief=False):
    """Show each exact repeated sequence once, with its original queue positions."""
    def render(i, copies=1):
        position = i + 1 if copies == 1 else f"{i + 1}-{i + copies} ({copies} repeats, counts per request)"
        return production_queue_line(
            position, rows[i], economy=economy, queue_edited=queue_edited,
            added=last_added if i == len(rows) - 1 else None,
        )

    # Compare complete requests, including progress, blockers and cancel limits.
    # A just-added request gets its own line even if its staged peers match.
    limit = len(rows) - int(last_added is not None)
    widths = (1, 2, 3) if len(rows) >= LONG_PRODUCTION_QUEUE else (1,) if brief else ()
    start = 0
    while start < len(rows):
        for width in widths:
            sequence = rows[start:start + width]
            end = start + width
            while end + width <= limit and rows[end:end + width] == sequence:
                end += width
            repeats = (end - start) // width
            if repeats < 2:
                continue
            if width == 1:
                yield render(start, repeats)
            else:
                yield f"Positions {start + 1}-{end}: {repeats} repeats in this order (counts per request)"
                for i in range(start, start + width):
                    yield "  " + render(i)
            start = end
            break
        else:
            yield render(start)
            start += 1


def brief_priority_lines(data, *, economy=None):
    if not data:
        return ["Production queue: none"]
    lines = ["Production queue (highest priority first):"]
    lines.extend(production_queue_lines(data, economy=economy, brief=True))
    return lines


def _pending_build_count(target, production_priority):
    # Native attempt counts are unrelated to the number of pending orders.
    return sum(
        row["remaining"] for row in production_priority
        if row.get("action") == "build" and row.get("target") == target
        and row.get("state") not in {"failed", "completed", "cancelled"}
        and isinstance(row.get("remaining"), int)
    )


def _scout_outcome(row):
    """Describe route progress independently of enemy sightings in the zone view."""
    progress = row.get("scout_progress") or {}
    if row.get("type") == "scout":
        outcome = "Scout route completed"
    elif row.get("type") == "demand_failed" and row.get("action") == "scout":
        reason, _, location = str(row.get("reason")).partition(" ")
        outcome = {
            "scout_withdrew": "Scout ordered to withdraw",
            "scout_path_blocked": "Scout path blocked",
            "scout_died": "Scout died",
        }.get(reason)
        if not outcome:
            return None
        if location:
            outcome += " " + location
        elif progress.get("moving_to"):
            outcome += f" en route to {progress['moving_to']}"
    else:
        return None
    if progress:
        reached = progress["reached"]
        outcome += f". Zone centers observed: {len(reached)}/{progress['total']}"
        if reached:
            outcome += " (" + ", ".join(reached) + ")"
    elif row.get("route"):
        outcome += f" ({value(row['route'])})"
    return outcome


def _current_build_events(events, priority):
    """A placement attempt can fail and recover within one decision step."""
    if not events or priority is None:
        return events
    started = {e["target"] for e in events if e.get("type") == "build_started" and e.get("target")}
    if not any(e.get("type") == "execution_warning" for e in events):
        return events
    # Native warnings identify a building type, not an individual order.
    failed = {e.get("target") for e in events if e.get("type") == "demand_failed"}
    started.difference_update(failed)
    # Only hide a warp placement retry when that unit finished and no order remains.
    trained = {e["target"] for e in events if e.get("type") == "train_completed" and e.get("target")}
    trained.difference_update(failed)
    trained.difference_update(row.get("target") for row in priority if row.get("action") == "train")
    warps = {prefix + target.replace("_", "").upper() for target in trained
             for prefix in ("WARPGATETRAIN_", "TRAINWARP_")}
    return [e for e in events if not (
        e.get("type") == "execution_warning" and (
            (e.get("placement_target") in started and not _pending_build_count(e["placement_target"], priority))
            or (e.get("reason") == "CantFindPlacementLocation" and e.get("command") in warps)
        )
    )]


# These per-unit commands belong to automatic combat and transport controllers.
# Keep their native rejections in the event log, separate from group order outcomes.
_AUTOMATIC_COMBAT_COMMANDS = {
    "ATTACK", "ATTACK_ATTACK", "MOVE", "MOVE_MOVE",
    "SIEGEMODE_SIEGEMODE", "UNSIEGE_UNSIEGE",
    "MORPH_VIKINGASSAULTMODE", "MORPH_VIKINGFIGHTERMODE",
    "UNLOADALLAT_MEDIVAC", "UNLOADALLAT_WARPPRISM", "UNLOADALLAT_OVERLORD",
}


def _training_order(row):
    if row.get("type") == "train_completed" and row.get("target") and "count" in row:
        requested = row.get("requested_count", row["count"])
        return row["target"], requested, row.get("actual_produced", requested)
    return None


def _brief_events(events):
    """Only collapse consecutive identical completions. Preserve order and multiplicity."""
    for order, rows in groupby(events, key=_training_order):
        if order is None:
            yield from rows
            continue
        unit, requested, actual = order
        n = sum(1 for _ in rows)
        label = "Training order completed" if n == 1 else f"{n} training orders completed"
        size = f"x{requested} total" if n == 1 else f"x{requested} each"
        if actual != requested:
            size += f" (produced {actual}" + (" per order)" if n > 1 else ")")
        yield f"{label}: {value(unit)} {size}"


def brief_change_lines(events, priority, mule_arrivals):
    """Shorten routine notices while keeping failure and scouting details intact."""
    lines = []
    labels = {"build_started": "Construction started", "research_queued": "Research queued"}
    for raw in _brief_events(_current_build_events(events, priority) or ()):
        if isinstance(raw, str):
            lines.append(raw)
            continue
        kind = raw.get("type")
        if kind in {"demand_accepted", "decision_rejected"}:
            continue
        if (kind == "execution_warning" and raw.get("command") in _AUTOMATIC_COMBAT_COMMANDS
                and not raw.get("placement_target")):
            continue
        row = {k: v for k, v in raw.items() if k not in {"event_id", "game_time_seconds"}
               and not (k == "target" and v in ("", None))}
        if kind in labels and row.get("target") and row.keys() <= {"type", "target", "count"}:
            count = f" {row['count']}" if "count" in row else ""
            lines.append(f"{labels[kind]}: {value(row['target'])}{count}")
        elif kind == "group_order_updated" and row.get("action") == "combat" and row.get("target") and (
                row.keys() == {"type", "group", "action", "style", "target"}):
            lines.append(f"{row['group']} {row['style']} order updated to {row['target']}")
        elif kind == "morph_townhall" and row.get("target") and row.get("to"):
            lines.append(f"Town hall morph started: {row['target']} -> {row['to']}")
        elif kind == "call_mule" and len(row) == 1:
            if not mule_arrivals:
                lines.append("call_mule: cast confirmed")
        else:
            detail = event_lines([row], production_priority=priority)
            lines.extend([detail[0].removeprefix("1. "), *detail[1:]])
    if mule_arrivals:
        lines.append("call_mule: MULE arrivals by zone: " + counts(mule_arrivals))
    return lines or ["none"]


def event_lines(events, *, omit_types=(), historical=False, production_priority=None):
    if not events:
        return ["none"]
    events = [row for row in events if row.get("type") not in omit_types]
    if not historical:
        events = _current_build_events(events, production_priority)
    if not events:
        return ["none"]
    lines = []
    if historical:
        lines.append("Historical — earlier decisions; not new this turn.")
    for index, row in enumerate(compact_counted(events, event=True), 1):
        stamp = ""
        if "event_id" in row or "game_time_seconds" in row:
            stamp = (
                f" [#{value(row.get('event_id'))}"
                f" @ {time_clock(row.get('game_time_seconds'))}]"
            )
        scout = _scout_outcome(row)
        if scout:
            lines.append(f"{index}. {scout}{stamp}")
            continue
        # Only replace transient placement diagnostics in the current model
        # view. Raw events and actual demand_failed outcomes remain intact.
        target = row.get("placement_target")
        if row.get("type") == "execution_warning" and target and not historical and production_priority is not None:
            pending = _pending_build_count(target, production_priority)
            if pending:
                lines.append(f"{index}. build_status{stamp}")
                if row.get("reason") == "CouldntReachTarget":
                    site = "expansion site" if target in {"command_center", "nexus", "hatchery"} else "building site"
                    lines.append(f"  Builder could not reach the {site} ({row.get('count', 1)} failed attempts).")
                lines.append(f"  {target} x{pending} is still active. The platform handles placement retries "
                             f"automatically. No resubmission needed. A new build would request another {target}.")
                continue
        kind = row.get("type")
        # A retreat keeps the original mission on the demand. Its target and
        # requested roster do not describe the withdrawal or its survivors.
        group = row.get("group")
        if kind == "group_order_updated" and group:
            if row.get("action") == "retreat" and not row.get("method"):
                destination = f" to {row['target']}" if row.get("target") else ""
                lines.append(f"{index}. {group} retreat ordered{destination}{stamp}")
                continue
            if row.get("reason") == "withdrawal_arrived" and row.get("target") and row.get("style") == "defend":
                lines.append(f"{index}. {group} retreat completed, defend order active at {row['target']}{stamp}")
                continue
        if kind == "combat_ended" and group:
            outcome = {"withdrawn": "withdrawn", "force_destroyed": "destroyed"}.get(row.get("end_reason"))
            if outcome:
                lines.append(f"{index}. {group} {outcome}{stamp}")
                continue
        if kind == "demand_failed" and row.get("action") in CAST_ACTIONS:
            reason = row.get("reason")
            detail = {
                "no_chrono_target": "no eligible building with active production or research",
                "no_inject_target": "no eligible town hall",
                "no_tumor_location": "no legal creep tumor location",
                "no_safe_mineral_target": "no safe mineral target",
                "no_legal_depot": "no eligible Supply Depot",
            }.get(reason, value(reason))
            lines.append(f"{index}. {row['action']}: cast failed ({detail}){stamp}")
            lines.extend(extras(row, {"type", "event_id", "game_time_seconds", "action", "reason"}))
            continue
        confirmation = ": cast confirmed" if kind in CAST_ACTIONS else ""
        known = {"type", "event_id", "game_time_seconds"}
        if kind == "chrono_boost" and row.get("target"):
            confirmation += f" on {value(row['target'])}"
            known.add("target")
        lines.append(f"{index}. {value(kind)}{confirmation}{stamp}")
        if kind == "train_completed" and "count" in row:
            lines.append(f"  Order quantity: {value(row.get('requested_count', row['count']))}")
            known.update({"count", "requested_count"})
        if row.get("type") == "combat_ended" and "units" in row:
            lines.append(f"  Requested units: {counts(row['units'])}")
            known.add("units")
        lines.extend(extras(row, known))
    return lines


def compact_counted(rows, *, event=False):
    """Merge adjacent simple macro notices for display only, not execution.

    Preserve richer receipts/events, boundaries and original structured records.
    """
    result = []
    previous_simple = False
    for raw in rows:
        row = dict(raw)
        identity = {"event_id", "game_time_seconds"}
        allowed = ({"type", "action", "target", "count"} | identity if event else
                   {"action", "result", "target", "count"})
        keys = set(row) - identity
        simple = (keys <= (allowed - identity) and row.get("action") in {"build", "train", "research"}
                  and type(row.get("count")) is int and row["count"] > 0
                  and (row.get("type") == "demand_accepted" if event else row.get("result") == "accepted"))
        key = {k: v for k, v in row.items() if k not in {"count", "event_id", "game_time_seconds"}}
        entry_key = "event_count" if event else "orders"
        if simple and previous_simple and result and {k: v for k, v in result[-1].items()
                                  if k not in {"count", entry_key, "event_id", "game_time_seconds"}} == key:
            result[-1]["count"] += row["count"]
            result[-1][entry_key] = result[-1].get(entry_key, 1) + 1
        else:
            result.append(row)
        previous_simple = simple
    return result


def _busy_producer(spec, race):
    """Name eligible slot types for this order, without inferring a building count."""
    host = spec.produced_at
    if spec.mechanism == "larva":
        return "no available larva"
    if spec.mechanism == "queue":
        if f"{host}_techlab" in spec.prerequisites:
            return f"{host.title()} with Tech Lab busy"
        return f"no free {facility_label(host)} slot"
    return "no free " + "/".join(prerequisite_keys(host, race=race)) + " slot"


_BUSY_PRODUCERS = {
    spec.name: _busy_producer(spec, race)
    for race in SUPPORTED_OWN_RACES
    for spec in catalogs.get_catalog(race=race).targets
    if spec.action == "research" or spec.mechanism in {"queue", "warp", "larva"}
}


def blocker_text(reason, *, target=None):
    if not isinstance(reason, str):
        return value(reason)
    if reason in {"producer_busy", "production_slot"}:
        return _BUSY_PRODUCERS.get(target, "producer busy for this request")
    if reason == "addon_host_unavailable" and target and target.endswith(("_techlab", "_reactor")):
        return f"no ready grounded {target.rsplit('_', 1)[0]} without an add-on"
    if target == "warpgate" and reason == "source_unit_unavailable":
        return "no completed Gateway to convert"
    explanations = {
        "no_available_geyser": "no eligible unoccupied geyser near a completed friendly base",
        "awaiting_chrono_target": "an active production or research order to appear",
        "resources": "resource budget unavailable",
        "minerals": "mineral budget",
        "vespene": "gas budget",
        "minerals_and_vespene": "mineral and gas budget",
        "supply": "insufficient available supply",
        "energy": "insufficient available energy",
        "no_larva": "no available larva",
        "warpgate_cooldown": "warpgate on cooldown",
        "unpowered": "compatible production or research buildings have no Pylon power",
        "producer_unavailable": "no ready grounded producer",
        "producer_techlab_unavailable": "no compatible producer with a ready attached Tech Lab",
        "addon_host_unavailable": "no ready grounded parent without an add-on",
        "addon_host_busy": "eligible add-on parents busy",
        "waiting_for_queue": "source building finishing its paid queue before morph",
        "warpgate_readiness_unknown": "Warp Gate readiness could not be queried",
        "no_build_location": "no legal nearby building placement is currently available",
        "build_location_rejected": "construction retry after the previous order was rejected",
        "builder_path_blocked": "no path to the selected building site, retrying placement",
        "build_order_rejected": "SC2 rejected the build order (NotSupported), retrying shortly",
        "no_powered_build_location": "Pylon power at a usable building location",
        "no_powered_warp_location": "no clear warp-in space found in a powered area",
        "no_tumor_location": "no legal nearby creep tumor placement",
        "no_available_expansion": "an eligible expansion site",
        "expansion_unsafe": "known enemy forces at the selected expansion site",
        "source_unit_reserved": "source already reserved by another demand",
        "source_unit_unavailable": "no eligible source building or unit",
    }
    if reason.startswith("prerequisite:"):
        return "requires ready " + reason.split(":", 1)[1]
    if reason.startswith("builder_unavailable:"):
        return "no ready " + reason.split(":", 1)[1] + " available to construct"
    return explanations.get(reason, value(reason))


def waiting_summary(action, target, priority, fallback):
    """All observed waiting reasons, not the last same-target reason alone."""
    matching = [row for row in (priority or [])
                if row.get("action") == action and row.get("target") == target]
    if not matching:
        if action == "train" and fallback.get("waiting_to_produce") == 0:
            return "none"
        if (action == "build" and fallback.get("waiting_to_start") == 0
                and fallback.get("worker_en_route") == 0):
            return "none"
        return blocker_text(fallback.get("waiting_for"), target=target)
    amounts = {}
    for row in matching:
        amount = row.get("waiting_to_produce") if action == "train" else row.get("remaining")
        if type(amount) is int and amount <= 0:
            continue
        reason = blocker_text(row.get("waiting_for"), target=target)
        previous = amounts.get(reason, 0)
        amounts[reason] = (previous + amount if type(previous) is int and type(amount) is int else None)
    return "; ".join(f"{reason}: {value(amount)}" for reason, amount in amounts.items()) or "none"


def priority_lines(data, economy=None):
    """Compact text for persistent macro work; structured rows keep full detail."""
    if not data:
        return ["none"]
    request_count = sum(
        int(row.get("request_count", 1))
        for row in data if isinstance(row, dict)
    )
    remaining_values = [
        row.get("remaining") for row in data
        if isinstance(row, dict) and type(row.get("remaining")) is int
    ]
    remaining_total = sum(remaining_values)
    lines = [
        f"Active macro requests: {request_count}"
        + (f" grouped into {len(data)} lines" if request_count != len(data) else "")
        + (f"; total remaining items: {remaining_total}" if remaining_values else ""),
    ]
    index = 1
    for row in data:
        count = row.get("request_count", 1)
        position = index if count == 1 else f"{index}-{index + count - 1}"
        parts = _request_parts(position, row, detail=True)
        index += count
        if row.get("cancellable_count"):
            parts.append(f"Cancellable: {row['cancellable_count']}")
        lines.append(" | ".join(parts))
        state = row.get("state")
        waiting_for = row.get("waiting_for")
        blocker = blocker_text(waiting_for, target=row.get("target"))
        if state == "failed":
            status = f"FAILED; reason: {blocker}"
        elif row.get("shortfall"):
            status = f"{execution_state_text(state)}; {production_wait(row, economy)}"
        elif waiting_for not in {None, "", "unknown"}:
            qualifier = "BLOCKED remainder" if state in {"in_production", "in_progress"} else "BLOCKED"
            status = f"{execution_state_text(state)}; {qualifier}: {blocker}"
        else:
            status = f"{execution_state_text(state)}; waiting: {blocker}"
        lines.append(f"   Status: {status}")
    return lines


def execution_state_text(state):
    """Explain reported phases only; never infer counts or completion."""
    return {
        "waiting_to_start": "not started",
        "worker_en_route": "worker assigned; construction not started",
        "under_construction": "construction underway",
        "in_production": "production active",
        "in_progress": "execution active",
        "completed": "command completed",
        "cancelled": "cancelled",
        "failed": "failed",
    }.get(state, value(state))


def _production_catalog(race):
    """Observation rendering remains usable for unavailable race catalogs."""
    try:
        return catalogs.get_catalog(race=race)
    except ValueError:
        return None


def _catalog_unavailable(race):
    return "unknown (catalog unavailable for own race " + value(race) + ")"


def _production_unit_technology(row, buildings, *, race="terran"):
    """Catalog-derived technology facts, independent of budget or slots."""
    catalog = _production_catalog(race)
    if catalog is None:
        return []
    ready = row.get("ready_grounded")
    if type(ready) is not int or ready <= 0:
        return []
    options = []
    for spec in catalog.targets:
        if spec.action != "train":
            continue
        if spec.produced_at != row.get("facility"):
            continue
        missing, unknown = [], []
        for req in spec.prerequisites:
            if req == spec.produced_at:
                continue
            if race == "terran" and req == spec.produced_at + "_techlab":
                count = row.get("techlab_hosts")
                name = "attached " + req
            else:
                facts = ([buildings.get(key, {}).get("completed", 0)
                          for key in prerequisite_keys(req, race=race)]
                         if isinstance(buildings, dict) else [None])
                positive = [value for value in facts if type(value) is int and value > 0]
                count = (sum(positive) if positive else
                         0 if all(type(value) is int for value in facts) else None)
                name = req
            if type(count) is not int:
                unknown.append(name)
            elif count <= 0:
                missing.append(name)
        notes = (["missing ready " + ", ".join(missing)] if missing else [])
        if unknown:
            notes.append("unknown readiness: " + ", ".join(unknown))
        options.append((spec.name, tuple(notes)))
    return options


def _production_unit_options(row, buildings, *, race="terran"):
    """Compatibility view; model input groups identical technology conditions."""
    return [name + " (" + ("; ".join(notes) or "tech ready") + ")"
            for name, notes in _production_unit_technology(row, buildings, race=race)]


def production_options(data, buildings, *, race="terran"):
    """Standalone technology view retained for callers; renderer groups by facility."""
    if data and _production_catalog(race) is None:
        return ["Unit technology: " + _catalog_unavailable(race)]
    lines = []
    for row in data:
        options = _production_unit_options(row, buildings, race=race)
        if options:
            lines.append(str(row["facility"]) + ": " + "; ".join(options))
    if not lines:
        return []
    return ["Training options for ready producers (tech only, not recommendations):",
            *lines,
            "Buildings provide capacity, NOT automatic production. Use explicit train requests for the units you choose. Tech ready does not mean affordable or an available slot; costs/supply remain in the game reference."]


def _shown_on_facility(spec, facility, race):
    """Larva is the live Zerg producer; the catalog names the town hall instead."""
    if race == "zerg" and spec.produced_at == "hatchery":
        if spec.name == "queen":
            return facility == "hatchery"
        return facility == "larva"
    return spec.produced_at == facility


def facility_training(facility, training, *, race="terran"):
    """Reuse canonical unit totals; never assign orders to individual buildings."""
    if not isinstance(training, dict):
        return "unknown"
    catalog = _production_catalog(race)
    if catalog is None:
        return _catalog_unavailable(race)
    specs = {spec.name: spec for spec in catalog.targets if spec.action == "train"}
    known = {spec.produced_at for spec in specs.values()}
    if race == "zerg":
        known.add("larva")
    if facility not in known:
        return "unknown (producer type not in current catalog)"
    parts, unmapped = [], []
    for target, row in sorted(training.items()):
        row = row if isinstance(row, dict) else {}
        paid = row.get("in_production")
        waiting = row.get("waiting_to_produce")
        paid = paid if type(paid) is int and paid >= 0 else None
        waiting = waiting if type(waiting) is int and waiting >= 0 else None
        if paid == 0 and waiting == 0:
            continue
        spec = specs.get(target)
        if spec is None:
            unmapped.append(str(target))
        elif _shown_on_facility(spec, facility, race):
            parts.append(f"{target} — In production: {value(paid)}, Unstarted: {value(waiting)}")
    if unmapped:
        parts.append("unmapped training targets: " + ", ".join(unmapped) + " (producer unknown)")
    return "; ".join(parts) or "none"


def production_lines(data, buildings, training, *, race="terran"):
    from sc2bench_env.interface.observations import training_slots

    columns = [("Facility", "facility"), ("Ready", "ready_grounded"),
                  ("Ready attached Tech Labs", "techlab_hosts"), ("Ready attached Reactors", "reactor_hosts"),
                  ("Capacity", "capacity"), ("Free production slots", "free_slots"),
                  ("Free Tech Lab slots", "free_techlab_slots"), ("Free Reactor slots", "free_reactor_slots")]
    if race != "terran":
        # Keep supplied capacity facts; never manufacture Terran-specific columns.
        common_columns = [("Facility", "facility"), ("Ready", "ready_grounded"),
                          ("Capacity", "capacity"), ("Free production slots", "free_slots"),
                          ("Ready to warp", "ready_to_warp"), ("Cooling", "cooling"),
                          ("Unpowered", "unpowered"),
                          ("Reserved for morph", "reserved_for_morph"),
                          ("Waiting for queue", "waiting_for_queue")]
        columns = [column for column in common_columns
                   if column[1] == "facility" or any(column[1] in row for row in data)]
    # Native waiting-queue positions are deliberately not used by persistent
    # platform tasks, because pre-filling them would make later cancel/priority
    # changes non-preemptible. Exposing those positions suggests capacity the
    # platform cannot actually schedule.
    hidden = {"occupied_slots", "queue_capacity", "queued_orders", "free_queue_positions"}
    rows = [{key: item for key, item in row.items() if key not in hidden} for row in data]
    for row in rows:
        if row.get("reserved_for_morph"):
            row["free_slots"], row["capacity"] = training_slots(row)
    return table(rows, columns)


def section(key, data, *, production_priority=None, buildings=None, training=None, race="terran", economy=None):
    if data is None:
        return ["unknown"]
    if key == "terminated":
        return [value(data)]
    if not data:
        return ["unknown" if key == "map_topology" else "none"]
    if key == "game":
        # One self-contained line so each decision remains readable without
        # relying on earlier chat history for race or time-limit identity.
        current = time_clock(data.get("game_time_seconds"))
        limit = time_clock(data.get("game_time_limit_seconds"))
        if limit != "unknown":
            timing = f"Time {current}/{limit}"
        else:
            timing = f"Time {current}"
        parts = [timing]
        if data.get("race") is not None:
            parts.append(f"own race {value(data.get('race'))}")
        if data.get("enemy_race") is not None:
            parts.append(f"enemy race {value(data.get('enemy_race'))}")
        if data.get("status") is not None:
            parts.append(f"status {value(data.get('status'))}")
        if data.get("result") is not None:
            parts.append(f"result {value(data.get('result'))}")
        if data.get("end_reason") is not None:
            parts.append(f"end_reason {value(data.get('end_reason'))}")
        extras_keys = {
            "game_time_seconds", "game_time_limit_seconds", "seconds_remaining",
            "race", "enemy_race", "status", "result", "end_reason",
        }
        lines = ["; ".join(parts)]
        remaining = data.get("seconds_remaining")
        if data.get("status") == "ongoing" and remaining is not None and 0 < remaining <= 300:
            lines.append(
                f"Final offensive: Only {time_clock(ceil(remaining))} remaining. "
                "Launch or continue your final offensive to destroy all remaining enemy structures before time runs out."
            )
        return [*lines, *extras(data, extras_keys, "")]
    if key == "economy":
        return [*brief_economy_lines(data, race=race),
                *extras(data, {"minerals", "vespene", "supply_used", "supply_cap", "supply_left",
                               "army_supply", "worker_count", "workers_on_minerals",
                               "mineral_worker_saturation", "workers_on_vespene",
                               "vespene_worker_saturation", "workers_other", "worker_assignment_limits",
                               "mineral_income_per_minute", "vespene_income_per_minute",
                               "bases_ready", "bases_building", "gas_sites_operational",
                               "gas_sites_building", "gas_sites_buildable"}, "")]
    if key == "map_control":
        return [*fields({name: item for name, item in data.items() if name != "base_resources"}),
                *resource_lines(data.get("base_resources", []))]
    if key == "map_topology":
        if not data.get("zones"):
            return ["unknown"]
        def neighbors(items):
            if items is None:
                return "unknown"
            return ", ".join(f"{item['zone_id']} ({value(item.get('path_distance'))})"
                             for item in items) or "none"
        return [f"Ground-path source: {value(data.get('distance_basis'))}",
                f"Neighbor basis: {value(data.get('neighbor_basis'))}",
                f"Verified ground-path pairs: {value(data.get('verified_path_pair_count'))}/"
                f"{value(data.get('total_path_pair_count'))}",
                *table(data["zones"], [("Zone", "zone_id"), ("Ramp", "has_ramp"),
                    ("Ground distance from own main", "path_distance_from_own_main"),
                    ("Ground distance to confirmed enemy main", "path_distance_to_enemy_main"),
                    ("Corridor neighbors (ground distance)", "corridor_neighbors", neighbors)]),
                *extras(data, {"distance_basis", "neighbor_basis", "verified_path_pair_count",
                               "total_path_pair_count", "zones"}, "")]
    if key == "production_priority":
        from sc2bench_env.runtime.observation_builder import compact_production_priority
        return priority_lines(compact_production_priority(data), economy)
    if key == "production":
        return production_lines(data, buildings, training, race=race)
    if key == "available_targets":
        if not isinstance(data, dict):
            return ["none"]
        lines = []
        for group in ("build", "train", "research", "morph_townhall"):
            names = data.get(group) or []
            lines.append(f"{group.capitalize()}: {', '.join(value(name) for name in names) or 'none'}")
        return lines
    if key == "relevant_zone_ids":
        if isinstance(data, dict):
            return fields(data)
        return [", ".join(value(item) for item in data) or "none"]
    if key == "zone_state":
        if not data:
            return ["none"]
        return [
            f"Relevant zones shown: {len(data)}.",
            *table(data, [
            ("Zone", "zone_id"), ("Role", "zone_role"), ("Known owner", "known_owner"),
            ("Center vision", "vision_state"),
            ("Own contents", "own_contents", lambda items: "OWN: " + content(items)),
            ("Visible enemy", "visible_enemy_contents", lambda items: "ENEMY visible: " + content(items)),
            ("Enemy history", "last_seen_enemy_contents", lambda items: "ENEMY last seen: " + content(items)),
            ("History age (s)", "enemy_information_age_seconds"),
            *([("Brief contacts", "recent_enemy_contacts", recent_contact_text)]
              if any(row.get("recent_enemy_contacts") for row in data) else []),
            *([("Enemy losses", "observed_enemy_losses", enemy_loss_text)]
              if any(row.get("observed_enemy_losses") for row in data) else []),
            ("Enemy weapon in range", "visible_enemy_weapon_in_range", lambda active: (
                "yes" if active is True else
                "no" if active is False else "unknown"
            )),
        ])]
    if key in {"building", "training"}:
        action = "build" if key == "building" else "train"
        waiting_key = "waiting_to_start" if key == "building" else "waiting_to_produce"
        priorities = production_priority or []
        represented = {
            row.get("target") for row in priorities
            if row.get("action") == action
        }
        unrepresented_waiting = any(
            type(row.get(waiting_key)) is int and row.get(waiting_key) > 0 and name not in represented
            for name, row in data.items()
        )
        compact = production_priority is not None and not unrepresented_waiting
        columns = [("Type", "type")]
        if key == "building":
            columns += [("Ready", "completed"), ("Under construction", "under_construction")]
            if not compact:
                columns += [("Worker en route", "worker_en_route"),
                            ("Waiting to start", "waiting_to_start")]
        else:
            columns += [("In production", "in_production")]
            if not compact:
                columns += [("Unstarted", "waiting_to_produce")]
        if not compact:
            columns.append(("Waiting reason (quantity)", "waiting_for", value))
        hidden = {"order_progress"}
        if compact:
            hidden |= {"waiting_for", "worker_en_route", "waiting_to_start", "waiting_to_produce"}
        rows = []
        for name, row in data.items():
            if compact and key == "training" and not (
                type(row.get("in_production")) is int and row.get("in_production") > 0
            ):
                continue
            view = {k: v for k, v in row.items() if k not in hidden}
            view["type"] = name
            if not compact:
                view["waiting_for"] = waiting_summary(
                    action, name, production_priority, row)
            rows.append(view)
        return table(rows, columns)
    if key == "own_forces":
        names = {"workers": "Living workers", "army": "Living army",
                 "free": "Available for dispatch from home pool",
                 "bunker_garrison": "Bunker garrison"}
        return [
            dispatch_status(data, item) if name == "assigned" else f"{names.get(name, label(name))}: {counts(item)}"
            for name, item in data.items() if name not in {"home_defense", "outside_pool"}
        ]
    if key == "structures":
        columns = [("Object ID", "id"), ("Type", "type")]
        if any(row.get("morphing_to") for row in data):
            columns.append(("Morphing to", "morphing_to", lambda name: name or "-"))
        return table(data, columns)
    if key == "research":
        return [f"{name}: {value(status)}" for name, status in data.items()]
    if key == "combat":
        return combat_lines(data)
    if key == "scouting":
        lines = []
        for name, row in data.items():
            lines.append(f"{name}:")
            if "route" in row:
                lines.append("  Route: " + ("unknown" if row["route"] is None else
                    (" -> ".join(value(item) for item in row["route"]) or "none")))
            if "waypoint_index" in row:
                count = row["waypoint_index"]
                progress = value(count)
                if count is not None and row.get("route"):
                    progress += f"/{len(row['route'])}"
                lines.append(f"  Zone centers observed: {progress}")
            lines.extend(extras(row, {"route", "waypoint_index"}))
        return lines
    if key == "recent_events":
        return event_lines(data, omit_types={"demand_accepted", "decision_rejected"},
                           production_priority=production_priority)
    return fields(data) if isinstance(data, dict) else fields({"items": data})


def render_text(observation, sections, *, race=None):
    game = observation.get("game")
    if race is None:
        if isinstance(game, dict) and "race" in game:
            race = game["race"]
        else:
            # Older dictionary callers may omit Game; an explicit unknown never defaults.
            race = observation.get("race", "terran")
    lines = []
    for key, title in sections:
        lines.extend([f"[{title}]", *section(key, observation.get(key),
                      production_priority=observation.get("production_priority"),
                      economy=observation.get("economy"),
                      buildings=observation.get("building"), training=observation.get("training"),
                      race=race), ""])
    return "\n".join(lines).rstrip()


def render_feedback_text(feedback, *, shown_events=None, include_receipts=True):
    lines = []
    if any(event.get("type") == "decision_rejected" for event in feedback.get("events", [])):
        lines.append("Batch rejected: no entries from this array applied; previously accepted work continues.")
    receipts = feedback.get("receipts", [])
    if include_receipts:
        lines.append("Action receipts:")
        if not receipts:
            lines.append("none")
        for index, row in enumerate(compact_counted(receipts), 1):
            meaning = receipt_meaning(row)
            lines.append(f"{index}. {value(row.get('name') or row.get('action'))}: {value(row.get('result'))}"
                         + (f" ({meaning})" if meaning else ""))
            display = dict(row)
            arguments = display.get("arguments")
            if isinstance(arguments, dict):
                for key, item in arguments.items():
                    display.setdefault(key, item)
            name = row.get("name") or row.get("action")
            if name == "cancel" and row.get("result") == "accepted":
                reason = row.get("reason")
                prefix = "cleared_waiting="
                if isinstance(reason, str) and reason.startswith(prefix) and reason[len(prefix):].isdigit():
                    display["reason"] = "unstarted work quantity removed: " + reason[len(prefix):]
            lines.extend(extras(display, {"action", "name", "arguments", "result"}))
    events = feedback.get("events", [])
    if shown_events is None:
        if events:
            if lines:
                lines.append("")
            lines.extend(["Execution events:", *event_lines(events)])
    else:
        # Prefer event_id when present so the same logical event is never shown
        # twice under two unrecognizable copies.
        shown_ids = {
            event.get("event_id") for event in shown_events
            if isinstance(event, dict) and event.get("event_id") is not None
        }
        remaining_shown = [event for event in shown_events if event.get("event_id") is None]
        additional = []
        for event in events:
            event_id = event.get("event_id") if isinstance(event, dict) else None
            if event_id is not None and event_id in shown_ids:
                continue
            if event_id is None and event in remaining_shown:
                remaining_shown.remove(event)
                continue
            additional.append(event)
        if additional:
            if lines:
                lines.append("")
            lines.extend(["Execution events:", *event_lines(additional)])
    corrections = [row for row in feedback.get("name_normalizations") or () if not formatting_only(row)]
    if include_receipts and corrections:
        if lines:
            lines.append("")
        lines.append("Name normalizations (use canonical names next time):")
        for row in corrections:
            verb = row.get("name") or row.get("action")
            if verb == "cancel":
                verb = f"cancel {value(row.get('target_action'))}"
            lines.append(f"entry {value(row.get('entry_index'))} ({value(verb)}): "
                         f"{value(row.get('original'))} -> {value(row.get('canonical'))}")
    lines.extend(extras(
        feedback,
        {"receipts", "events", "name_normalizations", "receipts_delivered"},
        "",
    ))
    return "\n".join(lines)


def receipt_meaning(row):
    """Last-submission effects, not the current execution/completion state."""
    result = row.get("result")
    if result == "accepted":
        return {
            "build": "additional construction registered",
            "train": "additional production registered",
            "research": "research request registered",
            "cancel": "cancellation processed",
            "combat": "army order registered",
            "merge_groups": "group merge registered",
            "retreat": "return order registered, not arrival",
            "scan": "cast request registered",
            "call_mule": "cast request registered",
            "supply_drop": "cast request registered",
            "chrono_boost": "cast request registered",
            "inject_larva": "cast request registered",
            "spawn_creep_tumor": "cast request registered",
            "scout": "scouting order registered",
            "morph_townhall": "morph request registered",
        }.get(row.get("name") or row.get("action"), "registered, not completion")
    return {
        "idempotent_noop": "unchanged; no additional work",
        "ignored_duplicate_action_id": "retry ignored; no additional work",
        "rejected": "not applied",
    }.get(result, "")
