"""Standard text for knowledge and read tool results."""
from __future__ import annotations


from typing import Any, Mapping, Sequence

from sc2bench_env.interface.observation_text import (
    army_order_text, clear_search_lines, enemy_loss_text, order_activity, paused_order_text, recent_contact_text,
    dispatch_status, facility_label, group_position_lines, home_contact_text, production_queue_line, time_clock,
)

def _display_value(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, Mapping):
        if not value:
            return "none"
        return "; ".join(
            f"{name}={_display_value(item)}" for name, item in value.items()
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            return "none"
        return ", ".join(_display_value(item) for item in value)
    return str(value)


def _display_distance(value: Any) -> str:
    """Render map distances compactly without changing stored precision."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.2f}"
    return _display_value(value)


def _display_resource_ratio(remaining: Any, initial: Any) -> str:
    ratio = f"{_display_value(remaining)}/{_display_value(initial)}"
    if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) and remaining == 0:
        return f"depleted ({ratio})"
    return ratio


def _display_list(value: Any) -> str:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return "unknown"
    items = [_display_value(item) for item in value]
    return ", ".join(items) if items else "none"


def _display_supply_provided(value: Any) -> str:
    if value in (0, 0.0, "0", "0.0"):
        return "none"
    return _display_value(value)


def _display_counts(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "unknown"
    if not value:
        return "none"
    return ", ".join(f"{name} x{count}" for name, count in value.items())


def _render_weapon(weapon: Mapping[str, Any]) -> str:
    """Keep every reported weapon fact without dumping Python-style mappings."""
    preferred = (
        ("targets", "targets"), ("damage", "damage"), ("attacks", "attacks"),
        ("range", "range"), ("minimum_range", "minimum range"),
        ("period", "period"), ("bonus", "bonus"), ("base_dps", "base_dps"),
        ("target_restrictions", "restrictions"), ("name", "name"),
    )
    parts = [
        f"{label} {_display_value(weapon.get(key))}"
        for key, label in preferred if key in weapon
    ]
    known = {key for key, _label in preferred}
    parts.extend(
        f"{key} {_display_value(value)}"
        for key, value in weapon.items() if key not in known
    )
    return "; ".join(parts) if parts else "unknown"


def _render_catalog_results(result: Mapping[str, Any], *, kind: str) -> str:
    headings = {
        "unit": "Unit data",
        "building": "Building data",
        "research": "Research data",
    }
    lines = [headings[kind]]
    rows = result.get("results")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        return "\n".join((*lines, "No results."))
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        name = _display_value(row.get("name"))
        if row.get("error"):
            extra = ""
            if row.get("candidates"):
                extra = f"; close candidates: {_display_list(row.get('candidates'))}"
            lines.append(f"- {name}: error: {_display_value(row.get('error'))}{extra}")
            continue
        lines.append(f"- {name}")
        batch = row.get("production_batch_size", 1)
        morph = row.get("mechanism") in {"unit_morph", "merge", "structure_morph"}
        cost_label = "Cost per order" if batch > 1 else "Additional cost" if morph else "Cost/time"
        lines.append(
            f"  {cost_label}: "
            f"{_display_value(row.get('minerals_per_order', row.get('minerals')))} minerals, "
            f"{_display_value(row.get('gas_per_order', row.get('vespene')))} gas; "
            f"{_display_value(row.get('time_seconds'))} seconds"
        )
        if kind == "unit":
            supply = _display_value(row.get("supply"))
            alive = _display_value(row.get("client_food_required"))
            if batch > 1:
                lines.append(f"  Output per order: {batch} units, {supply} supply total ({alive} per unit)")
            elif morph:
                lines.append(f"  Additional supply: {supply}; final supply per unit: {alive}")
            else:
                lines.append(f"  Supply per unit: {alive}")
            provided = _display_supply_provided(row.get("food_provided"))
            if "supply_cap_change" in row:
                lines[-1] += f"; Supply provided by completed form: {provided}; net cap change: {row['supply_cap_change']}"
            else:
                lines[-1] += f"; Supply provided when complete: {provided}"
            if row.get("source_options"):
                lines.append(f"  Merge sources: {_display_value(row.get('source_count'))} total from "
                             f"{_display_list(row['source_options'])}; mixed pairs allowed")
            elif row.get("mechanism") == "larva":
                lines.append("  Hatches from: larva")
            elif row.get("mechanism") == "unit_morph":
                lines.append(f"  Morphs from: {_display_value(row.get('produced_at'))}")
            elif row.get("producer_options"):
                lines.append(f"  Produced at: {' or '.join(row['producer_options'])}")
            else:
                lines.append(f"  Produced at: {_display_value(row.get('produced_at'))}")
        elif kind == "building":
            morph_source = row.get("morph_from") or (
                row.get("builder") if row.get("mechanism") == "structure_morph" else None
            )
            supply_label = (
                "Supply provided by completed form"
                if morph_source else "Supply provided when complete"
            )
            lines.append(
                f"  Builder: {_display_value(row.get('builder'))}; "
                f"kind {_display_value(row.get('kind'))}; "
                f"{supply_label}: {_display_supply_provided(row.get('food_provided'))}"
            )
            if morph_source:
                lines.append(f"  Morphs from: {_display_value(morph_source)}")
        else:
            lines.append(f"  Facility: {_display_value(row.get('facility'))}")
        if row.get("mechanism"):
            lines.append(f"  Mechanism: {_display_value(row.get('mechanism'))}")
        if kind == "unit" and "dispatchable" in row:
            lines.append(f"  Dispatchable: {_display_value(row.get('dispatchable'))}")
        if row.get("action") == "morph_townhall":
            lines.append("  Order this with morph_townhall and a townhall_<n> id.")
        prerequisites = row.get("prerequisites")
        if (kind == "research" or row.get("producer_options")) and isinstance(prerequisites, (list, tuple)):
            producer = row.get("facility") if kind == "research" else row.get("produced_at")
            extra = [req for req in prerequisites if req != producer]
            if extra:
                lines.append(f"  Also requires: {_display_list(extra)}")
            if row.get("availability") != "controllable":
                lines.append(f"  Availability: {_display_value(row.get('availability'))}")
        else:
            lines.append(
                f"  Prerequisites: {_display_list(prerequisites)}; "
                f"availability {_display_value(row.get('availability'))}"
            )
        if kind == "building":
            for category, targets in row.get("unlocks", {}).items():
                entries = [
                    f"{target} (also requires {', '.join(extra)})" if extra else target
                    for target, extra in targets.items()
                ]
                lines.append(f"  Unlocks {category}: {', '.join(entries)}")
        if kind == "research":
            lines.append(f"  Effect: {_display_value(row.get('description'))}")
            continue
        lines.append(f"  Roles: {_display_list(row.get('roles'))}")
        gaps = [
            label for label, key in (
                ("health", "health"), ("shields", "shields"), ("energy_max", "energy_max"),
            ) if row.get(key) == "unknown"
        ]
        if gaps:
            lines.append(
                f"  Data gaps: {', '.join(gaps)}; "
                f"Armor: {_display_value(row.get('armor'))}"
            )
        else:
            lines.append(
                f"  Health: {_display_value(row.get('health'))}; "
                f"Shields: {_display_value(row.get('shields'))}; "
                f"Energy max: {_display_value(row.get('energy_max'))}; "
                f"Armor: {_display_value(row.get('armor'))}"
            )
        if kind == "unit":
            speed = row.get("movement_speed")
            if isinstance(speed, float):
                speed = round(speed, 3)
            lines.append(
                f"  Movement speed: {_display_value(speed)}; "
                f"Sight: {_display_value(row.get('sight_range'))}; "
                f"Attributes: {_display_list(row.get('attributes'))}"
            )
        else:
            lines.append(
                f"  Sight: {_display_value(row.get('sight_range'))}; "
                f"Attributes: {_display_list(row.get('attributes'))}"
            )
        attack = row.get("can_attack")
        lines.append(
            "  Can attack: varies by form"
            if attack == "varies_by_form" else f"  Can attack: {_display_value(attack)}"
        )
        if row.get("form_note"):
            lines.append(f"  {_display_value(row.get('form_note'))}")
        forms = row.get("forms")
        if kind == "building" and attack == "none" and not any(
            form.get("attack_note") or form.get("weapons") for form in forms or () if isinstance(form, Mapping)
        ):
            forms = ()
        if isinstance(forms, Sequence) and not isinstance(forms, (str, bytes)) and forms:
            lines.append("  Forms:")
            for form in forms:
                if not isinstance(form, Mapping):
                    continue
                lines.append(
                    f"  - {_display_value(form.get('proto_name'))}, "
                    f"movement {_display_value(form.get('movement_layer'))}, "
                    f"can_attack {_display_value(form.get('can_attack'))}"
                )
                if form.get("attack_note"):
                    lines.append(f"    {form['attack_note']}")
                if not form.get("weapons") and form.get("can_attack") not in (None, "none", "unknown"):
                    lines.append("    Damage stats unavailable in this game version's unit data.")
                for weapon in form.get("weapons") or []:
                    if isinstance(weapon, Mapping):
                        lines.append(f"    Weapon: {_render_weapon(weapon)}")
                    else:
                        lines.append(f"    Weapon: {_display_value(weapon)}")
        platform = row.get("platform_behavior")
        if (platform is not None and platform not in ("unknown", "not_applicable")
                and platform != row.get("description") and platform != row.get("form_note")):
            lines.append(f"  Platform behavior: {_display_value(platform)}")
        lines.append(f"  Description: {_display_value(row.get('description'))}")
    return "\n".join(lines)


def _ramp_zone_ids(value: Any) -> str:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        return "unknown"
    names = [item if isinstance(item, str) and item else "unknown" for item in value]
    return ("candidates " if len(names) > 1 else "") + ", ".join(names)


def _terrain_ramp_lines(value: Any, *, vision: bool = False, indent: str = "") -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return [indent + "Terrain ramps: unknown"]
    if not value:
        return [indent + "Terrain ramps: none"]
    lines = [indent + "Terrain ramps:"]
    for ramp in value:
        if not isinstance(ramp, Mapping):
            lines.append(indent + "- unknown")
            continue
        name = ramp.get("ramp_id")
        name = name if isinstance(name, str) and name else "unknown"
        text = (f"{indent}- {name}: lower {_ramp_zone_ids(ramp.get('lower_zone_ids'))}"
                f" -> upper {_ramp_zone_ids(ramp.get('upper_zone_ids'))}")
        if vision:
            state = ramp.get("upper_vision")
            state = state if isinstance(state, str) and state in {"none", "partial", "full", "unknown"} else "unknown"
            text += f"; upper vision {state}"
            if "upper_visible_points" in ramp or "upper_total_points" in ramp:
                counts = [str(ramp[key]) if type(ramp.get(key)) is int and ramp[key] >= 0 else "unknown"
                          for key in ("upper_visible_points", "upper_total_points")]
                text += f" ({counts[0]}/{counts[1]} sampled points)"
        lines.append(text)
    return lines


def _render_map_overview(result: Mapping[str, Any]) -> str:
    topology = result.get("map_topology")
    if not isinstance(topology, Mapping) or not topology:
        return "Map overview\nNo map topology is available."
    lines = [f"Map overview at game time {time_clock(result.get('as_of_game_time'))}"]
    lines.append(
        f"Paths: {_display_value(topology.get('distance_basis'))}; "
        f"neighbors: {_display_value(topology.get('neighbor_basis'))}; coverage "
        f"{_display_value(topology.get('verified_path_pair_count'))}/"
        f"{_display_value(topology.get('total_path_pair_count'))} verified pairs"
    )
    zones = topology.get("zones")
    if not isinstance(zones, Sequence) or isinstance(zones, (str, bytes)) or not zones:
        lines.append("Zones: none")
        lines.extend(_terrain_ramp_lines(topology.get("ramps")))
        return "\n".join(lines)
    lines.append("Map coordinates: x increases east, y increases north.")
    lines.append("Zone | Center (x, y) | own-main | enemy-main | ramp | neighbors (path distance)")
    for zone in zones:
        if not isinstance(zone, Mapping):
            continue
        center = zone.get("center")
        center_text = "unknown"
        if isinstance(center, (list, tuple)) and len(center) == 2 and all(type(v) in (int, float) for v in center):
            center_text = f"({_display_value(center)})"
        neighbors = []
        for neighbor in zone.get("corridor_neighbors") or []:
            if isinstance(neighbor, Mapping):
                neighbors.append(
                    f"{_display_value(neighbor.get('zone_id'))} "
                    f"({_display_distance(neighbor.get('path_distance'))})"
                )
        lines.append(" | ".join((
            _display_value(zone.get("zone_id")),
            center_text,
            _display_distance(zone.get("path_distance_from_own_main")),
            _display_distance(zone.get("path_distance_to_enemy_main")),
            _display_value(zone.get("has_ramp")),
            ", ".join(neighbors) if neighbors else "none",
        )))
    lines.extend(_terrain_ramp_lines(topology.get("ramps")))
    return "\n".join(lines)


def _render_zone_state(result: Mapping[str, Any]) -> str:
    resources_by_zone = {
        row.get("zone_id"): row
        for row in result.get("base_resources") or []
        if isinstance(row, Mapping)
    }
    lines = [f"Zone state at game time {time_clock(result.get('as_of_game_time'))}"]
    zones = result.get("zones")
    if not isinstance(zones, Sequence) or isinstance(zones, (str, bytes)) or not zones:
        lines.append("No matching zones were returned.")
    else:
        for zone in zones:
            if not isinstance(zone, Mapping):
                continue
            zone_id = zone.get("zone_id")
            lines.append(
                f"- {_display_value(zone_id)}: role={_display_value(zone.get('zone_role'))}; "
                f"owner={_display_value(zone.get('known_owner'))}; "
                f"center vision={_display_value(zone.get('vision_state'))}; "
                "visible enemy weapon in range="
                f"{_display_value(zone.get('visible_enemy_weapon_in_range'))}"
            )
            own = zone.get("own_contents") if isinstance(zone.get("own_contents"), Mapping) else {}
            visible = zone.get("visible_enemy_contents") if isinstance(zone.get("visible_enemy_contents"), Mapping) else {}
            last_seen = zone.get("last_seen_enemy_contents") if isinstance(zone.get("last_seen_enemy_contents"), Mapping) else {}
            for label, contents in (("Own", own), ("Visible enemy", visible), ("Last seen enemy", last_seen)):
                units, buildings = contents.get("units"), contents.get("buildings")
                if units == {} and buildings == {}:
                    if label != "Last seen enemy":
                        lines.append(f"  {label}: none")
                    continue
                if label == "Own" and "under_construction" in contents:
                    from sc2bench_env.interface.observation_text import completed_buildings
                    line = (f"  Own: units in this zone={_display_counts(units)}; "
                            f"completed buildings={_display_counts(completed_buildings(contents))}")
                    if contents["under_construction"]:
                        line += f"; under construction={_display_counts(contents['under_construction'])}"
                else:
                    line = f"  {label}: units={_display_counts(units)}; buildings={_display_counts(buildings)}"
                if contents.get("deployed"):
                    line += "; of these, " + _display_counts(contents["deployed"])
                if label == "Last seen enemy":
                    age = zone.get("enemy_information_age_seconds")
                    line += f"; age={age}s" if age is not None else "; age=unknown"
                lines.append(line)
            if zone.get("recent_enemy_contacts"):
                lines.append("  " + recent_contact_text(zone["recent_enemy_contacts"]))
            if zone.get("observed_enemy_losses"):
                lines.append("  " + enemy_loss_text(zone["observed_enemy_losses"]))
            lines.extend(_terrain_ramp_lines(zone.get("ramps"), vision=True, indent="  "))
            resource = resources_by_zone.get(zone_id)
            if isinstance(resource, Mapping):
                lines.append(
                    "  Local deposits (remaining/initial): "
                    f"minerals={_display_resource_ratio(resource.get('minerals_remaining'), resource.get('minerals_initial'))}; "
                    f"gas={_display_resource_ratio(resource.get('vespene_remaining'), resource.get('vespene_initial'))}; "
                    f"own gas structures={_display_value(resource.get('owned_gas_structure_count'))}; "
                    f"unoccupied geysers={_display_value(resource.get('available_geyser_slots'))}/"
                    f"{_display_value(resource.get('geyser_slots'))}; "
                    f"visibility={_display_value(resource.get('resource_visibility'))}"
                )
    unknown = result.get("unknown_zone_ids")
    if isinstance(unknown, Sequence) and not isinstance(unknown, (str, bytes)) and unknown:
        lines.append(f"Unknown zone IDs: {_display_list(unknown)}")
    return "\n".join(lines)


def _render_production_state(result: Mapping[str, Any]) -> str:
    lines = [f"Production state at game time {time_clock(result.get('as_of_game_time'))}"]
    filters = result.get("filters") or {}
    if filters.get("actions"):
        lines.append("Actions: " + _display_list(filters["actions"]))
    if filters.get("targets"):
        lines.append("Targets: " + _display_list(filters["targets"]))
    if result.get("unknown_targets"):
        lines.append("Unknown production targets: " + _display_list(result["unknown_targets"]))
    work = result.get("persistent_work") or []
    lines.append("Queue at decision start, before staged changes (execution order):")
    if not work:
        lines.append("- none")
    positions = result.get("queue_positions")
    extra_fields = {
        "order_progress": "Progress", "mechanism": "Mechanism", "production_batch_size": "Batch size",
        "requested_count": "Requested", "actual_produced": "Actual produced",
    }
    known = {"action", "target", "to", "remaining", "state", "in_production", "waiting_to_produce",
             "cancellable_count", "waiting_for", "shortfall", "request_count", "submission", *extra_fields}
    for index, row in enumerate(work, 1):
        if not isinstance(row, Mapping):
            continue
        position = positions[index - 1] if positions else index
        fields = [production_queue_line(position, row, economy=result.get("stockpile"), detail=True)]
        fields.extend(f"{label}: {_display_value(row[key])}" for key, label in extra_fields.items()
                      if row.get(key) is not None)
        fields.extend(f"{key}={_display_value(item)}" for key, item in row.items()
                      if key not in known and item is not None)
        lines.append(" | ".join(fields))
    compatible = result.get("target_capacity") or []
    if compatible:
        lines.append("Compatible training capacity (before resource, supply and tech checks):")
        for row in compatible:
            if "available" in row:
                detail = f"{_display_value(row['available'])} available"
                if row.get("batch_size", 1) > 1:
                    detail += f", {row['batch_size']} units per larva"
            else:
                free, total = row.get("free_slots"), row.get("capacity")
                detail = f"free slots {_display_value(free)}"
                if total is not None:
                    detail += f"/{_display_value(total)}"
            lines.append(f"- {row['target']} via {facility_label(row['facility'])}: {detail}")
    if result.get("larva_available") is not None and not any(row["facility"] == "larva" for row in compatible):
        lines.append(f"Larva available: {_display_value(result.get('larva_available'))}")
    if "production_capacity" in result:
        from sc2bench_env.interface.observation_text import brief_facility_lines
        capacity = result.get("production_capacity")
        lines.append("Production capacity:")
        lines.extend(["- unknown"] if capacity is None else
                     ["- " + line for line in brief_facility_lines(capacity)])
    work = result.get("observed_work")
    if isinstance(work, Mapping):
        lines.append("Observed work:")
        for key, title in (("construction", "Construction/morphs"), ("training", "Training"), ("research", "Research")):
            value = work.get(key)
            shown = ("unknown" if value is None else _display_counts(value)
                     if isinstance(value, Mapping) else _display_list(value))
            lines.append(f"- {title}: {shown}")
    infrastructure = result.get("infrastructure")
    if isinstance(infrastructure, Mapping) and infrastructure:
        lines.append("Infrastructure:")
        for target, row in infrastructure.items():
            detail = "; ".join(
                f"{name}={_display_value(value)}" for name, value in row.items()
            ) if isinstance(row, Mapping) else _display_value(row)
            lines.append(f"- {target}: {detail}")
    return "\n".join(lines)


def _render_army_state(result: Mapping[str, Any]) -> str:
    lines = [f"Army at decision start ({time_clock(result.get('as_of_game_time'))})"]
    own = result.get("own_forces") if isinstance(result.get("own_forces"), Mapping) else {}
    lines.append(f"Total across all locations: {_display_counts(own.get('army'))}")
    if own.get("support"):
        lines.append(f"Non-combat support: {_display_counts(own.get('support'))}")
    from sc2bench_env.interface.races import deployment_counts
    general, restricted = deployment_counts(own.get("free"))
    lines.append(f"Available from group_0: {_display_counts(general)}")
    if restricted:
        lines.append(f"Defense only: {_display_counts(restricted)}")
    lines.append(dispatch_status(own, own.get("assigned"), _display_counts))
    if "bunker_garrison" in own:
        lines.append(f"Bunker garrison: {_display_counts(own.get('bunker_garrison'))}")
    raw_groups = result.get("groups")
    groups = raw_groups if isinstance(raw_groups, Mapping) else {}
    lines.append(f"Outbound groups: {_display_value(result.get('outbound_group_count'))}")
    lines.append("Groups:")
    if not groups:
        lines.append("- none" if isinstance(raw_groups, Mapping) else "- unknown")
    for name, row in groups.items():
        if not isinstance(row, Mapping):
            lines.append(f"- {name}: {_display_value(row)}")
            continue
        transition = row.get("order_transition")
        holding_after_attack = (
            isinstance(transition, Mapping)
            and transition.get("from") == "attack"
            and transition.get("to") == "defend"
            and transition.get("reason") == "target_confirmed_clear"
        )
        if name == "group_0" and own.get("free") is not None and own["free"] == row.get("alive"):
            lines.append("- group_0 (home pool)")
        else:
            lines.append(f"- {name}: {_display_counts(row.get('alive'))}")
        lines.extend(group_position_lines(row))
        if name == "group_0":
            lines.append(f"  Home rally target: {_display_value(row.get('target'))}; not an observed unit location")
            if contact := home_contact_text(row):
                lines.append(f"  Contact: {contact}")
        elif row.get("phase") == "recall_pending":
            lines.append("  Return requested, Nexus Recall pending")
        elif row.get("phase") == "withdrawing":
            lines.append(f"  Current activity: withdrawing to {row.get('withdraw_target') or 'home'}")
        elif paused := paused_order_text(row):
            lines.append(f"  Current order: {paused}")
        elif holding_after_attack:
            lines.append(
                f"  Follow-up order: defend {_display_value(row.get('target'))}"
            )
            if "holding_seconds" in row:
                lines.append(
                    f"  Defend order age: {_display_value(row.get('holding_seconds'))} s"
                )
            lines.append(
                f"  Previous order: attack {_display_value(row.get('target'))} — completed"
            )
        else:
            lines.append(
                f"  Current order: {army_order_text(row.get('style'), row.get('target'))} — {_display_value(row.get('status'))}"
            )
            if row.get("phase") is not None:
                lines.append(f"  Phase: {order_activity(row)}")
            if "order_seconds" in row:
                lines.append(
                    f"  Current order duration: {_display_value(row.get('order_seconds'))} s"
                )
        lines.extend(clear_search_lines(row))
        # Historical requests can include casualties. Only display live transfers.
        for transfer in row.get("pending_transfers") or ():
            lines.append(f"  Transfer pending from {_display_value(transfer.get('source'))}: "
                         f"{_display_counts(transfer.get('units'))}")
        transport = row.get("transport") or {}
        if transport.get("loaded_units") or transport.get("activity") not in (None, "support"):
            lines.append(f"  Transport: {_display_value(transport.get('activity'))}, "
                         f"loaded {_display_counts(transport.get('loaded_units'))}")
        for key in (
            "visible_enemy_nearby", "merged_from",
            "merge_pending_into", "pending_merge_sources",
        ):
            if key in row:
                labels = {
                    "visible_enemy_nearby": "Visible enemies nearby",
                    "merged_from": "Merged from",
                    "merge_pending_into": "Pending merge into",
                    "pending_merge_sources": "Pending merge sources",
                }
                lines.append(f"  {labels[key]}: {_display_value(row.get(key))}")
                if key == "visible_enemy_nearby" and row.get("contact_only_near_defenders"):
                    lines[-1] += " (only near automatic defenders)"
        if isinstance(transition, Mapping) and not holding_after_attack:
            lines.append(f"  Order transition: {_display_value(transition)}")
    unknown = result.get("unknown_groups")
    if unknown:
        lines.append(f"Unknown groups: {_display_list(unknown)}")
    return "\n".join(lines)


def render_tool_result(name: str, result: Any) -> str:
    """Render provider-facing tool output as compact, labeled text."""
    if not isinstance(result, Mapping):
        return f"Tool result for {name}\n{_display_value(result)}"
    if result.get("error") and name not in {
        "query_unit_data", "query_building_data", "query_research_data",
        "query_prerequisite_path",
    }:
        return f"Tool error for {name}: {_display_value(result.get('error'))}"
    if name == "query_map_overview":
        return _render_map_overview(result)
    if name == "query_zone_state":
        return _render_zone_state(result)
    if name == "query_route":
        segments = []
        for segment in result.get("segments") or []:
            if isinstance(segment, Mapping):
                segments.append(
                    f"{_display_value(segment.get('from'))} -> "
                    f"{_display_value(segment.get('to'))} "
                    f"({_display_distance(segment.get('distance'))})"
                )
        return "\n".join((
            f"Route at game time {time_clock(result.get('as_of_game_time'))}",
            f"From {_display_value(result.get('from_zone'))} to {_display_value(result.get('to_zone'))}",
            f"Path: {' -> '.join(str(item) for item in result.get('path') or []) or 'none'}",
            f"Segments: {'; '.join(segments) if segments else 'none'}",
            f"Total path distance: {_display_distance(result.get('total_distance'))}",
        ))
    if name == "query_production_state":
        return _render_production_state(result)
    if name == "query_army_state":
        return _render_army_state(result)
    if name == "query_unit_data":
        return _render_catalog_results(result, kind="unit")
    if name == "query_building_data":
        return _render_catalog_results(result, kind="building")
    if name == "query_research_data":
        return _render_catalog_results(result, kind="research")
    if name == "query_prerequisite_path":
        lines = [
            f"Prerequisite path for {_display_value(result.get('target'))}",
            "Static dependency path, not a match build order.",
        ]
        if result.get("error"):
            lines.append(f"Error: {_display_value(result.get('error'))}")
            if result.get("candidates"):
                lines.append(f"Close candidates: {_display_list(result.get('candidates'))}")
            return "\n".join(lines)
        live = "as_of_game_time" in result
        status_header = f" | Status at {time_clock(result['as_of_game_time'])}" if live else ""
        lines.append("Step | Type | Target | Minerals | Gas | Time | Requires" + status_header)
        for step in result.get("steps") or []:
            if not isinstance(step, Mapping):
                continue
            target = _display_value(step.get("target"))
            if step.get("units_per_order"):
                target += f" x{step['units_per_order']} per order"
            lines.append(
                f"{_display_value(step.get('step'))} | {_display_value(step.get('type'))} | "
                f"{target} | {_display_value(step.get('minerals'))} | "
                f"{_display_value(step.get('gas'))} | {_display_value(step.get('time_seconds'))} | "
                f"{_display_list(step.get('requires'))}"
                + (f" | {_display_value(step.get('status'))}" if live else "")
            )
        return "\n".join(lines)
    if name == "query_race_data":
        observable = result.get("observable_only") if isinstance(result.get("observable_only"), Mapping) else {}
        return "\n".join((
            f"{_display_value(result.get('race')).title()} catalog",
            f"Controllable units: {_display_list(result.get('units'))}",
            f"Controllable buildings: {_display_list(result.get('buildings'))}",
            f"Research: {_display_list(result.get('research'))}",
            f"Town hall morphs: {_display_list(result.get('morph_townhall'))}",
            f"Observable-only units: {_display_list(observable.get('units'))}",
            f"Observable-only buildings: {_display_list(observable.get('buildings'))}",
            f"Platform abilities: {_display_list(result.get('platform_abilities'))}",
        ))
    if result.get("status") == "queued" and isinstance(result.get("call"), Mapping):
        call = result["call"]
        arguments = call.get("arguments") if isinstance(call.get("arguments"), Mapping) else {}
        rendered_args = ", ".join(f"{key}={value}" for key, value in arguments.items())
        return f"Action queued: {_display_value(call.get('name'))}({rendered_args})"
    return f"Tool result for {name}: {_display_value(result)}"
