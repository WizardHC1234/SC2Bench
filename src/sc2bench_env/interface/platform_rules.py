"""Model-facing contract text; each rule has one presentation owner."""

GAME_BACKGROUND = """StarCraft II is a real-time strategy game. Both sides act concurrently under fog of war. Scouting reveals enemy development, army composition and movements.
- Economy. Income depends on how many workers are gathering, with diminishing returns beyond saturation. As mineral fields run out, fewer workers can mine there. New bases provide access to additional mineral fields and geysers. Plan ahead for the mineral cost and construction time of an expansion. Gas extraction requires a gas structure and workers. Shifting workers to gas can reduce mineral income.
- Resources. Workers, buildings, upgrades and troops draw from the same stockpile. Army composition and technology determine mineral and gas demand. Expansion and research trade immediate troop production for future gains.
- Production. Construction, training and research take time and can overlap with mining and combat. Compatible facilities can produce in parallel, each with its own queue or cooldown. Income and available production capacity for each unit type limit army growth and replacement of losses.
- Technology. Production and research require a compatible producer or source unit and completed prerequisites. Completed upgrades affect existing and future eligible units.
- Supply. Workers and troops share the supply cap. Supply providers raise the cap on completion. Total supply is capped at 200.
- Combat. Battles depend on the size, composition and upgrades of the forces present. Matchups depend on range, armor, damage bonuses and which units can attack air or ground targets. Cloaked or burrowed targets usually require detection.
"""

ROLE_RULES = """Destroy all enemy structures before the time limit. Fog may hide surviving enemies, including flying structures. Reaching the time limit results in a Tie.
"""

CONTROL_RULES = """Control boundary:
- You make the strategic decisions for construction, production, research, scouting and army orders. Supply Depots, MULEs, Supply Drops, town-hall morphs and scans require explicit actions.
- The backend handles building placement, mining, pathfinding, local combat and repairs. It resumes interrupted construction.
- The platform assigns existing workers automatically. Request additional workers through train.
- The platform adjusts gas staffing based on available workers, safe mining sites and resource stocks, with up to three workers per completed gas structure.
- The backend does not automatically replace destroyed production. Production buildings add capacity; units and research still require explicit requests.
"""

DECISION_SNAPSHOT_RULES = "- Query and Action calls made before advance use the same frozen decision snapshot. Actions report staged, rejected or no-op. Staged actions await submission and have spent no resources. Rejections leave other staged actions intact."

INTERACTION_RULES = f"""{DECISION_SNAPSHOT_RULES}
- Actions and advance may share a reply if advance is last. Use separate replies to inspect results or make corrections first. Call advance exactly once as the final tool call to submit and advance time. With no new actions, call advance by itself.
"""

EXECUTION_RULES = """Execution model:
- You can submit build and train requests in advance, even while waiting for resources, supply, prerequisites or production capacity.
- Accepted build and train requests persist across decisions until completed, cancelled or failed. Repeating one requests additional work. Calling cancel edits the queue by removing matching unstarted work.
- For a target unit total, subtract living units, units in production and unstarted requests before setting count.
- A build request completes when construction or morphing starts. The building can still be unfinished. Research requests complete on queue entry, so the upgrade can still be in progress. Training requests complete when units finish.
- Runnable requests spend resources in submission order. An earlier request waiting for minerals or gas can limit the budget for later requests. Work blocked by prerequisites, supply, capacity or placement reserves no resources. After advance, Changes reports execution progress, blockers and failures.
- The platform may cancel a damaged unfinished building under sustained attack.
"""

ARMY_RULES = """Army groups:
- Local combat micro executes existing orders. You decide attacks, retreats and reinforcements. New units do not automatically reinforce outbound groups.
- group_0 is the permanent home pool. Use its available counts for dispatch or reinforcement. Retreats to a specified zone defend it on arrival. Other retreats rejoin group_0 at home. New troops rally at the completed natural base or otherwise at the main. The rally target is a destination, not proof that its units are there.
- group_0 handles local contacts. Threatened bases can temporarily draw on nearby troops and idle reserves at home. Auto-defending units remain in their original groups and resume their current orders after release.
- Orders persist until changed. Defenders hold their assigned position. A fixed-target attack group holds at its destination once the target is visible and no enemies are visible nearby.
- Zone numbers do not imply adjacency. Use query_route for paths.
"""

GAME_RULES = """- SCVs gather gas from Refineries. A builder stops harvesting and can resume work when construction finishes.
- Command Centers, Orbital Commands and Planetary Fortresses train SCVs independently of army production. A Command Center must be idle to begin upgrading and cannot train SCVs during its upgrade.
- Each Barracks, Factory or Starport supports at most one add-on at a time, either a Reactor or a Tech Lab. A Reactor lets its host train two compatible units at once. A Tech Lab unlocks advanced units or research only at its host.
- Each Orbital Command has its own energy reserve shared by scans, MULEs and Supply Drops.
"""

PROTOSS_ROLE_RULES = ROLE_RULES

PROTOSS_CONTROL_RULES = """Control boundary:
- You make the strategic decisions for construction, production, research, scouting and army orders. Pylons and chrono_boost require explicit actions.
- The backend handles building placement, mining, pathfinding and local combat.
- The platform assigns existing workers automatically. Request additional workers through train.
- The platform adjusts gas staffing based on available workers, safe mining sites and resource stocks, with up to three workers per completed gas structure.
- The backend does not automatically replace destroyed production. Production buildings add capacity; units and research still require explicit requests.
"""

PROTOSS_GAME_RULES = """- Probes gather gas from Assimilators and can resume mining as soon as construction starts.
- Pylons provide supply and power nearby production and research facilities. Losing a Pylon can disable several facilities at once.
- Gateways, Robotics Facilities and Stargates produce different units. After warp_gate research, completed idle Gateways may convert automatically depending on the game version. Infrastructure lists gateway and warpgate separately. Warp Gates can each warp in one unit per cooldown where power and space are available.
- Each Nexus trains Probes and generates energy without Pylon power. Chrono Boost spends Nexus energy to temporarily speed up training or research at one structure.
"""

ZERG_ROLE_RULES = ROLE_RULES

ZERG_CONTROL_RULES = """Control boundary:
- You make the strategic decisions for construction, production, research, scouting and army orders. Overlords, town-hall morphs, inject_larva and spawn_creep_tumor require explicit actions.
- The backend handles building placement, mining, pathfinding and local combat. Queen energy is reported. Burrow, unburrow and Overlord Generate Creep are automatic.
- The platform assigns existing workers automatically. Request additional workers through train.
- The platform adjusts gas staffing based on available workers, safe mining sites and resource stocks, with up to three workers per completed gas structure.
- The backend does not automatically replace destroyed production. Production buildings add capacity; units and research still require explicit requests.
"""

ZERG_GAME_RULES = """- Drones gather gas from Extractors. Buildings constructed directly by Drones consume their builders. Most buildings require creep. Hatcheries and Extractors can be built off creep.
- Hatcheries, Lairs and Hives provide the same supply. Each generates larvae naturally while it has fewer than three. Additional Hatcheries increase larva production. Upgrading a base unlocks technology.
- Drones, Overlords and most army units compete for larvae. Multiple larvae can hatch in parallel. One larva produces two Zerglings.
- Bases train Queens without using larvae. Queens spend energy to inject a base, adding extra larvae after a delay.
- Some advanced units morph from existing units, consuming the source units.
"""

# Action-local behavior is exposed through each Action tool's schema.
COMBAT_DISPATCH_RULES = "dispatch_group atomically splits requested units from group_0 or another active group into a new attack or defend group. group_0 keeps its home-pool role; its rally target is not a guarantee of current unit location. attack_group and defend_group only change an existing outbound group's order."
COMBAT_RETARGET_RULES = "reinforce_group transfers a requested subset without changing the destination order; merge_groups transfers whole groups; retreat_group withdraws a whole group to a zone or home. Transfers do not pass through group_0 unless home is the destination."
COMBAT_STYLE_RULES = "attack advances toward the target zone and uses combat micro on contact. After arrival with the target visible and no visible enemies nearby, the group holds there. mode=clear instead searches continuously for enemy structures, using current sightings, last-seen positions and map search points; a completed sweep does not mean all enemies are destroyed. defend deploys near its target, prioritizes local combat on contact and resumes holding when contact ends. Acceptance is not arrival or success."

CLEAR_NOTE = (
    "Specify a target zone for ordinary attacks. Use mode=clear only for final cleanup "
    "when the enemy's main forces have been defeated and remaining resistance is limited."
)

ACTION_RULES = {
    "build": "Request one additional structure or structure form. The platform chooses a legal placement or a valid source building. A town hall is placed as an expansion. Gas buildings require an unoccupied geyser near a completed friendly base. Completes when construction or the structure morph starts.",
    "train": "count is the minimum number of additional target units. The platform trains, warps, hatches, morphs or merges them. A game batch may finish more than requested; Feedback then reports the requested count and the actual count. The request stays active until that minimum is met. Later losses do not reopen completed production.",
    "research": "Queued, active or completed research is ignored. The request completes on queue entry. Effects apply only after Research reports it completed. Reissue if the queue is lost.",
    "cancel": "Remove matching unstarted build, train, research or morph_townhall work using target_action and target. Optional count removes up to that quantity from the newest matching requests first; omit count to remove all matching unstarted work. Started or paid work remains without a refund.",
    "scan": "Spend 50 energy from a ready Orbital for temporary vision and detection in part of the target zone.",
    "call_mule": "Spend 50 energy from a ready Orbital to call a MULE at a safe owned mineral line.",
    "supply_drop": "Spend 50 Orbital energy to double the supply provided by one completed Supply Depot chosen by the platform. One drop per depot.",
    "chrono_boost": "Spend 50 energy from a ready Nexus to accelerate production or research at a platform-selected active structure.",
    "inject_larva": "Spend 25 energy from a ready Queen to inject a platform-selected town hall. The backend handles Transfuse.",
    "spawn_creep_tumor": "Spread creep toward the enemy using a burrowed tumor for free, or 25 energy from a ready Queen if needed.",
    "scout": 'Send one SCV along the ordered route. route="all" performs one expansion-zone sweep. A new scout command replaces existing scout work. The scout may withdraw from danger. Its death fails the task without automatic replacement. Waypoints track zone centers. Zone observations report visible and last-seen enemies.',
    "morph_townhall": "Morph the selected town hall to the requested form. The request completes when a native morph order or the target form is observed, not when the new form finishes.",
    "dispatch_group": "Split the requested units from group_0 or an active group into a new attack or defense group. The split is all-or-nothing and preserves the source ID and order. For clearing, use order=attack and mode=clear without target.",
    "attack_group": "Redirect an outbound group to attack a zone, whether or not the zone is currently visible. This does not create a group or change membership. Repeating the order preserves progress. With mode=clear, omit target. The group keeps searching for structures, prioritizing visible targets, then last sightings, then map search points.",
    "defend_group": "Redirect an outbound group to hold a zone, resuming after combat. For group_0, use dispatch_group with order=defend.",
    "reinforce_group": "Transfer all requested units together, keeping the destination order. Outbound groups count reinforcements before they physically regroup. Units returning to group_0 become available on arrival.",
    "merge_groups": "Merge whole outbound groups, keeping the destination ID and order. Use reinforce_group for group_0. Missing, duplicate, withdrawing or recalling groups reject the call.",
    "retreat_group": "Disengage and withdraw an outbound group. With target, keep the group and defend that zone on arrival. Without target, return home. Survivors join group_0 only after arrival.",
    "advance": "Submit staged actions and advance up to `seconds` of game time. Returns the next observation. Unless the game ends, active work continues.",
}

# Kept for harnesses that still quote the former per-turn reminder. The live
# contract owns these rules in INTERACTION_RULES; Brief OBS does not repeat
# the tutorial each turn.
DECISION_REQUEST = """[Decision Request]
Review the current Observation and Changes. Each Action immediately reports its staged effect, rejection or no-op. Review those results before calling advance. Staged actions are stored for this decision only; they have not been paid for, started or completed. Call advance to submit them and move game time forward. If no new action is needed, call advance alone.
"""

# Replaceable default advice. A harness may swap PromptParts.decision_guidance
# and keep the platform contract above.
PLANNING_RULES = (
    "When planning production, account for available resources, expected income, "
    "supply, prerequisites, completion times and pending orders."
)
AGENT_GUIDANCE = f"""- Use Read or Knowledge tools when the current decision requires information omitted from the Brief Observation. Reuse information that remains valid.
- {PLANNING_RULES}
"""
