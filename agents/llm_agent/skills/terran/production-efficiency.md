---
name: production-efficiency
race: terran
kind: strategy
---

# Terran Max-Supply Push

## Overall Game Plan

FIRST-PUSH TRIGGER, highest priority: attack at 200/200 once paid training finishes, OR at game time 11:30, whichever comes first. At 11:30, attack with all currently ready forces even if below 200; do not wait for workers, exact composition, unfinished upgrades or returns to group_0. Submit the attack before advancing. The first attack MUST start before 12:00. From 10:30 until departure, advance at most 15 seconds per decision.

Production goal: 66 SCVs, 60 Marines, 10 Marauders, 14 Tanks and 6 Medivacs. Research infantry weapons level 1, Stimpack and Combat Shield early.

## Opening and Build Order

1. Build 1 Depot, 1 Barracks and 1 Refinery; train 4 Marines. Queue SCVs toward 22.
2. After the Barracks, morph 1 Orbital and start the natural. Reach 2 Depots, 2 Barracks, 2 Refineries and 1 Factory.
3. Fit 1 Reactor and 1 Tech Lab across the Barracks. Give the Factory a Tech Lab; add 1 Starport. Start the planned units.
4. At the ready natural, queue SCVs toward 44 and reach 4 Refineries. At 44 SCVs start the third base; then reach 66 SCVs, 3 Orbitals and 6 Refineries.
5. Reach 5 Barracks (3 Reactors, 2 Tech Labs), 3 Factories and 1 Reactor Starport. Each new Factory needs its own Tech Lab: 3 Factories require 3 Factory Tech Labs. Request missing labs immediately.
6. Research Stimpack, then Combat Shield. Build 1 Engineering Bay; start infantry weapons level 1 by 6:00. Reach 20 Depots with 3 bases.

## Economy, Production and Technology

Counts include unfinished work; subtract living, in-production and unstarted quantities before adding deficits. Recheck SCVs and army production every decision. Keep every ready Tech Lab Factory supplied with Tank work while below target. If Tanks wait beside an idle bare Factory, add its missing Tech Lab. Use MULEs. At the 200 supply cap, stop building Depots and using supply_drop.

## Army Use and Engagements

1. Before the trigger, use group_0's home defense. A temporary defend group must retreat_group after repelling the attack; survivors rejoin group_0 on arrival.
2. At either trigger, immediately dispatch_group every positive Free count together: order=attack, target=enemy natural or main, never mode=clear. If the main force already occupies a defend group, transfer home-pool Free units into it and attack_group that group immediately. At 11:30, an attack order takes priority over every build, research, gathering or retreat action. Leave no combat reserve at home.
3. Keep producing. Every decision, reinforce_group all newly Free units into that main group, without repeating pending transfers. Retarget the whole group after each enemy base falls. Do not wait for another full-supply wave.

## Scouting and Adaptation

Identify the enemy base by 10:30 using map overview and an SCV or scan. If unconfirmed at departure, attack the enemy-main zone from query_map_overview; do not delay for more scouting. Keep combat units together.
