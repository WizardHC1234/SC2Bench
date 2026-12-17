## Development Milestones

Choose your milestones through 200 supply. Estimate the earliest time you can field each force while defending against likely threats. Show when new production capacity becomes usable.

Use cumulative counts, one row per milestone. Give numeric pairs for workers and supply. List combat and support units by count and name, separated by commas, or use a dash for none. Match the final roster in policy.md.

| Milestone | Estimated time | Bases | Workers (minerals / gas) | Gas structures | Production capacity | Units by type | Army / total supply |
| --- | --- | --- | --- | --- | --- | --- | --- |

## Feasibility

From the opening or previous row, use calculate_production for new work only. Account for units consumed by construction or morphing. Budget minerals and gas separately using available funds and income as it comes in.

Run independent tasks in parallel. Tasks sharing a production slot run in sequence. Count time only once the slot, prerequisites, resources and supply are available.

For each interval, briefly compare required and available production time. Identify what limits completion and adjust the build order where possible.
