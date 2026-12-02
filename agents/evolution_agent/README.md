# Local agentic evolution loop

This reference implementation runs **game → analysis → policy update → next game**.
The same model handles all stages. `--iterations N` means N policy updates and
N+1 games. Models choose their own file queries and reasoning within the two
postgame stages. The outer controller fixes phase boundaries, permissions and
budgets. This is an integration prototype for benchmark development.

The optimization target is one text policy, `policy.md`, injected into the next
game's system prompt. Gameplay reuses `ReActAgent` and the existing SC2 tools.
There is no extra memory database, skill library or code-writing subprocess.

## Run locally

Use the existing SC2Bench environment, installed StarCraft II and maps. The
replay exporter additionally needs `mpyq` and a version of `s2protocol` supporting
the replay build; the tested dependencies are in the `evolution` optional extra.
From the repository root:

```powershell
.\venv\Scripts\python.exe -m pip install -e ".[evolution]"
.\venv\Scripts\python.exe -m agents.evolution_agent run --iterations 1 --game-time-limit 120 --seed 7 --max-stage-calls 40
```

This runs two real games capped at 120 game seconds, including one analysis and
one policy update between them. A time-capped smoke run verifies integration;
it does not measure a win-rate improvement. The normal CLI default is 1800 game
seconds. The simulation seed is reused across games; it does not seed the LLM.

By default, model settings come from the existing `agents.llm_agent.config`
helpers and environment variables. `--model-key NAME` selects a model from the
existing ignored `agents/config.json`. `--temperature` and `--thinking` are shared
by all stages. Do not put API credentials in policies or record files.

Useful options:

- `--output records/evolution/my_run`: must be a new directory.
- `--iterations 1`: number of policy updates; zero runs only the initial game.
- `--max-stage-calls 24 --max-stage-tools 96`: separate caps for each postgame stage.
- `--sample-step 112`: state snapshot spacing in game loops; 112 is 5 game seconds.
- `--initial-policy FILE`: supply the initial playing policy; otherwise use a minimal neutral policy.
- `--opponent`, `--enemy-race`, `--race`, `--map`, `--seed`: existing game settings.

Export a previously completed native episode separately:

```powershell
.\venv\Scripts\python.exe -m agents.evolution_agent export records/YOUR_EPISODE --output records/text_match
```

The episode must contain `episode.txt` and `replay.SC2Replay`. The original native
record is preserved. Export never replaces an existing output directory.

## Files and permissions

```text
run/
  run.json                         # settings, budgets, phase/status, results
  policies/v000/{policy.md,version.json}
  policies/v001/{policy.md,version.json}
  rounds/000/
    game/<native episode>/         # existing SC2Bench recording
    gameplay_calls.jsonl           # exact messages/tools/responses per API call
    match/
      match.json                   # schema, timing, outcome, coverage/provenance
      map.json                     # terrain, pathing, placement, starts
      states.jsonl                 # sampled states of both players + neutral units
      events.jsonl                 # full decoded tracker/game and platform events
      interactions.jsonl           # model transcripts, usage, exact call exchanges
      replay.SC2Replay
    analysis/report.md             # model-written analysis
    candidate/policy.md             # model-written candidate
    analysis_trace.jsonl
    optimization_trace.jsonl
  rounds/001/...
```

| Phase | Can read | Can write | Tools |
|---|---|---|---|
| Game | Current policy in prompt and normal live observations | Existing gameplay actions | Existing SC2 tools |
| Analysis | Current match, current policy, its own notes | `analysis/*` | Generic file tools |
| Optimization | Current match, current policy, analysis | `candidate/policy.md` only | Generic file tools |

The file tools are `list_files`, `read_file`, `search_files`, `write_file`,
`edit_file`. Reads are paginated by **character offset**, and searches return
offsets that can be passed back to `read_file`. `search_files` does literal
substring matching, without interpreting strategy or selecting important events.
All text evidence is available to the agent. Tool outputs have bounded sizes.

The dispatcher enforces resolved-path containment and write permissions. A tool
name omitted from a stage is also rejected by the dispatcher. There is no shell
or Python execution tool in this initial version. Therefore the permission
boundary does not depend on trying to sandbox arbitrary model-written code.

Each stage and game starts with a fresh conversation. Only the published policy
crosses into gameplay; analysis and optimization exchange explicit files. An
unsuccessful phase stops the run and retains its trace. Candidates publish only
after the optimization session finishes and a nonblank policy of at most 16000
characters is validated. Publication is an atomic directory rename; old policy
versions remain available. This is **artifact validation**, not a performance
acceptance test: a new policy may perform worse or remain unchanged.

## Text replay semantics

The exporter re-simulates the entire replay twice, once from each player's own
perspective with fog disabled. An omniscient view alone does not populate all
enemy economy and order fields. The two aligned passes provide those fields for
both sides. Missing own-perspective data or incomplete playback fails the export.
The minimum version supports one controlled agent versus built-in AI in 1v1.

`states.jsonl` is ordered by `game_loop`. Each sample has `kind: player` rows
(economy, supply, score, upgrades, effects, map state) and `kind: unit` rows
(owner, stable tag, type, position, HP, orders, passengers and other available raw
fields). Neutral API units are normalized to `player_id: 0`; the original API
`owner` remains in `data`. Grids use per-row `[value, count]` run-length encoding.

`events.jsonl` retains all decoded replay tracker, game and message events, plus native
SC2Bench platform events/deltas. Events retain their source and original payload;
top-level `unit_tag` uses the canonical tracker ID (decimal string). Raw API IDs
have an additional high word in the tested SC2 build; `api_unit_tag` and `data.tag`
preserve the full API value. Export validates every sampled canonical ID against
tracker events and rejects missing mappings or collisions. Order targets retain
their raw ID and also expose `target_tracker_tag` for joining records.
Game-event user IDs are retained; player IDs are mapped only through replay
player-setup events. Unknown mappings stay null.
No model-generated diagnosis is inserted into the evidence.

Coverage is explicit in `match.json`: continuous state is sampled, not a lossless
every-frame video substitute. Lifecycle and other tracker events preserve the
events available in the replay. Built-in AI has no LLM transcript, and its full
command stream may be absent; active orders are captured at samples. Fog-disabled
visibility is a postgame replay view, not what the playing agent knew at that
time. Recorded original interactions show the inputs actually given to the LLM.
Raw replay metadata is preserved alongside the environment's end reason; a
time-limit termination is not evidence of a naturally won or lost match.

For existing episodes without exact call traces, interactions contain the saved
sessions and metrics, marked `exact_model_requests: false`. New loop runs record
every API exchange, including tool schemas, responses, reasoning when returned,
usage and policy hash. Raw evidence and postgame traces remain separate.

## Validation

```powershell
.\venv\Scripts\python.exe -m pytest tests/unit/test_evolution_loop.py tests/unit/test_text_replay.py tests/unit/test_react_agent.py -q
```

Tests cover file permissions, path escape, truncated replies, unsuccessful-update
rollback, both-player state merging, and loading the updated policy into the
next game's actual model request. Real SC2/model smoke runs are separate from
these deterministic tests. Run directories under `records/` are ignored by Git.
