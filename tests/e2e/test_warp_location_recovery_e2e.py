"""A repeated advisory warp location can still be refused by the live engine."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("blocked", ["rejected", "no_local_placement"])
def test_warp_in_recovers_from_a_rejected_point(monkeypatch, tmp_path, blocked):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.ids.ability_id import AbilityId as A
    from sc2bench_env import Environment, EpisodeConfig

    state = {}
    failures = []

    async def collect(act):
        ai = act.ai
        if not state:
            state["start"] = ai.time
            await ai.client.debug_all_resources()
            await ai.client.debug_create_unit([
                [U.PYLON, 1, ai.start_location.offset((6, 5)), ai.player_id],
                [U.WARPGATE, 1, ai.start_location.offset((6, 1)), ai.player_id],
                [U.CYBERNETICSCORE, 1, ai.start_location.offset((3, 7)), ai.player_id],
            ])
        if "blocked" not in state and ai.structures(U.PYLON).ready:
            state["blocked"] = ai.structures(U.PYLON).ready.first.position
            original = ai.find_placement

            async def suggested(ability, *args, **kwargs):
                # Only force the primary hint. SC2 validates alternative sites
                # and performs the actual warp-in.
                if ability == A.WARPGATETRAIN_STALKER:
                    return state["blocked"] if blocked == "rejected" else None
                return await original(ability, *args, **kwargs)

            monkeypatch.setattr(ai, "find_placement", suggested)
        failures.extend(e.result for e in ai.state.action_errors if e.ability_id == A.WARPGATETRAIN_STALKER.value)
        state["ready"] = ai.units(U.STALKER).ready.amount

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="protoss", enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=90))
        drive(env, [_wait(4)])
        _, feedback, _, _ = drive(env, [{"name": "train", "arguments": {"target": "stalker", "count": 1}}, _wait(20)])
        assert feedback.receipts and feedback.receipts[0].result == "accepted", feedback
        assert state["ready"] == 1, (state, failures)
        assert len(failures) == (1 if blocked == "rejected" else 0), failures
    finally:
        env.close()
