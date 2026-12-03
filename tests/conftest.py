"""Keep regression fixtures out of user-facing episode records."""
from functools import wraps
import pytest


@pytest.fixture
def windows_5016_snapshot():
    """Pin historical patch assertions independently of the retail profile."""
    from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match

    snapshot = require_snapshot_match(
        game_version="5.0.16.97563",
        data_version="F364D7C8BB1A0444ABC9BEE547B3FBB3",
        base_build=97563,
    )
    with game_data(snapshot):
        yield snapshot


@pytest.fixture(autouse=True)
def isolate_default_episode_records(monkeypatch, tmp_path):
    from sc2bench_env import Environment
    original = Environment.__init__

    @wraps(original)
    def isolated(self, *args, **kwargs):
        # Explicit recording roots are untouched. Non-pytest callers are unaffected.
        if kwargs.get("record_dir") is None:
            kwargs["record_dir"] = tmp_path / "records"
        original(self, *args, **kwargs)

    monkeypatch.setattr(Environment, "__init__", isolated)
