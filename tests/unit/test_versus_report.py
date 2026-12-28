from copy import deepcopy

from agents.react_agent.versus_report import render_report


def game(number, winner=None, *, status="completed", attempts=1, race="terran", reverse=False):
    left, right = ("B", "A") if reverse else ("A", "B")
    return dict(id=f"game-{number}", player_0=left, player_1=right, map_name="AcropolisLE",
                race=race, seed=number, attempts=attempts, status=status, winner=winner,
                game_time_seconds=65.8, finished_at=f"2026-12-27T01:0{number}:00Z")


def league(*games):
    return dict(models=["A", "B", "C"], status="running", games=games,
                max_parallel=3, updated_at="2026-12-27T01:30:00Z")


def test_versus_report_counts_swapped_seats_and_draws_once():
    progress = league(game(1, "A"), game(3, "A", reverse=True, attempts=3),
                      game(2, "tie", race="protoss"))
    original = deepcopy(progress)
    page = render_report(progress)
    assert progress == original
    assert "有效完赛<b>3 / 3" in page and "累计重试<b>2" in page
    assert '<th scope="row">A</th><td>3</td><td>66.7%<small>2 / 0 / 1' in page
    assert '<th scope="row">B</th><td>3</td><td>0.0%<small>0 / 2 / 1' in page
    assert '<th scope="row">C</th><td>0</td><td>—</td>' in page
    assert "100.0%<small>2 / 0 / 0" in page and "0.0%<small>0 / 0 / 1" in page
    assert "行模型对阵列模型" in page
    assert '66.7%<small>2 / 3</small>' in page and '0.0%<small>0 / 3</small>' in page
    assert page.index('title="game-3"') < page.index('title="game-2"') < page.index('title="game-1"')


def test_versus_report_excludes_incomplete_and_failed_games():
    progress = league(game(1, "B"), game(2, status="running"), game(3, status="failed", attempts=2),
                      game(4, status="pending", attempts=0), game(5))
    progress["games"][2]["error"] = "agent_call_failed"
    page = render_report(progress)
    assert "有效完赛<b>1 / 5" in page and "剩余局数<b>4" in page
    assert "待处理异常<b>2" in page and "agent_call_failed" in page
    assert "当前并发<b>1 / 3" in page and "01:05" in page
    assert "100.0%<small>1 / 1</small>" in page
    assert 'http-equiv="refresh"' in page and "09:30:00" in page


def test_versus_report_escapes_fields_and_stops_refresh_after_completion():
    progress = league(game(1, "A"))
    progress["status"] = "completed"
    progress["models"][1] = progress["games"][0]["player_1"] = "<script>x</script>"
    progress["games"][0]["id"] = '" onmouseover="hi'
    page = render_report(progress)
    assert "<script>" not in page and "&lt;script&gt;x&lt;/script&gt;" in page
    assert '" onmouseover=' not in page
    assert 'http-equiv="refresh"' not in page
