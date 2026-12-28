"""Render a self-contained report from a versus league progress snapshot."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from html import escape


_RACES = {"terran": "人族", "protoss": "神族", "zerg": "虫族"}
_STATUS = {"running": "运行中", "completed": "已完成", "stopped": "已停止", "incomplete": "未完成"}
_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6fa;color:#192e44;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;
     font-variant-numeric:tabular-nums}
main{max-width:1200px;margin:auto;padding:24px 16px}
header,.line{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
h1,h2{margin:0;font-size:21px}h2{font-size:16px}
small,p{color:#536780;font-size:13px;margin:4px 0}small{display:block;font-size:12px;font-weight:400}
section{margin-top:16px;background:white;border:1px solid #dce4ef;border-radius:12px;padding:16px}
.tag{font-weight:600;color:#075f5d;background:#d8f3ee;padding:5px 13px;border-radius:18px}
.warn{color:#943d15;background:#fff2df}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(136px,1fr));gap:12px;color:#536780}
.metrics b{font-size:21px;display:block;color:#192e44}
progress{display:block;width:100%;margin-top:13px;height:10px;accent-color:#087672}
.scroll{overflow:auto;max-height:430px;margin-top:10px}
table{border-spacing:0;width:100%;text-align:center}
th,td{padding:8px 12px;border-bottom:1px solid #e6edf4;white-space:nowrap}
th{font-weight:600;text-align:left}
thead th{position:sticky;top:0;background:#edf3fa;font-size:13px;text-align:center;z-index:2}
tbody tr:hover{background:#f6fafd}
.matrix th:first-child{position:sticky;left:0;background:#f3f7fc}
.matrix thead th:first-child{z-index:3}
.matrix thead th{white-space:normal;overflow-wrap:anywhere;min-width:98px}
.matrix td{color:#075f5d;font-weight:600}
.matrix .diag{background:#f6f8fb}
@media(max-width:640px){main{padding:14px 8px}section{padding:12px}th,td{padding:7px 9px}
.matrix th:first-child{max-width:125px;white-space:normal;overflow-wrap:anywhere}}
"""


def _clock(seconds):
    if seconds is None:
        return "—"
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02}:{seconds:02}"


def _rate(score):
    total = sum(score.values())
    return f"{score['win'] / total:.1%}" if total else "—"


def _cell(score, *, pair=False):
    total = sum(score.values())
    if not total:
        return "<td>—</td>"
    counts = (f"{score['win']} / {total}" if pair else
              f"{score['win']} / {score['loss']} / {score['tie']}")
    return f"<td>{_rate(score)}<small>{counts}</small></td>"


def _table(title, headers, rows, note="", css=""):
    heading = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(rows)
    if not body:
        return f"<section><h2>{title}</h2><p>暂无对局</p></section>"
    return (f'<section><div class="line"><h2>{title}</h2><p>{note}</p></div>'
            f'<div class="scroll"><table class="{css}"><thead><tr>{heading}</tr></thead>'
            f'<tbody>{body}</tbody></table></div></section>')


def _games_table(title, games, last_column):
    headers = ["席位 1", "席位 2", "种族", "地图", "种子", "游戏时间", "尝试次数", last_column]
    rows = []
    for game in games:
        if game["status"] == "completed":
            text = "平局" if game.get("winner") == "tie" else game.get("winner")
        elif game["status"] == "running":
            text = "对局中" if game.get("game_time_seconds") is not None else "启动中"
        else:
            text = game.get("error") or "未确认结果"
        name = game["map_name"].removesuffix("LE")
        cells = [game["player_0"], game["player_1"], _RACES[game["race"]], name,
                 game["seed"], _clock(game.get("game_time_seconds")), game["attempts"], text]
        rows.append(f'<tr title="{escape(game["id"])}">' +
                    "".join(f"<td>{escape(str(item))}</td>" for item in cells) + "</tr>")
    return _table(title, headers, rows)


def render_report(progress: dict) -> str:
    """Count each valid game once, regardless of how many attempts it took."""
    models, games = progress["models"], progress["games"]
    totals, races, pairs = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    completed, live, issues = [], [], []
    for game in games:
        left, right, winner = game["player_0"], game["player_1"], game.get("winner")
        if game["status"] == "running":
            live.append(game)
        elif game["status"] == "completed" and winner in (left, right, "tie"):
            completed.append(game)
            for player, other in ((left, right), (right, left)):
                outcome = "tie" if winner == "tie" else "win" if winner == player else "loss"
                totals[player][outcome] += 1
                races[player, game["race"]][outcome] += 1
                pairs[player, other][outcome] += 1
        elif game["status"] != "pending" or game.get("error"):
            issues.append(game)

    standings, matrix = [], []
    for model in models:
        label = f'<th scope="row">{escape(model)}</th>'
        score = totals[model]
        cells = "".join(_cell(races[model, race]) for race in _RACES)
        standings.append(f"<tr>{label}<td>{sum(score.values())}</td>{_cell(score)}{cells}</tr>")
        cells = "".join('<td class="diag">—</td>' if model == other else
                        _cell(pairs[model, other], pair=True) for other in models)
        matrix.append(f"<tr>{label}{cells}</tr>")

    status = progress["status"]
    running = status == "running"
    refresh = '<meta http-equiv="refresh" content="15">' if running else ""
    updated = datetime.fromisoformat(progress["updated_at"].replace("Z", "+00:00"))
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    stamp = updated.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    retries = sum(max(0, game["attempts"] - 1) for game in games)
    done, total = len(completed), len(games)
    completed.sort(key=lambda g: g.get("finished_at") or "", reverse=True)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SC2Bench · 模型对抗赛</title><style>{_STYLE}</style></head>
<body><main><header><div><h1>SC2Bench · 模型对抗赛</h1>
<p>北京时间 {stamp}{" · 每 15 秒刷新" if running else ""}</p></div>
<span class="tag{' warn' if status in ('incomplete', 'stopped') else ''}">{_STATUS[status]}</span></header>
<section><div class="metrics">
<div>有效完赛<b>{done} / {total}</b></div><div>剩余局数<b>{total - done}</b></div>
<div>当前并发<b>{len(live)} / {int(progress['max_parallel'])}</b></div>
<div>累计重试<b>{retries}</b></div><div>待处理异常<b>{len(issues)}</b></div></div>
<progress aria-label="有效完赛进度" value="{done}" max="{max(total, 1)}"></progress></section>
{_table("模型战绩", ["模型", "有效局数", "总胜率", *_RACES.values()], standings, "胜率下方为胜 / 负 / 平，平局计入总局数")}
{_table("两两胜率", ["行 ＼ 列", *models], matrix, "行模型对阵列模型 · 下方为行模型胜局 / 双方有效局数", "matrix")}
{_games_table("进行中", live, "状态") if running or live else ""}
{_games_table("待处理异常", issues, "原因") if issues else ""}
{_games_table("最近完赛", completed[:12], "获胜模型")}
</main></body></html>"""
