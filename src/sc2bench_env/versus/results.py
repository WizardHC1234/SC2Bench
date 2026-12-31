"""SC2 clock and result-table checks shared by live and recorded versus games."""

FRAMES_PER_SECOND = 22.4


def deadline_loop(seconds: float) -> int:
    """First SC2 frame at or beyond the platform's deadline."""
    frame = int(seconds * FRAMES_PER_SECOND)
    return frame if frame / FRAMES_PER_SECOND >= seconds else frame + 1


def reports_agree(reports, *, cutoff: bool) -> bool:
    """Compare each client's callback with both physical players' result tables."""
    own = {str(pid): str(result) for pid, result, _ in reports}
    if len(reports) != 2 or set(own) != {"1", "2"}:
        return False
    pair = sorted(own.values())
    leave_loss = ["Result.Defeat"] * 2
    if pair not in (["Result.Defeat", "Result.Victory"], ["Result.Tie"] * 2):
        if not cutoff or pair != leave_loss:
            return False
    saw_leave = False
    for pid, result, table in reports:
        if not isinstance(table, dict):
            return False
        rows = {str(k): str(v) for k, v in table.items()}
        # BurnySC2 leave() synthesizes only the departing client's own loss.
        if cutoff and str(result) == "Result.Defeat" and rows == {str(pid): "Result.Defeat"}:
            saw_leave = True
            continue
        if len(table) != 2 or rows != own or pair == leave_loss:
            return False
    # Two complete, decisive tables have no evidence of a platform resignation.
    return not cutoff or saw_leave or pair == ["Result.Tie"] * 2
