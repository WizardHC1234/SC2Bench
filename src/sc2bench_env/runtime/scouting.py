"""Geometry-only one-pass expansion ordering. No enemy inference."""

from math import hypot
from typing import Sequence


def order_expansions(candidates: Sequence[tuple], origin: Sequence[float], *, ground_distance=None):
    """Prefer fogged centers, then nearest next center.

    Candidates contain (zone_id, center_xy, center_visible), excluding own bases.
    Use verified terrain distances when supplied, falling back to straight lines.
    """
    pending = list(candidates)
    position = origin
    route = []

    def distance(item):
        if ground_distance is not None:
            length = ground_distance(position, item[1])
            if length is not None:
                return length
        return hypot(item[1][0] - position[0], item[1][1] - position[1])

    while pending:
        choice = min(pending, key=lambda item: (
            bool(item[2]),
            distance(item),
            item[0],
        ))
        pending.remove(choice)
        route.append(choice[0])
        position = choice[1]
    return route
