"""
Global correction of a finished layout (a large neighbourhood search, Shaw 1998): the few fragments that fit the worst
are taken out together and the best ways of putting them back are tried, instead of one at a time like in the greedy
placement. The layout is replaced only by one with a higher score, until there is none. There is no randomness.
"""
from itertools import combinations

import numpy as np

from models import ImageFragment
from .greedy_placer import (
    SCORE_LOG_ODDS, PlacedFragment, layout_score, next_to, own_side, placement_context, placement_neighbours,
    placement_score, score_weights, touching_sides,
)
from .rectangle_edge_matching import BOTTOM, EDGE_TRIM, LEFT, RIGHT, TOP

# how many fragments are taken out at once and how many ways of adding each of them back are followed
MAX_REMOVED = 4
# all the triples of that many worst fragments are tried
WORST_CONSIDERED = 6


def refine_placement(
    fragments: list[ImageFragment],
    table: np.ndarray,
    placement: list[PlacedFragment | None],
    trim: int = EDGE_TRIM,
    score: str = SCORE_LOG_ODDS,
    stop_callback=None,
    directions: list[int | None] | None = None,
) -> list[PlacedFragment | None]:
    """Returns the placement with its worst fitting fragments put in the best way found (or the same placement)."""
    def stopped():
        return stop_callback is not None and stop_callback()

    if len(placement) < 2 or any(place is None for place in placement):
        return placement
    context = placement_context(fragments, table, trim, directions)
    weights = score_weights(table, score)
    current, current_score = list(placement), layout_score(placement, table, score)
    tried = set()
    while True:
        best, best_score = None, current_score
        for removed in removal_sets(current, weights):
            if stopped():
                return current if best is None else best
            # a set can be worth another try only after the layout has changed
            key = (removed, tuple((p.group, p.x, p.y, p.turns) for i, p in enumerate(current) if i not in removed))
            if key in tried:
                continue
            tried.add(key)
            candidate = best_refill(current, removed, context, weights, stopped)
            if candidate is None:
                continue
            candidate_score = layout_score(candidate, table, score)
            if candidate_score > best_score:
                best, best_score = candidate, candidate_score
        if best is None:
            return current
        current, current_score = best, best_score
    return current


def removal_sets(placement: list[PlacedFragment], weights: np.ndarray) -> list[tuple[int, ...]]:
    """Which sets of fragments to take out: everything outside the biggest group and the worst fitting ones."""
    n = len(placement)
    total, count = np.zeros(n), np.zeros(n)
    for (a, i), (b, j) in placement_neighbours(placement):
        total[a] += weights[a, i, b, j]
        count[a] += 1
    worst = [int(a) for a in np.argsort(total / np.maximum(count, 1), kind="stable")]

    groups = [place.group for place in placement]
    biggest = max(sorted(set(groups)), key=groups.count)
    outside = [a for a in range(n) if groups[a] != biggest]
    order = outside + [a for a in worst if a not in outside]

    sets = {tuple(sorted(order[:size])) for size in range(2, MAX_REMOVED + 1)}
    sets |= {tuple(sorted(chosen)) for chosen in combinations(worst[:WORST_CONSIDERED], 3)}
    # only one group can stay, so everything outside of it has to be among the removed ones
    return sorted(s for s in sets if len(s) < n and set(outside) <= set(s))


def best_refill(placement, removed, context, weights, stopped) -> list[PlacedFragment] | None:
    """The best found way of adding all the removed fragments back, None if they can't all be added."""
    layout = [None if a in removed else place for a, place in enumerate(placement)]
    best, best_gain = None, -np.inf

    def search(gain):
        nonlocal best, best_gain
        missing = [a for a in removed if layout[a] is None]
        if not missing:
            # taking a fragment out of the middle and putting it elsewhere would leave a hole
            if gain > best_gain and is_connected(layout):
                best, best_gain = list(layout), gain
            return
        if stopped():
            return
        members = [a for a, place in enumerate(layout) if place is not None]
        options = {}
        for q in missing:
            for p in members:
                for side in (TOP, RIGHT, BOTTOM, LEFT):
                    for q_side in range(4):
                        if not np.isfinite(context.table[p, own_side(layout[p].turns, side), q, q_side]):
                            continue
                        place = next_to(layout[p], side, (q_side - (side + 2)) % 4, context.sizes[q])
                        key = (q, place.x, place.y, place.turns)
                        if key in options or placement_score(q, place, members, layout, context) is None:
                            continue
                        added = sum(
                            weights[q, own_side(place.turns, touch), r, own_side(layout[r].turns, (touch + 2) % 4)]
                            for r in members for touch in touching_sides(place, layout[r])
                        )
                        options[key] = (added, q, place)
        for added, q, place in sorted(options.values(), key=lambda option: -option[0])[:MAX_REMOVED]:
            layout[q] = place
            search(gain + added)
            layout[q] = None

    search(0.0)
    return best


def is_connected(placement: list[PlacedFragment]) -> bool:
    """Whether every fragment can be reached from every other one by going through touching sides."""
    touching = {}
    for (a, _), (b, _) in placement_neighbours(placement):
        touching.setdefault(a, set()).add(b)
    seen, waiting = {0}, [0]
    while waiting:
        for b in touching.get(waiting.pop(), set()) - seen:
            seen.add(b)
            waiting.append(b)
    return len(seen) == len(placement)
