from dataclasses import dataclass
import numpy as np
from models import ImageFragment
from .rectangle_edge_matching import (
    TOP, RIGHT, BOTTOM, LEFT, EDGE_TRIM, MAX_LENGTH_DIFFERENCE, best_buddies, core_pixels,
)

SCORE_LOG_ODDS = "Log odds"
SCORE_COMPATIBILITY = "Mutual compatibility"
SCORES = [SCORE_LOG_ODDS, SCORE_COMPATIBILITY]

# the put together document can't be longer than that many times its width (US Legal, the longest popular format, is
# 1.65 times as long as wide)
MAX_PAGE_ASPECT = 1.65
# only sides touching along (nearly) the whole length count, as the table compares whole sides: fragments touch if they
# share at least that part of the longer of the two sides
MIN_SHARED_SIDE = 0.9


@dataclass
class PlacedFragment:
    """
    Where a fragment was put.

    Attributes:
        group (int): Fragments that couldn't be joined are in different groups, each with its own coordinates.
        x, y (int): The top left corner, in pixels.
        turns (int): How many quarter turns counter-clockwise the fragment was rotated by.
        width, height (int): The size after the rotation.
    """
    group: int
    x: int
    y: int
    turns: int
    width: int
    height: int


@dataclass
class PlacementContext:
    """
    What is known about the fragments before the placement; it's the same for every start.

    Attributes:
        sizes (list): (width, height) of every fragment.
        table (np.ndarray): The dissimilarity table.
        confidence (np.ndarray): See `confidence_table`.
        buddies (set): The best buddies, in both orders.
        page (tuple): See `page_limits`.
        directions (list, optional): The text directions of the fragments, see `same_text_direction`.
    """
    sizes: list[tuple[int, int]]
    table: np.ndarray
    confidence: np.ndarray
    buddies: set
    page: tuple[float, float]
    directions: list[int | None] | None = None


def placement_context(
    fragments: list[ImageFragment],
    table: np.ndarray,
    trim: int = EDGE_TRIM,
    directions: list[int | None] | None = None,
) -> PlacementContext:
    sizes = [core_size(fragment, trim) for fragment in fragments]
    buddies = {pair for a, b in best_buddies(table) for pair in ((a, b), (b, a))}
    return PlacementContext(sizes, table, confidence_table(table), buddies, page_limits(sizes), directions)


def greedy_placement(
    fragments: list[ImageFragment],
    table: np.ndarray,
    trim: int = EDGE_TRIM,
    start: int | None = None,
    stop_callback=None,
    directions: list[int | None] | None = None,
) -> list[PlacedFragment | None]:
    """
    Puts the fragments together one by one, always adding the one that fits the best next to those already placed.

    Args:
        fragments (list[ImageFragment]): The straightened fragments.
        table (np.ndarray): The table from `dissimilarity_table`.
        trim (int, optional): How many pixels are cut off every side.
        start (int, optional): The fragment to begin with; chosen by `start_fragment` if not given.
        stop_callback (callable, optional): Function returning True if the user pressed Stop.
        directions (list, optional): The text directions of the fragments, see `same_text_direction`.

    Returns:
        list[PlacedFragment | None]: The place of every fragment, None for those not placed before Stop was pressed.
    """
    return place_from(placement_context(fragments, table, trim, directions), start, stop_callback)


def multi_start_placement(
    fragments: list[ImageFragment],
    table: np.ndarray,
    trim: int = EDGE_TRIM,
    stop_callback=None,
    score: str = SCORE_LOG_ODDS,
    directions: list[int | None] | None = None,
) -> list[PlacedFragment | None]:
    """Runs the greedy placement from every fragment and returns the layout with the highest `layout_score`."""
    context = placement_context(fragments, table, trim, directions)
    best, best_score = [], -np.inf
    for start in range(len(fragments)):
        if best and stop_callback is not None and stop_callback():
            break
        placement = place_from(context, start, stop_callback)
        value = layout_score(placement, table, score)
        if value > best_score:
            best, best_score = placement, value
    return best


def place_from(context: PlacementContext, start: int | None, stop_callback=None) -> list[PlacedFragment | None]:
    """One greedy placement: grows a group as long as anything fits, then begins another one with what is left."""
    def stopped():
        return stop_callback is not None and stop_callback()

    placement = [None] * len(context.sizes)
    group = 0
    while any(place is None for place in placement):
        if stopped():
            break
        if start is None or placement[start] is not None:
            start = start_fragment([a for a, place in enumerate(placement) if place is None], context)
        placement[start] = PlacedFragment(group, 0, 0, 0, *context.sizes[start])
        members = [start]
        while not stopped():
            best = best_addition(members, placement, context)
            if best is None:
                break
            added, place = best
            placement[added] = place
            members.append(added)
        group += 1
    return placement


def start_fragment(candidates: list[int], context: PlacementContext) -> int:
    """The fragment with the most best buddies; of those with the same number the one with the most certain ones."""
    def score(a):
        pairs = [(x, y) for x, y in context.buddies if x[0] == a]
        return len(pairs), sum(context.confidence[(*x, *y)] for x, y in pairs)

    return max(candidates, key=score)


def best_addition(
    members: list[int],
    placement: list[PlacedFragment | None],
    context: PlacementContext,
) -> tuple[int, PlacedFragment] | None:
    """The fragment that fits the group the best and its place, None if no fragment can be added."""
    unplaced = np.array([place is None for place in placement])
    best = None
    for p in members:
        for side in (TOP, RIGHT, BOTTOM, LEFT):
            p_side = own_side(placement[p].turns, side)
            row = np.where(unplaced[:, np.newaxis], context.confidence[p, p_side], -np.inf)
            for flat in np.argsort(-row, axis=None):
                q, q_side = divmod(int(flat), 4)
                if not np.isfinite(row[q, q_side]):
                    break
                # turned so q_side faces p
                place = next_to(placement[p], side, (q_side - (side + 2)) % 4, context.sizes[q])
                score = placement_score(q, place, members, placement, context)
                if score is not None and (best is None or score > best[0]):
                    best = score, q, place
    return None if best is None else best[1:]


def placement_score(
    q: int,
    candidate: PlacedFragment,
    members: list[int],
    placement: list[PlacedFragment | None],
    context: PlacementContext,
) -> tuple[bool, float] | None:
    """
    How well fragment `q` fits in the place `candidate`: whether any pair of its touching sides are best buddies, then
    the mean confidence of all the touching sides. None if it can't be put there.
    """
    if not same_text_direction(q, candidate, members, placement, context.directions):
        return None
    if not fits_on_page([placement[r] for r in members] + [candidate], context.page):
        return None
    confidences = []
    is_buddy = False
    for r in members:
        other = placement[r]
        if overlaps(candidate, other):
            return None
        for side in touching_sides(candidate, other):
            mine, theirs = (q, own_side(candidate.turns, side)), (r, own_side(other.turns, (side + 2) % 4))
            if not np.isfinite(context.table[(*mine, *theirs)]):
                return None
            confidences.append((context.confidence[(*mine, *theirs)] + context.confidence[(*theirs, *mine)]) / 2.0)
            is_buddy = is_buddy or (mine, theirs) in context.buddies
    if not confidences:
        return None
    return is_buddy, float(np.mean(confidences))


def same_text_direction(q, candidate, members, placement, directions) -> bool:
    """
    Whether the text of `q` would run like the text of ALL the members, not only of those it touches: a fragment
    without text could otherwise join two halves with their texts in opposite directions.
    """
    if directions is None or directions[q] is None:
        return True
    return all(
        directions[r] is None or (candidate.turns - directions[q] - placement[r].turns + directions[r]) % 4 == 0
        for r in members
    )


def confidence_table(table: np.ndarray) -> np.ndarray:
    """
    How much better every pair of sides is than the second best match of the first one: 1 - dissimilarity / second best
    (Paikin & Tal 2015). The closer to 1 the more certain, negative for worse matches than the second best one.
    """
    n = table.shape[0]
    rows = table.reshape(n * 4, n * 4)
    second = np.sort(rows, axis=1)[:, 1:2] if rows.shape[1] > 1 else np.full((n * 4, 1), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(np.isinf(second), 1.0, np.where(second > 0, 1.0 - rows / second, 0.0))
    result = np.where(np.isfinite(rows), result, -np.inf)
    return result.reshape(table.shape)


def score_weights(table: np.ndarray, score: str = SCORE_LOG_ODDS) -> np.ndarray:
    """
    How much every pair of sides adds to the score of a layout in which they touch.

    - SCORE_LOG_ODDS: the logarithm of the odds that the sides are neighbours, log(p / (1 - p)): above 0 if the network
      thinks they rather are, below 0 if they rather aren't,
    - SCORE_COMPATIBILITY: the mutual compatibility of the sides (Paikin & Tal 2015): 1 - dissimilarity / second best,
      averaged over both directions, negative values count as 0.
    """
    if score == SCORE_LOG_ODDS:
        # the limits only protect from log(0)
        probability = np.clip(1.0 - np.where(np.isfinite(table), table, 1.0), 1e-6, 1.0 - 1e-6)
        odds = np.log(probability / (1.0 - probability))
        return np.where(np.isfinite(table), odds, -1e3)
    if score == SCORE_COMPATIBILITY:
        compatibility = np.maximum(confidence_table(table), 0.0)
        return (compatibility + compatibility.transpose(2, 3, 0, 1)) / 2.0
    raise ValueError(f"Unknown layout score: {score}")


def layout_score(
    placement: list[PlacedFragment | None],
    table: np.ndarray,
    score: str = SCORE_LOG_ODDS,
) -> float:
    """The sum of `score_weights` of all the touching sides; the higher the better."""
    weights = score_weights(table, score)
    return sum((weights[(*x, *y)] for x, y in placement_neighbours(placement) if x[0] < y[0]), 0.0)


def placement_neighbours(placement: list[PlacedFragment | None]) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """All the touching sides, as ((fragment a, side), (fragment b, side)), in both orders."""
    pairs = set()
    for a, first in enumerate(placement):
        for b, second in enumerate(placement):
            if a == b or first is None or second is None or first.group != second.group:
                continue
            for side in touching_sides(first, second):
                pairs.add(((a, own_side(first.turns, side)), (b, own_side(second.turns, (side + 2) % 4))))
    return pairs


def render_groups(
    fragments: list[ImageFragment],
    placement: list[PlacedFragment | None],
    trim: int = EDGE_TRIM,
) -> list[ImageFragment]:
    """Draws every group as one image with a transparent background, in the order of `group_members`."""
    images = []
    for members in group_members(placement):
        left = min(placement[a].x for a in members)
        top = min(placement[a].y for a in members)
        width = max(placement[a].x + placement[a].width for a in members) - left
        height = max(placement[a].y + placement[a].height for a in members) - top
        image = np.zeros((height, width, 4), dtype=np.uint8)
        for a in members:
            place = placement[a]
            pixels = np.rot90(core_pixels(fragments[a], trim), place.turns)
            x, y = place.x - left, place.y - top
            region = image[y : y + place.height, x : x + place.width]
            opaque = pixels[..., 3] > 0
            region[opaque] = pixels[opaque]
        images.append(ImageFragment(data=image, original_x=0, original_y=0))
    return images


def group_members(placement: list[PlacedFragment | None]) -> list[list[int]]:
    """The fragments of every group, the group with the most fragments first."""
    groups = {}
    for a, place in enumerate(placement):
        if place is not None:
            groups.setdefault(place.group, []).append(a)
    return sorted(groups.values(), key=len, reverse=True)


def page_limits(sizes: list[tuple[int, int]]) -> tuple[float, float]:
    """The largest allowed longer and shorter dimension of the document, from the total area of the fragments."""
    area = sum(width * height for width, height in sizes)
    return np.sqrt(area * MAX_PAGE_ASPECT), np.sqrt(area)


def fits_on_page(group: list[PlacedFragment], page: tuple[float, float]) -> bool:
    width = max(place.x + place.width for place in group) - min(place.x for place in group)
    height = max(place.y + place.height for place in group) - min(place.y for place in group)
    long_limit, short_limit = page
    return max(width, height) <= long_limit and min(width, height) <= short_limit


def next_to(placed: PlacedFragment, side: int, turns: int, size: tuple[int, int]) -> PlacedFragment:
    """The place at the given side of `placed`, centred, for a fragment of the given size turned by `turns`."""
    width, height = (size[1], size[0]) if turns % 2 else size
    if side == RIGHT:
        x, y = placed.x + placed.width, placed.y + (placed.height - height) // 2
    elif side == LEFT:
        x, y = placed.x - width, placed.y + (placed.height - height) // 2
    elif side == BOTTOM:
        x, y = placed.x + (placed.width - width) // 2, placed.y + placed.height
    else:
        x, y = placed.x + (placed.width - width) // 2, placed.y - height
    return PlacedFragment(placed.group, x, y, turns, width, height)


def touching_sides(first: PlacedFragment, second: PlacedFragment) -> list[int]:
    """The sides of `first` (as it lies now) at which `second` touches it along the whole length."""
    shared_x = overlap(first.x, first.width, second.x, second.width)
    shared_y = overlap(first.y, first.height, second.y, second.height)
    sides = []
    if shared_y >= MIN_SHARED_SIDE * max(first.height, second.height):
        if abs(second.x - (first.x + first.width)) <= MAX_LENGTH_DIFFERENCE:
            sides.append(RIGHT)
        if abs(first.x - (second.x + second.width)) <= MAX_LENGTH_DIFFERENCE:
            sides.append(LEFT)
    if shared_x >= MIN_SHARED_SIDE * max(first.width, second.width):
        if abs(second.y - (first.y + first.height)) <= MAX_LENGTH_DIFFERENCE:
            sides.append(BOTTOM)
        if abs(first.y - (second.y + second.height)) <= MAX_LENGTH_DIFFERENCE:
            sides.append(TOP)
    return sides


def overlaps(first: PlacedFragment, second: PlacedFragment) -> bool:
    """Whether the fragments lie on each other; a few pixels are allowed, as sizes after straightening aren't exact."""
    return (
        overlap(first.x, first.width, second.x, second.width) > MAX_LENGTH_DIFFERENCE
        and overlap(first.y, first.height, second.y, second.height) > MAX_LENGTH_DIFFERENCE
    )


def overlap(start_a: int, length_a: int, start_b: int, length_b: int) -> int:
    """The length of the common part of two segments."""
    return max(0, min(start_a + length_a, start_b + length_b) - max(start_a, start_b))


def own_side(turns: int, side: int) -> int:
    """Which side of the fragment itself is at the given side after it was turned."""
    return (side + turns) % 4


def core_size(fragment: ImageFragment, trim: int = EDGE_TRIM) -> tuple[int, int]:
    """(width, height) of `core_pixels`."""
    height, width = core_pixels(fragment, trim).shape[:2]
    return width, height
