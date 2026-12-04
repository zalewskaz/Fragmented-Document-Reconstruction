import numpy as np
import pytest

from models import ImageFragment
from processing import rotate_fragment
from reconstruction_algorithms.rectangle_edge_matching import TOP, RIGHT, BOTTOM, LEFT, dissimilarity_table
from reconstruction_algorithms.greedy_placer import (
    PlacedFragment, greedy_placement, placement_neighbours, render_groups, confidence_table, touching_sides,
    overlaps, next_to, page_limits, fits_on_page, multi_start_placement, layout_score,
    SCORE_COMPATIBILITY, SCORE_LOG_ODDS
)
from test_rectangle_edge_matching import edge_model, true_neighbours

PADDING = 10

def make_page(height: int = 240, width: int = 360) -> np.ndarray:
    """A BGR page with a smooth pattern that's different everywhere, so every cut goes through some content."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    grey = 127 + 60 * np.sin(x / 23 + y / 41) + 60 * np.cos(y / 17 - x * y / 9000)
    return np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., np.newaxis], 3, axis=2)

def make_fragment(pixels: np.ndarray) -> ImageFragment:
    height, width = pixels.shape[:2]
    data = np.zeros((height + 2 * PADDING, width + 2 * PADDING, 4), dtype=np.uint8)
    data[PADDING:PADDING + height, PADDING:PADDING + width, :3] = pixels
    data[PADDING:PADDING + height, PADDING:PADDING + width, 3] = 255
    return ImageFragment(data=data, original_x=0, original_y=0)

def cut(page: np.ndarray, xs: list[int], ys: list[int]):
    """Cuts the page along the given lines; returns the fragments and their rects in the page."""
    fragments, rects = [], []
    xs, ys = [0] + xs + [page.shape[1]], [0] + ys + [page.shape[0]]
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            fragments.append(make_fragment(page[y0:y1, x0:x1]))
            rects.append((x0, y0, x1 - x0, y1 - y0))
    return fragments, rects

# ---------------------------------------------------------------------
# greedy_placement
# ---------------------------------------------------------------------

def test_clean_grid_is_put_back_together():
    fragments, rects = cut(make_page(), [120, 240], [120])

    placement = greedy_placement(fragments, dissimilarity_table(fragments, edge_model(), trim=0), trim=0)

    assert len({place.group for place in placement}) == 1
    assert placement_neighbours(placement) == true_neighbours(rects, [0] * len(rects))

def test_rotated_fragments_are_turned_back():
    fragments, rects = cut(make_page(), [120, 240], [120])
    turns = [0, 1, 2, 3, 1, 2]
    rotated = [rotate_fragment(fragment, 90 * k) if k else fragment for fragment, k in zip(fragments, turns)]

    placement = greedy_placement(rotated, dissimilarity_table(rotated, edge_model(), trim=0), trim=0)

    # the neighbours are found with the right sides, whichever way the whole result is turned
    assert placement_neighbours(placement) == true_neighbours(rects, turns)

def test_fragments_that_cant_touch_form_separate_groups():
    page = make_page()
    # sides of different lengths can't be put together
    fragments = [make_fragment(page[:100, :100]), make_fragment(page[:50, 100:180])]

    placement = greedy_placement(fragments, dissimilarity_table(fragments, edge_model()))

    assert {place.group for place in placement} == {0, 1}

def test_stop_leaves_the_rest_unplaced():
    fragments, _ = cut(make_page(), [120, 240], [120])
    calls = []

    def stop_after_two():
        calls.append(1)
        return len(calls) > 2

    placement = greedy_placement(fragments, dissimilarity_table(fragments, edge_model()), stop_callback=stop_after_two)

    assert any(place is None for place in placement)
    assert any(place is not None for place in placement)

# ---------------------------------------------------------------------
# render_placement
# ---------------------------------------------------------------------

def test_render_puts_the_page_back():
    page = make_page()
    fragments, _ = cut(page, [120, 240], [120])

    placement = greedy_placement(fragments, dissimilarity_table(fragments, edge_model(), trim=0), trim=0)
    groups = render_groups(fragments, placement, trim=0)

    # one group: the whole page, possibly turned
    assert len(groups) == 1
    pixels = groups[0].data
    assert (pixels[..., 3] == 255).all()
    assert any(pixels.shape[:2] == np.rot90(page, k).shape[:2] and np.array_equal(pixels[..., :3], np.rot90(page, k))
               for k in range(4))

def test_render_groups_biggest_first():
    page = make_page()
    # two pieces that make a 150 x 100 page together, and a small one that fits nowhere
    fragments = [make_fragment(page[:100, :75]), make_fragment(page[150:190, 200:230]), make_fragment(page[:100, 75:150])]

    placement = greedy_placement(fragments, dissimilarity_table(fragments, edge_model()))
    groups = render_groups(fragments, placement)

    assert len(groups) == 2
    assert groups[0].data.shape[0] * groups[0].data.shape[1] > groups[1].data.shape[0] * groups[1].data.shape[1]

# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def test_confidence_table():
    table = np.full((3, 4, 3, 4), np.inf)
    table[0, RIGHT, 1, LEFT] = table[1, LEFT, 0, RIGHT] = 1.0
    table[0, RIGHT, 2, LEFT] = table[2, LEFT, 0, RIGHT] = 4.0

    confidence = confidence_table(table)

    assert confidence[0, RIGHT, 1, LEFT] == pytest.approx(0.75)   # 1 - 1 / 4
    assert confidence[0, RIGHT, 2, LEFT] == pytest.approx(0)      # 1 - 4 / 4
    assert confidence[1, LEFT, 0, RIGHT] == 1                     # the only option
    assert confidence[0, TOP, 1, BOTTOM] == -np.inf

def test_next_to_touching_and_overlaps():
    placed = PlacedFragment(0, 0, 0, 0, 100, 50)

    right = next_to(placed, RIGHT, 1, (50, 30))   # turned by a quarter: 30 wide, 50 high

    assert (right.x, right.y, right.width, right.height) == (100, 0, 30, 50)
    assert touching_sides(placed, right) == [RIGHT]
    assert touching_sides(right, placed) == [LEFT]
    assert not overlaps(placed, right)
    assert overlaps(placed, PlacedFragment(0, 50, 0, 0, 100, 50))

def test_fits_on_page():
    page = page_limits([(100, 100)] * 4)
    square = [PlacedFragment(0, x, y, 0, 100, 100) for x in (0, 100) for y in (0, 100)]
    row = [PlacedFragment(0, x, 0, 0, 100, 100) for x in (0, 100, 200, 300)]

    assert fits_on_page(square, page)
    assert not fits_on_page(row, page)

# ---------------------------------------------------------------------
# multi_start_placement, layout_score
# ---------------------------------------------------------------------

def test_multi_start_is_at_least_as_good_as_every_start():
    fragments, _ = cut(make_page(), [120, 240], [120])
    table = dissimilarity_table(fragments, edge_model(), trim=0)

    best = layout_score(multi_start_placement(fragments, table, trim=0), table)

    for start in range(len(fragments)):
        assert best >= layout_score(greedy_placement(fragments, table, trim=0, start=start), table)

def test_layout_score():
    table = np.full((2, 4, 2, 4), np.inf)
    table[0, RIGHT, 1, LEFT] = table[1, LEFT, 0, RIGHT] = 0.25
    side_by_side = [PlacedFragment(0, 0, 0, 0, 100, 50), PlacedFragment(0, 100, 0, 0, 100, 50)]
    apart = [PlacedFragment(0, 0, 0, 0, 100, 50), PlacedFragment(1, 0, 0, 0, 100, 50)]

    # one pair of touching sides, counted once
    # odds 3 : 1 of being neighbours
    assert layout_score(side_by_side, table, SCORE_LOG_ODDS) == pytest.approx(np.log(3))
    assert layout_score(side_by_side, table, SCORE_COMPATIBILITY) == pytest.approx(1.0)
    assert layout_score(apart, table, SCORE_LOG_ODDS) == layout_score(apart, table, SCORE_COMPATIBILITY) == 0

def test_log_odds_reward_only_pairs_that_are_rather_neighbours():
    table = np.full((2, 4, 2, 4), np.inf)
    touching = [PlacedFragment(0, 0, 0, 0, 100, 50), PlacedFragment(0, 100, 0, 0, 100, 50)]
    for probability, sign in ((0.8, 1), (0.5, 0), (0.2, -1)):
        table[0, RIGHT, 1, LEFT] = table[1, LEFT, 0, RIGHT] = 1 - probability
        assert np.sign(round(layout_score(touching, table, SCORE_LOG_ODDS), 9)) == sign
