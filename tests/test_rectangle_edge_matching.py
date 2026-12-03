import functools
from pathlib import Path

import numpy as np
import pytest

from models import ImageFragment
from processing import rotate_fragment
from reconstruction_algorithms.rectangle_edge_matching import (
    TOP, RIGHT, BOTTOM, LEFT, dissimilarity_table, best_buddies, fragment_core, keep_text_direction, extract_edge_patch,
)
from reconstruction_algorithms.greedy_placer import overlap, own_side
from reconstruction_algorithms.nn_models import load_edge_model

PADDING = 10
# neighbours can overlap by that much: the pixels of a cut line can be divided between both of them at random
MAX_COMMON_PIXELS = 2


@functools.cache
def edge_model():
    """The trained network from the repository, loaded once."""
    return load_edge_model(Path(__file__).resolve().parents[1] / "weights" / "edge.pt", "cpu")


def true_neighbours(
    rects: list[tuple[int, int, int, int]],
    quarter_turns: list[int],
    max_gap: int = 4,
    min_overlap: float = 0.9,
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """
    Which sides of the fragments touched in the original image, as ((fragment a, side), (fragment b, side)) in both
    orders, with the sides as they are after the fragments were turned by `quarter_turns` (counter-clockwise).

    Fragments are neighbours if the gap between them is at most `max_gap` pixels (or they share at most
    MAX_COMMON_PIXELS) and they share at least `min_overlap` of the longer of the two sides.
    """
    pairs = set()
    for a, (ax, ay, aw, ah) in enumerate(rects):
        for b, (bx, by, bw, bh) in enumerate(rects):
            if a == b:
                continue
            if -MAX_COMMON_PIXELS <= bx - (ax + aw) <= max_gap and overlap(ay, ah, by, bh) >= min_overlap * max(ah, bh):
                original_sides = (RIGHT, LEFT)
            elif -MAX_COMMON_PIXELS <= by - (ay + ah) <= max_gap and overlap(ax, aw, bx, bw) >= min_overlap * max(aw, bw):
                original_sides = (BOTTOM, TOP)
            else:
                continue
            # a fragment turned by one quarter counter-clockwise has its original top on the left, etc.
            side_a = (original_sides[0] - quarter_turns[a]) % 4
            side_b = (original_sides[1] - quarter_turns[b]) % 4
            pairs |= {((a, side_a), (b, side_b)), ((b, side_b), (a, side_a))}
    return pairs


def make_page(height: int = 240, width: int = 360) -> np.ndarray:
    """A BGR page with a smooth pattern that's different everywhere, so every cut goes through some content."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    grey = 127 + 60 * np.sin(x / 23 + y / 41) + 60 * np.cos(y / 17 - x * y / 9000)
    return np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., np.newaxis], 3, axis=2)

def make_fragment(pixels: np.ndarray) -> ImageFragment:
    """Wraps BGR pixels into a BGRA fragment with a transparent margin, like the ones made in module 1."""
    height, width = pixels.shape[:2]
    data = np.zeros((height + 2 * PADDING, width + 2 * PADDING, 4), dtype=np.uint8)
    data[PADDING:PADDING + height, PADDING:PADDING + width, :3] = pixels
    data[PADDING:PADDING + height, PADDING:PADDING + width, 3] = 255
    return ImageFragment(data=data, original_x=0, original_y=0)

@pytest.fixture(scope="module")
def grid():
    """The page cut into 2 x 3 pieces (rows x columns), with their rects in the page."""
    page = make_page()
    fragments, rects = [], []
    for y in (0, 120):
        for x in (0, 120, 240):
            fragments.append(make_fragment(page[y:y + 120, x:x + 120]))
            rects.append((x, y, 120, 120))
    return fragments, rects

# ---------------------------------------------------------------------
# fragment_core, document_cores, extract_edge_patch
# ---------------------------------------------------------------------

def test_fragment_core_cuts_off_margin_and_trim():
    fragment = make_fragment(np.full((50, 70, 3), 128, dtype=np.uint8))

    assert fragment_core(fragment, trim=0).shape == (50, 70, 3)
    assert fragment_core(fragment, trim=2).shape == (46, 66, 3)

def test_dark_scans_are_reversed():
    page = (make_page() // 2 + 128).astype(np.uint8)   # light background
    fragments = [make_fragment(page[:, :180]), make_fragment(page[:, 180:])]
    reversed_fragments = [make_fragment(255 - page[:, :180]), make_fragment(255 - page[:, 180:])]

    assert np.allclose(dissimilarity_table(fragments, edge_model()), dissimilarity_table(reversed_fragments, edge_model()), equal_nan=True)

@pytest.mark.parametrize("side, other", [(RIGHT, LEFT), (BOTTOM, TOP), (LEFT, RIGHT), (TOP, BOTTOM)])
def test_edge_patches_of_neighbours_lie_opposite_each_other(side, other):
    page = np.arange(40 * 40 * 3, dtype=np.float32).reshape(40, 40, 3)
    halves = {RIGHT: (page[:, :20], page[:, 20:]), BOTTOM: (page[:20], page[20:]),
              LEFT: (page[:, 20:], page[:, :20]), TOP: (page[20:], page[:20])}
    a, b = halves[side]
    joined = np.hstack([extract_edge_patch(a, side), extract_edge_patch(b, other, True)])
    whole = np.rot90(page, side - 1)[:, 4:36]
    assert np.array_equal(joined, whole)


# ---------------------------------------------------------------------
# dissimilarity_table, best_buddies
# ---------------------------------------------------------------------

def test_table_shape_symmetry_and_self(grid):
    fragments, _ = grid

    table = dissimilarity_table(fragments, edge_model())

    assert table.shape == (6, 4, 6, 4)
    assert np.array_equal(table, table.transpose(2, 3, 0, 1))
    for a in range(6):
        assert np.isinf(table[a, :, a, :]).all()

def test_sides_of_different_length_are_not_compared():
    short = make_fragment(np.full((40, 60, 3), 255, dtype=np.uint8))
    long = make_fragment(np.full((40, 90, 3), 255, dtype=np.uint8))

    table = dissimilarity_table([short, long], edge_model())

    # the 40 px sides match, the 60 px and 90 px ones don't
    assert np.isfinite(table[0, RIGHT, 1, LEFT])
    assert np.isinf(table[0, TOP, 1, BOTTOM])

def test_true_neighbours_are_found_in_a_clean_grid(grid):
    fragments, rects = grid

    table = dissimilarity_table(fragments, edge_model(), trim=0)
    truth = true_neighbours(rects, [0] * len(rects))

    # every cut goes through the pattern, so every side with a neighbour finds it, and every two neighbours are best buddies
    assert len(truth) == 14
    for (a, i), (b, j) in truth:
        assert np.unravel_index(np.argmin(table[a, i]), table.shape[2:]) == (b, j)
    assert truth <= {pair for a, b in best_buddies(table) for pair in ((a, b), (b, a))}

def test_rotated_fragment_still_matches_with_the_right_side(grid):
    fragments, rects = grid
    # turn the top middle piece by 90 degrees counter-clockwise: its original left side is now at the bottom
    turned = list(fragments)
    turned[1] = rotate_fragment(fragments[1], 90)

    table = dissimilarity_table(turned, edge_model(), trim=0)

    best = np.unravel_index(np.argmin(table[0, RIGHT]), (6, 4))
    assert (int(best[0]), int(best[1])) == (1, BOTTOM)

# keep_text_direction

@pytest.mark.parametrize("turns_a", range(4))
@pytest.mark.parametrize("turns_b", range(4))
def test_keep_text_direction_allows_only_upright_neighbours(turns_a, turns_b):
    table = keep_text_direction(np.ones((2, 4, 2, 4)), [turns_a, turns_b])
    allowed = {(i, j) for i in range(4) for j in range(4) if np.isfinite(table[0, i, 1, j])}
    assert allowed == {(own_side(turns_a, side), own_side(turns_b, (side + 2) % 4)) for side in range(4)}


def test_keep_text_direction_leaves_unknown_alone():
    table = np.ones((2, 4, 2, 4))
    assert np.array_equal(keep_text_direction(table, [1, None]), table)
