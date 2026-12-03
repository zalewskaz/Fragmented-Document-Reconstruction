from dataclasses import replace

import numpy as np
import pytest

from models import ImageFragment
from reconstruction_algorithms.greedy_placer import (
    SCORES, PlacedFragment, greedy_placement, layout_score, multi_start_placement, placement_neighbours,
)
from test_rectangle_edge_matching import true_neighbours
from reconstruction_algorithms.rectangle_edge_matching import keep_text_direction
from reconstruction_algorithms.refinement import is_connected, refine_placement


@pytest.fixture(scope="module")
def case():
    """3 x 3 fragments with known costs: low for the true neighbours, high (and slightly different) for the rest."""
    fragments = [ImageFragment(np.full((120, 120, 4), 255, dtype=np.uint8), x, y)
                 for y in range(0, 360, 120) for x in range(0, 360, 120)]
    truth = true_neighbours([(f.original_x, f.original_y, 120, 120) for f in fragments], [0] * 9)
    table = np.random.default_rng(0).uniform(1.0, 1.4, (9, 4, 9, 4))
    table = np.maximum(table, table.transpose(2, 3, 0, 1))
    for a in range(9):
        table[a, :, a, :] = np.inf
    for x, y in truth:
        table[x][y] = 0.1
    good = [PlacedFragment(0, f.original_x, f.original_y, 0, 120, 120) for f in fragments]
    assert placement_neighbours(good) == truth
    return fragments, table, good


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("cycle", [(0, 1), (0, 1, 2), (4, 8, 2)])
def test_puts_mixed_up_fragments_right(case, score, cycle):
    fragments, table, good = case
    mixed = list(good)
    for a, b in zip(cycle, cycle[1:] + cycle[:1]):
        mixed[a] = replace(good[b], turns=good[a].turns)
    assert placement_neighbours(mixed) != placement_neighbours(good)
    refined = refine_placement(fragments, table, mixed, trim=0, score=score)
    assert placement_neighbours(refined) == placement_neighbours(good)


@pytest.mark.parametrize("score", SCORES)
def test_leaves_a_good_layout_alone(case, score):
    fragments, table, good = case
    assert refine_placement(fragments, table, good, trim=0, score=score) == good


@pytest.mark.parametrize("score", SCORES)
def test_never_lowers_the_score(case, score):
    fragments, table, good = case
    apart = [PlacedFragment(a, 0, 0, 0, 120, 120) for a in range(len(fragments))]
    refined = refine_placement(fragments, table, apart, trim=0, score=score)
    assert layout_score(refined, table, score) >= layout_score(apart, table, score)
    assert all(place is not None for place in refined)


def test_stops(case):
    fragments, table, good = case
    assert refine_placement(fragments, table, good, trim=0, stop_callback=lambda: True) == good


@pytest.mark.parametrize("score", SCORES)
def test_leaves_no_hole(score):
    """Strip 2 fits its neighbours badly and would fit well under the last one, but the place after it can't stay empty."""
    strips = [ImageFragment(np.full((40, 220, 4), 255, dtype=np.uint8), 0, 0) for _ in range(5)]
    top, bottom = 0, 2
    table = np.full((5, 4, 5, 4), np.inf)
    for a in range(5):
        for b in range(5):
            if a != b:
                table[a, bottom, b, top] = table[b, top, a, bottom] = 0.999
    for a, b, cost in ((0, 1, 0.05), (1, 2, 0.99), (2, 3, 0.99), (3, 4, 0.05), (4, 2, 0.05)):
        table[a, bottom, b, top] = table[b, top, a, bottom] = cost
    stack = [PlacedFragment(0, 0, 40 * a, 0, 220, 40) for a in range(5)]
    refined = refine_placement(strips, table, stack, trim=0, score=score)
    assert is_connected(refined)


def test_is_connected(case):
    good = case[2]
    assert is_connected(good)
    assert not is_connected([good[0], good[1], replace(good[2], x=good[2].x + 120)])
    assert not is_connected([good[0], replace(good[1], group=1)])


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("place", ["greedy", "multi-start", "refinement"])
def test_strip_without_text_does_not_join_opposite_halves(place, score):
    """Strip 2 has no text, so it can touch both halves, even though their texts run in opposite directions."""
    strips = [ImageFragment(np.full((40, 220, 4), 255, dtype=np.uint8), 0, 0) for _ in range(5)]
    directions = [0, 0, None, 2, 2]
    top, bottom = 0, 2
    table = np.full((5, 4, 5, 4), np.inf)
    for a in range(5):
        for b in range(5):
            for i in (top, bottom):
                for j in (top, bottom):
                    if a != b:
                        table[a, i, b, j] = 0.6
    # the network would turn the second half (3, 4) upside down
    for a, i, b, j in ((0, bottom, 1, top), (1, bottom, 2, top), (2, bottom, 3, top), (3, bottom, 4, top)):
        table[a, i, b, j] = table[b, j, a, i] = 0.05
    table = keep_text_direction(table, directions)

    if place == "greedy":
        result = greedy_placement(strips, table, trim=0, directions=directions)
    else:
        result = multi_start_placement(strips, table, trim=0, score=score, directions=directions)
        if place == "refinement":
            result = refine_placement(strips, table, result, trim=0, score=score, directions=directions)
    for group in {p.group for p in result}:
        text = {(p.turns - d) % 4 for p, d in zip(result, directions) if p.group == group and d is not None}
        assert len(text) <= 1
