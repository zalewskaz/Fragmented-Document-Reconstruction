import random

import cv2
import numpy as np
import pytest

import train_nn
from models import EdgePixelAttributionOption
from reconstruction_algorithms.nn_models import load_edge_model
from test_rectangle_edge_matching import edge_model, true_neighbours


def make_pattern(height: int = 1400, width: int = 1080) -> np.ndarray:
    """A BGRA page with smooth spots, different everywhere, so every cut goes through some content."""
    noise = np.random.default_rng(0).random((height, width)).astype(np.float32)
    spots = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 12), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(spots, cv2.COLOR_GRAY2BGRA)


def cut(seed: int, option: EdgePixelAttributionOption | None = None):
    """Cuts the pattern; with `option` that attribution of the cut line pixels is always chosen."""
    rng = random.Random(seed)
    if option is not None:
        choice = rng.choice
        rng.choice = lambda items: option if items[0] in list(EdgePixelAttributionOption) else choice(items)
    return train_nn.cut_document(make_pattern(), rng)


@pytest.mark.parametrize("option", [EdgePixelAttributionOption.DISAPPEAR,
                                    EdgePixelAttributionOption.NON_RANDOM_ATTRIBUTION])
def test_true_neighbours_of_a_cut_document_match_best(option):
    cases = [cut(seed, option) for seed in range(5)]
    for _, truth in cases:
        assert truth and all((second, first) in truth for first, second in truth)
    assert train_nn.best_match_share(cases, edge_model()) > 0.8


def test_every_attribution_of_the_line_pixels_is_used():
    chosen = []
    for seed in range(30):
        rng = random.Random(seed)
        choice = rng.choice
        rng.choice = lambda items: chosen.append(picked := choice(items)) or picked
        train_nn.cut_document(make_pattern(140, 108), rng)
    assert set(EdgePixelAttributionOption) <= {item for item in chosen if isinstance(item, EdgePixelAttributionOption)}


def test_the_same_seed_gives_the_same_fragments():
    first, second = cut(3), cut(3)
    assert first[1] == second[1] and len(first[0]) > 1
    assert all(np.array_equal(a.data, b.data) for a, b in zip(first[0], second[0]))


@pytest.mark.parametrize("method", train_nn.CUTS)
def test_every_piece_touches_its_neighbours(monkeypatch, method):
    """The true neighbours are the same as those found from where the pieces were on the page."""
    monkeypatch.setattr(train_nn, "CUTS", [method])
    monkeypatch.setattr(train_nn, "rotate_fragment", lambda fragment, angle: fragment)
    for seed in range(4):
        fragments, truth = cut(seed)
        rects = [(f.original_x, f.original_y, f.data.shape[1] - 20, f.data.shape[0] - 20) for f in fragments]
        assert truth == true_neighbours(rects, [0] * len(fragments))


def test_pairs_are_labelled_with_the_true_neighbour_first():
    fragments, truth = cut(1, EdgePixelAttributionOption.DISAPPEAR)
    pairs = train_nn.labelled_pairs(fragments, truth, random.Random(0))
    labels = [label for _, _, label in pairs]
    assert labels and labels == ([1] + [0] * train_nn.WRONG_PAIRS) * (len(labels) // (1 + train_nn.WRONG_PAIRS))
    seams = {0: [], 1: []}
    for first, second, label in pairs:
        # sides can differ by a few pixels, so only the common part is compared
        length = min(len(first), len(second))
        seams[label].append(np.abs(first[:length, -1] - second[:length, 0]).mean())
    assert np.mean(seams[1]) < 0.5 * np.mean(seams[0])


def test_training_saves_weights_that_can_be_loaded(monkeypatch, tmp_path):
    paths = []
    for k in range(3):
        cv2.imwrite(str(tmp_path / f"{k}.png"), make_pattern(280, 220)[..., :3])
        paths.append(tmp_path / f"{k}.png")
    monkeypatch.setattr(train_nn, "BATCH_SIZE", 32)
    train_nn.train(paths, paths, epochs=2, out=tmp_path / "edge.pt")
    assert load_edge_model(tmp_path / "edge.pt") is not None
