from pathlib import Path

import numpy as np
import pytest

from models import ImageFragment
from processing.fragment_rotation import rotate_fragment
from reconstruction_algorithms import run_rectangles
from reconstruction_algorithms.nn_models import load_edge_model
from reconstruction_algorithms.rectangle_reconstruction import turned_corner

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "edge.pt"


@pytest.mark.parametrize("turns", range(4))
def test_turned_corner_follows_rot90(turns):
    image = np.zeros((7, 10), dtype=np.uint8)
    image[2:5, 3:9] = 1
    ys, xs = np.nonzero(np.rot90(image, turns))
    assert turned_corner(3, 2, 6, 3, 10, 7, turns) == (xs.min(), ys.min())


def strip(rng, width, height):
    data = np.zeros((height, width, 4), dtype=np.uint8)
    data[..., :3] = 235
    for y in range(10, height - 10, 18):
        for x in range(0, width, 20):
            if rng.random() < 0.7:
                data[y:y + 7, x:x + 14, :3] = 30
    data[..., 3] = 255
    return data


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="the network weights are missing")
def test_poses_show_where_each_given_fragment_is():
    rng = np.random.default_rng(0)
    page = strip(rng, 240, 300)
    given = [
        rotate_fragment(ImageFragment(page[:, :120].copy(), 0, 0), 90),
        rotate_fragment(ImageFragment(page[:, 120:].copy(), 0, 0), 180),
    ]
    image, poses = run_rectangles(given, load_edge_model(WEIGHTS, "cpu"))

    assert len(poses) == len(given)
    for pose, fragment in zip(poses, given):
        assert pose.data is fragment.data
        assert pose.rotation % 90 == 0
        upright = np.rot90(pose.data, round(-pose.rotation / 90) % 4)
        ys, xs = np.nonzero(upright[..., 3] > 0)
        # the result shows the fragments without one pixel on every side, see EDGE_TRIM
        core = upright[ys.min() + 1:ys.max(), xs.min() + 1:xs.max(), :3]
        shown = image[pose.original_y:pose.original_y + core.shape[0], pose.original_x:pose.original_x + core.shape[1]]
        assert np.array_equal(shown[..., :3], core)
