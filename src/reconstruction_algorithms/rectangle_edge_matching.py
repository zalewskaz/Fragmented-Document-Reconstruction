import cv2
import numpy as np
import torch
import torch.nn.functional as F
from models import ImageFragment

TOP, RIGHT, BOTTOM, LEFT = range(4)

# How many pixels are cut off every side before comparing: after rotating and straightening the outermost ones are a mix
# of the paper and the background. Values 0, 1, 2, 3 and 5 were tested: without the trim the true neighbour was the best
# match less often.
EDGE_TRIM = 1
# how many pixels deep into the fragment the network sees
BAND_DEPTH = 16
# sides whose lengths differ by more pixels can't be neighbours
MAX_LENGTH_DIFFERENCE = 4

EDGE_PAIR_SIZE = (BAND_DEPTH, 256)  # (width, height) of one edge band in the input of the network
EDGE_BATCH_SIZE = 128  # how many pairs the network judges at once


def keep_text_direction(table: np.ndarray, directions: list[int | None]) -> np.ndarray:
    """
    Forbids (cost = inf) the pairs of sides that would join two fragments with their texts in different directions.
    Fragments whose direction isn't known (None) aren't limited.
    """
    table = table.copy()
    for a, turns_a in enumerate(directions):
        for b, turns_b in enumerate(directions):
            if a == b or turns_a is None or turns_b is None:
                continue
            for i in range(4):
                for j in range(4):
                    # when both are upright, touching sides are opposite: right and left or bottom and top
                    if ((i - turns_a) - (j - turns_b)) % 4 != 2:
                        table[a, i, b, j] = np.inf
    return table


def best_buddies(table: np.ndarray) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """
    Finds the pairs of sides that are each other's best match ("best buddies", Pomeranz et al. 2011).
    """
    n = table.shape[0]
    if n == 0:
        return []
    flat = table.reshape(n * 4, n * 4)
    best = np.argmin(flat, axis=1)
    has_match = np.isfinite(flat[np.arange(n * 4), best])

    pairs = []
    for x in range(n * 4):
        y = best[x]
        if has_match[x] and x < y and best[y] == x:
            pairs.append(((x // 4, x % 4), (y // 4, y % 4)))
    return pairs


def core_pixels(fragment: ImageFragment, trim: int = EDGE_TRIM) -> np.ndarray:
    """
    Returns the BGRA pixels of a straightened fragment without its transparent margin and `trim` pixels on every side.
    The whole fragment is taken if nothing would be left after the trimming.
    """
    ys, xs = np.nonzero(fragment.data[..., 3] > 0)
    if len(ys) == 0:
        return np.array([[[255, 255, 255, 0]]], dtype=np.uint8)

    y0, y1 = int(ys.min()) + trim, int(ys.max()) + 1 - trim
    x0, x1 = int(xs.min()) + trim, int(xs.max()) + 1 - trim
    if y0 >= y1 or x0 >= x1:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
    return fragment.data[y0:y1, x0:x1]


def fragment_core(fragment: ImageFragment, trim: int = EDGE_TRIM) -> np.ndarray:
    """The colours (BGR) of `core_pixels`, as floats."""
    return core_pixels(fragment, trim)[..., :3].astype(np.float32)


def document_cores(fragments: list[ImageFragment], trim: int = EDGE_TRIM) -> list[np.ndarray]:
    """
    The cores of all the fragments of a document, reversed if it's dark, so the text is always dark on a light
    background. Used both for training and for matching.
    """
    cores = [fragment_core(fragment, trim) for fragment in fragments]
    if cores and np.median(np.concatenate([core.reshape(-1) for core in cores])) < 128:
        cores = [255.0 - core for core in cores]
    return cores


def extract_edge_patch(core: np.ndarray, side: int, on_the_left: bool = False) -> np.ndarray:
    """
    Extracts the `BAND_DEPTH` pixels deep band along `side` of `core`, turned so the side is on its right
    (on its left with `on_the_left`) - rows of two touching sides then lie opposite each other.
    Used both for training and for matching.
    """
    turned = np.rot90(core, side - 1)[:, -BAND_DEPTH:]
    if on_the_left:
        turned = turned[::-1, ::-1]
    return np.ascontiguousarray(turned)


def prepare_edge_pair_batch(pairs_data: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """
    Builds a (N, 6, H, W) float32 batch from edge patch pairs (RGB_a + RGB_b) in [0, 1].
    """
    width, height = EDGE_PAIR_SIZE
    batch = np.empty((len(pairs_data), 6, height, width), dtype=np.float32)
    for idx, pair in enumerate(pairs_data):
        for k, patch in enumerate(pair):
            resized = cv2.resize(patch.astype(np.uint8), EDGE_PAIR_SIZE, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            batch[idx, 3 * k : 3 * k + 3] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return batch


def side_length(core: np.ndarray, side: int) -> int:
    return core.shape[0] if side in (RIGHT, LEFT) else core.shape[1]


@torch.inference_mode()
def dissimilarity_table(
    fragments: list[ImageFragment],
    model: torch.nn.Module,
    trim: int = EDGE_TRIM,
    device: torch.device | str = "cpu",
    stop_callback=None,
) -> np.ndarray:
    """
    How badly every side of every fragment fits every side of every other one: 1 - the probability that they are
    neighbours, given by the network. The result is symmetric, has the shape (n, 4, n, 4) and is infinite for the sides
    of one fragment and for sides of different lengths.
    """
    n = len(fragments)
    table = np.full((n, 4, n, 4), np.inf, dtype=np.float32)
    if n < 2:
        return table

    cores = document_cores(fragments, trim)

    candidate_indices: list[tuple[int, int, int, int]] = []
    patch_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for a in range(n):
        if stop_callback is not None and stop_callback():
            return table
        for b in range(a + 1, n):
            for i in range(4):
                for j in range(4):
                    if abs(side_length(cores[a], i) - side_length(cores[b], j)) > MAX_LENGTH_DIFFERENCE:
                        continue
                    candidate_indices.append((a, i, b, j))
                    patch_pairs.append((extract_edge_patch(cores[a], i), extract_edge_patch(cores[b], j, True)))

    if not candidate_indices:
        return table

    model.eval()
    device = torch.device(device)
    model.to(device)

    dissimilarities: list[float] = []
    for start in range(0, len(patch_pairs), EDGE_BATCH_SIZE):
        if stop_callback is not None and stop_callback():
            break
        chunk = patch_pairs[start : start + EDGE_BATCH_SIZE]
        x = torch.from_numpy(prepare_edge_pair_batch(chunk)).to(device)
        probs_neighbor = F.softmax(model(x), dim=-1)[:, 1]
        dissimilarities.extend((1.0 - probs_neighbor).cpu().tolist())

    for (a, i, b, j), cost in zip(candidate_indices, dissimilarities):
        table[a, i, b, j] = cost
        table[b, j, a, i] = cost

    return table