"""
Trains the network comparing the sides of fragments (EdgeMatchNet).

The folder with the pages has subfolders train, val and test (see scripts/prepare_datasets.py), which don't share any
documents, so the network is always judged on documents it has never seen. Every epoch cuts the training documents
anew. The weights from the epoch which is the best on the validation documents are kept; the test documents are used
once, at the end.

Usage (from the repository root):
    python src/train_nn.py [--docs data/train_docs] [--epochs 5] [--out weights/edge.pt]
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import EdgePixelAttributionOption, ImageFragment, SplittingMethod
from processing.fragment_rotation import rotate_fragment
from processing.fragment_straightening import straighten_fragment
from processing.image_splitter import split_image
from processing.mask_generator import generate_mask
from reconstruction_algorithms.nn_models import EdgeMatchNet, WEIGHTS_VERSION, default_device, load_edge_model
from reconstruction_algorithms.rectangle_edge_matching import (
    TOP, RIGHT, BOTTOM, LEFT, MAX_LENGTH_DIFFERENCE, dissimilarity_table,
    document_cores, extract_edge_patch, prepare_edge_pair_batch, side_length,
)
from utils.io import VALID_EXTENSIONS, read_image

# the ways of cutting into rectangles
CUTS = [
    SplittingMethod.EVEN_VERTICAL, SplittingMethod.EVEN_HORIZONTAL, SplittingMethod.EVEN_RECTANGLES,
    SplittingMethod.RANDOM_VERTICAL, SplittingMethod.RANDOM_HORIZONTAL, SplittingMethod.RANDOM_RECTANGLES,
]
# the biggest number of strips in each direction: in the training, and in the validation and the test, where the cost
# grows with the square of the number of fragments, as all their sides are compared with each other
MAX_STRIPS = 16
MAX_CHECKED_STRIPS = 8
# how many wrong pairs of sides there are in the training for every pair of true neighbours: with 1 the network was
# clearly worse, with all of them (about 32) the training takes about three times longer; to be checked in the future
WRONG_PAIRS = 7
# how many pairs of sides are in one step of the training
BATCH_SIZE = 256


def image_paths(folder: Path) -> list[Path]:
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VALID_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images in {folder} - make the sets with scripts/prepare_datasets.py first")
    return paths


def cut_document(
    page: np.ndarray, rng: random.Random, max_strips: int = MAX_STRIPS,
) -> tuple[list[ImageFragment], set]:
    """
    Cuts the page into strips or rectangles with module 1 (with any attribution of the cut line pixels), then tilts and
    straightens every fragment like module 2.

    Returns:
        tuple[list[ImageFragment], set]: The fragments and the true neighbours, as ((a, side), (b, side)), in both
        orders.
    """
    # module 1 draws with the global generators
    random.seed(rng.random())
    np.random.seed(rng.getrandbits(32))
    mask = generate_mask(rng.choice(CUTS), *page.shape[:2], rng.randint(2, max_strips), rng.randint(2, max_strips))
    pieces = split_image(page, mask, rng.choice(list(EdgePixelAttributionOption)).value)
    cols = 1 + int(mask[0].sum())

    # less than 45 degrees, so straightening brings the fragment back to its original orientation
    straightened = [straighten_fragment(rotate_fragment(piece, rng.uniform(-40, 40))) for piece in pieces]
    truth = set()
    for a in range(len(pieces)):
        # the pieces are numbered row by row
        for b, side, other_side in ((a + 1, RIGHT, LEFT), (a + cols, BOTTOM, TOP)):
            if b < len(pieces) and (side == BOTTOM or b % cols != 0):
                truth |= {((a, side), (b, other_side)), ((b, other_side), (a, side))}
    fragments, rectangles = zip(*straightened)
    truth = {(x, y) for x, y in truth if rectangles[x[0]] and rectangles[y[0]]}
    return list(fragments), truth


def labelled_pairs(fragments: list[ImageFragment], truth: set, rng: random.Random) -> list[tuple]:
    """
    The edge patches of every pair of true neighbours (with label 1) and of WRONG_PAIRS others (with label 0): the same
    side with sides of other fragments that have a similar length (the ones the app would have to reject).
    """
    cores = document_cores(fragments)
    sides = [(a, side) for a in range(len(cores)) for side in (TOP, RIGHT, BOTTOM, LEFT)]

    def similar(first, second):
        lengths = [side_length(cores[a], side) for a, side in (first, second)]
        return abs(lengths[0] - lengths[1]) <= MAX_LENGTH_DIFFERENCE

    pairs = []
    for here, there in sorted(truth):
        wrong = [side for side in sides if side[0] != here[0] and side != there and similar(side, here)]
        if not wrong or not similar(here, there):
            continue
        patch = extract_edge_patch(cores[here[0]], here[1])
        for a, side in [there, *rng.choices(wrong, k=WRONG_PAIRS)]:
            pairs.append((patch, extract_edge_patch(cores[a], side, True), int((a, side) == there)))
    return pairs


def train_epoch(model, optimizer, paths, rng, device) -> float:
    """One pass over the documents, read one by one, as they may not fit in the memory. Returns the mean loss."""
    model.train()
    waiting, losses = [], []
    for path in rng.sample(paths, len(paths)):
        waiting += labelled_pairs(*cut_document(read_image(path), rng), rng)
        while len(waiting) >= BATCH_SIZE:
            batch, waiting = waiting[:BATCH_SIZE], waiting[BATCH_SIZE:]
            x = torch.from_numpy(prepare_edge_pair_batch([(first, second) for first, second, _ in batch])).to(device)
            labels = torch.tensor([label for _, _, label in batch], device=device)
            loss = F.cross_entropy(model(x), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return sum(losses) / max(1, len(losses))


def make_cases(paths: list[Path], seed: int):
    """Cuts every page once, one at a time, as they may not fit in the memory; the same cuts for the same seed."""
    rng = random.Random(seed)
    for path in paths:
        yield cut_document(read_image(path), rng, MAX_CHECKED_STRIPS)


def best_match_share(cases, model, device="cpu") -> float:
    """How many sides have their true neighbour as the best match among all the sides of the document."""
    right = total = 0
    for fragments, truth in cases:
        table = dissimilarity_table(fragments, model, device=device)
        for (a, i), (b, j) in truth:
            best = np.unravel_index(np.argmin(table[a, i]), table.shape[2:])
            right += (int(best[0]), int(best[1])) == (b, j)
            total += 1
    return right / max(1, total)


def train(train_paths: list[Path], val_paths: list[Path], epochs: int, out: Path, device: str = "cpu"):
    """Trains the network and saves the weights from the epoch that was the best on the validation pages in `out`."""
    torch.manual_seed(0)
    rng = random.Random(0)
    model = EdgeMatchNet().to(device)
    optimizer = torch.optim.Adam(model.parameters())
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best_share = -1.0
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, optimizer, train_paths, rng, device)
        schedule.step()
        share = best_match_share(make_cases(val_paths, seed=1), model, device)
        print(f"  epoch {epoch}/{epochs} | loss {loss:.3f} | validation: {100 * share:.1f}%", flush=True)
        if share > best_share:
            best_share = share
            torch.save({"version": WEIGHTS_VERSION, "state_dict": model.cpu().state_dict()}, out)
            model.to(device)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", type=Path, default=root / "data" / "train_docs")
    parser.add_argument("--out", type=Path, default=root / "weights" / "edge.pt")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    device = default_device()
    train_paths, val_paths, test_paths = (image_paths(args.docs / part) for part in ("train", "val", "test"))
    print(f"Pages: {len(train_paths)} training, {len(val_paths)} validation, {len(test_paths)} test; {device}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    train(train_paths, val_paths, args.epochs, args.out, device)

    share = best_match_share(make_cases(test_paths, seed=2), load_edge_model(args.out, device), device)
    print(f"Saved: {args.out}. Test documents, best match is the true neighbour: {100 * share:.1f}%")


if __name__ == "__main__":
    main()
