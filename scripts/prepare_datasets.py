"""
Chooses the pages of all the sets from the Tobacco800 and RVL-CDIP archives (zip files from Kaggle):

All the pages are divided by documents 70/10/10/10 into:

- data/train_docs/train: training,
- data/train_docs/val: validation - choosing the epoch, methods and settings,
- data/train_docs/test: checking the network after training,
- data/final_test: must not be used for training, for choosing the method or any setting - only once, for the results
  that are reported.

Left out are: documents used in the evaluation (data/full_docs) with their other pages, near copies of a page already
taken, nearly blank and nearly black pages. From RVL-CDIP the same number of pages of every class is taken. The choice
is always the same for the same archives.

Usage (from the repository root):
    python scripts/prepare_datasets.py --tobacco tobacco.zip --rvl rvl.zip
"""
import argparse
import collections
import random
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from utils.io import VALID_EXTENSIONS

# share of dark pixels, counted after a negative has been inverted: below 0.5% a page is nearly blank, above 40%
# nearly black
MIN_INK, MAX_INK = 0.005, 0.4
# two pages are near copies if at most that many of the 256 bits of their hashes differ
MAX_COPY_DISTANCE = 12


def document_name(path: Path) -> str:
    """
    The document a page belongs to. Tobacco800 pages start with the name of the document (three letters, a digit, a
    digit or letter, a letter, two digits) and the rest can be anything, e.g. aah97e00-page02_1 or chg15f00-full_2.
    In RVL-CDIP every file is a separate document.
    """
    match = re.fullmatch(r"([a-z]{3}\d[\da-z][a-z]\d{2})(\D.*)?", path.stem)
    return match.group(1) if match else path.stem


# share of the documents in every set
SHARES = {"train": 0.7, "val": 0.1, "test": 0.1, "final_test": 0.1}


def split_documents(paths: list[Path], seed: int = 0) -> dict[str, list[Path]]:
    """Divides the pages into the sets of SHARES by drawing documents, so all the pages of one document are in the same
    set. Every set but train gets its share rounded, at least one document; train gets the rest."""
    documents = {}
    for path in paths:
        documents.setdefault(document_name(path), []).append(path)
    names = shuffled(sorted(documents), seed)
    if len(names) < len(SHARES):
        raise ValueError(f"At least {len(SHARES)} documents are needed, found {len(names)}")
    drawn, start = {}, 0
    for part, share in SHARES.items():
        if part != "train":
            count = max(1, round(share * len(names)))
            drawn[part], start = names[start:start + count], start + count
    drawn["train"] = names[start:]
    return {part: [path for name in drawn[part] for path in documents[name]] for part in SHARES}


def page_hash(page: np.ndarray) -> np.ndarray:
    """
    A short "fingerprint" of a page (difference hash, dHash), used for finding near copies.

    1. The page is shrunk to 17 x 16 pixels, so only the layout of dark and light areas is left. The resolution and
       the contrast of the scan hardly matter then.
    2. In every row each pixel is compared with the one to the left of it: 1 if it's brighter, 0 if not.
       17 pixels in a row give 16 comparisons, so 16 rows give 16 * 16 = 256 bits.

    Example of a part of a row: brightness 200, 120, 150, 150 gives bits 0 (darker), 1 (brighter), 0 (the same).
    Copies of the same page have nearly the same bits, different pages differ in many of them.
    """
    small = cv2.resize(page, (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return (small[:, 1:] > small[:, :-1]).ravel()


def dark_on_light(page: np.ndarray) -> np.ndarray:
    """Inverts pages with light text on a dark background, so that text is always dark."""
    return 255 - page if np.median(page) < 128 else page


class Chooser:
    """
    Decides which pages are taken. One chooser is used for all the sets, so it remembers the pages taken into
    the previous ones and the sets can't have near copies of the same page.
    """

    def __init__(self, evaluation_folder: Path):
        # the evaluation documents are remembered from the start, as if they had already been taken
        self.evaluation_names, self.hashes = set(), []
        for path in evaluation_folder.glob("*"):
            if path.suffix.lower() in VALID_EXTENSIONS:
                page = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                if page is not None:
                    self.evaluation_names.add(document_name(path))
                    self.hashes.append(page_hash(dark_on_light(page)))
        self.reasons = collections.Counter()  # how many pages were taken and left out, for the report

    def takes(self, name: str, data: bytes) -> bool:
        reason = self.why_not(name, data)
        self.reasons[reason or "taken"] += 1
        return reason is None

    def why_not(self, name: str, data: bytes) -> str | None:
        """Why the page is left out; None if it's taken (its hash is remembered then)."""
        # another page of an evaluation document
        if document_name(Path(name)) in self.evaluation_names:
            return "used in the evaluation"
        page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if page is None:
            return "can't be read"
        page = dark_on_light(page)
        # nearly blank or nearly black: the share of dark pixels
        if not MIN_INK <= (page < 128).mean() <= MAX_INK:
            return "blank or black"
        # near copy: the number of differing bits (Hamming distance) to the most similar page taken so far
        code = page_hash(page)
        if self.hashes and (np.array(self.hashes) != code).sum(axis=1).min() <= MAX_COPY_DISTANCE:
            return "copy of another page"
        self.hashes.append(code)
        return None


def image_names(archive: zipfile.ZipFile) -> list[str]:
    # sorted, so the order doesn't depend on how the archive was packed
    return sorted(n for n in archive.namelist() if Path(n).suffix.lower() in VALID_EXTENSIONS)


def shuffled(names: list[str], seed: int) -> list[str]:
    """A shuffled copy; the constant seed makes the choice the same every time."""
    names = list(names)
    random.Random(seed).shuffle(names)
    return names


def take(archive: zipfile.ZipFile, names: list[str], count: int | None, out: Path, chooser: Chooser) -> list[str]:
    """Saves the first `count` (None: all) pages the chooser takes; the pages looked at are removed from `names`."""
    out.mkdir(parents=True, exist_ok=True)
    taken = []
    while names and (count is None or len(taken) < count):
        name = names.pop(0)
        try:
            data = archive.read(name)
        except zipfile.BadZipFile:
            chooser.reasons["can't be read"] += 1
            continue
        if chooser.takes(name, data):
            # only the file name is used, so nothing can be written outside of the folder
            (out / Path(name).name).write_bytes(data)
            taken.append(name)
    return taken


def report(title: str, chooser: Chooser):
    print(title, dict(chooser.reasons), flush=True)
    chooser.reasons.clear()


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tobacco", type=Path, required=True)
    parser.add_argument("--rvl", type=Path, required=True)
    parser.add_argument("--rvl-per-class", type=int, default=400, help="pages taken from every class of RVL-CDIP")
    parser.add_argument("--out", type=Path, default=root / "data", help="where the folders of the sets are made")
    args = parser.parse_args()
    train_docs, final_test = args.out / "train_docs", args.out / "final_test"
    for folder in (train_docs, final_test):
        if folder.exists() and any(folder.iterdir()):
            sys.exit(f"{folder} isn't empty - the sets are chosen only once")

    chooser = Chooser(root / "data" / "full_docs")
    # all the suitable pages of Tobacco800...
    with zipfile.ZipFile(args.tobacco) as archive:
        take(archive, image_names(archive), None, train_docs, chooser)
    report("Tobacco800:", chooser)

    with zipfile.ZipFile(args.rvl) as archive:
        # ...and the same number of random pages of every class of RVL-CDIP (the class is the name of the folder)
        classes = collections.defaultdict(list)
        for name in image_names(archive):
            classes[Path(name).parent.name].append(name)
        for _, names in sorted(classes.items()):
            take(archive, shuffled(names, 0), args.rvl_per_class, train_docs, chooser)
        report("RVL-CDIP:", chooser)

    folders = {part: train_docs / part for part in SHARES} | {"final_test": final_test}
    for part, paths in split_documents(sorted(train_docs.iterdir())).items():
        folders[part].mkdir(parents=True, exist_ok=True)
        for path in paths:
            path.rename(folders[part] / path.name)
        print(f"  {part}: {len(paths)}")


if __name__ == "__main__":
    main()
