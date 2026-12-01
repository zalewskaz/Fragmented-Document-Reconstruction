import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytesseract

from models import ImageFragment

# words read with a lower confidence (0-100) don't count
MIN_WORD_CONFIDENCE = 60
# about two well read words; with less text the direction of a fragment isn't certain
MIN_TEXT_SCORE = 160
# at least 3 letters (of any alphabet), shorter words are read in noise and upside down text as well
WORD_PATTERN = re.compile(r"[^\W\d_]{3,}")


def orient_fragment(fragment: ImageFragment, stop_callback=None) -> tuple[ImageFragment, bool]:
    """
    Rotates a straightened fragment or a put together document by a multiple of 90 degrees so its text is upright.

    It's read with OCR (Tesseract) in all four orientations and the one in which the most text is read wins.

    Args:
        fragment (ImageFragment): The fragment in BGRA format, with transparent background.
        stop_callback (callable, optional): Function returning True if the user pressed Stop.

    Returns:
        tuple[ImageFragment, bool]: The rotated fragment and whether its orientation is known - if no words were found
        or Tesseract isn't installed, the fragment is returned unchanged.
    """
    scores = orientation_scores(fragment, stop_callback)
    if max(scores) == 0:
        return fragment, False
    turns = int(np.argmax(scores))
    if turns == 0:
        return fragment, True
    return ImageFragment(
        data=np.ascontiguousarray(np.rot90(fragment.data, turns)),
        original_x=fragment.original_x,
        original_y=fragment.original_y,
        rotation=(fragment.rotation + 90 * turns) % 360,
    ), True


def orient_fragments(fragments: list[ImageFragment], stop_callback=None) -> list[tuple[ImageFragment, bool]]:
    """
    Orients every fragment in the list (see `orient_fragment`).

    Args:
        fragments (list[ImageFragment]): The straightened fragments.
        stop_callback (callable, optional): Function returning True if the user pressed Stop -
                                            checked before each fragment; the fragments done so far are returned.

    Returns:
        list[tuple[ImageFragment, bool]]: For each fragment: the oriented fragment and whether its orientation is known.
    """
    results = []
    for fragment in fragments:
        if stop_callback is not None and stop_callback():
            break
        results.append(orient_fragment(fragment, stop_callback))
    return results


def text_directions(fragments: list[ImageFragment], stop_callback=None) -> list[int | None]:
    """
    For every straightened fragment: how many quarter turns counter-clockwise make its text upright. None if it isn't
    certain: too little text was read or Tesseract isn't installed.
    """
    # the fragments are read at the same time, so a single Tesseract shouldn't take all the cores
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")

    def direction(fragment):
        scores = orientation_scores(fragment, stop_callback)
        return int(np.argmax(scores)) if max(scores) >= MIN_TEXT_SCORE else None

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(direction, fragments))


def orientation_scores(fragment: ImageFragment, stop_callback=None) -> list[float]:
    """
    How much text is read (see `text_score`) after 0, 1, 2 and 3 quarter turns counter-clockwise; zeros if Tesseract
    isn't installed or the user pressed Stop.
    """
    image = ocr_image(fragment)
    scores = []
    for turns in range(4):
        if stop_callback is not None and stop_callback():
            return [0.0] * 4
        try:
            scores.append(text_score(np.rot90(image, turns)))
        except pytesseract.TesseractNotFoundError:
            return [0.0] * 4
    return scores


def ocr_image(fragment: ImageFragment) -> np.ndarray:
    """Greyscale, dark text on a white background: negatives are reversed and transparent pixels are white."""
    opaque = fragment.data[..., 3] > 0
    gray = cv2.cvtColor(fragment.data[..., :3], cv2.COLOR_BGR2GRAY)
    if opaque.any() and np.median(gray[opaque]) < 128:
        gray = 255 - gray
    return np.where(opaque, gray, 255).astype(np.uint8)


def text_score(image: np.ndarray) -> float:
    """
    Returns how much text OCR reads on the image: the sum of the confidences (0-100) of the words read with confidence
    at least MIN_WORD_CONFIDENCE that have at least 3 letters. 0 if no such word was found.
    """
    data = pytesseract.image_to_data(np.ascontiguousarray(image), config="--psm 11",
                                     output_type=pytesseract.Output.DICT)
    return sum(
        float(confidence) for text, confidence in zip(data["text"], data["conf"])
        if float(confidence) >= MIN_WORD_CONFIDENCE and WORD_PATTERN.fullmatch(text.strip(".,;:()\"'"))
    )
