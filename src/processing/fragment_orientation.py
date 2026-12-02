import cv2
import numpy as np
from rapidocr import RapidOCR

from models import ImageFragment

# a fragment's direction is given only if at least that many lines of text were found: with fewer the classifier
# was wrong more often
MIN_LINES = 3

_engine = None


def ocr_engine() -> RapidOCR:
    """RapidOCR, loaded when it's used for the first time (it takes a few seconds)."""
    global _engine
    if _engine is None:
        _engine = RapidOCR(params={"Global.log_level": "error"})
    return _engine


def orient_fragment(fragment: ImageFragment, stop_callback=None) -> tuple[ImageFragment, bool]:
    """
    Rotates a straightened fragment or a put together document by a multiple of 90 degrees so its text is upright.

    Args:
        fragment (ImageFragment): The fragment in BGRA format, with transparent background.
        stop_callback (callable, optional): Function returning True if the user pressed Stop.

    Returns:
        tuple[ImageFragment, bool]: The rotated fragment and whether its orientation is known - if no text was found,
        the fragment is returned unchanged.
    """
    votes, _ = direction_votes(fragment, stop_callback)
    if votes.sum() == 0:
        return fragment, False
    turns = int(np.argmax(votes))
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
    certain: fewer than MIN_LINES lines of text were found.
    """
    directions = []
    for fragment in fragments:
        votes, lines = direction_votes(fragment, stop_callback)
        directions.append(int(np.argmax(votes)) if lines >= MIN_LINES else None)
    return directions


def direction_votes(fragment: ImageFragment, stop_callback=None) -> tuple[np.ndarray, int]:
    """
    Which of the 4 directions (quarter turns counter-clockwise that make the text upright) the lines of text found on
    the fragment point to: each line votes with its length. Also returns the number of lines that voted.

    RapidOCR finds the lines and its direction classifier says if each of them is upright or upside down. Lines higher
    than wide are sideways - RapidOCR turns them by a quarter counter-clockwise before classifying them. So one reading
    is enough, instead of reading the fragment in all 4 orientations. Only the lines the classifier is sure about
    count (with the confidence RapidOCR itself requires).
    """
    votes, lines = np.zeros(4), 0
    if stop_callback is not None and stop_callback():
        return votes, lines
    engine = ocr_engine()
    image, record = engine.preprocess_img(cv2.cvtColor(ocr_image(fragment), cv2.COLOR_GRAY2BGR))
    try:
        crops, detected = engine.detect_and_crop(image, record)
    except Exception:  # RapidOCR raises an error when it finds no text
        return votes, lines
    classifier = engine._load_cls_model()
    for box, (label, confidence) in zip(detected.boxes, classifier(crops).cls_res):
        if confidence < engine.cfg.Cls.cls_thresh:
            continue
        width, height = np.ptp(box[:, 0]), np.ptp(box[:, 1])
        sideways, upside_down = height > width, label == "180"
        votes[(1 if sideways else 0) + (2 if upside_down else 0)] += max(width, height)
        lines += 1
    return votes, lines


def ocr_image(fragment: ImageFragment) -> np.ndarray:
    """Greyscale, dark text on a white background: negatives are reversed and transparent pixels are white."""
    opaque = fragment.data[..., 3] > 0
    gray = cv2.cvtColor(fragment.data[..., :3], cv2.COLOR_BGR2GRAY)
    if opaque.any() and np.median(gray[opaque]) < 128:
        gray = 255 - gray
    return np.where(opaque, gray, 255).astype(np.uint8)
