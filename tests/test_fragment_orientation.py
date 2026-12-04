import cv2
import numpy as np
import pytest

from models import ImageFragment
from processing import fragment_orientation as fo


def document():
    data = np.full((40, 80, 4), 255, dtype=np.uint8)
    data[5:15, 5:30, :3] = 0
    return ImageFragment(data=data, original_x=0, original_y=0)


def votes_for(monkeypatch, votes, lines):
    monkeypatch.setattr(fo, "direction_votes", lambda fragment, stop_callback=None: (np.array(votes, float), lines))


@pytest.mark.parametrize("turns", range(4))
def test_turns_to_the_direction_with_the_most_votes(monkeypatch, turns):
    votes_for(monkeypatch, [10.0 if t == turns else 1.0 for t in range(4)], 5)
    result, known = fo.orient_fragment(document())
    assert known
    assert np.array_equal(result.data, np.rot90(document().data, turns))
    assert result.rotation == 90 * turns


def test_no_text_leaves_the_fragment_unchanged(monkeypatch):
    votes_for(monkeypatch, [0, 0, 0, 0], 0)
    doc = document()
    assert fo.orient_fragment(doc) == (doc, False)


@pytest.mark.parametrize("lines, expected", [(fo.MIN_LINES, 2), (fo.MIN_LINES - 1, None), (0, None)])
def test_text_direction_only_with_enough_lines(monkeypatch, lines, expected):
    votes_for(monkeypatch, [1, 0, 5, 0] if lines else [0, 0, 0, 0], lines)
    assert fo.text_directions([document()]) == [expected]


def test_every_fragment_is_oriented_until_stop(monkeypatch):
    votes_for(monkeypatch, [1, 0, 0, 0], 5)
    assert len(fo.orient_fragments([document()] * 3)) == 3
    answers = iter([False, False, True, True, True])
    assert len(fo.orient_fragments([document()] * 3, lambda: next(answers))) < 3


def test_stop_gives_no_votes():
    votes, lines = fo.direction_votes(document(), lambda: True)
    assert lines == 0 and not votes.any()


def test_light_text_on_dark_is_inverted_and_transparent_is_white():
    doc = document()
    doc.data[..., :3] = 255 - doc.data[..., :3]
    doc.data[:, 60:] = 0
    image = fo.ocr_image(doc)
    assert np.median(image) == 255
    assert image[:, 60:].min() == 255


def text_page() -> ImageFragment:
    """A page with printed lines of text, upright."""
    page = np.full((420, 640, 3), 255, dtype=np.uint8)
    for k, line in enumerate(["The quick brown fox jumps", "over the lazy dog again", "Pack my box with five dozen",
                              "liquor jugs and more words", "Sphinx of black quartz judge"]):
        cv2.putText(page, line, (20, 60 + 70 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    return ImageFragment(np.dstack([page, np.full(page.shape[:2], 255, np.uint8)]), 0, 0)


@pytest.mark.parametrize("turns", range(4))
def test_real_ocr_finds_how_the_text_is_turned(turns):
    """With the real RapidOCR: a page turned by `turns` quarters needs `-turns` of them to be upright again."""
    page = text_page()
    page.data = np.ascontiguousarray(np.rot90(page.data, turns))
    assert fo.text_directions([page]) == [(-turns) % 4]
