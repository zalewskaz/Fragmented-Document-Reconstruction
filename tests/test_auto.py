import cv2
import numpy as np
import pytest
import random

from src.models.fragment import ImageFragment
from src.models.parameters_enums import ReconstructingMethod
from src.processing.fragment_straightening import largest_contour
from src.reconstruction_algorithms.auto import (
    Shape,
    choose_reconstruction_method,
    classify_piece,
    get_shape,
)

from src.models.parameters_enums import (
    EdgePixelAttributionOption,
    ExtractionMethod,
    RotationOption,
    SplittingMethod,
)
from src.processing import (
    extract_fragments,
    get_fragment_contours,
    image_splitter,
    mask_generator,
)


def _rotate_bgra(bgra: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotates a BGRA image without clipping corners."""
    if angle_deg % 360 == 0:
        return bgra
    h, w = bgra.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_v, sin_v = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(np.ceil(h * sin_v + w * cos_v)) + 4
    new_h = int(np.ceil(h * cos_v + w * sin_v)) + 4
    M[0, 2] += (new_w / 2.0) - center[0]
    M[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        bgra,
        M,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def make_rect_fragment(w: int, h: int, angle_deg: float = 0.0, pad: int = 12) -> ImageFragment:
    """Creates a synthetic rectangular BGRA fragment with optional rotation."""
    canvas = np.zeros((h + 2 * pad, w + 2 * pad, 4), dtype=np.uint8)
    cv2.rectangle(canvas, (pad, pad), (pad + w - 1, pad + h - 1), (220, 220, 220, 255), thickness=-1)
    canvas = _rotate_bgra(canvas, angle_deg)
    return ImageFragment(data=canvas, original_x=0, original_y=0, rotation=float(angle_deg % 360))


def make_polygon_fragment(vertices: list[tuple[int, int]], angle_deg: float = 0.0, pad: int = 12) -> ImageFragment:
    """Creates a synthetic polygonal BGRA fragment from a list of (x, y) vertices."""
    pts = np.array(vertices, dtype=np.int32)
    min_x, min_y = pts.min(axis=0)
    max_x, max_y = pts.max(axis=0)
    shifted = pts - np.array([min_x - pad, min_y - pad])

    w = int(max_x - min_x + 2 * pad + 1)
    h = int(max_y - min_y + 2 * pad + 1)
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.fillPoly(canvas, [shifted], (210, 210, 210, 255))
    canvas = _rotate_bgra(canvas, angle_deg)
    return ImageFragment(data=canvas, original_x=0, original_y=0, rotation=float(angle_deg % 360))


def make_curved_fragment(rx: int = 70, ry: int = 55, pad: int = 12) -> ImageFragment:
    """Creates a synthetic elliptical/curved BGRA fragment."""
    w = 2 * rx + 2 * pad
    h = 2 * ry + 2 * pad
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.ellipse(canvas, (w // 2, h // 2), (rx, ry), 0, 0, 360, (200, 200, 200, 255), thickness=-1)
    return ImageFragment(data=canvas, original_x=0, original_y=0, rotation=0.0)


# --- Tests for edge cases & single pieces ---


def test_get_shape_empty_or_transparent_returns_unknown():
    assert get_shape([]) == Shape.UNKNOWN

    empty_mask = np.zeros((100, 100, 4), dtype=np.uint8)
    empty_frag = ImageFragment(data=empty_mask, original_x=0, original_y=0, rotation=0.0)
    assert get_shape([empty_frag]) == Shape.UNKNOWN


@pytest.mark.parametrize(
    ("fragment", "expected_piece_shape"),
    [
        (make_rect_fragment(120, 180, angle_deg=25.0), Shape.RECTANGLES),
        (make_polygon_fragment([(0, 0), (140, 0), (110, 120), (20, 120)]), Shape.POLYGONS),
        (make_polygon_fragment([(60, 0), (120, 45), (95, 115), (25, 115), (0, 45)]), Shape.POLYGONS),
        (make_curved_fragment(65, 65), Shape.CURVES),
    ],
)
def test_classify_piece(fragment, expected_piece_shape):
    contour = largest_contour(fragment)
    assert contour is not None
    rect = cv2.minAreaRect(contour)
    assert classify_piece(contour, rect) == expected_piece_shape


# --- Tests for full fragment sets ---


@pytest.mark.parametrize("angles", [[0.0] * 5, [0.0, 90.0, 180.0, 270.0, 90.0], [12.0, -35.0, 47.0, 110.0, 5.0]])
def test_get_shape_strips(angles):
    # 5 elongated strips of identical length (420 px) and width (60 px)
    fragments = [make_rect_fragment(60, 420, angle_deg=ang) for ang in angles]
    assert get_shape(fragments) == Shape.STRIPS


def test_get_shape_even_grid():
    # 4x3 grid of identical rectangles
    fragments = [make_rect_fragment(120, 160, angle_deg=(i * 90.0) % 360) for i in range(12)]
    assert get_shape(fragments) == Shape.GRID


def test_get_shape_random_grid():
    # 3x3 uneven grid: column widths and row heights repeat across columns/rows
    col_widths = [100, 145, 190]
    row_heights = [110, 165, 220]
    angles = [0.0, 15.0, 90.0, 135.0, 180.0, 220.0, 270.0, 310.0, 42.0]

    fragments = [
        make_rect_fragment(w, h, angle_deg=angles[idx])
        for idx, (w, h) in enumerate((w, h) for w in col_widths for h in row_heights)
    ]
    assert get_shape(fragments) == Shape.GRID


def test_get_shape_segments():
    # 3 vertical strips of total height 600 px, each cut horizontally at independent heights
    columns = [
        (110, [130, 190, 280]),  # sum = 600
        (135, [150, 210, 240]),  # sum = 600
        (160, [115, 225, 260]),  # sum = 600
    ]
    fragments = [
        make_rect_fragment(col_w, seg_h, angle_deg=(idx * 37.0) % 360)
        for idx, (col_w, heights) in enumerate(columns)
        for seg_h in heights
    ]
    assert get_shape(fragments) == Shape.SEGMENTS


def test_get_shape_general_rectangles_fallback():
    # Fewer than 4 rectangles with different sizes -> falls back to Shape.RECTANGLES
    fragments = [
        make_rect_fragment(100, 140),
        make_rect_fragment(180, 230),
    ]
    assert get_shape(fragments) == Shape.RECTANGLES


def test_get_shape_polygons():
    tri = make_polygon_fragment([(0, 0), (150, 10), (70, 140)], angle_deg=18.0)
    trap = make_polygon_fragment([(20, 0), (130, 0), (160, 120), (0, 120)], angle_deg=73.0)
    pent = make_polygon_fragment([(75, 0), (150, 55), (120, 140), (30, 140), (0, 55)], angle_deg=140.0)
    hex_frag = make_polygon_fragment([(40, 0), (110, 0), (150, 65), (110, 130), (40, 130), (0, 65)])

    assert get_shape([tri, trap, pent, hex_frag]) == Shape.POLYGONS


def test_get_shape_curves_and_threshold():
    poly = make_polygon_fragment([(0, 0), (150, 10), (70, 140)])
    curve = make_curved_fragment(65, 50)

    # 1 curve out of 4 pieces (25% <= 30% default threshold) -> POLYGONS
    assert get_shape([poly, poly, poly, curve]) == Shape.POLYGONS

    # 2 curves out of 4 pieces (50% > 30% default threshold) -> CURVES
    assert get_shape([poly, poly, curve, curve]) == Shape.CURVES


def test_choose_reconstruction_method():
    strips = [make_rect_fragment(50, 350) for _ in range(4)]
    grid = [make_rect_fragment(120, 150) for _ in range(6)]
    segments = [
        make_rect_fragment(w, h)
        for w, hs in [(110, [130, 190, 280]), (135, [150, 210, 240]), (160, [115, 225, 260])]
        for h in hs
    ]
    polygons = [make_polygon_fragment([(0, 0), (150, 10), (70, 140)]) for _ in range(4)]
    curves = [make_curved_fragment(60, 50) for _ in range(4)]

    assert choose_reconstruction_method(strips) == ReconstructingMethod.PAIRWISE
    assert choose_reconstruction_method(grid) == ReconstructingMethod.RECTANGLES
    assert choose_reconstruction_method(segments) == ReconstructingMethod.RECTANGLES
    assert choose_reconstruction_method(polygons) == ReconstructingMethod.EVOLUTION
    assert choose_reconstruction_method(curves) == ReconstructingMethod.EMD

def _make_synthetic_document(width: int = 1000, height: int = 1400) -> np.ndarray:
    """Creates a synthetic BGRA document page with horizontal text-like lines."""
    doc = np.full((height, width, 4), 255, dtype=np.uint8)
    doc[:, :, :3] = 245
    for y in range(100, height - 100, 45):
        line_w = width - 220 if (y // 45) % 5 != 0 else width // 2
        cv2.rectangle(doc, (100, y), (100 + line_w, y + 12), (40, 40, 40, 255), thickness=-1)
    return doc


@pytest.mark.parametrize(
    ("splitting_method", "splitting_params", "rotation_option", "expected_shape"),
    [
        (
            SplittingMethod.EVEN_VERTICAL,
            {"strips_vertical_n": 8},
            RotationOption.NO_ROTATION.value,
            Shape.STRIPS,
        ),
        (
            SplittingMethod.EVEN_HORIZONTAL,
            {"strips_horizontal_n": 5},
            RotationOption.ROTATION_90DEG.value,
            Shape.STRIPS,
        ),
        (
            SplittingMethod.EVEN_RECTANGLES,
            {"strips_vertical_n": 4, "strips_horizontal_n": 3},
            RotationOption.ROTATION_90DEG.value,
            Shape.GRID,
        ),
        (
            SplittingMethod.RANDOM_RECTANGLES,
            {"strips_vertical_n": 3, "strips_horizontal_n": 3},
            RotationOption.ROTATION_RANDOM.value,
            Shape.GRID,
        ),
        (
            SplittingMethod.SEGMENTED_STRIPS,
            {"strips_vertical_n": 3, "strips_horizontal_n": 3},
            RotationOption.ROTATION_RANDOM.value,
            Shape.SEGMENTS,
        ),
        (
            SplittingMethod.VORONOI_POLYGONS,
            {"points_n": 8},
            RotationOption.ROTATION_RANDOM.value,
            Shape.POLYGONS,
        ),
        (
            SplittingMethod.BEZIER_CURVES,
            {"lines_n": 3, "points_k": 2},
            RotationOption.ROTATION_RANDOM.value,
            Shape.CURVES,
        ),
    ],
)
def test_get_shape_from_real_cutting_pipeline(
    splitting_method: SplittingMethod,
    splitting_params: dict,
    rotation_option: str,
    expected_shape: Shape,
):
    """Runs real mask generation, image splitting, contour extraction, and verifies detected Shape."""
    seed = 42
    random.seed(seed)
    np.random.seed(seed)

    image = _make_synthetic_document(width=1000, height=1400)
    height, width = image.shape[:2]

    result_mask = mask_generator.generate_mask(splitting_method, height, width, **splitting_params)
    _, pieces_on_background = image_splitter.fragment_image(
        image,
        result_mask,
        EdgePixelAttributionOption.DISAPPEAR.value,
        rotation_option,
    )

    extraction_mask, _ = get_fragment_contours(pieces_on_background, ExtractionMethod.FLOOD_FILL)
    extracted_fragments = extract_fragments(pieces_on_background, extraction_mask)

    assert len(extracted_fragments) > 0
    assert get_shape(extracted_fragments) == expected_shape