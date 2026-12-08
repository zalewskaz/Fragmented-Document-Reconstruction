from enum import Enum
from typing import Counter
import cv2
import numpy as np
from src.models.fragment import ImageFragment
from src.models.parameters_enums import ReconstructingMethod
from src.processing.fragment_straightening import largest_contour, is_rectangle
from src.reconstruction_algorithms import run_evolution_cluster, run_emd, run_pairwise, run_rectangles

class Shape(str, Enum):
    STRIPS = "Strip"
    RECTANGLES = "Rectangles"
    POLYGONS = "Polygons"
    CURVES = "Curved shapes"
    UNKNOWN = "Unknown"

def classify_piece(
    contour: np.ndarray,
    rect,
    min_rect_fill: float = 0.92,
    poly_eps_factor: float = 0.004,
    max_poly_vertices: int = 6,
) -> Shape:
    area = cv2.contourArea(contour)
    w, h = rect[1]
    if area <= 0 or w == 0 or h == 0:
        return Shape.UNKNOWN

    if area / (w * h) >= min_rect_fill:
        return Shape.RECTANGLES

    perimeter = cv2.arcLength(contour, closed=True)
    approx = cv2.approxPolyDP(contour, epsilon=poly_eps_factor * perimeter, closed=True)
    area_preservation = cv2.contourArea(approx) / area

    if len(approx) <= max_poly_vertices and area_preservation >= 0.96:
        return Shape.POLYGONS

    return Shape.CURVES


def get_shape(
    fragments: list[ImageFragment],
    length_tol: float = 0.04,
    curve_threshold: float = 0.30,
) -> Shape:
    if not fragments:
        return Shape.UNKNOWN

    piece_types: list[Shape] = []
    strip_widths: list[float] = []
    strip_lengths: list[float] = []

    for frag in fragments:
        contour = largest_contour(frag)
        if contour is None:
            return Shape.UNKNOWN

        rect = cv2.minAreaRect(contour)
        p_type = classify_piece(contour, rect)
        if p_type == Shape.UNKNOWN:
            return Shape.UNKNOWN

        piece_types.append(p_type)

        w, h = rect[1]
        strip_widths.append(min(w, h))
        strip_lengths.append(max(w, h))

    if all(t == Shape.RECTANGLES for t in piece_types):
        if len(fragments) >= 3:
            mean_len = float(np.mean(strip_lengths))
            mean_width = float(np.mean(strip_widths))

            equal_lengths = (max(strip_lengths) - min(strip_lengths)) <= length_tol * mean_len
            is_elongated = mean_width > 0 and (mean_len / mean_width) >= 3.0

            if equal_lengths and is_elongated:
                return Shape.STRIPS

        return Shape.RECTANGLES

    curve_count = sum(1 for t in piece_types if t == Shape.CURVES)
    curve_ratio = curve_count / len(piece_types)

    if curve_ratio > curve_threshold:
        return Shape.CURVES

    return Shape.POLYGONS

def choose_reconstruction_method(fragments: list[ImageFragment]) -> ReconstructingMethod:
    shape = get_shape(fragments)

    match shape:
        case Shape.STRIPS:
            return ReconstructingMethod.PAIRWISE
        case Shape.RECTANGLES:
            return ReconstructingMethod.RECTANGLES
        case Shape.POLYGONS:
            return ReconstructingMethod.EVOLUTION
        case Shape.CURVES:
            return ReconstructingMethod.EMD
        case _:
            return ReconstructingMethod.EVOLUTION