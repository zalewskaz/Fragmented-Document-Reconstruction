import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from enum import Enum
import cv2
import numpy as np
from src.models.fragment import ImageFragment
from src.models.parameters_enums import ReconstructingMethod
from src.processing.fragment_straightening import largest_contour
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[2]
SCENARIOS_PATH = ROOT_DIR / "data" / "reconstruct_scenarios.json"
SELECTOR_MODEL_PATH = ROOT_DIR / "data" / "auto_selector.joblib"

_SELECTOR_MODEL = None
_CACHED_SCENARIOS: list[dict[str, Any]] | None = None

FN_TO_METHOD: dict[str, ReconstructingMethod] = {
    "run_emd": ReconstructingMethod.EMD,
    "run_evolution_cluster": ReconstructingMethod.EVOLUTION,
    "run_pairwise": ReconstructingMethod.PAIRWISE,
    "run_rectangles": ReconstructingMethod.RECTANGLES,
}

class Shape(str, Enum):
    STRIPS = "Strip"
    GRID = "Grid"
    SEGMENTS = "Segments"
    RECTANGLES = "Rectangles"
    POLYGONS = "Polygons"
    CURVES = "Curved shapes"
    UNKNOWN = "Unknown"

ALL_KNOWN_SHAPES = {
    Shape.STRIPS,
    Shape.GRID,
    Shape.SEGMENTS,
    Shape.RECTANGLES,
    Shape.POLYGONS,
    Shape.CURVES,
}


def _get_selector_model():
    global _SELECTOR_MODEL
    if _SELECTOR_MODEL is None:
        if not SELECTOR_MODEL_PATH.is_file():
            raise FileNotFoundError(f"Auto-selector model not found: {SELECTOR_MODEL_PATH}")
        _SELECTOR_MODEL = joblib.load(SELECTOR_MODEL_PATH)
    return _SELECTOR_MODEL


def _get_reconstruct_scenarios() -> list[dict[str, Any]]:
    global _CACHED_SCENARIOS
    if _CACHED_SCENARIOS is None:
        with open(SCENARIOS_PATH, mode="r", encoding="utf-8") as f:
            raw = json.load(f)

        parsed: list[dict[str, Any]] = []
        for item in raw:
            if not item.get("enabled", True):
                continue

            raw_shapes = item.get("supported_shapes", "ALL")
            if raw_shapes == "ALL":
                supported = set(ALL_KNOWN_SHAPES)
            else:
                supported = {
                    Shape[s.upper()] if s.upper() in Shape.__members__ else Shape(s)
                    for s in raw_shapes
                }

            clean_params = {
                k: v for k, v in item.get("reconstruct_params", {}).items()
                if k != "model"
            }

            parsed.append({
                "reconstruct_name": item["reconstruct_name"],
                "supported_shapes": supported,
                "method": FN_TO_METHOD[item["reconstruct_fn"]],
                "params": clean_params,
            })
        _CACHED_SCENARIOS = parsed
    return _CACHED_SCENARIOS

def _cluster_1d(values: list[float], tol: float) -> list[tuple[float, list[int]]]:
    """Groups 1D values within `tol` of the cluster mean; returns `(mean, indices)` sorted by count desc."""
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    clusters: list[tuple[float, list[int]]] = []
    cur_vals = [indexed[0][1]]
    cur_idxs = [indexed[0][0]]

    for idx, val in indexed[1:]:
        cur_mean = sum(cur_vals) / len(cur_vals)
        if abs(val - cur_mean) <= tol:
            cur_vals.append(val)
            cur_idxs.append(idx)
        else:
            clusters.append((sum(cur_vals) / len(cur_vals), cur_idxs))
            cur_vals = [val]
            cur_idxs = [idx]

    clusters.append((sum(cur_vals) / len(cur_vals), cur_idxs))
    clusters.sort(key=lambda c: len(c[1]), reverse=True)
    return clusters


def _classify_rectangular_layout(
    fragments: list[ImageFragment],
    length_tol: float = 0.04,
) -> str:
    """
    Distinguishes rectangular fragment layouts into:
    'strips', 'grid', 'segments', 'rectangles' (ambiguous/mixed), or 'non_rectangular'.
    """
    if not fragments:
        return "none"

    sides_list: list[tuple[float, float]] = []
    for frag in fragments:
        contour = largest_contour(frag)
        if contour is None:
            return "non_rectangular"
        rect = cv2.minAreaRect(contour)
        if classify_piece(contour, rect) != Shape.RECTANGLES:
            return "non_rectangular"
        w, h = rect[1]
        sides_list.append((min(w, h), max(w, h)))

    n = len(sides_list)
    short_sides = [s[0] for s in sides_list]
    long_sides = [s[1] for s in sides_list]

    if n >= 3:
        mean_len = float(np.mean(long_sides))
        mean_width = float(np.mean(short_sides))
        equal_lengths = (max(long_sides) - min(long_sides)) <= length_tol * mean_len
        is_elongated = mean_width > 0 and (mean_len / mean_width) >= 3.0
        if equal_lengths and is_elongated:
            return "strips"

    if n < 4:
        return "rectangles"

    max_dim = max(long_sides)
    tol = max(3.5, 0.01 * max_dim)

    all_sides = [s for pair in sides_list for s in pair]
    side_clusters = _cluster_1d(all_sides, tol)

    assigned_strip_w: list[float | None] = [None] * n
    assigned_seg_h: list[float | None] = [None] * n

    for c_mean, side_idxs in side_clusters:
        if len(side_idxs) < 2:
            break
        frag_hits: dict[int, float] = {}
        for s_idx in side_idxs:
            f_idx = s_idx // 2
            if assigned_strip_w[f_idx] is None and f_idx not in frag_hits:
                s0, s1 = sides_list[f_idx]
                other = s1 if abs(s0 - c_mean) <= abs(s1 - c_mean) else s0
                frag_hits[f_idx] = other
        if len(frag_hits) >= 2:
            for f_idx, other_side in frag_hits.items():
                assigned_strip_w[f_idx] = c_mean
                assigned_seg_h[f_idx] = other_side

    matched_indices = [i for i in range(n) if assigned_strip_w[i] is not None]
    if len(matched_indices) / n >= 0.80:
        strip_groups: dict[float, list[float]] = {}
        for i in matched_indices:
            w_key = assigned_strip_w[i]
            strip_groups.setdefault(w_key, []).append(assigned_seg_h[i])

        strip_sums = [sum(hs) for hs in strip_groups.values()]
        sums_consistent = True
        if len(strip_sums) >= 2:
            mean_sum = float(np.mean(strip_sums))
            sums_consistent = mean_sum > 0 and (float(np.std(strip_sums)) / mean_sum) <= 0.08

        if sums_consistent:
            seg_heights = [assigned_seg_h[i] for i in matched_indices]
            h_clusters = _cluster_1d(seg_heights, tol)
            repeated_h_count = sum(len(idxs) for _, idxs in h_clusters if len(idxs) >= 2)
            row_repeat_ratio = repeated_h_count / len(seg_heights)

            return "grid" if row_repeat_ratio >= 0.75 else "segments"

    both_repeat = 0
    for s0, s1 in sides_list:
        c0 = sum(1 for a, b in sides_list if abs(a - s0) <= tol or abs(b - s0) <= tol)
        c1 = sum(1 for a, b in sides_list if abs(a - s1) <= tol or abs(b - s1) <= tol)
        if c0 >= 2 and c1 >= 2:
            both_repeat += 1
    if both_repeat / n >= 0.80:
        return "grid"

    return "rectangles"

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
        layout = _classify_rectangular_layout(fragments, length_tol=length_tol)
        return {
            "strips": Shape.STRIPS,
            "grid": Shape.GRID,
            "segments": Shape.SEGMENTS,
        }.get(layout, Shape.RECTANGLES)

    curve_count = sum(1 for t in piece_types if t == Shape.CURVES)
    curve_ratio = curve_count / len(piece_types)

    if curve_ratio > curve_threshold:
        return Shape.CURVES

    return Shape.POLYGONS

def choose_reconstruction_method(
    fragments: list[ImageFragment],
) -> tuple[ReconstructingMethod, dict[str, Any]]:
    from .benchmarking import get_features

    shape = get_shape(fragments)

    candidates = [
        sc for sc in _get_reconstruct_scenarios()
        if shape in sc["supported_shapes"]
    ]
    if not candidates:
        return ReconstructingMethod.EVOLUTION, {}

    case = SimpleNamespace(
        extracted_fragments=fragments,
        detected_shape=shape,
    )
    raw_feats = get_features(case)
    base_row = {
        **raw_feats,
        "ext_frags": raw_feats["n_frag"],
        "detected_shape": shape.value,
    }

    candidate_rows = [
        {**base_row, "reconstruct": sc["reconstruct_name"]}
        for sc in candidates
    ]
    X_candidates = pd.DataFrame(candidate_rows)

    model = _get_selector_model()
    predicted_errors = model.predict(X_candidates)
    best_sc = candidates[int(np.argmin(predicted_errors))]

    return best_sc["method"], dict(best_sc["params"])