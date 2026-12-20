from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

for _path in (ROOT_DIR, ROOT_DIR / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import csv
import math
import random
import time
from typing import Any, Callable
from datetime import datetime

import cv2
import numpy as np

from models import (
    EdgePixelAttributionOption,
    ExtractionMethod,
    ImageFragment,
    RotationOption,
    SplittingMethod,
)
from processing import extract_fragments, get_fragment_contours
from reconstruction_algorithms import run_emd, run_evolution_cluster, run_pairwise, run_rectangles
from src.processing import mask_generator, image_splitter
from utils import read_image
from src.reconstruction_algorithms.nn_models import default_device, load_edge_model
from src.ui.main_window import EDGE_WEIGHTS_PATH

from scipy.optimize import linear_sum_assignment
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
from rapidfuzz.distance import Levenshtein

from dataclasses import dataclass
from reconstruction_algorithms.auto import Shape, _classify_rectangular_layout, get_shape
from scipy.spatial import cKDTree

_OCR_ENGINE: RapidOCR | None = None
_ORIG_OCR_CACHE: dict[Path, str] = {}

def _fragment_invariant_features(frag: ImageFragment) -> tuple[float, np.ndarray]:
    """Extracts translation- and rotation-invariant shape + ink descriptors from a BGRA fragment."""
    alpha = frag.data[:, :, 3]
    mask = (alpha > 127).astype(np.uint8)
    area = float(np.count_nonzero(mask))
    if area == 0:
        return 0.0, np.zeros(26, dtype=np.float64)

    # Shape descriptors: compactness + log-scaled Hu moments
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(cv2.arcLength(max(contours, key=cv2.contourArea), True)) if contours else 1.0
    compactness = (4.0 * np.pi * area) / max(perim * perim, 1.0)

    moments = cv2.moments(mask)
    hu = cv2.HuMoments(moments).ravel()[:2]
    hu_log = -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-12))

    # Appearance descriptors: BGR mean/std + normalized 16-bin grayscale histogram inside mask
    bgr = frag.data[:, :, :3]
    bgr_pixels = bgr[mask > 0].astype(np.float64) / 255.0
    bgr_mean = np.mean(bgr_pixels, axis=0)
    bgr_std = np.std(bgr_pixels, axis=0)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], mask, [16], [0, 256]).ravel().astype(np.float64)
    hist /= area

    feat_vec = np.concatenate(([compactness], hu_log[:4], bgr_mean * 2.0, bgr_std * 2.0, hist * 3.0))
    return area, feat_vec


def pair_fragments_one_to_one(
    original_fragments: list[ImageFragment],
    reconstructed_fragments: list[ImageFragment],
) -> list[tuple[ImageFragment, ImageFragment]]:
    """
    Pairs each fragment from `original_fragments` with its closest counterpart in
    `reconstructed_fragments` using rotation-invariant area, Hu moments, and ink histograms.
    """
    n_orig = len(original_fragments)
    n_rec = len(reconstructed_fragments)
    if n_orig == 0 or n_rec == 0:
        return []

    orig_feats = [_fragment_invariant_features(f) for f in original_fragments]
    rec_feats = [_fragment_invariant_features(f) for f in reconstructed_fragments]

    cost_matrix = np.zeros((n_orig, n_rec), dtype=np.float64)
    for i, (area_o, vec_o) in enumerate(orig_feats):
        for j, (area_r, vec_r) in enumerate(rec_feats):
            max_area = max(area_o, area_r, 1.0)
            area_rel_diff = abs(area_o - area_r) / max_area
            feat_dist = float(np.linalg.norm(vec_o - vec_r))
            cost_matrix[i, j] = 8.0 * area_rel_diff + feat_dist

    if linear_sum_assignment is not None:
        row_idx, col_idx = linear_sum_assignment(cost_matrix)
        return [(original_fragments[r], reconstructed_fragments[c]) for r, c in zip(row_idx, col_idx)]

    # Fallback greedy 1-to-1 assignment if scipy is unavailable
    pairs = []
    work = cost_matrix.copy()
    for _ in range(min(n_orig, n_rec)):
        r, c = np.unravel_index(int(np.argmin(work)), work.shape)
        pairs.append((original_fragments[r], reconstructed_fragments[c]))
        work[r, :] = np.inf
        work[:, c] = np.inf
    return pairs

def _rotated_bbox_size(w: int, h: int, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
    return w * cos_a + h * sin_a, w * sin_a + h * cos_a


def _fragment_center(frag: ImageFragment) -> tuple[float, float]:
    h, w = frag.data.shape[:2]
    rot_w, rot_h = _rotated_bbox_size(w, h, frag.rotation)
    return frag.original_x + 0.5 * rot_w, frag.original_y + 0.5 * rot_h


def _align_reconstructed_to_anchor(
    reconstructed_fragments: list[ImageFragment],
    anchor_idx: int,
    target_orig: ImageFragment,
) -> list[ImageFragment]:
    """
    Translates and rotates the entire reconstructed layout rigidly so that
    `reconstructed_fragments[anchor_idx]` matches `target_orig`'s center and rotation.
    """
    anchor_rec = reconstructed_fragments[anchor_idx]
    ax_rec, ay_rec = _fragment_center(anchor_rec)
    ax_orig, ay_orig = _fragment_center(target_orig)

    # CCW rotation needed to align anchor_rec onto target_orig
    delta_deg = (target_orig.rotation - anchor_rec.rotation) % 360.0
    rad = math.radians(delta_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    aligned: list[ImageFragment] = []
    for frag in reconstructed_fragments:
        cx, cy = _fragment_center(frag)
        dx = cx - ax_rec
        dy = cy - ay_rec

        # OpenCV / image-space CCW rotation (x right, y down)
        rot_dx = cos_a * dx + sin_a * dy
        rot_dy = -sin_a * dx + cos_a * dy

        new_cx = ax_orig + rot_dx
        new_cy = ay_orig + rot_dy
        new_rot = float((frag.rotation + delta_deg) % 360.0)

        h, w = frag.data.shape[:2]
        new_rot_w, new_rot_h = _rotated_bbox_size(w, h, new_rot)
        new_x = int(round(new_cx - 0.5 * new_rot_w))
        new_y = int(round(new_cy - 0.5 * new_rot_h))

        aligned.append(
            ImageFragment(
                data=frag.data,
                original_x=new_x,
                original_y=new_y,
                rotation=new_rot,
            )
        )

    return aligned


def location_and_rotation(
    pairs: list[tuple[ImageFragment, ImageFragment]],
    w_loc: float = 1.0,
    w_rot: float = 2.0,
    max_loc_error: float | None = None,
) -> dict[str, float]:
    """
    Computes the mean position error (px), rotation error (deg), and weighted combined score
    across matched fragment pairs.
    """
    if not pairs:
        return {
            "loc_err_px": float("inf"),
            "rot_err_deg": float("inf"),
            "loc_rot_score": float("inf"),
        }

    total_loc_err = 0.0
    total_rot_err = 0.0
    total_combined = 0.0
    total_weight = 0.0

    for orig_frag, rec_frag in pairs:
        area = float(np.count_nonzero(orig_frag.data[:, :, 3] > 127))
        weight = max(area, 1.0)
        
        cx1, cy1 = _fragment_center(orig_frag)
        cx2, cy2 = _fragment_center(rec_frag)
        loc_err = math.hypot(cx1 - cx2, cy1 - cy2)

        # Cap per-fragment position error so a single misplaced outlier doesn't dominate the mean
        if max_loc_error is not None:
            loc_err = min(loc_err, max_loc_error)

        rot_err = abs((orig_frag.rotation - rec_frag.rotation + 180.0) % 360.0 - 180.0)

        total_loc_err += weight * loc_err
        total_rot_err += weight * rot_err
        total_combined += weight * (w_loc * loc_err + w_rot * rot_err)
        total_weight += weight

    loc_err_px = total_loc_err / total_weight
    rot_err_deg = total_rot_err / total_weight
    raw_score = total_combined / total_weight

    if max_loc_error is not None:
        max_possible = max(w_loc * max_loc_error + w_rot * 180.0, 1e-8)
        score = min(1.0, raw_score / max_possible)
    else:
        score = raw_score

    return {
        "loc_err_px": loc_err_px,
        "rot_err_deg": rot_err_deg,
        "loc_rot_score": score,
    }


def full_location_and_rotation(
    original_fragments: list[ImageFragment],
    reconstructed_fragments: list[ImageFragment],
    w_loc: float = 1.0,
    w_rot: float = 2.0,
    max_loc_error: float | None = None,
) -> dict[str, float]:
    """
    Evaluates reconstruction accuracy invariant to global translation and rotation
    by testing every fragment as the alignment anchor and returning the breakdown
    for the alignment that minimizes the combined error.
    """
    base_pairs = pair_fragments_one_to_one(original_fragments, reconstructed_fragments)
    if not base_pairs:
        return {
            "loc_err_px": float("inf"),
            "rot_err_deg": float("inf"),
            "loc_rot_score": float("inf"),
        }

    rec_id_to_idx = {id(frag): idx for idx, frag in enumerate(reconstructed_fragments)}
    best_breakdown = {
        "loc_err_px": float("inf"),
        "rot_err_deg": float("inf"),
        "loc_rot_score": float("inf"),
    }

    for orig_anchor, rec_anchor in base_pairs:
        anchor_idx = rec_id_to_idx[id(rec_anchor)]
        aligned_rec = _align_reconstructed_to_anchor(
            reconstructed_fragments, anchor_idx, orig_anchor
        )
        aligned_pairs = [
            (orig_f, aligned_rec[rec_id_to_idx[id(rec_f)]])
            for orig_f, rec_f in base_pairs
        ]
        breakdown = location_and_rotation(
            aligned_pairs, w_loc=w_loc, w_rot=w_rot, max_loc_error=max_loc_error
        )
        if breakdown["loc_rot_score"] < best_breakdown["loc_rot_score"]:
            best_breakdown = breakdown

    return best_breakdown

# def _get_ocr_engine() -> RapidOCR:
#     global _OCR_ENGINE
#     if _OCR_ENGINE is None:
#         _OCR_ENGINE = RapidOCR(
#             params={
#                 "Det.limit_side_len": 1600,
#                 "Det.box_thresh": 0.3,
#                 "Det.thresh": 0.25,
#             }
#         )
#     return _OCR_ENGINE

def _get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR(
            params={
                # Prevents noisy lines from being accidentally flipped into gibberish
                "Global.use_cls": False,
                # the values below were chosen on a grid on FUNSD (experiments/ocr); against the earlier
                # thresh 0.25, text_score 0.2 and unclip_ratio 1.8 they lower the CER on its test part
                # from 0.088 to 0.085 (better on 32 of 50 pages, Wilcoxon p = 0.002)
                # lines read with a lower confidence are dropped (the default of RapidOCR and PaddleOCR)
                "Global.text_score": 0.5,
                # the shorter side scaled up to 1600 px - the setting that helps the most (736 by default)
                "Det.limit_side_len": 1600,
                "Det.box_thresh": 0.3,
                "Det.thresh": 0.3,
                # how much the detected boxes grow: 1.5 as in the DB paper (Liao et al. 2020) and PaddleOCR;
                # bigger boxes take in letters of the neighbouring words and lines
                "Det.unclip_ratio": 1.5,
            }
        )
    return _OCR_ENGINE

def _prepare_image_for_ocr(image: np.ndarray) -> np.ndarray:
    """Converts grayscale or BGRA images to 3-channel BGR (compositing alpha onto white)."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        white_bg = np.full_like(rgb, 255.0)
        return (rgb * alpha + white_bg * (1.0 - alpha)).astype(np.uint8)
    return image

def extract_ocr_text(image: np.ndarray) -> str:
    """Runs RapidOCR on an image and returns whitespace-normalized text."""
    engine = _get_ocr_engine()
    ocr_input = _prepare_image_for_ocr(image)
    output = engine(ocr_input)
    txts = output.txts or []
    return " ".join(" ".join(txts).split())

def ocr_edit_distance_metric(
    original_image: np.ndarray,
    reconstructed_image: np.ndarray,
    orig_cache_key: Path | None = None,
) -> dict[str, Any]:
    """
    Compares OCR text of the original and reconstructed images using edit distance.
    Returns raw edit distance and Character Error Rate (CER = edit_dist / len(orig_text)).
    """
    if orig_cache_key is not None and orig_cache_key in _ORIG_OCR_CACHE:
        orig_text = _ORIG_OCR_CACHE[orig_cache_key]
    else:
        orig_text = extract_ocr_text(original_image)
        if orig_cache_key is not None:
            _ORIG_OCR_CACHE[orig_cache_key] = orig_text

    rec_text = extract_ocr_text(reconstructed_image)
    edit_dist = Levenshtein.distance(orig_text, rec_text)

    if orig_text:
        cer = edit_dist / len(orig_text)
    else:
        cer = 0.0 if not rec_text else 1.0

    return {
        "ocr_edit_dist": edit_dist,
        "ocr_cer": cer,
        "orig_text": orig_text,
        "rec_text": rec_text,
    }

def _format_params(params: dict[str, Any] | None) -> str:
    if not params:
        return "default"
    return ", ".join(f"{k}={v}" for k, v in params.items())

@dataclass
class PreparedBenchmarkCase:
    image_path: Path
    image: np.ndarray
    splitting_method: SplittingMethod
    splitting_params: dict[str, Any]
    rotation_option: str
    extraction_method: ExtractionMethod
    seed: int
    original_fragments: list[ImageFragment]
    extracted_fragments: list[ImageFragment]
    detected_shape: Shape
    extract_time_s: float


def prepare_benchmark_case(
    image_path: Path,
    splitting_method: SplittingMethod,
    splitting_params: dict[str, Any],
    extraction_method: ExtractionMethod = ExtractionMethod.FLOOD_FILL,
    edge_pixel_option: str = EdgePixelAttributionOption.DISAPPEAR.value,
    rotation_option: str = RotationOption.NO_ROTATION.value,
    seed: int = 42,
) -> PreparedBenchmarkCase:
    """Cuts, scatters, extracts fragments once and detects their global shape."""
    random.seed(seed)
    np.random.seed(seed)

    image = read_image(image_path)
    height, width = image.shape[:2]

    result_mask = mask_generator.generate_mask(splitting_method, height, width, **splitting_params)
    original_fragments, pieces_on_background = image_splitter.fragment_image(
        image, result_mask, edge_pixel_option, rotation_option
    )

    t_ext_start = time.perf_counter()
    extraction_mask, _ = get_fragment_contours(pieces_on_background, extraction_method)
    extracted_fragments = extract_fragments(pieces_on_background, extraction_mask)
    extract_time_s = time.perf_counter() - t_ext_start

    detected_shape = get_shape(extracted_fragments)

    return PreparedBenchmarkCase(
        image_path=image_path,
        image=image,
        splitting_method=splitting_method,
        splitting_params=splitting_params,
        rotation_option=rotation_option,
        extraction_method=extraction_method,
        seed=seed,
        original_fragments=original_fragments,
        extracted_fragments=extracted_fragments,
        detected_shape=detected_shape,
        extract_time_s=extract_time_s,
    )


def evaluate_reconstruction(
    case: PreparedBenchmarkCase,
    reconstruct_name: str,
    reconstruct_fn: Callable[..., tuple[np.ndarray, list[ImageFragment]]],
    reconstruct_params: dict[str, Any] | None = None,
    w_loc: float = 1.0,
    w_rot: float = 2.0,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Runs a single reconstruction algorithm on a prepared case and computes metrics."""
    random.seed(case.seed)
    np.random.seed(case.seed)

    reconstruct_params = reconstruct_params or {}
    height, width = case.image.shape[:2]

    t_rec_start = time.perf_counter()
    reconstructed_image, reconstructed_fragments = reconstruct_fn(
        list(case.extracted_fragments), **reconstruct_params
    )
    reconstruct_time_s = time.perf_counter() - t_rec_start

    max_loc_err = 0.5 * math.hypot(width, height)
    pose_metrics = full_location_and_rotation(
        case.original_fragments,
        reconstructed_fragments,
        w_loc=w_loc,
        w_rot=w_rot,
        max_loc_error=max_loc_err,
    )
    ocr_metrics = ocr_edit_distance_metric(
        case.image,
        reconstructed_image,
        orig_cache_key=case.image_path,
    )

    n_orig = len(case.original_fragments)
    n_ext = len(case.extracted_fragments)
    frag_ratio = (n_ext / n_orig) if n_orig > 0 else 0.0

    features = {
        k: (round(v, 4) if isinstance(v, float) else v)
        for k, v in get_features(case).items()
        if k not in {"n_frag", "shape"}
    }

    row_dict = {
        "doc_id": case.image_path.stem,
        "split_method": case.splitting_method.value,
        "split_params": _format_params(case.splitting_params),
        "detected_shape": case.detected_shape.value,
        "rotation_opt": case.rotation_option,
        "reconstruct": reconstruct_name,
        "rec_params": _format_params(reconstruct_params),
        "orig_frags": n_orig,
        "ext_frags": n_ext,
        "frag_ratio": round(frag_ratio, 3),
        "extract_time": round(case.extract_time_s, 2),
        "reconstruct_time": round(reconstruct_time_s, 2),
        "loc_err_px": round(pose_metrics["loc_err_px"], 2),
        "rot_err_deg": round(pose_metrics["rot_err_deg"], 2),
        "loc_rot_score": round(pose_metrics["loc_rot_score"], 2),
        "ocr_edit_dist": ocr_metrics["ocr_edit_dist"],
        "ocr_cer": round(ocr_metrics["ocr_cer"], 4),
        **features,
    }

    ocr_debug = {
        "doc_id": case.image_path.stem,
        "split_method": case.splitting_method.value,
        "detected_shape": case.detected_shape.value,
        "reconstruct": reconstruct_name,
        "ocr_edit_dist": ocr_metrics["ocr_edit_dist"],
        "ocr_cer": round(ocr_metrics["ocr_cer"], 4),
        "orig_text": ocr_metrics["orig_text"],
        "rec_text": ocr_metrics["rec_text"],
    }

    return row_dict, reconstructed_image, ocr_debug

def get_features(case) -> dict:
    """
    Returns the fragments' features:
    - number of fragments
    - size of fragments (mean, std, min, max)
    - number of vertices (mean, std, min, max) & boundary curviness (mean, max)
    - shape of fragments & rectangular layout (grid vs. segments)
    - text and image content ratios
    - place of the cut (whether cut borders intersect text or images)
    - grayscale intensity statistics of the whole document and along cut edges
    """
    fragments = case.extracted_fragments
    shape = case.detected_shape.value
    n_frag = len(fragments)

    if n_frag == 0:
        return {
            "n_frag": 0,
            "shape": shape,
            "rect_layout": "none",
            "area_mean": 0.0,
            "area_std": 0.0,
            "area_min": 0.0,
            "area_max": 0.0,
            "vertices_mean": 0.0,
            "vertices_std": 0.0,
            "vertices_min": 0.0,
            "vertices_max": 0.0,
            "curviness_mean": 0.0,
            "curviness_max": 0.0,
            "text_ratio": 0.0,
            "image_ratio": 0.0,
            "content_ratio": 0.0,
            "cut_text_ratio": 0.0,
            "cut_image_ratio": 0.0,
            "cut_content_ratio": 0.0,
            "frags_with_text_cut_ratio": 0.0,
            "frags_with_image_cut_ratio": 0.0,
            "whole_gray_mean": 0.0,
            "whole_gray_std": 0.0,
            "edge_gray_mean": 0.0,
            "edge_gray_std": 0.0,
            "edge_whole_gray_diff": 0.0,
        }

    areas: list[float] = []
    vertex_counts: list[float] = []
    curviness_vals: list[float] = []

    total_area = 0.0
    total_text_px = 0.0
    total_image_px = 0.0

    # Edge statistics
    total_edge_px = 0.0
    total_edge_text_px = 0.0
    total_edge_image_px = 0.0
    frags_with_text_cut = 0
    frags_with_image_cut = 0
    valid_frags = 0

    # Brightness sums
    whole_gray_sum = 0.0
    whole_gray_sq_sum = 0.0
    edge_gray_sum = 0.0
    edge_gray_sq_sum = 0.0

    border_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for frag in fragments:
        mask = frag.data[:, :, -1] > 127
        area = float(np.count_nonzero(mask))
        areas.append(area)

        if area <= 0:
            continue

        valid_frags += 1
        n_vertices, curviness = _fragment_contour_metrics(mask)
        vertex_counts.append(float(n_vertices))
        curviness_vals.append(curviness)

        gray_u8 = frag.data[:, :, 0]
        gray = gray_u8.astype(np.float64)

        # Text and images inside the fragments
        text_mask, image_mask = _classify_content_masks(gray_u8, mask)
        total_area += area
        total_text_px += float(np.count_nonzero(text_mask))
        total_image_px += float(np.count_nonzero(image_mask))

        # Fragment edge (4px)
        eroded = cv2.erode(mask.astype(np.uint8), border_kernel) > 0
        border_band = mask & (~eroded)
        if not np.any(border_band):
            border_band = mask

        edge_px = float(np.count_nonzero(border_band))
        edge_text_px = float(np.count_nonzero(border_band & text_mask))
        edge_image_px = float(np.count_nonzero(border_band & image_mask))

        total_edge_px += edge_px
        total_edge_text_px += edge_text_px
        total_edge_image_px += edge_image_px

        if edge_text_px >= 5:
            frags_with_text_cut += 1
        if edge_image_px >= 10:
            frags_with_image_cut += 1

        # Edge and fragment brightness
        w_gray = gray[mask]
        whole_gray_sum += float(w_gray.sum())
        whole_gray_sq_sum += float(np.square(w_gray).sum())

        e_gray = gray[border_band]
        edge_gray_sum += float(e_gray.sum())
        edge_gray_sq_sum += float(np.square(e_gray).sum())

    areas_arr = np.array(areas, dtype=np.float64)
    area_mean = float(np.mean(areas_arr))
    area_std = float(np.std(areas_arr))
    area_min = float(np.min(areas_arr))
    area_max = float(np.max(areas_arr))

    if vertex_counts:
        verts_arr = np.array(vertex_counts, dtype=np.float64)
        vertices_mean = float(np.mean(verts_arr))
        vertices_std = float(np.std(verts_arr))
        vertices_min = float(np.min(verts_arr))
        vertices_max = float(np.max(verts_arr))

        curv_arr = np.array(curviness_vals, dtype=np.float64)
        curviness_mean = float(np.mean(curv_arr))
        curviness_max = float(np.max(curv_arr))
    else:
        vertices_mean = vertices_std = vertices_min = vertices_max = 0.0
        curviness_mean = curviness_max = 0.0

    text_ratio = (total_text_px / total_area) if total_area > 0 else 0.0
    image_ratio = (total_image_px / total_area) if total_area > 0 else 0.0

    cut_text_ratio = (total_edge_text_px / total_edge_px) if total_edge_px > 0 else 0.0
    cut_image_ratio = (total_edge_image_px / total_edge_px) if total_edge_px > 0 else 0.0

    if total_area > 0:
        whole_gray_mean = whole_gray_sum / total_area
        whole_gray_std = float(np.sqrt(max(0.0, (whole_gray_sq_sum / total_area) - whole_gray_mean**2)))
    else:
        whole_gray_mean = whole_gray_std = 0.0

    if total_edge_px > 0:
        edge_gray_mean = edge_gray_sum / total_edge_px
        edge_gray_std = float(np.sqrt(max(0.0, (edge_gray_sq_sum / total_edge_px) - edge_gray_mean**2)))
    else:
        edge_gray_mean = edge_gray_std = 0.0

    rect_layout = _classify_rectangular_layout(fragments)

    return {
        "n_frag": n_frag,
        "shape": shape,
        "rect_layout": rect_layout,
        "area_mean": area_mean,
        "area_std": area_std,
        "area_min": area_min,
        "area_max": area_max,
        "vertices_mean": vertices_mean,
        "vertices_std": vertices_std,
        "vertices_min": vertices_min,
        "vertices_max": vertices_max,
        "curviness_mean": curviness_mean,
        "curviness_max": curviness_max,
        "text_ratio": text_ratio,
        "image_ratio": image_ratio,
        "content_ratio": text_ratio + image_ratio,
        "cut_text_ratio": cut_text_ratio,
        "cut_image_ratio": cut_image_ratio,
        "cut_content_ratio": cut_text_ratio + cut_image_ratio,
        "frags_with_text_cut_ratio": (frags_with_text_cut / valid_frags) if valid_frags > 0 else 0.0,
        "frags_with_image_cut_ratio": (frags_with_image_cut / valid_frags) if valid_frags > 0 else 0.0,
        "whole_gray_mean": whole_gray_mean,
        "whole_gray_std": whole_gray_std,
        "edge_gray_mean": edge_gray_mean,
        "edge_gray_std": edge_gray_std,
        "edge_whole_gray_diff": abs(edge_gray_mean - whole_gray_mean),
    }


def _fragment_contour_metrics(
    mask: np.ndarray,
    min_rect_fill: float = 0.92,
    poly_eps_factor: float = 0.008,
    coarse_eps_factor: float = 0.025,
) -> tuple[int, float]:
    """
    Returns `(num_vertices, curviness)` for the largest external contour in `mask`.
    - `num_vertices`: 4 for rectangular pieces, otherwise vertex count after Douglas-Peucker simplification.
    - `curviness`: relative area deviation between the true contour and a coarse chord polygon.
    """
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0, 0.0

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    if area <= 0.0 or perimeter <= 0.0:
        return 0, 0.0

    approx_coarse = cv2.approxPolyDP(contour, epsilon=coarse_eps_factor * perimeter, closed=True)
    coarse_area = float(cv2.contourArea(approx_coarse))
    curviness = abs(area - coarse_area) / area

    _, (w, h), _ = cv2.minAreaRect(contour)
    if w > 0.0 and h > 0.0 and (area / (w * h)) >= min_rect_fill:
        return 4, curviness

    approx_fine = cv2.approxPolyDP(contour, epsilon=poly_eps_factor * perimeter, closed=True)
    return int(len(approx_fine)), curviness


def _classify_content_masks(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns boolean masks `(text_mask, image_mask)` for dark foreground pixels inside `mask`.
    """
    text_mask = np.zeros(mask.shape, dtype=bool)
    image_mask = np.zeros(mask.shape, dtype=bool)

    fg_vals = gray[mask]
    if fg_vals.size == 0:
        return text_mask, image_mask

    paper_level = float(np.percentile(fg_vals, 85))
    dark_mask = (mask & (gray < max(paper_level - 35.0, 40.0))).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)

    for label_id in range(1, num_labels):
        comp_area = int(stats[label_id, cv2.CC_STAT_AREA])
        if comp_area < 4:
            continue

        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        fill_ratio = comp_area / max(w * h, 1)
        max_dim = max(w, h)
        min_dim = min(w, h)

        comp_pixels = labels == label_id
        is_text = max_dim <= 110 and min_dim <= 55 and fill_ratio < 0.75

        if is_text:
            text_mask[comp_pixels] = True
        else:
            image_mask[comp_pixels] = True

    return text_mask, image_mask

def format_results_table(rows: list[dict[str, Any]]) -> str:
    """Formats a list of benchmark result dicts into a clean Markdown/ASCII table."""
    if not rows:
        return "No benchmark results."

    headers = list(rows[0].keys())
    str_rows = [[str(row.get(h, "")) for h in headers] for row in rows]
    widths = [
        max(len(h), max(len(r[i]) for r in str_rows))
        for i, h in enumerate(headers)
    ]

    # Right-align numeric columns, left-align text columns
    is_numeric = [
        all(isinstance(row.get(h), (int, float)) for row in rows)
        for h in headers
    ]

    def _format_line(cells: list[str]) -> str:
        formatted = [
            cell.rjust(widths[i]) if is_numeric[i] else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return "| " + " | ".join(formatted) + " |"

    sep_cells = [
        ("-" * (widths[i] - 1) + ":") if is_numeric[i] else (":" + "-" * (widths[i] - 1))
        for i in range(len(headers))
    ]

    lines = [
        _format_line(headers),
        "| " + " | ".join(sep_cells) + " |",
        *(_format_line(r) for r in str_rows),
    ]
    return "\n".join(lines)


def save_ocr_debug(ocr_logs: list[dict[str, Any]], out_path: Path) -> None:
    if not ocr_logs:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, mode="w", encoding="utf-8") as f:
        for log in ocr_logs:
            f.write(
                f"=== {log['doc_id']} | {log['split_method']} ({log['detected_shape']}) | "
                f"{log['reconstruct']} | edit_dist={log['ocr_edit_dist']} | cer={log['ocr_cer']} ===\n"
            )
            f.write(f"[ORIG ({len(log['orig_text'])})]: {log['orig_text']}\n")
            f.write(f"[REC  ({len(log['rec_text'])})]: {log['rec_text']}\n\n")


def save_results_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Saves benchmark result rows to a CSV file (column names match dict keys)."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path.as_posix(), mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def render_benchmark_preview(image: np.ndarray, row: dict[str, Any]) -> np.ndarray:
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = image[:, :, :3].copy()
    else:
        bgr = image.copy()

    h, w = bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    line_1 = (
        f"Doc: {row['doc_id']} | Split: {row['split_method']} ({row['detected_shape']}) | "
        f"Method: {row['reconstruct']}"
    )
    line_2 = (
        f"Loc err: {row['loc_err_px']} px | Rot err: {row['rot_err_deg']} deg | "
        f"Score: {row['loc_rot_score']} | Time: {row['reconstruct_time']}s"
    )
    line_3 = f"OCR CER: {row['ocr_cer']} (dist: {row['ocr_edit_dist']})"

    lines = [line_1, line_2, line_3]

    font_scale = max(0.38, min(0.85, w / 1650.0))
    thickness = max(1, int(round(font_scale * 1.6)))
    x_pad = max(10, int(14 * font_scale))
    max_text_w = max(50, w - 2 * x_pad)

    longest_w = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    if longest_w > max_text_w:
        font_scale = max(0.3, font_scale * (max_text_w / longest_w))
        thickness = max(1, int(round(font_scale * 1.6)))
        x_pad = max(8, int(14 * font_scale))

    line_step = max(16, int(34 * font_scale))
    banner_h = line_step * 3 + max(12, int(22 * font_scale))
    y_start = max(14, int(30 * font_scale))

    canvas = cv2.copyMakeBorder(
        bgr, banner_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28)
    )

    colors = [(255, 255, 255), (130, 230, 170), (130, 200, 255)]
    for i, (line, color) in enumerate(zip(lines, colors)):
        cv2.putText(
            canvas,
            line,
            (x_pad, y_start + i * line_step),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    return canvas

def show_benchmark_viewer(previews: list[tuple[str, np.ndarray]]) -> None:
    if not previews:
        return

    win_name = "Benchmark Viewer"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 850, 1050)

    idx = 0
    total = len(previews)
    while True:
        title, img = previews[idx]
        cv2.setWindowTitle(
            win_name, f"[{idx + 1}/{total}] {title}  (Space/D: next | A/P: back | Q/ESC: close)"
        )
        cv2.imshow(win_name, img)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("a"), ord("A"), ord("p"), ord("P")):
            idx = max(0, idx - 1)
        elif key in (ord(" "), ord("d"), ord("D")):
            idx = min(total - 1, idx + 1)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    # TODO: add more documents and scenarios
    docs_dir = DATA_DIR / "full_docs"
    doc_paths = sorted(docs_dir.glob("*.tif"))[:1] # + png

    device = default_device()
    if not EDGE_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"The weights of the network are missing: {EDGE_WEIGHTS_PATH}")
    edge_model = load_edge_model(EDGE_WEIGHTS_PATH, device)

    ALL_SHAPES = {Shape.STRIPS, Shape.RECTANGLES, Shape.POLYGONS, Shape.CURVES}

    SHOW_PREVIEW = True

    splitting_scenarios = [
        # {
        #     "splitting_method": SplittingMethod.EVEN_VERTICAL,
        #     "splitting_params": {"strips_vertical_n": 8},
        #     "rotation_option": RotationOption.NO_ROTATION.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.EVEN_HORIZONTAL,
        #     "splitting_params": {"strips_horizontal_n": 5},
        #     "rotation_option": RotationOption.NO_ROTATION.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.EVEN_RECTANGLES,
        #     "splitting_params": {"strips_vertical_n": 4, "strips_horizontal_n": 3},
        #     "rotation_option": RotationOption.ROTATION_90DEG.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.RANDOM_RECTANGLES,
        #     "splitting_params": {"strips_vertical_n": 2, "strips_horizontal_n": 3},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.SEGMENTED_STRIPS,
        #     "splitting_params": {"strips_vertical_n": 2, "strips_horizontal_n": 3},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.VORONOI_POLYGONS,
        #     "splitting_params": {"points_n": 10},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
        {
            "splitting_method": SplittingMethod.VORONOI_POLYGONS,
            "splitting_params": {"points_n": 5},
            "rotation_option": RotationOption.ROTATION_RANDOM.value,
        },
        # {
        #     "splitting_method": SplittingMethod.BEZIER_CURVES,
        #     "splitting_params": {"lines_n": 3, "points_k": 2},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.BEZIER_CURVES,
        #     "splitting_params": {"lines_n": 2, "points_k": 1},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
    ]

    reconstruct_scenarios = [
        # {
        #     "reconstruct_name": "Pairwise MGC+ATSP",
        #     "supported_shapes": {Shape.STRIPS},
        #     "reconstruct_fn": run_pairwise,
        #     "reconstruct_params": {"matching_algorithm": "atsp", 
        #                             "scoring_function": "mahalanobis gradient compatibility", 
        #                             "use_anchor": False,
        #                             "blank_edge_protection": True,
        #                             "ratio_normalization": False,
        #                             "use_best_buddies": False,}
        # },
        # {
        #     "reconstruct_name": "Pairwise compare_edge_pixels+greedy_recursive",
        #     "supported_shapes": {Shape.STRIPS},
        #     "reconstruct_fn": run_pairwise,
        #     "reconstruct_params": {"matching_algorithm": "greedy recursive", 
        #                             "scoring_function": "compare edge pixels", 
        #                             "blur_fraction": 0.5,
        #                             "scoring_norm": "L1",
        #                             "blank_edge_protection": True,
        #                             "ratio_normalization": False,
        #                             "use_best_buddies": False,}
        # },
        # {
        #     "reconstruct_name": "Neural Network",
        #     "supported_shapes": {Shape.STRIPS, Shape.RECTANGLES, Shape.GRID, Shape.SEGMENTS},
        #     "reconstruct_fn": run_rectangles,
        #     "reconstruct_params": {"model": edge_model}
        # },
        # {
        #     "reconstruct_name": "Partial EMD (default)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {
        #         "cut_mode": "auto",
        #         "seeds_per_pair": 24,
        #         "eps_ratio": 0.028,
        #         "min_common_len": 25.0,
        #         "allow_blank_borders": False,
        #         "force_attach_orphans": True,
        #     },
        # },
        # {
        #     "reconstruct_name": "Partial EMD (fast)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {
        #         "cut_mode": "auto",
        #         "seeds_per_pair": 8,
        #         "eps_ratio": 0.028,
        #         "min_common_len": 25.0,
        #         "allow_blank_borders": False,
        #         "force_attach_orphans": True,
        #     },
        # },
        # {
        #     "reconstruct_name": "Partial EMD (high tolerance)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {
        #         "cut_mode": "auto",
        #         "seeds_per_pair": 36,
        #         "eps_ratio": 0.045,
        #         "min_common_len": 20.0,
        #         "allow_blank_borders": False,
        #         "force_attach_orphans": True,
        #     },
        # },
        # {
        #     "reconstruct_name": "Partial EMD (strict + blank borders)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {
        #         "cut_mode": "auto",
        #         "seeds_per_pair": 24,
        #         "eps_ratio": 0.018,
        #         "min_common_len": 35.0,
        #         "allow_blank_borders": True,
        #         "force_attach_orphans": True,
        #     },
        # },
        # {
        #     "reconstruct_name": "Partial EMD (straight only)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {
        #         "cut_mode": "straight",
        #         "seeds_per_pair": 24,
        #         "eps_ratio": 0.028,
        #         "min_common_len": 25.0,
        #         "allow_blank_borders": False,
        #         "force_attach_orphans": True,
        #     },
        # },
        # {
        #     "reconstruct_name": "Partial EMD (curved only)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {
        #         "cut_mode": "curved",
        #         "seeds_per_pair": 24,
        #         "eps_ratio": 0.028,
        #         "min_common_len": 25.0,
        #         "allow_blank_borders": False,
        #         "force_attach_orphans": True,
        #     },
        # },
        # {
        #     "reconstruct_name": "Evolutionary GA (default)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_evolution_cluster,
        #     "reconstruct_params": {
        #         "funkhouser": False,
        #         "generations": 300,
        #         "pop_size": 150,
        #         "scale_factor": 4.0,
        #         "step_px": 16,
        #         "min_edge_len": 50.0,
        #         "crossover_prob": 0.8,
        #         "mutation_prob": 0.25,
        #         "k": 3,
        #         "max_jaccard": 0.85,
        #         "epsilon": 0.012,
        #         "w_overlap": 1200.0,
        #         "w_out": 2500.0,
        #         "w_compact": 2.5,
        #         "w_edge_len": 60.0,
        #         "w_color_diff": 1.5,
        #         "w_cycle": 6000.0,
        #         "w_ink_match": 300.0,
        #     },
        # },
        # {
        #     "reconstruct_name": "Evolutionary GA (Funkhouser pre-matching)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_evolution_cluster,
        #     "reconstruct_params": {
        #         "funkhouser": True,
        #         "top_k": 5,
        #         "generations": 300,
        #         "pop_size": 150,
        #         "scale_factor": 4.0,
        #         "step_px": 16,
        #         "min_edge_len": 50.0,
        #         "crossover_prob": 0.8,
        #         "mutation_prob": 0.25,
        #         "k": 3,
        #         "max_jaccard": 0.85,
        #         "epsilon": 0.012,
        #         "w_overlap": 1200.0,
        #         "w_out": 2500.0,
        #         "w_compact": 2.5,
        #         "w_edge_len": 60.0,
        #         "w_color_diff": 1.5,
        #         "w_cycle": 6000.0,
        #         "w_ink_match": 300.0,
        #     },
        # },
        # {
        #     "reconstruct_name": "Evolutionary GA (Fast)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_evolution_cluster,
        #     "reconstruct_params": {
        #         "funkhouser": True,
        #         "top_k": 4,
        #         "generations": 150,
        #         "pop_size": 80,
        #         "scale_factor": 5.0,
        #         "step_px": 24,
        #         "min_edge_len": 50.0,
        #         "crossover_prob": 0.85,
        #         "mutation_prob": 0.3,
        #         "k": 3,
        #         "max_jaccard": 0.85,
        #         "epsilon": 0.015,
        #         "w_overlap": 1500.0,
        #         "w_out": 3000.0,
        #         "w_compact": 3.0,
        #         "w_edge_len": 75.0,
        #         "w_color_diff": 1.5,
        #         "w_cycle": 6000.0,
        #         "w_ink_match": 350.0,
        #     },
        # },
        # {
        #     "reconstruct_name": "Evolutionary GA (high precision)",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_evolution_cluster,
        #     "reconstruct_params": {
        #         "funkhouser": False,
        #         "generations": 450,
        #         "pop_size": 220,
        #         "scale_factor": 2.5,
        #         "step_px": 10,
        #         "min_edge_len": 25.0,
        #         "crossover_prob": 0.8,
        #         "mutation_prob": 0.25,
        #         "k": 3,
        #         "max_jaccard": 0.80,
        #         "epsilon": 0.008,
        #         "w_overlap": 600.0,
        #         "w_out": 1200.0,
        #         "w_compact": 1.5,
        #         "w_edge_len": 45.0,
        #         "w_color_diff": 1.2,
        #         "w_cycle": 6500.0,
        #         "w_ink_match": 250.0,
        #     },
        # },
        {
            "reconstruct_name": "Evolutionary GA (text & compactness focused)",
            "supported_shapes": ALL_SHAPES,
            "reconstruct_fn": run_evolution_cluster,
            "reconstruct_params": {
                "funkhouser": True,
                "top_k": 6,
                "generations": 350,
                "pop_size": 160,
                "scale_factor": 3.5,
                "step_px": 14,
                "min_edge_len": 40.0,
                "crossover_prob": 0.75,
                "mutation_prob": 0.35,
                "k": 4,
                "max_jaccard": 0.75,
                "epsilon": 0.012,
                "w_overlap": 1400.0,
                "w_out": 2800.0,
                "w_compact": 4.5,
                "w_edge_len": 50.0,
                "w_color_diff": 2.0,
                "w_cycle": 8000.0,
                "w_ink_match": 550.0,
            },
        },
    ]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RESULTS_DIR / f"benchmark_{timestamp}"
    images_out_dir = run_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    ocr_logs: list[dict[str, Any]] = []
    result_previews: list[tuple[str, np.ndarray]] = []

    for doc_path in doc_paths:
        for split_cfg in splitting_scenarios:
            case = prepare_benchmark_case(
                image_path=doc_path,
                splitting_method=split_cfg["splitting_method"],
                splitting_params=split_cfg["splitting_params"],
                extraction_method=ExtractionMethod.FLOOD_FILL,
                edge_pixel_option=EdgePixelAttributionOption.DISAPPEAR.value,
                rotation_option=split_cfg["rotation_option"],
                seed=42,
            )

            for rec_cfg in reconstruct_scenarios:
                if case.detected_shape not in rec_cfg["supported_shapes"]:
                    continue

                try:
                    row, result_image, ocr_debug = evaluate_reconstruction(
                        case=case,
                        reconstruct_name=rec_cfg["reconstruct_name"],
                        reconstruct_fn=rec_cfg["reconstruct_fn"],
                        reconstruct_params=rec_cfg["reconstruct_params"],
                    )
                    results.append(row)
                    ocr_logs.append(ocr_debug)

                    preview_img = render_benchmark_preview(result_image, row)
                    title = f"{doc_path.stem} | {case.splitting_method.value} | {rec_cfg['reconstruct_name']}"
                    result_previews.append((title, preview_img))

                    safe_rec = rec_cfg["reconstruct_name"].replace(" ", "_").replace("+", "_")
                    out_img_name = f"{doc_path.stem}__{case.splitting_method.name}__{safe_rec}.png"
                    cv2.imwrite(str(images_out_dir / out_img_name), result_image)
                except Exception as exc:
                    print(f"  [ERROR] {rec_cfg['reconstruct_name']}: {exc}")

    print("\n" + format_results_table(results))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # save_ocr_debug(ocr_logs, run_dir / f"ocr_debug_{timestamp}.txt")
    save_results_csv(results, run_dir / f"benchmark_results_{timestamp}.csv")

    if SHOW_PREVIEW:
        show_benchmark_viewer(result_previews)