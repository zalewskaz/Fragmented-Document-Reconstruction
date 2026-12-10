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
from reconstruction_algorithms.auto import Shape, get_shape
from scipy.spatial import cKDTree

ContactPair = tuple[tuple[int, int], tuple[int, int]]

_OCR_ENGINE: RapidOCR | None = None
_ORIG_OCR_CACHE: dict[Path, str] = {}

def _extract_rect_contour_with_sides(
    frag: ImageFragment,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zwraca punkty konturu (N, 2) oraz przypisane im numery boków (0..3)
    wyznaczone na podstawie 4 narożników minimalnego prostokąta otaczającego.
    """
    mask = (frag.data[:, :, 3] > 127).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.int32)

    contour = max(contours, key=cv2.contourArea)
    pts = contour[:, 0, :].astype(np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.int32)

    rect = cv2.minAreaRect(contour)
    corners = cv2.boxPoints(rect).astype(np.float64)  # (4, 2)

    tree = cKDTree(pts)
    _, vertex_indices = tree.query(corners)
    sorted_v_idx = np.sort(vertex_indices)

    side_ids = np.zeros(n_pts, dtype=np.int32)
    for side_idx in range(4):
        start = sorted_v_idx[side_idx]
        end = sorted_v_idx[(side_idx + 1) % 4]
        if start <= end:
            side_ids[start:end] = side_idx
        else:
            side_ids[start:] = side_idx
            side_ids[:end] = side_idx

    return pts, side_ids


def _image_patch_mae_at_angle(
    orig_frag: ImageFragment,
    orig_center: np.ndarray,
    rec_frag: ImageFragment,
    rec_center: np.ndarray,
    deg: float,
) -> float:
    """
    Obraca obraz fragmentu `rec_frag` o `deg` stopni (CCW) wokół środka jego maski,
    nakłada na środek `orig_frag` i liczy średni błąd bezwzględny pikseli BGR.
    """
    orig_h, orig_w = orig_frag.data.shape[:2]
    cx_rec, cy_rec = float(rec_center[0]), float(rec_center[1])
    cx_orig, cy_orig = float(orig_center[0]), float(orig_center[1])

    M = cv2.getRotationMatrix2D((cx_rec, cy_rec), deg, 1.0)
    M[0, 2] += cx_orig - cx_rec
    M[1, 2] += cy_orig - cy_rec

    warped = cv2.warpAffine(
        rec_frag.data,
        M,
        (orig_w, orig_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    valid = (orig_frag.data[:, :, 3] > 127) & (warped[:, :, 3] > 127)
    if np.count_nonzero(valid) == 0:
        return float("inf")

    orig_bgr = orig_frag.data[:, :, :3][valid].astype(np.float32)
    rec_bgr = warped[:, :, :3][valid].astype(np.float32)
    return float(np.mean(np.abs(orig_bgr - rec_bgr)))


def _transfer_side_ids_to_reconstructed(
    orig_frag: ImageFragment,
    orig_pts: np.ndarray,
    orig_side_ids: np.ndarray,
    rec_frag: ImageFragment,
    rec_pts: np.ndarray,
) -> np.ndarray:
    if len(orig_pts) == 0 or len(rec_pts) == 0:
        return np.empty((len(rec_pts),), dtype=np.int32)

    orig_center = np.mean(orig_pts, axis=0)
    rec_center = np.mean(rec_pts, axis=0)

    orig_centered = orig_pts - orig_center
    rec_centered = rec_pts - rec_center
    orig_tree = cKDTree(orig_centered)

    def _eval_contour_angle(deg: float) -> tuple[float, np.ndarray]:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.column_stack((
            c * rec_centered[:, 0] + s * rec_centered[:, 1],
            -s * rec_centered[:, 0] + c * rec_centered[:, 1],
        ))
        dists, indices = orig_tree.query(rot)
        return float(np.mean(dists)), indices

    best_contour_deg = 0.0
    min_contour_dist = float("inf")
    for deg in range(0, 360, 3):
        dist, _ = _eval_contour_angle(float(deg))
        if dist < min_contour_dist:
            min_contour_dist, best_contour_deg = dist, float(deg)

    for step in range(-6, 7):
        deg = (best_contour_deg + 0.5 * step) % 360.0
        dist, _ = _eval_contour_angle(deg)
        if dist < min_contour_dist:
            min_contour_dist, best_contour_deg = dist, deg

    best_pixel_mae = float("inf")
    best_indices = np.zeros(len(rec_pts), dtype=np.int64)

    for k in range(4):
        cand_deg = (best_contour_deg + k * 90.0) % 360.0
        c_dist, indices = _eval_contour_angle(cand_deg)

        if c_dist > min_contour_dist * 1.35 + 1.5:
            continue

        pixel_mae = _image_patch_mae_at_angle(
            orig_frag, orig_center, rec_frag, rec_center, cand_deg
        )
        if pixel_mae < best_pixel_mae:
            best_pixel_mae = pixel_mae
            best_indices = indices

    return orig_side_ids[best_indices]

def _local_points_to_canvas(frag: ImageFragment, local_xy: np.ndarray) -> np.ndarray:
    if len(local_xy) == 0:
        return local_xy
    h, w = frag.data.shape[:2]
    cx, cy = _fragment_center(frag)
    dx = local_xy[:, 0] - 0.5 * w
    dy = local_xy[:, 1] - 0.5 * h

    rad = math.radians(frag.rotation)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    canvas_x = cx + cos_a * dx + sin_a * dy
    canvas_y = cy - sin_a * dx + cos_a * dy
    return np.column_stack((canvas_x, canvas_y))


def _detect_contacts_on_canvas(
    fragments: list[ImageFragment],
    canvas_contours: list[np.ndarray],
    side_id_lists: list[np.ndarray],
    contact_tol_px: float = 6.0,
    min_contact_px: int = 8,
) -> set[ContactPair]:
    n = len(fragments)
    bboxes: list[tuple[float, float, float, float] | None] = []
    trees: list[cKDTree | None] = []

    for pts in canvas_contours:
        if len(pts) == 0:
            bboxes.append(None)
            trees.append(None)
        else:
            min_xy = np.min(pts, axis=0) - contact_tol_px
            max_xy = np.max(pts, axis=0) + contact_tol_px
            bboxes.append((float(min_xy[0]), float(min_xy[1]), float(max_xy[0]), float(max_xy[1])))
            trees.append(cKDTree(pts))

    contacts: set[ContactPair] = set()

    for i in range(n):
        if bboxes[i] is None:
            continue
        ax1, ay1, ax2, ay2 = bboxes[i]
        pts_i = canvas_contours[i]
        sides_i = side_id_lists[i]

        for j in range(i + 1, n):
            if bboxes[j] is None or trees[j] is None:
                continue
            bx1, by1, bx2, by2 = bboxes[j]
            if ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1:
                continue

            dists, nn_idx = trees[j].query(pts_i, distance_upper_bound=contact_tol_px)
            valid = np.isfinite(dists)
            if np.count_nonzero(valid) < min_contact_px:
                continue

            sides_j = side_id_lists[j]
            pair_counts: dict[tuple[int, int], int] = {}
            for s_a, s_b in zip(sides_i[valid], sides_j[nn_idx[valid]]):
                key = (int(s_a), int(s_b))
                pair_counts[key] = pair_counts.get(key, 0) + 1

            for (side_a, side_b), count in pair_counts.items():
                len_a = int(np.count_nonzero(sides_i == side_a))
                len_b = int(np.count_nonzero(sides_j == side_b))
                required_px = min(min_contact_px, max(3, int(0.25 * min(len_a, len_b))))

                if count >= required_px:
                    contacts.add(((i, side_a), (j, side_b)))

    return contacts

def format_contact_pair(pair: ContactPair) -> str:
    (f1, s1), (f2, s2) = pair
    return f"frag {f1} (side {s1}) <-> frag {f2} (side {s2})"


def edge_contact_metrics(
    original_fragments: list[ImageFragment],
    reconstructed_fragments: list[ImageFragment],
    contact_tol_px: float = 6.0,
    min_contact_px: int = 8,
) -> dict[str, Any]:
    matched_pairs = pair_fragments_one_to_one(original_fragments, reconstructed_fragments)
    if len(matched_pairs) < 2:
        return {
            "gt_contacts": 0,
            "pred_contacts": 0,
            "correct_contacts": 0,
            "wrong_contacts": 0,
            "missed_contacts": 0,
            "contact_precision": 0.0,
            "contact_recall": 0.0,
            "contact_f1": 0.0,
            "correct_pairs": [],
            "wrong_pairs": [],
            "missed_pairs": [],
        }

    orig_id_to_idx = {id(f): idx for idx, f in enumerate(original_fragments)}
    matched_pairs.sort(key=lambda pair: orig_id_to_idx[id(pair[0])])

    orig_ordered = [p[0] for p in matched_pairs]
    rec_ordered = [p[1] for p in matched_pairs]

    orig_canvas_contours: list[np.ndarray] = []
    rec_canvas_contours: list[np.ndarray] = []
    orig_sides_all: list[np.ndarray] = []
    rec_sides_all: list[np.ndarray] = []

    for orig_frag, rec_frag in zip(orig_ordered, rec_ordered):
        orig_local_pts, orig_sides = _extract_rect_contour_with_sides(orig_frag)
        rec_local_pts, _ = _extract_rect_contour_with_sides(rec_frag)
        rec_sides = _transfer_side_ids_to_reconstructed(
            orig_frag, orig_local_pts, orig_sides, rec_frag, rec_local_pts
        )

        orig_canvas_contours.append(_local_points_to_canvas(orig_frag, orig_local_pts))
        rec_canvas_contours.append(_local_points_to_canvas(rec_frag, rec_local_pts))
        orig_sides_all.append(orig_sides)
        rec_sides_all.append(rec_sides)

    gt_set = _detect_contacts_on_canvas(
        orig_ordered, orig_canvas_contours, orig_sides_all, contact_tol_px, min_contact_px
    )
    pred_set = _detect_contacts_on_canvas(
        rec_ordered, rec_canvas_contours, rec_sides_all, contact_tol_px, min_contact_px
    )

    correct_set = gt_set & pred_set
    wrong_set = pred_set - gt_set
    missed_set = gt_set - pred_set

    tp = len(correct_set)
    fp = len(wrong_set)
    fn = len(missed_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gt_set) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 1.0

    return {
        "gt_contacts": len(gt_set),
        "pred_contacts": len(pred_set),
        "correct_contacts": tp,
        "wrong_contacts": fp,
        "missed_contacts": fn,
        "contact_precision": precision,
        "contact_recall": recall,
        "contact_f1": f1,
        "correct_pairs": [format_contact_pair(p) for p in sorted(correct_set)],
        "wrong_pairs": [format_contact_pair(p) for p in sorted(wrong_set)],
        "missed_pairs": [format_contact_pair(p) for p in sorted(missed_set)],
    }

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
    hu = cv2.HuMoments(moments).ravel()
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

    for orig_frag, rec_frag in pairs:
        cx1, cy1 = _fragment_center(orig_frag)
        cx2, cy2 = _fragment_center(rec_frag)
        loc_err = math.hypot(cx1 - cx2, cy1 - cy2)

        # Cap per-fragment position error so a single misplaced outlier doesn't dominate the mean
        if max_loc_error is not None:
            loc_err = min(loc_err, max_loc_error)

        rot_err = abs((orig_frag.rotation - rec_frag.rotation + 180.0) % 360.0 - 180.0)

        total_loc_err += loc_err
        total_rot_err += rot_err
        total_combined += w_loc * loc_err + w_rot * rot_err

    n = len(pairs)
    return {
        "loc_err_px": total_loc_err / n,
        "rot_err_deg": total_rot_err / n,
        "loc_rot_score": total_combined / n,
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
                # Prevents low-confidence lines from being silently dropped (default is 0.5)
                "Global.text_score": 0.2,
                # Detection resolution & thresholds
                "Det.limit_side_len": 1600,
                "Det.box_thresh": 0.3,
                "Det.thresh": 0.25,
                # Slightly expands detected boxes so tall/faint letters aren't clipped
                "Det.unclip_ratio": 1.8,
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

    use_contacts = reconstruct_fn in (run_pairwise, run_rectangles)
    if use_contacts:
        contact_metrics = edge_contact_metrics(
            case.original_fragments,
            reconstructed_fragments,
            contact_tol_px=6.0,
            min_contact_px=8,
        )
    else:
        contact_metrics = None

    n_orig = len(case.original_fragments)
    n_ext = len(case.extracted_fragments)
    frag_ratio = (n_ext / n_orig) if n_orig > 0 else 0.0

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
        "gt_contacts": contact_metrics["gt_contacts"] if contact_metrics else "-",
        "ok_contacts": contact_metrics["correct_contacts"] if contact_metrics else "-",
        "bad_contacts": contact_metrics["wrong_contacts"] if contact_metrics else "-",
        "contact_prec": round(contact_metrics["contact_precision"], 3) if contact_metrics else "-",
        "contact_rec": round(contact_metrics["contact_recall"], 3) if contact_metrics else "-",
        "contact_f1": round(contact_metrics["contact_f1"], 3) if contact_metrics else "-",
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
    font_scale = max(0.5, min(1.15, w / 1150.0))
    thickness = max(1, int(round(font_scale * 1.8)))
    line_step = int(32 * font_scale)
    banner_h = line_step * 3 + int(24 * font_scale)

    canvas = cv2.copyMakeBorder(
        bgr, banner_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28)
    )

    line_1 = (
        f"Doc: {row['doc_id']} | Split: {row['split_method']} ({row['detected_shape']}) | "
        f"Method: {row['reconstruct']}"
    )
    line_2 = (
        f"Loc err: {row['loc_err_px']} px | Rot err: {row['rot_err_deg']} deg | "
        f"Score: {row['loc_rot_score']} | Time: {row['reconstruct_time']}s"
    )
    line_3 = f"OCR CER: {row['ocr_cer']} (dist: {row['ocr_edit_dist']})"
    if row["gt_contacts"] != "-":
        line_3 += (
            f" | Contacts: {row['ok_contacts']}/{row['gt_contacts']} "
            f"(precission: {row['contact_prec']}, F1: {row['contact_f1']})"
        )

    x_pad = int(16 * font_scale)
    y_start = int(28 * font_scale)
    cv2.putText(canvas, line_1, (x_pad, y_start), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(canvas, line_2, (x_pad, y_start + line_step), font, font_scale, (130, 230, 170), thickness, cv2.LINE_AA)
    cv2.putText(canvas, line_3, (x_pad, y_start + 2 * line_step), font, font_scale, (130, 200, 255), thickness, cv2.LINE_AA)

    return canvas


def show_benchmark_viewer(previews: list[tuple[str, np.ndarray]]) -> None:
    if not previews:
        return

    win_name = "Benchmark Viewer"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 850, 1050)

    idx = 0
    total = len(previews)
    while 0 <= idx < total:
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
        else:
            idx += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    # TODO: add more documents and scenarios
    docs_dir = DATA_DIR / "full_docs"
    doc_paths = sorted(docs_dir.glob("*.tif"))[:5] # + png

    device = default_device()
    if not EDGE_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"The weights of the network are missing: {EDGE_WEIGHTS_PATH}")
    edge_model = load_edge_model(EDGE_WEIGHTS_PATH, device)

    ALL_SHAPES = {Shape.STRIPS, Shape.RECTANGLES, Shape.POLYGONS, Shape.CURVES}

    SHOW_PREVIEW = True

    splitting_scenarios = [
        {
            "splitting_method": SplittingMethod.EVEN_VERTICAL,
            "splitting_params": {"strips_vertical_n": 7},
            "rotation_option": RotationOption.NO_ROTATION.value,
        },
        # {
        #     "splitting_method": SplittingMethod.EVEN_RECTANGLES,
        #     "splitting_params": {"strips_vertical_n": 3, "strips_horizontal_n": 3},
        #     "rotation_option": RotationOption.ROTATION_90DEG.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.VORONOI_POLYGONS,
        #     "splitting_params": {"points_n": 10},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
        # {
        #     "splitting_method": SplittingMethod.BEZIER_CURVES,
        #     "splitting_params": {"lines_n": 3, "points_k": 2},
        #     "rotation_option": RotationOption.ROTATION_RANDOM.value,
        # },
    ]

    reconstruct_scenarios = [
        {
            "reconstruct_name": "Pairwise MGC+ATSP",
            "supported_shapes": {Shape.STRIPS},
            "reconstruct_fn": run_pairwise,
            "reconstruct_params": {"matching_algorithm": "atsp", 
                                    "scoring_function": "mahalanobis gradient compatibility", 
                                    "use_anchor": False,
                                    "blank_edge_protection": True,
                                    "ratio_normalization": False,
                                    "use_best_buddies": False,}
        },
        {
            "reconstruct_name": "Pairwise compare_edge_pixels+greedy_recursive",
            "supported_shapes": {Shape.STRIPS},
            "reconstruct_fn": run_pairwise,
            "reconstruct_params": {"matching_algorithm": "greedy recursive", 
                                    "scoring_function": "compare edge pixels", 
                                    "blur_fraction": 0.5,
                                    "scoring_norm": "L1",
                                    "blank_edge_protection": True,
                                    "ratio_normalization": False,
                                    "use_best_buddies": False,}
        },
        {
            "reconstruct_name": "Neural Network",
            "supported_shapes": {Shape.STRIPS, Shape.RECTANGLES},
            "reconstruct_fn": run_rectangles,
            "reconstruct_params": {"model": edge_model}
        },
        # {
        #     "reconstruct_name": "Partial EMD",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_emd,
        #     "reconstruct_params": {"cut_mode": "auto"},
        # },
        # {
        #     "reconstruct_name": "Evolutionary GA",
        #     "supported_shapes": ALL_SHAPES,
        #     "reconstruct_fn": run_evolution_cluster,
        #     "reconstruct_params": {"generations": 300, 
        #                            "pop_size": 150},
        # },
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

            print(
                f"[{doc_path.stem}] Split: {case.splitting_method.value} -> "
                f"Detected shape: {case.detected_shape.value} ({len(case.extracted_fragments)} frags)"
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