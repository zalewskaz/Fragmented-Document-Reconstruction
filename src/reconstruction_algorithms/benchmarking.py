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

SIDE_TOP = 0
SIDE_RIGHT = 1
SIDE_BOTTOM = 2
SIDE_LEFT = 3
_SIDE_NAMES = {
    SIDE_TOP: "top",
    SIDE_RIGHT: "right",
    SIDE_BOTTOM: "bottom",
    SIDE_LEFT: "left",
}


def _local_points_to_canvas(frag: ImageFragment, local_xy: np.ndarray) -> np.ndarray:
    """Transforms local `frag.data` coordinates into global canvas coordinates."""
    if len(local_xy) == 0:
        return local_xy
    h, w = frag.data.shape[:2]
    cx = frag.original_x + 0.5 * w
    cy = frag.original_y + 0.5 * h
    dx = local_xy[:, 0] - 0.5 * w
    dy = local_xy[:, 1] - 0.5 * h

    rad = math.radians(frag.rotation)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    canvas_x = cx + cos_a * dx + sin_a * dy
    canvas_y = cy - sin_a * dx + cos_a * dy
    return np.column_stack((canvas_x, canvas_y))


def _straighten_fragment_patch(
    frag: ImageFragment,
) -> tuple[np.ndarray, tuple[float, float, float, float], float, float]:
    """
    Rotates `frag.data` into an upright orientation, composites opaque pixels onto white,
    and returns:
      `(tight_upright_bgr_patch, (wx0, wy0, wx1, wy1), warped_canvas_w, warped_canvas_h)`
    where `(wx0, wy0, wx1, wy1)` is the tight bounding box of opaque pixels inside
    the `(warped_canvas_w, warped_canvas_h)` rotated frame.
    """
    h, w = frag.data.shape[:2]
    alpha = frag.data[:, :, 3]
    rgb = frag.data[:, :, :3]
    composited = np.where(alpha[:, :, None] > 127, rgb, 255).astype(np.uint8)

    snapped_deg = int(round(frag.rotation / 90.0) * 90) % 360
    if abs((frag.rotation - snapped_deg + 180.0) % 360.0 - 180.0) < 0.5:
        if snapped_deg == 90:
            rot_bgr = cv2.rotate(composited, cv2.ROTATE_90_COUNTERCLOCKWISE)
            rot_alpha = cv2.rotate(alpha, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif snapped_deg == 180:
            rot_bgr = cv2.rotate(composited, cv2.ROTATE_180)
            rot_alpha = cv2.rotate(alpha, cv2.ROTATE_180)
        elif snapped_deg == 270:
            rot_bgr = cv2.rotate(composited, cv2.ROTATE_90_CLOCKWISE)
            rot_alpha = cv2.rotate(alpha, cv2.ROTATE_90_CLOCKWISE)
        else:
            rot_bgr = composited
            rot_alpha = alpha

        out_h, out_w = rot_bgr.shape[:2]
        ys, xs = np.where(rot_alpha > 127)
        if len(xs) == 0:
            return rot_bgr, (0.0, 0.0, float(out_w), float(out_h)), float(out_w), float(out_h)

        wx0, wx1 = float(xs.min()), float(xs.max() + 1)
        wy0, wy1 = float(ys.min()), float(ys.max() + 1)
        patch = rot_bgr[int(wy0):int(wy1), int(wx0):int(wx1)]
        return patch, (wx0, wy0, wx1, wy1), float(out_w), float(out_h)

    def _warp_candidate(
        angle_deg: float,
    ) -> tuple[float, np.ndarray, tuple[float, float, float, float], float, float]:
        rot_w, rot_h = _rotated_bbox_size(w, h, angle_deg)
        out_w, out_h = max(1, int(round(rot_w))), max(1, int(round(rot_h)))
        M = cv2.getRotationMatrix2D((0.5 * w, 0.5 * h), angle_deg, 1.0)
        M[0, 2] += 0.5 * out_w - 0.5 * w
        M[1, 2] += 0.5 * out_h - 0.5 * h

        warped_bgr = cv2.warpAffine(
            composited, M, (out_w, out_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
        warped_alpha = cv2.warpAffine(
            alpha, M, (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        warped_bgr = np.where(warped_alpha[:, :, None] > 127, warped_bgr, 255).astype(np.uint8)

        wys, wxs = np.where(warped_alpha > 127)
        if len(wxs) == 0:
            return 0.0, warped_bgr, (0.0, 0.0, float(out_w), float(out_h)), float(out_w), float(out_h)

        wx0, wx1 = float(wxs.min()), float(wxs.max() + 1)
        wy0, wy1 = float(wys.min()), float(wys.max() + 1)
        bbox_area = max((wx1 - wx0) * (wy1 - wy0), 1.0)
        fill_ratio = float(len(wxs)) / bbox_area
        patch = warped_bgr[int(wy0):int(wy1), int(wx0):int(wx1)]
        return fill_ratio, patch, (wx0, wy0, wx1, wy1), float(out_w), float(out_h)

    cand_pos = _warp_candidate(frag.rotation)
    cand_neg = _warp_candidate(-frag.rotation)
    best = cand_pos if cand_pos[0] >= cand_neg[0] else cand_neg
    return best[1], best[2], best[3], best[4]


def _extract_original_bbox_and_patch(
    frag: ImageFragment,
) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """
    Returns the tight unrotated document bounding box `(x0, y0, x1, y1)` and
    upright BGR crop for a ground-truth fragment in `original_fragments`.
    In `original_fragments`, `(frag.original_x, frag.original_y)` is the unrotated
    top-left position in the original document while `frag.data` is pre-rotated.
    """
    patch, (wx0, wy0, wx1, wy1), _, _ = _straighten_fragment_patch(frag)
    upright_w = wx1 - wx0
    upright_h = wy1 - wy0
    x0 = float(frag.original_x)
    y0 = float(frag.original_y)
    return (x0, y0, x0 + upright_w, y0 + upright_h), patch


def _extract_reconstructed_bbox_and_patch(
    frag: ImageFragment,
) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """
    Returns the tight axis-aligned canvas bounding box `(x0, y0, x1, y1)` and
    upright BGR crop for a fragment in `reconstructed_fragments`.
    """
    cx, cy = _fragment_center(frag)
    patch, (wx0, wy0, wx1, wy1), out_w, out_h = _straighten_fragment_patch(frag)
    x0 = cx - 0.5 * out_w + wx0
    y0 = cy - 0.5 * out_h + wy0
    x1 = cx - 0.5 * out_w + wx1
    y1 = cy - 0.5 * out_h + wy1
    return (x0, y0, x1, y1), patch


def _rotate_patch_ccw_90(patch: np.ndarray, k: int) -> np.ndarray:
    """Rotates an image patch counter-clockwise by `k * 90` degrees (`k` in 0..3)."""
    k = k % 4
    if k == 1:
        return cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if k == 2:
        return cv2.rotate(patch, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    return patch


def _patch_similarity_error(orig_patch: np.ndarray, rec_patch: np.ndarray, k: int) -> float:
    """
    Computes visual mismatch between `orig_patch` rotated by `k * 90` deg CCW and `rec_patch`
    using blurred grayscale MAE combined with horizontal/vertical ink projection profiles.
    """
    rot_orig = _rotate_patch_ccw_90(orig_patch, k)
    rec_h, rec_w = rec_patch.shape[:2]
    if rec_h == 0 or rec_w == 0:
        return float("inf")

    resized_orig = cv2.resize(rot_orig, (rec_w, rec_h), interpolation=cv2.INTER_AREA)
    gray_o = cv2.cvtColor(resized_orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_r = cv2.cvtColor(rec_patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

    blur_o = cv2.GaussianBlur(gray_o, (11, 11), 3.0)
    blur_r = cv2.GaussianBlur(gray_r, (11, 11), 3.0)
    patch_mae = float(np.mean(np.abs(blur_o - blur_r)))

    # 1D ink profiles (strongly penalizes 180-degree flips of text lines)
    ink_o = 255.0 - gray_o
    ink_r = 255.0 - gray_r
    row_err = float(np.mean(np.abs(np.mean(ink_o, axis=1) - np.mean(ink_r, axis=1))))
    col_err = float(np.mean(np.abs(np.mean(ink_o, axis=0) - np.mean(ink_r, axis=0))))

    return patch_mae + 0.5 * (row_err + col_err)


def _valid_rotations_for_aspect(
    orig_patch: np.ndarray, rec_patch: np.ndarray, aspect_tol: float = 0.25
) -> list[int]:
    """Returns candidate `k` in {0, 1, 2, 3} whose rotated aspect ratio matches `rec_patch`."""
    oh, ow = orig_patch.shape[:2]
    rh, rw = rec_patch.shape[:2]
    r_aspect = rw / max(float(rh), 1.0)

    valid_k: list[int] = []
    for k in range(4):
        cand_w, cand_h = (ow, oh) if k % 2 == 0 else (oh, ow)
        c_aspect = cand_w / max(float(cand_h), 1.0)
        rel_diff = abs(c_aspect - r_aspect) / max(c_aspect, r_aspect, 1e-6)
        if rel_diff <= aspect_tol:
            valid_k.append(k)

    return valid_k if valid_k else [0, 1, 2, 3]


def _pair_rect_fragments_visually(
    orig_bboxes: list[tuple[float, float, float, float]],
    rec_bboxes: list[tuple[float, float, float, float]],
    orig_patches: list[np.ndarray],
    rec_patches: list[np.ndarray],
) -> tuple[list[tuple[int, int]], list[dict[int, float]], int]:
    """
    Pairs original and reconstructed rectangular fragments 1-to-1 using direct
    visual patch similarity across valid 90-degree rotations, plus a spatially
    aligned tie-breaker for identical blank margin strips.
    Returns `(sorted_index_pairs, per_pair_rotation_errors, global_k)`.
    """
    n_orig = len(orig_patches)
    n_rec = len(rec_patches)

    # Precompute pairwise visual errors for all valid 90-degree rotations
    pair_rot_errors: list[list[dict[int, float]]] = [
        [{} for _ in range(n_rec)] for _ in range(n_orig)
    ]
    visual_cost = np.zeros((n_orig, n_rec), dtype=np.float64)

    for i, o_patch in enumerate(orig_patches):
        oh, ow = o_patch.shape[:2]
        o_area = float(oh * ow)
        for j, r_patch in enumerate(rec_patches):
            rh, rw = r_patch.shape[:2]
            r_area = float(rh * rw)
            area_diff = abs(o_area - r_area) / max(o_area, r_area, 1.0)

            valid_ks = _valid_rotations_for_aspect(o_patch, r_patch)
            errs = {k: _patch_similarity_error(o_patch, r_patch, k) for k in valid_ks}
            pair_rot_errors[i][j] = errs
            visual_cost[i, j] = min(errs.values()) + 25.0 * area_diff

    # Initial assignment to find the most ink-rich anchor fragment
    init_rows, init_cols = linear_sum_assignment(visual_cost)
    anchor_i, anchor_j = max(
        zip(init_rows, init_cols),
        key=lambda ij: float(np.std(orig_patches[ij[0]])),
    )

    # Determine the anchor's true CCW 90-degree rotation `anchor_k`
    anchor_errs = pair_rot_errors[anchor_i][anchor_j]
    anchor_k = min(anchor_errs, key=anchor_errs.get)

    # Align reconstructed bbox centers onto original canvas using `-anchor_k * 90` deg
    ax_o = 0.5 * (orig_bboxes[anchor_i][0] + orig_bboxes[anchor_i][2])
    ay_o = 0.5 * (orig_bboxes[anchor_i][1] + orig_bboxes[anchor_i][3])
    ax_r = 0.5 * (rec_bboxes[anchor_j][0] + rec_bboxes[anchor_j][2])
    ay_r = 0.5 * (rec_bboxes[anchor_j][1] + rec_bboxes[anchor_j][3])

    inv_rad = math.radians(-90.0 * anchor_k)
    cos_a, sin_a = math.cos(inv_rad), math.sin(inv_rad)

    aligned_rec_centers: list[tuple[float, float]] = []
    for bx0, by0, bx1, by1 in rec_bboxes:
        dx = 0.5 * (bx0 + bx1) - ax_r
        dy = 0.5 * (by0 + by1) - ay_r
        aligned_rec_centers.append((
            ax_o + cos_a * dx + sin_a * dy,
            ay_o - sin_a * dx + cos_a * dy,
        ))

    # Refine assignment with a small spatial tie-breaker for blank margin pieces
    full_cost = visual_cost.copy()
    for i, (ox0, oy0, ox1, oy1) in enumerate(orig_bboxes):
        ox, oy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
        for j, (rx, ry) in enumerate(aligned_rec_centers):
            full_cost[i, j] += 0.01 * math.hypot(ox - rx, oy - ry)

    row_idx, col_idx = linear_sum_assignment(full_cost)
    pairs = sorted(zip(row_idx.tolist(), col_idx.tolist()), key=lambda ij: ij[0])

    # Majority-vote global rotation across ink-bearing fragments
    votes: list[int] = []
    chosen_errs_list: list[dict[int, float]] = []
    for i, j in pairs:
        errs = pair_rot_errors[i][j]
        chosen_errs_list.append(errs)
        if float(np.std(orig_patches[i])) > 8.0:
            votes.append(min(errs, key=errs.get))

    global_k = max(set(votes), key=votes.count) if votes else anchor_k
    return pairs, chosen_errs_list, global_k


def _detect_rect_contacts(
    bboxes: list[tuple[float, float, float, float]],
    side_maps: list[tuple[int, int, int, int]],
    edge_gap_tol_px: float = 50.0,
    min_overlap_ratio: float = 0.25,
) -> tuple[set[ContactPair], float]:
    """
    Detects edge-to-edge contacts between axis-aligned rectangular fragments on the canvas.
    Only checks parallel opposing sides (`RIGHT <-> LEFT` and `BOTTOM <-> TOP`) with no
    intervening fragment in between. Returns `(contacts, max_detected_gap_px)`.
    """
    n = len(bboxes)
    contacts: set[ContactPair] = set()
    max_gap_found = 0.0

    def _has_intervening_x(
        left_idx: int, right_idx: int, gap_x0: float, gap_x1: float, y_ov0: float, y_ov1: float
    ) -> bool:
        if gap_x1 <= gap_x0:
            return False
        ov_h = max(y_ov1 - y_ov0, 1.0)
        for m in range(n):
            if m == left_idx or m == right_idx:
                continue
            mx0, my0, mx1, my1 = bboxes[m]
            mw = max(mx1 - mx0, 1.0)
            m_cx = 0.5 * (mx0 + mx1)
            if gap_x0 <= m_cx <= gap_x1:
                x_blk = min(gap_x1, mx1) - max(gap_x0, mx0)
                y_blk = min(y_ov1, my1) - max(y_ov0, my0)
                if x_blk >= 0.5 * mw and y_blk >= 0.3 * ov_h:
                    return True
        return False

    def _has_intervening_y(
        top_idx: int, bottom_idx: int, gap_y0: float, gap_y1: float, x_ov0: float, x_ov1: float
    ) -> bool:
        if gap_y1 <= gap_y0:
            return False
        ov_w = max(x_ov1 - x_ov0, 1.0)
        for m in range(n):
            if m == top_idx or m == bottom_idx:
                continue
            mx0, my0, mx1, my1 = bboxes[m]
            mh = max(my1 - my0, 1.0)
            m_cy = 0.5 * (my0 + my1)
            if gap_y0 <= m_cy <= gap_y1:
                y_blk = min(gap_y1, my1) - max(gap_y0, my0)
                x_blk = min(x_ov1, mx1) - max(x_ov0, mx0)
                if y_blk >= 0.5 * mh and x_blk >= 0.3 * ov_w:
                    return True
        return False

    for i in range(n):
        ax0, ay0, ax1, ay1 = bboxes[i]
        aw = max(ax1 - ax0, 1.0)
        ah = max(ay1 - ay0, 1.0)
        acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)

        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = bboxes[j]
            bw = max(bx1 - bx0, 1.0)
            bh = max(by1 - by0, 1.0)
            bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

            y_ov0, y_ov1 = max(ay0, by0), min(ay1, by1)
            y_overlap = y_ov1 - y_ov0

            x_ov0, x_ov1 = max(ax0, bx0), min(ax1, bx1)
            x_overlap = x_ov1 - x_ov0

            # Horizontal adjacency: RIGHT <-> LEFT
            if y_overlap >= min_overlap_ratio * min(ah, bh):
                min_x_gap = -min(80.0, 0.25 * min(aw, bw))
                max_x_gap = max(edge_gap_tol_px, 0.08 * min(aw, bw))

                gap_lr = bx0 - ax1
                if (
                    acx < bcx
                    and ax0 < bx0
                    and ax1 < bx1
                    and min_x_gap <= gap_lr <= max_x_gap
                    and not _has_intervening_x(i, j, ax1, bx0, y_ov0, y_ov1)
                ):
                    contacts.add(((i, side_maps[i][SIDE_RIGHT]), (j, side_maps[j][SIDE_LEFT])))
                    max_gap_found = max(max_gap_found, max(0.0, gap_lr))
                    continue

                gap_rl = ax0 - bx1
                if (
                    bcx < acx
                    and bx0 < ax0
                    and bx1 < ax1
                    and min_x_gap <= gap_rl <= max_x_gap
                    and not _has_intervening_x(j, i, bx1, ax0, y_ov0, y_ov1)
                ):
                    contacts.add(((i, side_maps[i][SIDE_LEFT]), (j, side_maps[j][SIDE_RIGHT])))
                    max_gap_found = max(max_gap_found, max(0.0, gap_rl))
                    continue

            # Vertical adjacency: BOTTOM <-> TOP
            if x_overlap >= min_overlap_ratio * min(aw, bw):
                min_y_gap = -min(80.0, 0.25 * min(ah, bh))
                max_y_gap = max(edge_gap_tol_px, 0.08 * min(ah, bh))

                gap_tb = by0 - ay1
                if (
                    acy < bcy
                    and ay0 < by0
                    and ay1 < by1
                    and min_y_gap <= gap_tb <= max_y_gap
                    and not _has_intervening_y(i, j, ay1, by0, x_ov0, x_ov1)
                ):
                    contacts.add(((i, side_maps[i][SIDE_BOTTOM]), (j, side_maps[j][SIDE_TOP])))
                    max_gap_found = max(max_gap_found, max(0.0, gap_tb))
                    continue

                gap_bt = ay0 - by1
                if (
                    bcy < acy
                    and by0 < ay0
                    and by1 < ay1
                    and min_y_gap <= gap_bt <= max_y_gap
                    and not _has_intervening_y(j, i, by1, ay0, x_ov0, x_ov1)
                ):
                    contacts.add(((i, side_maps[i][SIDE_TOP]), (j, side_maps[j][SIDE_BOTTOM])))
                    max_gap_found = max(max_gap_found, max(0.0, gap_bt))
                    continue

    return contacts, max_gap_found


def edge_contact_metrics(
    original_fragments: list[ImageFragment],
    reconstructed_fragments: list[ImageFragment],
    min_overlap_ratio: float = 0.25,
) -> dict[str, Any]:
    """
    Evaluates edge-to-edge adjacency accuracy for strips, rectangles, and segmented strips by:
      1. Pairing each original fragment 1-to-1 with its reconstructed counterpart
         via direct visual patch matching.
      2. Determining each reconstructed fragment's 90-degree rotation `k` in {0, 1, 2, 3}
         and mapping its canvas edges (top=0, right=1, bottom=2, left=3) back to original sides.
      3. Measuring ground-truth cut gaps directly from the original layout and comparing
         detected grid adjacencies against the ground-truth layout.
    """
    if len(original_fragments) < 2 or len(reconstructed_fragments) < 2:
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
            "debug_mapping": "",
        }

    orig_bboxes_all: list[tuple[float, float, float, float]] = []
    rec_bboxes_all: list[tuple[float, float, float, float]] = []
    orig_patches_all: list[np.ndarray] = []
    rec_patches_all: list[np.ndarray] = []

    for frag in original_fragments:
        bbox, patch = _extract_original_bbox_and_patch(frag)
        orig_bboxes_all.append(bbox)
        orig_patches_all.append(patch)

    for frag in reconstructed_fragments:
        bbox, patch = _extract_reconstructed_bbox_and_patch(frag)
        rec_bboxes_all.append(bbox)
        rec_patches_all.append(patch)

    pairs, per_pair_errs, _ = _pair_rect_fragments_visually(
        orig_bboxes_all, rec_bboxes_all, orig_patches_all, rec_patches_all
    )

    # Ink-contrast-weighted consensus vote so blank margin pieces never outvote text pieces
    weighted_votes: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    for (orig_i, _), errs in zip(pairs, per_pair_errs):
        ink_std = float(np.std(orig_patches_all[orig_i]))
        if ink_std > 12.0 and errs:
            sorted_vals = sorted(errs.values())
            best_k = min(errs, key=errs.get)
            margin = (sorted_vals[1] - sorted_vals[0]) if len(sorted_vals) > 1 else 10.0
            weighted_votes[best_k] += (ink_std - 12.0) * max(margin, 1.0)

    global_k = max(weighted_votes, key=weighted_votes.get) if any(weighted_votes.values()) else 0

    orig_bboxes = [orig_bboxes_all[i] for i, _ in pairs]
    rec_bboxes = [rec_bboxes_all[j] for _, j in pairs]

    rec_side_maps: list[tuple[int, int, int, int]] = []
    mapping_tokens: list[str] = []

    for (orig_i, rec_j), errs in zip(pairs, per_pair_errs):
        chosen_k = global_k if global_k in errs else min(errs, key=errs.get)
        if float(np.std(orig_patches_all[orig_i])) > 15.0:
            best_k = min(errs, key=errs.get)
            if errs[best_k] < errs[chosen_k] - 12.0:
                chosen_k = best_k

        rec_side_maps.append(tuple((s + chosen_k) % 4 for s in range(4)))  # type: ignore[arg-type]
        mapping_tokens.append(f"{orig_i}->{rec_j}(k={chosen_k})")

    # Derive ground-truth contacts and cut-line gap directly from the original layout
    doc_w = max(b[2] for b in orig_bboxes) - min(b[0] for b in orig_bboxes)
    doc_h = max(b[3] for b in orig_bboxes) - min(b[1] for b in orig_bboxes)
    gt_gap_tol = max(45.0, 0.04 * max(doc_w, doc_h))

    identity_side_maps = [(0, 1, 2, 3)] * len(pairs)
    gt_set, max_orig_gap = _detect_rect_contacts(
        orig_bboxes, identity_side_maps, gt_gap_tol, min_overlap_ratio
    )

    rec_gap_tol = max(50.0, max_orig_gap + 35.0)
    pred_set, _ = _detect_rect_contacts(
        rec_bboxes, rec_side_maps, rec_gap_tol, min_overlap_ratio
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
        "debug_mapping": ", ".join(mapping_tokens),
    }


def format_contact_pair(pair: ContactPair) -> str:
    """Formats a canonical contact pair as a human-readable string."""
    (f1, s1), (f2, s2) = pair
    return f"frag {f1} ({_SIDE_NAMES[s1]}) <-> frag {f2} ({_SIDE_NAMES[s2]})"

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
        )
        if contact_metrics["correct_contacts"] < contact_metrics["gt_contacts"]:
            print(
                f"    [{reconstruct_name}] Contacts {contact_metrics['correct_contacts']}/{contact_metrics['gt_contacts']} | "
                f"map=[{contact_metrics['debug_mapping']}] | "
                f"wrong={contact_metrics['wrong_pairs']} | missed={contact_metrics['missed_pairs']}"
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
            f"(precision: {row['contact_prec']}, F1: {row['contact_f1']})"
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
        #     "splitting_method": SplittingMethod.EVEN_RECTANGLES,
        #     "splitting_params": {"strips_vertical_n": 4, "strips_horizontal_n": 3},
        #     "rotation_option": RotationOption.ROTATION_90DEG.value,
        # },
        {
            "splitting_method": SplittingMethod.RANDOM_RECTANGLES,
            "splitting_params": {"strips_vertical_n": 2, "strips_horizontal_n": 3},
            "rotation_option": RotationOption.ROTATION_RANDOM.value,
        },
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