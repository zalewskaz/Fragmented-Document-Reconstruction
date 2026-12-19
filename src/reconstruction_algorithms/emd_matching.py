# [Fast algorithm for 2D fragment assembly based on partial EMD](https://link-1springer-1com-1000096j91094.eczyt.bg.pw.edu.pl/content/pdf/10.1007/s00371-016-1303-3.pdf)

import cv2
import numpy as np
from dataclasses import dataclass
from models import ImageFragment
from tqdm import tqdm
from processing.background_arrange import pick_background_colour, DARK_BACKGROUND
from processing.fragment_orientation import orient_fragment
from processing import straighten_fragments


@dataclass
class ProcessedFragment:
    fragment: ImageFragment
    points: np.ndarray          # (N, 2) uniformly sampled contour vertices (~6px step, capped at 300)
    dense_points: np.ndarray    # (M, 2) high-res contour points (~2.5px step, capped at 600) for ICP
    dense_normals: np.ndarray   # (M, 2) inward unit normals at dense contour points
    dense_ink: np.ndarray       # (M,) fine-scale inward ink density along dense contour
    arc_lengths: np.ndarray     # (N,) cumulative arc length
    weights: np.ndarray         # (N,) vertex weights (segment lengths)
    curvature: np.ndarray       # (N,) signed Liu et al. (2008) multiscale height-function curvature
    ink_features: np.ndarray    # (N, 2) [fine_row_ink, local_text_activity]
    is_salient_cut: np.ndarray  # (N,) True where boundary has geometric curvature or text crossings
    ink_map: np.ndarray         # (H, W) float32 paper-normalized ink map in [0, 1]
    text_line_angle: float      # Dominant text-line orientation in [0, pi)
    has_text_lines: bool        # True if fragment has clear directional text rows
    is_bidirectional: bool      # True if page mixes horizontal & vertical text regions

@dataclass
class CompositePiece:
    image_bgra: np.ndarray
    proc: ProcessedFragment
    members: list[tuple[ImageFragment, np.ndarray]]

class _ProgressBridge:
    """Forwards `pbar.update(step)` calls to both tqdm (when enabled) and `progress_callback`."""

    def __init__(self, pbar: tqdm, start_frac: float, end_frac: float, progress_callback=None):
        self._pbar = pbar
        self._start = start_frac
        self._end = end_frac
        self._cb = progress_callback
        self.n = 0
        self.total = max(1, int(pbar.total or 1))

    def update(self, step: int = 1) -> None:
        self.n += step
        self._pbar.update(step)
        if self._cb is not None:
            ratio = min(1.0, self.n / self.total)
            overall = self._start + (self._end - self._start) * ratio
            self._cb(overall, "Matching curved seams...")

def _rot90_affine_2x3(w: int, h: int, turns: int) -> np.ndarray:
    turns %= 4
    if turns == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if turns == 1:  # 90 deg CCW
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(w)]], dtype=np.float64)
    if turns == 2:  # 180 deg
        return np.array([[-1.0, 0.0, float(w)], [0.0, -1.0, float(h)]], dtype=np.float64)
    return np.array([[0.0, -1.0, float(h)], [1.0, 0.0, 0.0]], dtype=np.float64)


def _deskew_and_orient_piece(
    piece: CompositePiece,
    stop_callback=None,
) -> CompositePiece | None:
    """
    Straightens a tilted assembled document using deterministic text-line structure tensors
    first (with `straighten_fragments` as a fallback for non-text pages), then snaps its
    90-degree orientation via `orient_fragment`.
    """
    def stopped() -> bool:
        return stop_callback is not None and stop_callback()

    doc_bgra = piece.image_bgra
    members = list(piece.members)

    mask = (doc_bgra[:, :, 3] > 127).astype(np.uint8) * 255
    ink_map = _extract_ink_map(doc_bgra, mask)
    line_angle, has_text, is_bidir = _estimate_text_line_orientation(ink_map, mask)

    horizontal_locked = False

    if has_text and not is_bidir:
        tilt_rad = ((line_angle + 0.25 * np.pi) % (0.5 * np.pi)) - 0.25 * np.pi
        tilt_deg = float(np.degrees(tilt_rad))

        if abs(tilt_deg) > 1.0:
            h_old, w_old = doc_bgra.shape[:2]
            M_deskew = cv2.getRotationMatrix2D((w_old / 2.0, h_old / 2.0), tilt_deg, 1.0)
            cos_v, sin_v = abs(M_deskew[0, 0]), abs(M_deskew[0, 1])
            w_new = int(np.ceil(h_old * sin_v + w_old * cos_v))
            h_new = int(np.ceil(h_old * cos_v + w_old * sin_v))
            M_deskew[0, 2] += (w_new / 2.0) - (w_old / 2.0)
            M_deskew[1, 2] += (h_new / 2.0) - (h_old / 2.0)

            doc_bgra = cv2.warpAffine(
                doc_bgra,
                M_deskew,
                (w_new, h_new),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            members = [(frag, _compose_affine_2x3(M_deskew, M)) for frag, M in members]

        applied_deg = tilt_deg if abs(tilt_deg) > 1.0 else 0.0
        final_line_angle = (line_angle - np.radians(applied_deg)) % np.pi
        if min(final_line_angle, np.pi - final_line_angle) < np.radians(15.0):
            horizontal_locked = True
    else:
        doc_frag = ImageFragment(data=doc_bgra, original_x=0, original_y=0, rotation=0.0)
        straightened_list = (
            straighten_fragments([doc_frag], stop_callback)
            if stop_callback is not None
            else straighten_fragments([doc_frag])
        )
        if stopped():
            return None

        straightened_doc, _ = straightened_list[0]
        delta_deg = float(straightened_doc.rotation % 360.0)
        if delta_deg > 1e-3 and abs(delta_deg - 360.0) > 1e-3:
            h_old, w_old = doc_bgra.shape[:2]
            h_new, w_new = straightened_doc.data.shape[:2]
            M_deskew = cv2.getRotationMatrix2D((w_old / 2.0, h_old / 2.0), delta_deg, 1.0)
            M_deskew[0, 2] += (w_new / 2.0) - (w_old / 2.0)
            M_deskew[1, 2] += (h_new / 2.0) - (h_old / 2.0)

            doc_bgra = straightened_doc.data
            members = [(frag, _compose_affine_2x3(M_deskew, M)) for frag, M in members]

    oriented_doc, _ = orient_fragment(
        ImageFragment(data=doc_bgra, original_x=0, original_y=0, rotation=0.0),
        stop_callback=stop_callback,
    )
    if stopped():
        return None

    turns = int(round(oriented_doc.rotation / 90.0)) % 4
    if horizontal_locked and turns in (1, 3):
        turns = 0
    if turns > 0:
        h_cur, w_cur = doc_bgra.shape[:2]
        M_rot = _rot90_affine_2x3(w_cur, h_cur, turns)
        doc_bgra = oriented_doc.data
        members = [(frag, _compose_affine_2x3(M_rot, M)) for frag, M in members]

    return CompositePiece(image_bgra=doc_bgra, proc=piece.proc, members=members)

def _extract_ink_map(bgra: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Extracts a paper-normalized ink density map in [0, 1] (0 = clean paper, 1 = dark ink),
    invariant to yellowed paper, uneven scanner lighting, and shadows.
    """
    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    valid = mask > 0
    if not np.any(valid):
        return np.zeros_like(gray)

    median_paper = float(np.median(gray[valid]))
    gray_filled = np.where(valid, gray, median_paper)
    local_paper_bg = cv2.GaussianBlur(gray_filled, (35, 35), 0)

    ink = np.clip((local_paper_bg - gray_filled) / np.maximum(local_paper_bg, 0.20), 0.0, 1.0)
    return np.where(valid, ink, 0.0)


def _estimate_text_line_orientation(ink: np.ndarray, mask: np.ndarray) -> tuple[float, bool, bool]:
    """
    Estimates text-line orientation using structure tensors on blurred ink bands:
      - When text runs in one dominant direction (2-theta coherence >= 0.32), returns
        orientation modulo 180 deg in [0, pi) and `is_bidirectional = False`.
      - When a page mixes horizontal captions + vertical columns (2-theta coherence < 0.32
        but 4-theta grid coherence >= 0.24), returns grid axis modulo 90 deg and `is_bidirectional = True`.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    interior = cv2.erode(mask, kernel, iterations=2) > 0
    if np.count_nonzero(interior) < 350:
        return 0.0, False, False

    if float(np.mean(ink[interior])) < 0.012:
        return 0.0, False, False

    ink_bands = cv2.GaussianBlur(ink, (15, 15), 0)
    gx = cv2.Sobel(ink_bands, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ink_bands, cv2.CV_32F, 0, 1, ksize=3)

    gx_in = gx[interior]
    gy_in = gy[interior]

    j_xx = float(np.sum(gx_in * gx_in))
    j_yy = float(np.sum(gy_in * gy_in))
    j_xy = float(np.sum(gx_in * gy_in))

    denom = j_xx + j_yy + 1e-8
    coherence_2 = np.hypot(j_xx - j_yy, 2.0 * j_xy) / denom

    if coherence_2 >= 0.32:
        grad_normal_angle = 0.5 * np.arctan2(2.0 * j_xy, j_xx - j_yy)
        line_angle = (grad_normal_angle + 0.5 * np.pi) % np.pi
        return float(line_angle), True, False

    mag = np.hypot(gx_in, gy_in)
    strong = mag > 0.015
    if np.count_nonzero(strong) < 80:
        return 0.0, False, False

    angles = np.arctan2(gy_in[strong], gx_in[strong])
    w = mag[strong]
    c4 = float(np.sum(w * np.cos(4.0 * angles)))
    s4 = float(np.sum(w * np.sin(4.0 * angles)))
    coherence_4 = np.hypot(c4, s4) / (float(np.sum(w)) + 1e-8)

    if coherence_4 >= 0.24:
        grid_angle = (0.25 * np.arctan2(s4, c4)) % (0.5 * np.pi)
        return float(grid_angle), True, True

    return 0.0, False, False


def _compute_inward_normals(points: np.ndarray) -> np.ndarray:
    """Computes unit inward-pointing normals for a closed 2D polygon."""
    signed_area = 0.5 * float(np.sum(
        points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1]
    ))
    tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangents /= (np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8)

    if signed_area >= 0.0:
        return np.column_stack((-tangents[:, 1], tangents[:, 0]))
    return np.column_stack((tangents[:, 1], -tangents[:, 0]))


def compute_liu_multiscale_curvature(
    points: np.ndarray,
    radii: list[float] = [18.0, 36.0, 60.0],
    num_dirs: int = 720
) -> np.ndarray:
    """
    Implements the unified multiscale curvature estimator by Liu et al. (2008) (Section 4.1).
    """
    n = len(points)
    if n < 10:
        return np.zeros(n, dtype=np.float64)

    diffs = np.roll(points, -1, axis=0) - points
    step_len = float(np.mean(np.linalg.norm(diffs, axis=1)))
    if step_len <= 1e-6:
        return np.zeros(n, dtype=np.float64)

    out_normals = -_compute_inward_normals(points)

    angles = np.linspace(0.0, 2.0 * np.pi, num_dirs, endpoint=False)
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    angle_step = (2.0 * np.pi) / num_dirs

    is_outward = (out_normals @ dirs.T) > 0.0
    tol = 1e-3 * step_len

    total_curv = np.zeros(n, dtype=np.float64)
    valid_scales = 0

    for r in radii:
        w = int(round(r / step_len))
        if w < 2 or 2 * w + 1 >= n:
            continue

        offsets = np.array([k for k in range(-w, w + 1) if k != 0], dtype=np.int32)
        idx = (np.arange(n)[:, None] + offsets[None, :]) % n
        rel_vectors = points[idx] - points[:, None, :]

        heights = rel_vectors @ dirs.T
        euclid_dists = np.linalg.norm(rel_vectors, axis=2)
        too_far = euclid_dists > (1.25 * r)

        heights_max = np.where(too_far[:, :, None], -np.inf, heights)
        heights_min = np.where(too_far[:, :, None], np.inf, heights)

        is_convex = is_outward & (np.max(heights_max, axis=1) <= tol)
        is_concave = is_outward & (np.min(heights_min, axis=1) >= -tol)

        signed_turning_angle = angle_step * (
            np.sum(is_convex, axis=1).astype(np.float64) - np.sum(is_concave, axis=1).astype(np.float64)
        )

        arc_span = 2.0 * w * step_len
        total_curv += (signed_turning_angle / arc_span) * 50.0
        valid_scales += 1

    if valid_scales == 0:
        return np.zeros(n, dtype=np.float64)

    return total_curv / valid_scales


def _sample_text_boundary_profile(
    contour_pts: np.ndarray,
    ink_map: np.ndarray,
    mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Samples ink density at 3 shallow inward depths (~1.5px, ~3px, ~6px inward) along the boundary
    to preserve text-line vs. inter-line whitespace phase.
    """
    h, w = mask.shape[:2]
    pts_int = np.clip(np.round(contour_pts).astype(int), [0, 0], [w - 1, h - 1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    ink_blurred = cv2.GaussianBlur(ink_map, (3, 3), 0)
    depth_samples = []

    for iters in (1, 2, 4):
        eroded = cv2.erode(mask, kernel, iterations=iters)
        if np.count_nonzero(eroded) == 0:
            eroded = mask
        _, labels = cv2.distanceTransformWithLabels(
            cv2.bitwise_not(eroded), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        ys, xs = np.where(eroded > 0)
        valid_coords = np.column_stack((ys, xs))
        lbl_idx = np.clip(labels[pts_int[:, 1], pts_int[:, 0]] - 1, 0, len(valid_coords) - 1)
        yx = valid_coords[lbl_idx]
        depth_samples.append(ink_blurred[yx[:, 0], yx[:, 1]])

    band = np.column_stack(depth_samples).astype(np.float64)
    raw_fine_ink = 0.50 * band[:, 0] + 0.35 * band[:, 1] + 0.15 * band[:, 2]

    padded = np.pad(raw_fine_ink, pad_width=1, mode='wrap')
    fine_ink = np.convolve(padded, np.array([0.25, 0.50, 0.25]), mode='valid')

    win_band = np.stack([np.roll(fine_ink, k, axis=0) for k in range(-2, 3)], axis=1)
    local_text_activity = np.clip(np.max(win_band, axis=1) * 1.4, 0.0, 1.0)

    return fine_ink, local_text_activity


def preprocess_fragment(
    frag: ImageFragment,
    simplify_eps_ratio: float = 0.001,
    is_composite: bool = False
) -> ProcessedFragment:
    """
    Preprocesses a BGRA fragment (Section 4.1) with paper-normalized ink maps,
    inward normals, and text-line orientation estimation.
    """
    alpha = frag.data[:, :, 3]
    _, mask = cv2.threshold(alpha, 127, 255, cv2.THRESH_BINARY)

    close_size = 9 if is_composite else 5
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    main_contour = max(contours, key=cv2.contourArea)
    raw_pts = main_contour.reshape(-1, 2).astype(np.float64)

    perimeter = cv2.arcLength(main_contour, closed=True)

    # Dense contour (~2.5px step, capped at 600 points) for sub-pixel ICP
    closed_raw = np.vstack((raw_pts, raw_pts[0]))
    num_dense = int(np.clip(round(perimeter / 2.5), 100, 600))
    dense_points = resample_polyline(closed_raw, num_samples=num_dense + 1)[:-1]
    dense_normals = _compute_inward_normals(dense_points)

    # 0.1% Douglas-Peucker simplification (Section 4.1) followed by uniform ~6px resampling
    eps_mult = 0.0018 if is_composite else simplify_eps_ratio
    epsilon = eps_mult * perimeter
    approx = cv2.approxPolyDP(main_contour, epsilon, closed=True).reshape(-1, 2).astype(np.float64)
    closed_approx = np.vstack((approx, approx[0]))
    num_pts = int(np.clip(round(perimeter / 6.0), 60, 300))
    points = resample_polyline(closed_approx, num_samples=num_pts + 1)[:-1]

    diffs = np.roll(points, -1, axis=0) - points
    seg_lengths = np.linalg.norm(diffs, axis=1)
    arc_lengths = np.concatenate(([0.0], np.cumsum(seg_lengths)[:-1]))

    curvatures = compute_liu_multiscale_curvature(points, radii=[18.0, 36.0, 60.0], num_dirs=720)

    ink_map = _extract_ink_map(frag.data, mask)
    fine_ink, local_text_activity = _sample_text_boundary_profile(points, ink_map, mask)
    dense_ink, _ = _sample_text_boundary_profile(dense_points, ink_map, mask)

    ink_features = np.column_stack((fine_ink, local_text_activity))
    is_salient_cut = (np.abs(curvatures) > 0.04) | (local_text_activity > 0.14)

    text_line_angle, has_text_lines, is_bidirectional = _estimate_text_line_orientation(ink_map, mask)

    return ProcessedFragment(
        fragment=frag,
        points=points,
        dense_points=dense_points,
        dense_normals=dense_normals,
        dense_ink=dense_ink,
        arc_lengths=arc_lengths,
        weights=seg_lengths,
        curvature=curvatures,
        ink_features=ink_features,
        is_salient_cut=is_salient_cut,
        ink_map=ink_map,
        text_line_angle=text_line_angle,
        has_text_lines=has_text_lines,
        is_bidirectional=is_bidirectional
    )


def find_candidate_seeds(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    top_k: int = 24,
    allow_blank_borders: bool = False
) -> list[tuple[int, int]]:
    """
    Captures alignment moments using lambda1=0.1, lambda2=0.9 (Section 4.2),
    combining Liu multiscale curvature with text-line phase along the boundary.
    """
    curv2_rev = -f2.curvature[::-1]
    ink2_rev = f2.ink_features[::-1]
    salient2_rev = f2.is_salient_cut[::-1]

    curv_diff = np.abs(f1.curvature[:, None] - curv2_rev[None, :])
    ink_diff = np.linalg.norm(f1.ink_features[:, None, :] - ink2_rev[None, :, :], axis=2) / np.sqrt(2.0)

    cost_matrix = 0.9 * (0.75 * curv_diff + 0.25 * ink_diff)

    if not allow_blank_borders:
        valid_mask = f1.is_salient_cut[:, None] & salient2_rev[None, :]
        cost_matrix = np.where(valid_mask, cost_matrix, 10.0)

    pad = 2
    padded_cost = np.pad(cost_matrix.astype(np.float32), pad_width=pad, mode='wrap')
    kernel = np.eye(5, dtype=np.float32) / 5.0
    smoothed_cost = cv2.filter2D(padded_cost, -1, kernel)[pad:-pad, pad:-pad]

    seeds = []
    work_cost = smoothed_cost.copy()
    nms_radius = max(3, min(work_cost.shape) // 22)

    for _ in range(top_k):
        min_idx = np.argmin(work_cost)
        r, c = np.unravel_index(min_idx, work_cost.shape)
        if work_cost[r, c] >= 5.0:
            break
        seeds.append((int(r), int(c)))
        r_slice = slice(max(0, r - nms_radius), min(work_cost.shape[0], r + nms_radius + 1))
        c_slice = slice(max(0, c - nms_radius), min(work_cost.shape[1], c + nms_radius + 1))
        work_cost[r_slice, c_slice] = 10.0

    return seeds


def _compute_vertex_weights_and_arcs(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes cumulative arc lengths and Voronoi vertex weights for an open polyline segment."""
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    arc_lens = np.concatenate(([0.0], np.cumsum(seg_lens)))

    weights = np.zeros(len(pts), dtype=np.float64)
    weights[0] = 0.5 * seg_lens[0]
    weights[-1] = 0.5 * seg_lens[-1]
    if len(pts) > 2:
        weights[1:-1] = 0.5 * (seg_lens[:-1] + seg_lens[1:])

    return arc_lens, weights


def _subsample_for_emd(
    pts: np.ndarray,
    q: np.ndarray,
    max_nodes: int = 48
) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) <= max_nodes:
        return pts, q
    idx = np.linspace(0, len(pts) - 1, max_nodes).round().astype(int)
    return pts[idx], q[idx]


def compute_segment_emd(
    pts1: np.ndarray, q1: np.ndarray,
    pts2: np.ndarray, q2: np.ndarray,
    lambda1: float = 0.5, lambda2: float = 0.5
) -> tuple[float, float]:
    """Computes Cost*(j1, k1, j2, k2) = Cost * max(||seg1||, ||seg2||) as defined in Section 3 (Eq. 2)."""
    pts1_s, q1_s = _subsample_for_emd(pts1, q1, max_nodes=48)
    pts2_s, q2_s = _subsample_for_emd(pts2, q2, max_nodes=48)

    l1, w1 = _compute_vertex_weights_and_arcs(pts1_s)
    l2, w2 = _compute_vertex_weights_and_arcs(pts2_s)

    total_len1 = l1[-1]
    total_len2 = l2[-1]
    if total_len1 <= 1e-6 or total_len2 <= 1e-6:
        return float('inf'), 0.0

    norm_w1 = (w1 / total_len1).astype(np.float32)
    norm_w2 = (w2 / total_len2).astype(np.float32)

    rel_l1 = l1 / total_len1
    rel_l2 = l2 / total_len2

    len_diff = np.abs(rel_l1[:, None] - rel_l2[None, :])
    prop_diff = np.linalg.norm(q1_s[:, None, :] - q2_s[None, :, :], axis=2)
    cost_matrix = (lambda1 * len_diff + lambda2 * prop_diff).astype(np.float32)

    sig1 = norm_w1.reshape(-1, 1)
    sig2 = norm_w2.reshape(-1, 1)

    emd_cost, _, _ = cv2.EMD(sig1, sig2, cv2.DIST_USER, cost=cost_matrix)
    max_len = max(total_len1, total_len2)
    return float(emd_cost * max_len), float(min(total_len1, total_len2))


def _extract_circular_slice(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    n = len(arr)
    indices = (np.arange(start, start + length)) % n
    return arr[indices]


def resample_polyline(points: np.ndarray, num_samples: int = 50) -> np.ndarray:
    if len(points) < 2:
        return np.repeat(points, num_samples, axis=0)

    diffs = np.diff(points, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = cum_len[-1]

    if total_len <= 1e-6:
        return np.repeat(points[:1], num_samples, axis=0)

    target_lens = np.linspace(0, total_len, num_samples)
    x_interp = np.interp(target_lens, cum_len, points[:, 0])
    y_interp = np.interp(target_lens, cum_len, points[:, 1])
    return np.column_stack((x_interp, y_interp))


def _svd_rigid_transform_2d(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Computes exact 2D rigid transformation (pure rotation + translation, scale = 1.0)."""
    centroid_src = np.mean(src_pts, axis=0)
    centroid_dst = np.mean(dst_pts, axis=0)

    src_centered = src_pts - centroid_src
    dst_centered = dst_pts - centroid_dst

    H = src_centered.T @ dst_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_dst - R @ centroid_src
    M = np.hstack((R, t.reshape(2, 1)))
    return M.astype(np.float64)


def _check_non_overlapping_transform(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    M: np.ndarray,
    max_overlap_ratio: float = 0.015,
    max_overlap_pixels: int = 240
) -> bool:
    """
    Seam-aware interior collision check using a 1px (3x3) erosion so anti-aliased seams
    can meet along long cuts without allowing corner wedges to overlap printed text.
    """
    img1 = f1.fragment.data
    img2 = f2.fragment.data
    h1, w1 = img1.shape[:2]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask1 = cv2.erode((img1[:, :, 3] > 127).astype(np.uint8), kernel, iterations=1)
    mask2 = cv2.erode((img2[:, :, 3] > 127).astype(np.uint8), kernel, iterations=1)

    min_area = min(np.count_nonzero(mask1), np.count_nonzero(mask2))
    if min_area == 0:
        return False

    warped_mask2 = cv2.warpAffine(mask2, M, (w1, h1), flags=cv2.INTER_NEAREST)
    overlap_area = int(np.count_nonzero(mask1 & warped_mask2))
    return overlap_area <= max_overlap_pixels and (overlap_area / min_area) <= max_overlap_ratio


def _refine_alignment_icp(
    M_init: np.ndarray,
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    rough_src_seg: np.ndarray,
    rough_dst_seg: np.ndarray,
    iterations: int = 16,
    max_overlap_pixels: int = 320
) -> np.ndarray:
    """Collision-guarded Point-to-Point Local Rigid ICP on dense contour points near the seam."""
    dense_src = f2.dense_points
    dense_dst = f1.dense_points

    dist_to_src_seg = np.min(np.linalg.norm(dense_src[:, None, :] - rough_src_seg[None, :, :], axis=2), axis=1)
    dist_to_dst_seg = np.min(np.linalg.norm(dense_dst[:, None, :] - rough_dst_seg[None, :, :], axis=2), axis=1)

    local_src = dense_src[dist_to_src_seg < 22.0]
    local_dst = dense_dst[dist_to_dst_seg < 22.0]

    if len(local_src) < 10 or len(local_dst) < 10:
        return M_init

    M = M_init.copy()
    for _ in range(iterations):
        src_trans = (local_src @ M[:, :2].T) + M[:, 2]
        dists = np.linalg.norm(src_trans[:, None, :] - local_dst[None, :, :], axis=2)
        min_dists = np.min(dists, axis=1)
        nn_idx = np.argmin(dists, axis=1)

        valid = min_dists < 10.0
        if np.count_nonzero(valid) < 8:
            break

        valid_src = local_src[valid]
        valid_dst = local_dst[nn_idx[valid]]
        valid_errs = min_dists[valid]

        keep = max(8, int(0.85 * len(valid_src)))
        best_idx = np.argsort(valid_errs)[:keep]

        M_new = _svd_rigid_transform_2d(valid_src[best_idx], valid_dst[best_idx])
        if not _check_non_overlapping_transform(
            f1, f2, M_new, max_overlap_ratio=0.018, max_overlap_pixels=max_overlap_pixels
        ):
            break

        if np.max(np.abs(M_new - M)) < 1e-4:
            M = M_new
            break
        M = M_new

    return M


def _check_text_orientation_compatibility(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    M: np.ndarray,
    max_angle_diff_deg: float = 10.5
) -> tuple[bool, float]:
    """
    Verifies text orientation compatibility:
      - Direct modulo-180 alignment (parallel text lines) gets full weight (1.15x).
      - Orthogonal modulo-90 alignment (mixed horizontal captions + vertical columns across
        different pieces of the same page) is also permitted (0.85x) so bilingual/technical
        layouts don't get forced sideways by 90 deg.
    """
    if not (f1.has_text_lines and f2.has_text_lines):
        return True, 1.0

    rot_angle = float(np.arctan2(M[1, 0], M[0, 0]))
    a1 = f1.text_line_angle % np.pi
    a2 = (f2.text_line_angle + rot_angle) % np.pi

    diff_180 = abs(a2 - a1)
    diff_180 = np.degrees(min(diff_180, np.pi - diff_180))
    if diff_180 <= max_angle_diff_deg:
        return True, 1.15

    diff_90 = abs((a2 % (0.5 * np.pi)) - (a1 % (0.5 * np.pi)))
    diff_90 = np.degrees(min(diff_90, 0.5 * np.pi - diff_90))
    if diff_90 <= 8.5:
        return True, 0.85

    return False, 0.0


def _compute_text_row_1d_ncc(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    M: np.ndarray,
    in_contact: np.ndarray,
    nn_idx: np.ndarray
) -> tuple[float, float]:
    """
    Projects a 24px-deep inward band on BOTH sides of the touching seam onto the
    document's 1D reading axis (perpendicular to text lines) and computes Normalized
    Cross-Correlation (NCC) of the resulting text-row waveforms.
    """
    if not (f1.has_text_lines or f2.has_text_lines):
        return 0.0, 0.0

    phi = f1.text_line_angle if f1.has_text_lines else (
        (f2.text_line_angle + float(np.arctan2(M[1, 0], M[0, 0]))) % np.pi
    )
    u_read = np.array([-np.sin(phi), np.cos(phi)], dtype=np.float64)

    depths = np.array([3.0, 7.0, 11.0, 15.0, 19.0, 23.0], dtype=np.float64)

    c1_pts = f1.dense_points[nn_idx[in_contact]]
    c1_norms = f1.dense_normals[nn_idx[in_contact]]
    pts1_band = (c1_pts[:, None, :] + c1_norms[:, None, :] * depths[None, :, None]).reshape(-1, 2)

    h1, w1 = f1.ink_map.shape
    ix1 = np.round(pts1_band[:, 0]).astype(int)
    iy1 = np.round(pts1_band[:, 1]).astype(int)
    ok1 = (ix1 >= 0) & (ix1 < w1) & (iy1 >= 0) & (iy1 < h1)
    pts1_band = pts1_band[ok1]
    val1 = f1.ink_map[iy1[ok1], ix1[ok1]]

    c2_pts_nat = f2.dense_points[in_contact]
    c2_norms_nat = f2.dense_normals[in_contact]
    pts2_nat = (c2_pts_nat[:, None, :] + c2_norms_nat[:, None, :] * depths[None, :, None]).reshape(-1, 2)

    h2, w2 = f2.ink_map.shape
    ix2 = np.round(pts2_nat[:, 0]).astype(int)
    iy2 = np.round(pts2_nat[:, 1]).astype(int)
    ok2 = (ix2 >= 0) & (ix2 < w2) & (iy2 >= 0) & (iy2 < h2)
    pts2_nat = pts2_nat[ok2]
    val2 = f2.ink_map[iy2[ok2], ix2[ok2]]
    pts2_band = (pts2_nat @ M[:, :2].T) + M[:, 2]

    if len(val1) < 12 or len(val2) < 12:
        return 0.0, 0.0

    y1 = pts1_band @ u_read
    y2 = pts2_band @ u_read

    bin_size = 1.5
    y_min = min(float(np.min(y1)), float(np.min(y2)))
    y_max = max(float(np.max(y1)), float(np.max(y2)))
    num_bins = int(np.ceil((y_max - y_min) / bin_size)) + 1
    if num_bins < 8 or num_bins > 2000:
        return 0.0, 0.0

    b1 = np.clip(np.floor((y1 - y_min) / bin_size).astype(int), 0, num_bins - 1)
    b2 = np.clip(np.floor((y2 - y_min) / bin_size).astype(int), 0, num_bins - 1)

    sum1 = np.bincount(b1, weights=val1, minlength=num_bins)
    cnt1 = np.bincount(b1, minlength=num_bins)
    sum2 = np.bincount(b2, weights=val2, minlength=num_bins)
    cnt2 = np.bincount(b2, minlength=num_bins)

    both = (cnt1 > 0) & (cnt2 > 0)
    valid_bins = int(np.count_nonzero(both))
    if valid_bins < 8:
        return 0.0, float(valid_bins * bin_size)

    prof1 = sum1[both] / cnt1[both]
    prof2 = sum2[both] / cnt2[both]

    if float(np.std(prof1)) < 0.015 or float(np.std(prof2)) < 0.015:
        return 0.0, float(valid_bins * bin_size)

    ncc = float(np.corrcoef(prof1, prof2)[0, 1])
    if np.isnan(ncc):
        ncc = 0.0
    return ncc, float(valid_bins * bin_size)


def _score_alignment_candidate(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    M: np.ndarray,
    max_overlap_ratio: float = 0.016,
    max_median_seam_gap: float = 5.0
) -> float:
    """
    Evaluates a rigid transform M by combining:
      1. Text-line orientation compatibility (modulo 180 deg primary, modulo 90 deg fallback).
      2. Seam-length-proportional non-overlapping interiors + opposing inward seam normals.
      3. Tight physical seam contact length.
      4. 24px-deep 1D text-row waveform NCC + direct stroke continuation across the seam.
    """
    orient_ok, orient_weight = _check_text_orientation_compatibility(f1, f2, M)
    if not orient_ok:
        return 0.0

    trans2 = (f2.dense_points @ M[:, :2].T) + M[:, 2]
    dist_mat = np.linalg.norm(trans2[:, None, :] - f1.dense_points[None, :, :], axis=2)
    min_dists = np.min(dist_mat, axis=1)
    nn_idx = np.argmin(dist_mat, axis=1)

    in_contact = min_dists < 7.0
    contact_count = int(np.count_nonzero(in_contact))
    if contact_count < 8:
        return 0.0

    if float(np.median(min_dists[in_contact])) > max_median_seam_gap:
        return 0.0

    # Opposing inward normals ensure edge-to-edge contact rather than overlap
    norms2_rot = f2.dense_normals[in_contact] @ M[:, :2].T
    norms1_matched = f1.dense_normals[nn_idx[in_contact]]
    mean_dot = float(np.mean(np.sum(norms1_matched * norms2_rot, axis=1)))
    if mean_dot > -0.55:
        return 0.0

    contact_len_px = contact_count * 2.5
    allowed_overlap_px = max(140, int(1.6 * contact_len_px))
    if not _check_non_overlapping_transform(
        f1, f2, M, max_overlap_ratio=max_overlap_ratio, max_overlap_pixels=allowed_overlap_px
    ):
        return 0.0

    ncc, valid_span_px = _compute_text_row_1d_ncc(f1, f2, M, in_contact, nn_idx)

    ink2 = f2.dense_ink[in_contact]
    ink1 = f1.dense_ink[nn_idx[in_contact]]
    stroke_matches = float(np.sum(np.minimum(ink1, ink2)))

    if valid_span_px >= 18.0:
        if ncc < -0.15:
            return 0.0
        text_factor = 1.0 + 3.0 * max(0.0, ncc)
    else:
        text_factor = 1.0

    return float((contact_len_px * text_factor + 12.0 * stroke_matches) * orient_weight)


def compute_rigid_alignment(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    quadruple: tuple[int, int, int, int],
    stop_callback=None,
) -> tuple[np.ndarray, float]:
    """
    Computes the 2x3 strict rigid transformation matrix aligning f2 onto f1:
      1. Initial Kabsch/SVD alignment from the matched boundary segment.
      2. Curvature-adaptive tangential slide search along the seam locked via 24px 1D text-row NCC.
      3. Collision-guarded pixel-accurate geometric ICP refinement.
    """
    j1, k1, j2_rev, k2 = quadruple

    pts1_seg = _extract_circular_slice(f1.points, j1, k1)
    pts2_seg = _extract_circular_slice(f2.points[::-1], j2_rev, k2)
    curv1_seg = _extract_circular_slice(f1.curvature, j1, k1)
    curv2_seg = _extract_circular_slice(-f2.curvature[::-1], j2_rev, k2)

    dst_pts = resample_polyline(pts1_seg, num_samples=50)
    src_pts = resample_polyline(pts2_seg, num_samples=50)

    M_init = _svd_rigid_transform_2d(src_pts, dst_pts)

    aligned_src = (src_pts @ M_init[:, :2].T) + M_init[:, 2]
    errors = np.linalg.norm(aligned_src - dst_pts, axis=1)
    keep_count = max(10, int(0.85 * len(src_pts)))
    inlier_idx = np.argsort(errors)[:keep_count]
    M_trimmed = _svd_rigid_transform_2d(src_pts[inlier_idx], dst_pts[inlier_idx])

    seg_len_est = float(np.sum(np.linalg.norm(np.diff(dst_pts, axis=0), axis=1)))
    overlap_cap = max(180, int(1.8 * seg_len_est))

    M_base = _refine_alignment_icp(
        M_trimmed, f1, f2, src_pts, dst_pts, iterations=16, max_overlap_pixels=overlap_cap
    )

    best_M = M_base
    best_score = _score_alignment_candidate(f1, f2, M_base)

    # Adapt tangential slide range to curve strength: strong curves lock 2D position tightly,
    # while straight cuts slide +/- 72px to align text rows.
    seg_curv = 0.5 * (float(np.mean(np.abs(curv1_seg))) + float(np.mean(np.abs(curv2_seg))))
    if seg_curv > 0.055:
        max_slide, step_slide = 16, 4
    elif seg_curv > 0.035:
        max_slide, step_slide = 36, 4
    else:
        max_slide, step_slide = 160, 2

    tangent = dst_pts[-1] - dst_pts[0]
    t_norm = float(np.linalg.norm(tangent))
    if t_norm > 1e-6 and (f1.has_text_lines or f2.has_text_lines):
        u_tan = tangent / t_norm
        for ds in range(-max_slide, max_slide + 1, step_slide):
            if stop_callback is not None and stop_callback():
                break
            if ds == 0:
                continue
            M_shifted = M_base.copy()
            M_shifted[:, 2] += float(ds) * u_tan
            M_cand = _refine_alignment_icp(
                M_shifted, f1, f2, src_pts, dst_pts, iterations=6, max_overlap_pixels=overlap_cap
            )
            if seg_curv > 0.035:
                anchor_prior = 0.80 + 0.20 * float(np.exp(-0.5 * (ds / 36.0) ** 2))
            else:
                anchor_prior = 1.0
            score = _score_alignment_candidate(f1, f2, M_cand) * anchor_prior
            if score > best_score:
                best_score = score
                best_M = M_cand

    return best_M, best_score


def _expand_boundary_with_step(
    j1: int, k1: int, j2: int, k2: int,
    step: int, max_k1: int, max_k2: int,
    f1_points: np.ndarray, pts2_rev: np.ndarray,
    prop1: np.ndarray, prop2_rev: np.ndarray,
    epsilon: float
) -> tuple[int, int, int, int, float]:
    """Expands the matched boundary quadruple by `step` vertices while Cost* <= epsilon."""
    n1 = len(f1_points)
    n2 = len(pts2_rev)
    best_len = 0.0

    while k1 + step <= max_k1 and k2 + step <= max_k2:
        candidates = [
            ((j1 - step) % n1, k1 + step, (j2 - step) % n2, k2 + step),
            (j1, k1 + step, j2, k2 + step),
            ((j1 - step) % n1, k1 + step, j2, k2),
            (j1, k1 + step, j2, k2),
            (j1, k1, (j2 - step) % n2, k2 + step),
            (j1, k1, j2, k2 + step),
        ]

        best_step_cost = float('inf')
        best_step_len = 0.0
        best_next_quad = None

        for cand_j1, cand_k1, cand_j2, cand_k2 in candidates:
            pts1_sub = _extract_circular_slice(f1_points, cand_j1, cand_k1)
            pts2_sub = _extract_circular_slice(pts2_rev, cand_j2, cand_k2)

            len1 = np.sum(np.linalg.norm(np.diff(pts1_sub, axis=0), axis=1))
            len2 = np.sum(np.linalg.norm(np.diff(pts2_sub, axis=0), axis=1))
            if max(len1, len2) > 1.3 * min(len1, len2):
                continue

            q1_sub = _extract_circular_slice(prop1, cand_j1, cand_k1)
            q2_sub = _extract_circular_slice(prop2_rev, cand_j2, cand_k2)

            cost_star, common_len = compute_segment_emd(
                pts1_sub, q1_sub,
                pts2_sub, q2_sub,
                lambda1=0.5, lambda2=0.5
            )

            if cost_star < best_step_cost:
                best_step_cost = cost_star
                best_step_len = common_len
                best_next_quad = (cand_j1, cand_k1, cand_j2, cand_k2)

        if best_next_quad is None or best_step_cost > epsilon:
            break

        j1, k1, j2, k2 = best_next_quad
        best_len = best_step_len

    return j1, k1, j2, k2, best_len


def find_longest_common_boundary(
    f1: ProcessedFragment,
    f2: ProcessedFragment,
    eps_ratio: float = 0.028,
    min_common_len: float = 25.0,
    allow_blank_borders: bool = False,
    top_k: int = 24,
    pbar: tqdm | None = None,
    stop_callback=None,
) -> tuple[float, np.ndarray | None]:
    """
    Finds the best curved/salient common boundary between f1 and f2 using Partial EMD
    (Liu et al. 2008), testing both the full grown arc and trimmed interior sub-arcs
    (to prevent sharp-corner over-expansion onto outer page borders).
    """
    seeds = find_candidate_seeds(f1, f2, top_k=top_k, allow_blank_borders=allow_blank_borders)

    pts2_rev = f2.points[::-1]
    curv2_rev = -f2.curvature[::-1]
    ink2_rev = f2.ink_features[::-1]
    salient2_rev = f2.is_salient_cut[::-1]

    prop1 = np.hstack((f1.curvature[:, None] * 0.75, f1.ink_features * (0.25 / np.sqrt(2.0))))
    prop2_rev = np.hstack((curv2_rev[:, None] * 0.75, ink2_rev * (0.25 / np.sqrt(2.0))))

    ref_perimeter = 2.0 * float(min(np.sum(f1.weights), np.sum(f2.weights)))
    epsilon = min(eps_ratio * ref_perimeter, 42.0)

    best_score = 0.0
    best_M = None

    n1 = len(f1.points)
    n2 = len(f2.points)
    init_win = min(6, n1 - 2, n2 - 2)
    if init_win < 3:
        if pbar is not None:
            pbar.update(top_k)
        return 0.0, None

    max_k1 = int(0.75 * n1)
    max_k2 = int(0.75 * n2)
    coarse_step = max(2, min(n1, n2) // 60)

    for j1_seed, j2_seed in seeds:
        # after Stop the result is thrown away anyway, so the pair just gets no match
        if stop_callback is not None and stop_callback():
            return 0.0, None
        j1 = (j1_seed - init_win // 2) % n1
        j2 = (j2_seed - init_win // 2) % n2
        k1, k2 = init_win, init_win

        j1, k1, j2, k2, len_coarse = _expand_boundary_with_step(
            j1, k1, j2, k2, coarse_step, max_k1, max_k2,
            f1.points, pts2_rev, prop1, prop2_rev, epsilon
        )

        j1, k1, j2, k2, len_fine = _expand_boundary_with_step(
            j1, k1, j2, k2, 1, max_k1, max_k2,
            f1.points, pts2_rev, prop1, prop2_rev, epsilon
        )

        seed_best_len = max(len_coarse, len_fine)

        if seed_best_len >= min_common_len:
            # Evaluate full segment plus central 65% and 82% sub-arcs to shed corner-overhang tails
            quad_candidates = [(j1, k1, j2, k2)]
            if k1 >= 14 and k2 >= 14:
                for frac in (0.82, 0.65):
                    nk1 = max(8, int(round(k1 * frac)))
                    nk2 = max(8, int(round(k2 * frac)))
                    nj1 = (j1 + (k1 - nk1) // 2) % n1
                    nj2 = (j2 + (k2 - nk2) // 2) % n2
                    quad_candidates.append((nj1, nk1, nj2, nk2))

            for q_j1, q_k1, q_j2, q_k2 in quad_candidates:
                c1 = _extract_circular_slice(f1.curvature, q_j1, q_k1)
                c2 = _extract_circular_slice(curv2_rev, q_j2, q_k2)
                s1 = _extract_circular_slice(f1.is_salient_cut, q_j1, q_k1)
                s2 = _extract_circular_slice(salient2_rev, q_j2, q_k2)

                salient_ratio = 0.5 * (float(np.mean(s1)) + float(np.mean(s2)))
                curve_strength = float(np.mean(np.abs(c1)) + np.mean(np.abs(c2)))

                if allow_blank_borders or salient_ratio >= 0.40:
                    M_cand, align_score = compute_rigid_alignment(f1, f2, (q_j1, q_k1, q_j2, q_k2), stop_callback)
                    if align_score > 0.0:
                        curve_bonus = 1.0 + min(2.5, curve_strength * 5.0)
                        effective_score = align_score * (0.25 + 0.75 * salient_ratio) * curve_bonus
                        if effective_score > best_score:
                            best_score = effective_score
                            best_M = M_cand

        if pbar is not None:
            pbar.update(1)

    if pbar is not None and len(seeds) < top_k:
        pbar.update(top_k - len(seeds))

    return best_score, best_M


def _extract_straight_text_segments(f: ProcessedFragment, min_len: float = 45.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Extracts straight polygon edges of `f` that cross printed text (excluding blank outer
    document borders). Returns list of (p_start, p_end) in counter-clockwise contour order.
    """
    n = len(f.points)
    curv_smooth = np.convolve(np.pad(np.abs(f.curvature), 1, mode='wrap'), [0.25, 0.5, 0.25], mode='valid')
    is_straight = curv_smooth < 0.035

    segments = []
    visited = np.zeros(n, dtype=bool)
    for start in range(n):
        if visited[start] or not is_straight[start]:
            continue
        end = start
        while not visited[end % n] and is_straight[end % n] and (end - start) < n:
            visited[end % n] = True
            end += 1
        if end - start < 4:
            continue

        indices = np.arange(start, end) % n
        seg_pts = f.points[indices]
        seg_len = float(np.linalg.norm(seg_pts[-1] - seg_pts[0]))
        if seg_len < min_len:
            continue

        seg_ink = f.ink_features[indices, 1]
        if float(np.mean(seg_ink)) < 0.14:
            continue

        segments.append((seg_pts[0].copy(), seg_pts[-1].copy()))

    return segments


def _find_best_straight_text_match(
    f1: ProcessedFragment,
    f2: ProcessedFragment
) -> tuple[float, np.ndarray | None]:
    """
    Matches straight interior document cuts by aligning text-line orientation and sliding
    along the cut to maximize 24px 1D text-row NCC.
    """
    segs1 = _extract_straight_text_segments(f1, min_len=45.0)
    segs2 = _extract_straight_text_segments(f2, min_len=45.0)
    if not segs1 or not segs2:
        return 0.0, None

    best_score = 0.0
    best_M = None

    for p1_a, p1_b in segs1:
        v1 = p1_b - p1_a
        len1 = float(np.linalg.norm(v1))
        if len1 < 1e-6:
            continue
        u1 = v1 / len1
        ang1 = float(np.arctan2(u1[1], u1[0]))

        for p2_a, p2_b in segs2:
            v2 = p2_a - p2_b
            len2 = float(np.linalg.norm(v2))
            if len2 < 1e-6:
                continue
            u2 = v2 / len2
            ang2 = float(np.arctan2(u2[1], u2[0]))

            rot = ang1 - ang2
            c, s = np.cos(rot), np.sin(rot)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)

            M_rot_only = np.hstack((R, np.zeros((2, 1))))
            orient_ok, _ = _check_text_orientation_compatibility(f1, f2, M_rot_only, max_angle_diff_deg=10.5)
            if not orient_ok:
                continue

            mid2_rot = R @ (0.5 * (p2_a + p2_b))
            half_len2 = 0.5 * len2
            s_min = -half_len2 + 25.0
            s_max = len1 + half_len2 - 25.0
            if s_max <= s_min:
                continue

            overlap_cap = max(180, int(1.6 * min(len1, len2)))
            for ds in np.arange(s_min, s_max + 1.0, 4.0):
                target_mid = p1_a + float(ds) * u1
                t = target_mid - mid2_rot
                M_init = np.hstack((R, t.reshape(2, 1)))

                if not _check_non_overlapping_transform(
                    f1, f2, M_init, max_overlap_ratio=0.02, max_overlap_pixels=overlap_cap
                ):
                    continue

                seg1_line = np.vstack((p1_a, p1_b))
                seg2_line = np.vstack((p2_b, p2_a))
                M_cand = _refine_alignment_icp(
                    M_init, f1, f2, seg2_line, seg1_line, iterations=8, max_overlap_pixels=overlap_cap
                )
                score = _score_alignment_candidate(f1, f2, M_cand, max_overlap_ratio=0.016)
                if score > best_score:
                    best_score = score
                    best_M = M_cand

    return best_score, best_M


def _fallback_boundary_slide_alignment(
    f1: ProcessedFragment,
    f2: ProcessedFragment
) -> np.ndarray:
    """
    Last-resort alignment: searches candidate boundary windows respecting text-line orientation
    and 24px 1D text-row continuity. If a piece is an isolated blank margin scrap with no valid
    seam, parks it cleanly alongside the main document without overlapping it.
    """
    n1 = len(f1.points)
    n2 = len(f2.points)
    pts2_rev = f2.points[::-1]
    curv2_rev = -f2.curvature[::-1]
    ink2_rev = f2.ink_features[::-1]
    salient2_rev = f2.is_salient_cut[::-1]

    win = max(6, min(16, n1 // 4, n2 // 4))
    step1 = max(1, n1 // 44)
    step2 = max(1, n2 // 44)

    candidates = []
    for j1 in range(0, n1, step1):
        c1 = _extract_circular_slice(f1.curvature, j1, win)
        ik1 = _extract_circular_slice(f1.ink_features, j1, win)
        sal1 = float(np.mean(_extract_circular_slice(f1.is_salient_cut, j1, win)))

        for j2 in range(0, n2, step2):
            c2 = _extract_circular_slice(curv2_rev, j2, win)
            ik2 = _extract_circular_slice(ink2_rev, j2, win)
            sal2 = float(np.mean(_extract_circular_slice(salient2_rev, j2, win)))

            feat_err = float(np.mean(np.abs(c1 - c2)) + 0.4 * np.mean(np.linalg.norm(ik1 - ik2, axis=1)))
            sal_bonus = 0.5 * (sal1 + sal2)
            score_key = feat_err - 0.65 * sal_bonus
            if feat_err < 1.5:
                candidates.append((score_key, j1, j2))

    candidates.sort(key=lambda x: x[0])

    best_M = None
    best_quality = 25.0

    for _, j1, j2 in candidates[:50]:
        seg1 = _extract_circular_slice(f1.points, j1, win)
        seg2 = _extract_circular_slice(pts2_rev, j2, win)

        M_init = _svd_rigid_transform_2d(seg2, seg1)
        M = _refine_alignment_icp(M_init, f1, f2, seg2, seg1, iterations=14, max_overlap_pixels=260)

        quality = _score_alignment_candidate(f1, f2, M, max_overlap_ratio=0.020)
        if quality > best_quality:
            best_quality = quality
            best_M = M

    if best_M is not None:
        return best_M

    # Park unattached scrap cleanly alongside main piece aligned to document text-line angle
    pts1 = f1.points
    pts2 = f2.points
    rot = (f1.text_line_angle - f2.text_line_angle) if (f1.has_text_lines and f2.has_text_lines) else 0.0
    c, s = np.cos(rot), np.sin(rot)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    pts2_rot = pts2 @ R.T
    t = np.array([
        np.max(pts1[:, 0]) - np.min(pts2_rot[:, 0]) + 10.0,
        np.mean(pts1[:, 1]) - np.mean(pts2_rot[:, 1])
    ])
    return np.hstack((R, t.reshape(2, 1)))

def _compose_affine_2x3(M_outer: np.ndarray, M_inner: np.ndarray) -> np.ndarray:
    A = np.vstack((M_outer, [0.0, 0.0, 1.0]))
    B = np.vstack((M_inner, [0.0, 0.0, 1.0]))
    return (A @ B)[:2, :]


def _render_members_to_canvas(
    members: list[tuple[ImageFragment, np.ndarray]],
    pad: int = 4
) -> tuple[np.ndarray, list[tuple[ImageFragment, np.ndarray]]]:
    all_corners = []
    for frag, M in members:
        h, w = frag.data.shape[:2]
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        trans_corners = cv2.transform(corners.reshape(-1, 1, 2), M).reshape(-1, 2)
        all_corners.append(trans_corners)

    stacked = np.vstack(all_corners)
    min_xy = np.floor(stacked.min(axis=0)).astype(int)
    max_xy = np.ceil(stacked.max(axis=0)).astype(int)

    offset_x = float(-min_xy[0] + pad)
    offset_y = float(-min_xy[1] + pad)
    canvas_w = int((max_xy[0] - min_xy[0]) + 2 * pad)
    canvas_h = int((max_xy[1] - min_xy[1]) + 2 * pad)

    acc_bgr = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    acc_alpha = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
    updated_members = []

    for frag, M in members:
        M_shifted = M.copy()
        M_shifted[0, 2] += offset_x
        M_shifted[1, 2] += offset_y
        updated_members.append((frag, M_shifted))

        warped = cv2.warpAffine(frag.data, M_shifted, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
        a = warped[:, :, 3:4].astype(np.float32) / 255.0
        bgr = warped[:, :, :3].astype(np.float32)

        acc_bgr += bgr * a
        acc_alpha += a

    safe_alpha = np.maximum(acc_alpha, 1e-6)
    out_bgr = np.clip(acc_bgr / safe_alpha, 0, 255).astype(np.uint8)
    out_alpha = np.clip(acc_alpha * 255.0, 0, 255).astype(np.uint8)

    merged_bgra = np.dstack((out_bgr, out_alpha))
    return merged_bgra, updated_members


def merge_two_pieces(
    piece1: CompositePiece,
    piece2: CompositePiece,
    M_2to1: np.ndarray
) -> CompositePiece:
    combined_members = list(piece1.members)
    for frag, M_mem in piece2.members:
        M_composed = _compose_affine_2x3(M_2to1, M_mem)
        combined_members.append((frag, M_composed))

    merged_bgra, updated_members = _render_members_to_canvas(combined_members, pad=4)

    temp_frag = ImageFragment(data=merged_bgra, original_x=0, original_y=0, rotation=0.0)
    merged_proc = preprocess_fragment(temp_frag, is_composite=True)

    return CompositePiece(image_bgra=merged_bgra, proc=merged_proc, members=updated_members)


def _greedy_assembly_pass(
    pieces: list[CompositePiece],
    pair_matcher_fn,
    pbar: tqdm | None = None,
    stop_callback=None,
) -> list[CompositePiece]:
    """Runs a greedy pairwise assembly pass using `pair_matcher_fn(proc1, proc2) -> (score, M)`."""
    n = len(pieces)
    if n <= 1:
        return pieces

    sim_matrix = np.zeros((n, n), dtype=np.float64)
    transforms: dict[tuple[int, int], np.ndarray | None] = {}

    for i in range(n):
        for j in range(i + 1, n):
            if stop_callback is not None and stop_callback():
                return pieces
            score, M = pair_matcher_fn(pieces[i].proc, pieces[j].proc, pbar=pbar)
            sim_matrix[i, j] = sim_matrix[j, i] = score
            transforms[(i, j)] = M

    while len(pieces) > 1:
        if stop_callback is not None and stop_callback():
            return pieces
        upper_tri = np.triu(sim_matrix, k=1)
        max_idx = np.argmax(upper_tri)
        i, j = np.unravel_index(max_idx, sim_matrix.shape)

        if sim_matrix[i, j] <= 0.0 or transforms.get((i, j)) is None:
            break

        M_j_to_i = transforms[(i, j)]
        merged_piece = merge_two_pieces(pieces[i], pieces[j], M_j_to_i)

        old_indices = [k for k in range(len(pieces)) if k not in (i, j)]
        remaining_pieces = [pieces[k] for k in old_indices]

        new_n = len(remaining_pieces) + 1
        new_sim = np.zeros((new_n, new_n), dtype=np.float64)
        new_transforms = {}

        for new_r, old_r in enumerate(old_indices):
            for new_c in range(new_r + 1, len(old_indices)):
                old_c = old_indices[new_c]
                new_sim[new_r, new_c] = new_sim[new_c, new_r] = sim_matrix[old_r, old_c]
                key = (min(old_r, old_c), max(old_r, old_c))
                new_transforms[(new_r, new_c)] = transforms[key]

        merged_idx = new_n - 1
        for new_r in range(len(old_indices)):
            if stop_callback is not None and stop_callback():
                return pieces
            score_new, M_new = pair_matcher_fn(remaining_pieces[new_r].proc, merged_piece.proc, pbar=pbar)
            new_sim[new_r, merged_idx] = new_sim[merged_idx, new_r] = score_new
            new_transforms[(new_r, merged_idx)] = M_new

        pieces = remaining_pieces + [merged_piece]
        sim_matrix = new_sim
        transforms = new_transforms

    return pieces


def _extract_valid_fragments(fragments) -> list[ImageFragment]:
    if fragments is None:
        return []
    if isinstance(fragments, np.ndarray) and fragments.ndim == 3:
        return []
    return [f for f in list(fragments) if hasattr(f, "data") and isinstance(f.data, np.ndarray)]


def _build_reconstructed_fragments(
    original_fragments: list[ImageFragment],
    final_piece: CompositePiece,
) -> list[ImageFragment]:
    """
    Extracts updated (original_x, original_y, rotation) for each fragment from its final
    2x3 rigid transform on `final_piece.image_bgra`, preserving input fragment order.
    """
    transform_by_id = {id(frag): M for frag, M in final_piece.members}
    reconstructed: list[ImageFragment] = []

    for frag in original_fragments:
        M = transform_by_id.get(id(frag))
        if M is None:
            # Fragment was not attached (possible only when force_attach_orphans=False)
            reconstructed.append(
                ImageFragment(
                    data=frag.data,
                    original_x=frag.original_x,
                    original_y=frag.original_y,
                    rotation=frag.rotation,
                )
            )
            continue

        h, w = frag.data.shape[:2]
        corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
        trans_corners = (corners @ M[:, :2].T) + M[:, 2]

        new_x = int(round(float(np.min(trans_corners[:, 0]))))
        new_y = int(round(float(np.min(trans_corners[:, 1]))))

        delta_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        new_rotation = float((frag.rotation + delta_deg) % 360.0)

        reconstructed.append(
            ImageFragment(
                data=frag.data,
                original_x=new_x,
                original_y=new_y,
                rotation=new_rotation,
            )
        )

    return reconstructed

def run_emd(
    fragments: list[ImageFragment],
    cut_mode: str = "auto",
    eps_ratio: float = 0.028,
    min_common_len: float = 25.0,
    allow_blank_borders: bool = False,
    force_attach_orphans: bool = True,
    seeds_per_pair: int = 24,
    progress_callback=None,
    stop_callback=None,
) -> tuple[np.ndarray | None, list[ImageFragment]]:
    def stopped() -> bool:
        return stop_callback is not None and stop_callback()

    mode = cut_mode.lower().strip()
    if mode not in ("auto", "curved", "straight"):
        raise ValueError(f"Unknown cut_mode: {cut_mode!r}. Expected 'auto', 'curved', or 'straight'.")

    fragments_list = _extract_valid_fragments(fragments)
    if not fragments_list:
        return np.zeros((400, 400, 3), dtype=np.uint8), []
    if len(fragments_list) == 1:
        single = fragments_list[0]
        if progress_callback is not None:
            progress_callback(1.0, "Done")
        return _bgra_to_bgr_with_bg(single.data), [
            ImageFragment(
                data=single.data,
                original_x=0,
                original_y=0,
                rotation=single.rotation,
            )
        ]

    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    pieces: list[CompositePiece] = []
    total_frags = len(fragments_list)

    for idx, frag in enumerate(fragments_list):
        if stopped():
            return None, []
        if progress_callback is not None:
            progress_callback(0.10 * (idx / total_frags), f"Preprocessing {idx + 1}/{total_frags}")
        pieces.append(
            CompositePiece(
                image_bgra=frag.data.copy(),
                proc=preprocess_fragment(frag, is_composite=False),
                members=[(frag, identity.copy())],
            )
        )

    n = len(pieces)
    run_curved = mode in ("auto", "curved")
    run_straight = mode in ("auto", "straight")
    total_steps = ((n - 1) ** 2) * seeds_per_pair if run_curved else 1
    pass1_end = 0.85 if run_straight else 0.95

    with tqdm(total=total_steps, desc="Reconstructing (EMD)", disable=(progress_callback is not None)) as raw_pbar:
        pbar = _ProgressBridge(raw_pbar, start_frac=0.10, end_frac=pass1_end, progress_callback=progress_callback)

        # Pass 1: Curved & salient cuts via Partial EMD + 1D text-row tangential lock
        if run_curved:
            pieces = _greedy_assembly_pass(
                pieces,
                lambda p1, p2, pbar=None: find_longest_common_boundary(
                    p1,
                    p2,
                    eps_ratio=eps_ratio,
                    min_common_len=min_common_len,
                    allow_blank_borders=allow_blank_borders,
                    top_k=seeds_per_pair,
                    pbar=pbar,
                    stop_callback=stop_callback,
                ),
                pbar=pbar,
                stop_callback=stop_callback,
            )
            if stopped():
                return None, []

        # Pass 2: Straight interior cuts crossing printed text
        if run_straight and len(pieces) > 1:
            m = len(pieces)
            pass2_pairs = max(1, (m - 1) ** 2)
            pass2_done = [0]

            def _straight_matcher(p1, p2, pbar=None):
                res = _find_best_straight_text_match(p1, p2)
                pass2_done[0] += 1
                if progress_callback is not None:
                    frac = min(1.0, pass2_done[0] / pass2_pairs)
                    progress_callback(0.85 + 0.10 * frac, "Matching straight text cuts...")
                return res

            if progress_callback is not None:
                progress_callback(0.85, "Matching straight text cuts...")
            pieces = _greedy_assembly_pass(
                pieces,
                _straight_matcher,
                pbar=None,
                stop_callback=stop_callback,
            )
            if stopped():
                return None, []

        # Pass 3: Force-attach any remaining pieces or keep only the largest assembled component
        if len(pieces) > 1:
            if progress_callback is not None:
                progress_callback(0.95, "Attaching remaining pieces...")
            if force_attach_orphans:
                while len(pieces) > 1:
                    if stopped():
                        return None, []
                    pieces.sort(key=lambda p: len(p.proc.points), reverse=True)
                    main_piece = pieces[0]
                    orphan_piece = pieces[1]
                    M_attach = _fallback_boundary_slide_alignment(main_piece.proc, orphan_piece.proc)
                    merged = merge_two_pieces(main_piece, orphan_piece, M_attach)
                    pieces = [merged] + pieces[2:]
            else:
                pieces.sort(key=lambda p: int(np.count_nonzero(p.image_bgra[:, :, 3])), reverse=True)

        if pbar.n < pbar.total:
            pbar.update(pbar.total - pbar.n)

    if progress_callback is not None:
        progress_callback(0.98, "Straightening & orienting document...")

    oriented_piece = _deskew_and_orient_piece(pieces[0], stop_callback=stop_callback)
    if oriented_piece is None:
        return None, []
    pieces[0] = oriented_piece

    if progress_callback is not None:
        progress_callback(0.99, "Rendering result...")

    reconstructed_img = _bgra_to_bgr_with_bg(pieces[0].image_bgra)
    reconstructed_fragments = _build_reconstructed_fragments(fragments_list, pieces[0])

    if progress_callback is not None:
        progress_callback(1.0, "Done")

    return reconstructed_img, reconstructed_fragments

def _bgra_to_bgr_with_bg(
    bgra: np.ndarray, 
    bg_colour: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """Composites a BGRA image over a solid BGR background colour."""
    if bg_colour is None:
        visible_pixels = bgra[bgra[:, :, 3] > 0]
        if len(visible_pixels) > 0:
            bg_colour = pick_background_colour(visible_pixels.reshape(1, -1, 4))
        else:
            bg_colour = DARK_BACKGROUND

    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    bgr = bgra[:, :, :3].astype(np.float32)
    
    bg_bgr = np.array(bg_colour[:3], dtype=np.float32)

    composited = bgr * alpha + bg_bgr * (1.0 - alpha)
    return np.clip(composited, 0, 255).astype(np.uint8)