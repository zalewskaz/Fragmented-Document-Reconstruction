import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.reconstruction_algorithms import emd_matching as emd
from src.models import ImageFragment

# ---------------------------------------------------------------------------
# Helpers for generating synthetic document fragments
# ---------------------------------------------------------------------------

def _make_document_canvas(width: int = 260, height: int = 320, paper_val: int = 245) -> np.ndarray:
    """Creates a synthetic BGR document page with horizontal text-like rows."""
    rng = np.random.default_rng(42)
    img = np.full((height, width, 3), paper_val, dtype=np.uint8)

    for y in range(36, height - 30, 20):
        x = 28
        while x < width - 45:
            word_w = int(rng.integers(14, 38))
            if x + word_w >= width - 28:
                break
            cv2.rectangle(img, (x, y - 5), (x + word_w, y + 2), (25, 25, 25), thickness=-1)
            if rng.random() > 0.55:
                cv2.rectangle(img, (x + 2, y - 9), (x + 6, y - 5), (25, 25, 25), thickness=-1)
            x += word_w + int(rng.integers(6, 13))

    return img


def _crop_and_rotate_fragment(
    doc_bgr: np.ndarray,
    mask: np.ndarray,
    angle_deg: float = 0.0,
    pad: int = 8
) -> ImageFragment:
    """Crops a fragment using a binary mask, optionally rotates it, and returns a BGRA ImageFragment."""
    ys, xs = np.where(mask > 0)
    x0, x1 = max(0, xs.min() - pad), min(doc_bgr.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(doc_bgr.shape[0], ys.max() + pad + 1)

    crop_bgr = doc_bgr[y0:y1, x0:x1].copy()
    crop_alpha = np.where(mask[y0:y1, x0:x1] > 0, 255, 0).astype(np.uint8)
    bgra = np.dstack((crop_bgr, crop_alpha))

    if abs(angle_deg) > 1e-6:
        h, w = bgra.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
        new_w = int(np.ceil(h * sin_a + w * cos_a)) + 2 * pad
        new_h = int(np.ceil(h * cos_a + w * sin_a)) + 2 * pad
        M[0, 2] += (new_w / 2.0) - cx
        M[1, 2] += (new_h / 2.0) - cy
        bgra = cv2.warpAffine(
            bgra, M, (new_w, new_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0)
        )

    return ImageFragment(data=bgra, original_x=0, original_y=0, rotation=0.0)


def _make_rect_fragment(
    width: int = 160,
    height: int = 160,
    with_text: bool = True,
    vertical_text: bool = False
) -> ImageFragment:
    """Creates a rectangular BGRA fragment with optional horizontal or vertical text lines."""
    bgra = np.zeros((height + 16, width + 16, 4), dtype=np.uint8)
    bgra[8:8 + height, 8:8 + width, :3] = 245
    bgra[8:8 + height, 8:8 + width, 3] = 255

    if with_text:
        if not vertical_text:
            for y in range(24, height - 12, 18):
                cv2.line(bgra, (20, y), (width - 12, y), (20, 20, 20, 255), thickness=3)
        else:
            for x in range(24, width - 12, 18):
                cv2.line(bgra, (x, 20), (x, height - 12), (20, 20, 20, 255), thickness=3)

    return ImageFragment(data=bgra, original_x=0, original_y=0, rotation=0.0)

def _measure_reconstructed_paper_bbox_area(recon_bgr: np.ndarray) -> int:
    """Measures the bounding-box area of bright reconstructed paper pixels (paper_val ~ 245)."""
    gray = cv2.cvtColor(recon_bgr, cv2.COLOR_BGR2GRAY)
    paper_mask = (gray > 180).astype(np.uint8)
    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    ys, xs = np.where(paper_mask > 0)
    assert len(xs) > 0 and len(ys) > 0
    return int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))

# ---------------------------------------------------------------------------
# 1. Geometry, curvature, and rigid transform tests
# ---------------------------------------------------------------------------

def test_compute_inward_normals_pointing_inside():
    top = np.column_stack((np.arange(0, 100, 5), np.zeros(20)))
    right = np.column_stack((np.full(20, 100), np.arange(0, 100, 5)))
    bottom = np.column_stack((np.arange(100, 0, -5), np.full(20, 100)))
    left = np.column_stack((np.zeros(20), np.arange(100, 0, -5)))
    square = np.vstack((top, right, bottom, left)).astype(np.float64)

    for poly in (square, square[::-1]):  # both CCW and CW winding orders
        normals = emd._compute_inward_normals(poly)
        norms_len = np.linalg.norm(normals, axis=1)
        assert np.allclose(norms_len, 1.0, atol=1e-5)

        shifted = poly + 5.0 * normals
        dist_before = np.linalg.norm(poly - np.array([50.0, 50.0]), axis=1)
        dist_after = np.linalg.norm(shifted - np.array([50.0, 50.0]), axis=1)
        assert np.all(dist_after < dist_before)


def test_resample_polyline_uniform_spacing():
    line = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]])  # total arc length = 70
    resampled = emd.resample_polyline(line, num_samples=8)

    assert resampled.shape == (8, 2)
    diffs = np.linalg.norm(np.diff(resampled, axis=0), axis=1)
    assert np.allclose(diffs, 10.0, atol=1e-5)

    single = emd.resample_polyline(np.array([[5.0, 7.0]]), num_samples=4)
    assert single.shape == (4, 2)
    assert np.allclose(single, [5.0, 7.0])


def test_liu_multiscale_curvature_corners_vs_straight_edges():
    step = 6.0
    s = 240.0
    pts = np.vstack([
        np.column_stack((np.arange(0, s, step), np.zeros(int(s / step)))),
        np.column_stack((np.full(int(s / step), s), np.arange(0, s, step))),
        np.column_stack((np.arange(s, 0, -step), np.full(int(s / step), s))),
        np.column_stack((np.zeros(int(s / step)), np.arange(s, 0, -step))),
    ])

    curv = emd.compute_liu_multiscale_curvature(pts, radii=[18.0, 36.0, 60.0], num_dirs=360)
    assert curv.shape == (len(pts),)

    # Mid-edge vertex (index 20) should be near zero; corner vertex (index 0) strongly positive
    assert abs(curv[20]) < 0.03
    assert curv[0] > 0.15

    tiny = emd.compute_liu_multiscale_curvature(pts[:6])
    assert np.all(tiny == 0.0)


def test_svd_rigid_transform_2d_recovers_rotation_and_translation():
    rng = np.random.default_rng(7)
    src = rng.uniform(-50.0, 120.0, size=(40, 2))

    theta = np.deg2rad(37.5)
    R_true = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t_true = np.array([42.0, -18.5])
    dst = (src @ R_true.T) + t_true

    M = emd._svd_rigid_transform_2d(src, dst)
    assert M.shape == (2, 3)
    assert np.isclose(np.linalg.det(M[:, :2]), 1.0, atol=1e-6)
    assert np.allclose(M[:, :2], R_true, atol=1e-5)
    assert np.allclose(M[:, 2], t_true, atol=1e-5)


def test_compose_affine_2x3():
    M1 = np.array([[0.0, -1.0, 10.0], [1.0, 0.0, 20.0]])
    M2 = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]])
    M_comp = emd._compose_affine_2x3(M1, M2)

    pt = np.array([2.0, 4.0])
    p_seq = (M1[:, :2] @ ((M2[:, :2] @ pt) + M2[:, 2])) + M1[:, 2]
    p_comp = (M_comp[:, :2] @ pt) + M_comp[:, 2]
    assert np.allclose(p_seq, p_comp, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Ink extraction, text orientation, and preprocessing tests
# ---------------------------------------------------------------------------

def test_extract_ink_map_lighting_invariance_and_mask():
    frag_bright = _make_rect_fragment(120, 120, with_text=True)
    mask = (frag_bright.data[:, :, 3] > 0).astype(np.uint8) * 255
    ink_bright = emd._extract_ink_map(frag_bright.data, mask)

    assert np.all(ink_bright[mask == 0] == 0.0)
    assert float(np.max(ink_bright)) > 0.55
    assert float(np.median(ink_bright[mask > 0])) < 0.05

    # Simulate yellowed/darker paper scan
    frag_yellow = ImageFragment(data=frag_bright.data.copy(), original_x=0, original_y=0, rotation=0.0)
    frag_yellow.data[:, :, :3] = np.clip(frag_yellow.data[:, :, :3].astype(int) - 60, 0, 255).astype(np.uint8)
    ink_yellow = emd._extract_ink_map(frag_yellow.data, mask)

    assert np.corrcoef(ink_bright.ravel(), ink_yellow.ravel())[0, 1] > 0.97


def test_estimate_text_line_orientation_horizontal_vertical_and_blank():
    # 1. Horizontal text rows
    f_horiz = _make_rect_fragment(180, 180, with_text=True, vertical_text=False)
    mask_h = (f_horiz.data[:, :, 3] > 0).astype(np.uint8) * 255
    ink_h = emd._extract_ink_map(f_horiz.data, mask_h)
    ang_h, has_h, bidir_h = emd._estimate_text_line_orientation(ink_h, mask_h)
    assert has_h is True
    assert bidir_h is False
    assert min(ang_h, np.pi - ang_h) < np.deg2rad(6.0)

    # 2. Vertical text columns
    f_vert = _make_rect_fragment(180, 180, with_text=True, vertical_text=True)
    mask_v = (f_vert.data[:, :, 3] > 0).astype(np.uint8) * 255
    ink_v = emd._extract_ink_map(f_vert.data, mask_v)
    ang_v, has_v, bidir_v = emd._estimate_text_line_orientation(ink_v, mask_v)
    assert has_v is True
    assert bidir_v is False
    assert abs(ang_v - 0.5 * np.pi) < np.deg2rad(6.0)

    # 3. Blank page
    f_blank = _make_rect_fragment(180, 180, with_text=False)
    mask_b = (f_blank.data[:, :, 3] > 0).astype(np.uint8) * 255
    ink_b = emd._extract_ink_map(f_blank.data, mask_b)
    _, has_b, _ = emd._estimate_text_line_orientation(ink_b, mask_b)
    assert has_b is False


def test_preprocess_fragment_outputs_consistent_shapes():
    frag = _make_rect_fragment(180, 140, with_text=True)
    proc = emd.preprocess_fragment(frag)

    n = len(proc.points)
    m = len(proc.dense_points)
    assert 60 <= n <= 300
    assert 100 <= m <= 600
    assert proc.dense_normals.shape == (m, 2)
    assert proc.dense_ink.shape == (m,)
    assert proc.curvature.shape == (n,)
    assert proc.ink_features.shape == (n, 2)
    assert proc.is_salient_cut.shape == (n,)
    assert proc.has_text_lines is True


# ---------------------------------------------------------------------------
# 3. Partial EMD, collision check, and text orientation compatibility tests
# ---------------------------------------------------------------------------

def test_compute_segment_emd_identical_vs_mismatched():
    pts = np.column_stack((np.linspace(0, 100, 25), np.zeros(25)))
    q_same = np.column_stack((np.linspace(0.0, 0.5, 25), np.ones(25) * 0.2, np.ones(25) * 0.3))
    q_diff = np.column_stack((np.linspace(0.8, 0.0, 25), np.zeros(25), np.zeros(25)))

    cost_same, len_same = emd.compute_segment_emd(pts, q_same, pts.copy(), q_same.copy())
    cost_diff, _ = emd.compute_segment_emd(pts, q_same, pts.copy(), q_diff)

    assert np.isclose(len_same, 100.0, atol=1e-4)
    assert cost_same < 1e-3
    assert cost_diff > cost_same + 5.0


def test_check_text_orientation_compatibility():
    p1 = emd.preprocess_fragment(_make_rect_fragment(160, 160, with_text=True))
    p2 = emd.preprocess_fragment(_make_rect_fragment(160, 160, with_text=True))

    # 0 deg -> parallel text lines (1.15x weight)
    M_0 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ok_0, w_0 = emd._check_text_orientation_compatibility(p1, p2, M_0)
    assert ok_0 is True and np.isclose(w_0, 1.15)

    # 90 deg -> orthogonal mixed layout allowed (0.85x weight)
    M_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    ok_90, w_90 = emd._check_text_orientation_compatibility(p1, p2, M_90)
    assert ok_90 is True and np.isclose(w_90, 0.85)

    # 35 deg -> skewed orientation rejected
    th = np.deg2rad(35.0)
    M_35 = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0]])
    ok_35, w_35 = emd._check_text_orientation_compatibility(p1, p2, M_35)
    assert ok_35 is False and w_35 == 0.0


def test_check_non_overlapping_transform():
    p1 = emd.preprocess_fragment(_make_rect_fragment(120, 120, with_text=False))
    p2 = emd.preprocess_fragment(_make_rect_fragment(120, 120, with_text=False))

    # Edge-to-edge contact (shifted 120 px right) -> valid
    M_touch = np.array([[1.0, 0.0, 120.0], [0.0, 1.0, 0.0]])
    assert bool(emd._check_non_overlapping_transform(p1, p2, M_touch)) is True

    # Deep interior overlap (shifted only 40 px right) -> rejected
    M_overlap = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, 0.0]])
    assert bool(emd._check_non_overlapping_transform(p1, p2, M_overlap)) is False


def _angle_diff_deg(a: float, b: float) -> float:
    """Returns the shortest angular distance in degrees between two angles."""
    return abs((a - b + 180.0) % 360.0 - 180.0)

def _rotated_bbox_center(frag: ImageFragment) -> tuple[float, float]:
    """Returns the (cx, cy) center of `frag` after rotating its bounding box by `frag.rotation`."""
    h, w = frag.data.shape[:2]
    rad = np.deg2rad(frag.rotation)
    cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
    rot_w = w * cos_a + h * sin_a
    rot_h = w * sin_a + h * cos_a
    return frag.original_x + 0.5 * rot_w, frag.original_y + 0.5 * rot_h

# ---------------------------------------------------------------------------
# 4. Integration tests for run_emd, reconstructed fragments, and compositing
# ---------------------------------------------------------------------------

def test_bgra_to_bgr_with_bg_uses_background_picker(monkeypatch):
    called = {"count": 0}

    def fake_picker(pixels):
        called["count"] += 1
        return (10, 20, 30, 255)

    monkeypatch.setattr(emd, "pick_background_colour", fake_picker)

    bgra = np.zeros((20, 20, 4), dtype=np.uint8)
    bgra[5:15, 5:15] = (200, 210, 220, 255)

    res = emd._bgra_to_bgr_with_bg(bgra, bg_colour=None)
    assert called["count"] == 1
    assert res.shape == (20, 20, 3)
    assert tuple(res[0, 0]) == (10, 20, 30)
    assert tuple(res[10, 10]) == (200, 210, 220)

    # Fully transparent image -> falls back to DARK_BACKGROUND
    empty_bgra = np.zeros((10, 10, 4), dtype=np.uint8)
    res_empty = emd._bgra_to_bgr_with_bg(empty_bgra, bg_colour=None)
    assert tuple(res_empty[0, 0]) == tuple(emd.DARK_BACKGROUND[:3])


def test_run_emd_edge_cases():
    out_empty, frags_empty = emd.run_emd([])
    assert out_empty.shape == (400, 400, 3)
    assert out_empty.dtype == np.uint8
    assert np.all(out_empty == 0)
    assert frags_empty == []

    out_none, frags_none = emd.run_emd(None)
    assert out_none.shape == (400, 400, 3)
    assert frags_none == []

    single_frag = ImageFragment(
        data=_make_rect_fragment(100, 80, with_text=True).data,
        original_x=45,
        original_y=60,
        rotation=15.0,
    )
    out_single, frags_single = emd.run_emd([single_frag])
    assert out_single.ndim == 3 and out_single.shape[2] == 3
    assert out_single.dtype == np.uint8
    assert len(frags_single) == 1
    assert frags_single[0].data is single_frag.data
    assert frags_single[0].original_x == 0
    assert frags_single[0].original_y == 0
    assert np.isclose(frags_single[0].rotation, 15.0)


def test_build_reconstructed_fragments_transforms_and_unattached_fallback():
    frag_attached = ImageFragment(
        data=np.zeros((40, 60, 4), dtype=np.uint8),
        original_x=5,
        original_y=10,
        rotation=30.0,
    )
    frag_orphan = ImageFragment(
        data=np.zeros((30, 30, 4), dtype=np.uint8),
        original_x=123,
        original_y=456,
        rotation=75.0,
    )

    M_90_cw = np.array([[0.0, -1.0, 100.0], [1.0, 0.0, 50.0]], dtype=np.float64)
    dummy_proc = emd.preprocess_fragment(_make_rect_fragment(80, 80, with_text=False))
    final_piece = emd.CompositePiece(
        image_bgra=np.zeros((200, 200, 4), dtype=np.uint8),
        proc=dummy_proc,
        members=[(frag_attached, M_90_cw)],
    )

    result = emd._build_reconstructed_fragments([frag_attached, frag_orphan], final_piece)
    assert len(result) == 2

    # Corners (0,0), (60,0), (60,40), (0,40) map to x in [60, 100], y in [50, 110]
    assert result[0].data is frag_attached.data
    assert result[0].original_x == 60
    assert result[0].original_y == 50
    assert np.isclose(result[0].rotation, (30.0 + 90.0) % 360.0)

    # Unattached fragment preserves its original coordinates and rotation
    assert result[1].data is frag_orphan.data
    assert result[1].original_x == 123
    assert result[1].original_y == 456
    assert np.isclose(result[1].rotation, 75.0)


def test_run_emd_reconstructs_two_curved_tear_pieces():
    """End-to-end Pass 1 test: splits a text page along a wavy tear and rotates one half."""
    doc = _make_document_canvas(width=260, height=320, paper_val=245)
    h, w = doc.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w]
    in_page = (xx >= 15) & (xx < w - 15) & (yy >= 15) & (yy < h - 15)
    cut_x = 130.0 + 22.0 * np.sin(2.0 * np.pi * yy / 140.0)

    mask_left = (in_page & (xx <= cut_x)).astype(np.uint8) * 255
    mask_right = (in_page & (xx > cut_x)).astype(np.uint8) * 255

    frag_left = _crop_and_rotate_fragment(doc, mask_left, angle_deg=0.0)
    frag_right = _crop_and_rotate_fragment(doc, mask_right, angle_deg=28.0)

    expected_area = int(np.count_nonzero(in_page))
    recon, frags = emd.run_emd([frag_left, frag_right])

    assert recon.ndim == 3 and recon.shape[2] == 3
    bbox_area = _measure_reconstructed_paper_bbox_area(recon)
    assert abs(bbox_area - expected_area) / expected_area < 0.14

    assert len(frags) == 2
    assert frags[0].data is frag_left.data
    assert frags[1].data is frag_right.data
    for f in frags:
        assert 0 <= f.original_x < recon.shape[1]
        assert 0 <= f.original_y < recon.shape[0]
    assert _angle_diff_deg(frags[0].rotation, 0.0) < 5.0
    assert _angle_diff_deg(frags[1].rotation, 28.0) < 5.0
    cx0, cy0 = _rotated_bbox_center(frags[0])
    cx1, cy1 = _rotated_bbox_center(frags[1])
    assert cx1 > cx0
    assert abs(cy1 - cy0) < 15.0

def test_run_emd_reconstructs_straight_text_cut_pieces():
    """End-to-end Pass 2 test: splits a text page with a straight cut and flips one piece 180 deg."""
    doc = _make_document_canvas(width=260, height=300, paper_val=245)
    h, w = doc.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w]
    in_page = (xx >= 15) & (xx < w - 15) & (yy >= 15) & (yy < h - 15)

    mask_left = (in_page & (xx <= 130)).astype(np.uint8) * 255
    mask_right = (in_page & (xx > 130)).astype(np.uint8) * 255

    frag_left = _crop_and_rotate_fragment(doc, mask_left, angle_deg=0.0)
    frag_right = _crop_and_rotate_fragment(doc, mask_right, angle_deg=180.0)

    expected_area = int(np.count_nonzero(in_page))
    recon, frags = emd.run_emd([frag_left, frag_right])

    bbox_area = _measure_reconstructed_paper_bbox_area(recon)
    assert abs(bbox_area - expected_area) / expected_area < 0.18

    assert len(frags) == 2
    assert frags[0].data is frag_left.data
    assert frags[1].data is frag_right.data
    for f in frags:
        assert 0 <= f.original_x < recon.shape[1]
        assert 0 <= f.original_y < recon.shape[0]
    assert _angle_diff_deg(frags[0].rotation, 0.0) < 5.0
    assert _angle_diff_deg(frags[1].rotation, 180.0) < 5.0
    cx0, cy0 = _rotated_bbox_center(frags[0])
    cx1, cy1 = _rotated_bbox_center(frags[1])
    assert cx1 > cx0
    assert abs(cy1 - cy0) <= 45.0

def test_pair_gets_no_match_after_stop():
    """After Stop the search for the common boundary ends before the first seed."""
    left = emd.preprocess_fragment(_make_rect_fragment(80, 80, with_text=True))
    right = emd.preprocess_fragment(_make_rect_fragment(80, 80, with_text=True))

    assert emd.find_longest_common_boundary(left, right, stop_callback=lambda: True) == (0.0, None)
