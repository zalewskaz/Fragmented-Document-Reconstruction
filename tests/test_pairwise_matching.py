import cv2
import numpy as np
import pytest

from models import ImageFragment
from reconstruction_algorithms import pairwise_matching as pm


# ==========================================
# SYNTHETIC DOCUMENT & FRAGMENT TEST HELPERS
# ==========================================


def make_solid_bgra(
    height: int,
    width: int,
    bgr: tuple[int, int, int] = (255, 255, 255),
    alpha: int = 255,
) -> np.ndarray:
    """Creates a uniform BGRA uint8 image."""
    img = np.empty((height, width, 4), dtype=np.uint8)
    img[:, :, 0] = bgr[0]
    img[:, :, 1] = bgr[1]
    img[:, :, 2] = bgr[2]
    img[:, :, 3] = alpha
    return img


def make_synthetic_document(
    height: int = 60,
    strip_width: int = 24,
    num_strips: int = 5,
    left_margin: int = 0,
    right_margin: int = 0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Generates a deterministic, high-contrast, horizontally smooth, non-periodic
    BGRA document split into `num_strips` vertical strips.

    - Interior edges have high vertical variance (>> 10.0) so they are never
      flagged as blank margins.
    - True adjacent seams are smooth (small pixel jumps and tiny curvature),
      while non-adjacent seams differ sharply.
    - Optional solid-white `left_margin` and `right_margin` simulate document
      margins for anchor and blank-edge-protection testing.
    """
    total_width = strip_width * num_strips
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, total_width, dtype=np.float32)[None, :]

    gray = (
        127.5
        + 50.0 * np.sin(2.0 * np.pi * (1.5 * y + 0.7 * x))
        + 35.0 * np.cos(2.0 * np.pi * (3.0 * y - 0.55 * x * x))
        + 25.0 * (2.0 * x - 1.0) * np.sin(2.0 * np.pi * 4.5 * y)
    )
    gray_u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    doc = np.empty((height, total_width, 4), dtype=np.uint8)
    doc[:, :, 0] = gray_u8
    doc[:, :, 1] = gray_u8
    doc[:, :, 2] = gray_u8
    doc[:, :, 3] = 255

    if left_margin > 0:
        doc[:, :left_margin, :3] = 255
    if right_margin > 0:
        doc[:, -right_margin:, :3] = 255

    strips = [
        doc[:, i * strip_width : (i + 1) * strip_width, :].copy()
        for i in range(num_strips)
    ]
    return doc, strips


def wrap_strips_as_fragments(
    strips: list[np.ndarray],
    pad_left: int = 0,
    pad_right: int = 0,
    pad_top: int = 0,
    pad_bottom: int = 0,
    order: list[int] | None = None,
    rotate_indices: set[int] | None = None,
) -> list[ImageFragment]:
    """
    Wraps strip arrays in ImageFragment objects, optionally rotating selected
    original indices by 180 degrees and adding transparent padding filled with
    loud hidden RGB noise to verify alpha masking.
    """
    indices = order if order is not None else list(range(len(strips)))
    rotate_set = rotate_indices or set()
    fragments: list[ImageFragment] = []

    for idx in indices:
        strip = strips[idx].copy()
        if idx in rotate_set:
            strip = cv2.rotate(strip, cv2.ROTATE_180)

        h = strip.shape[0]
        parts = []
        if pad_left > 0:
            parts.append(make_solid_bgra(h, pad_left, bgr=(0, 0, 255), alpha=0))
        parts.append(strip)
        if pad_right > 0:
            parts.append(make_solid_bgra(h, pad_right, bgr=(255, 0, 0), alpha=0))
        padded = np.hstack(parts)

        w = padded.shape[1]
        v_parts = []
        if pad_top > 0:
            v_parts.append(make_solid_bgra(pad_top, w, bgr=(0, 255, 0), alpha=0))
        v_parts.append(padded)
        if pad_bottom > 0:
            v_parts.append(make_solid_bgra(pad_bottom, w, bgr=(0, 255, 255), alpha=0))
        padded = np.vstack(v_parts)

        fragments.append(
            ImageFragment(data=padded, original_x=0, original_y=0, rotation=0.0)
        )
    return fragments


def make_linear_ramp_strips(
    height: int = 20, width: int = 8, slope: int = 5
) -> tuple[dict, dict]:
    """
    Creates two adjacent processed strips forming an exact horizontal linear
    ramp `10 + 2*y + slope*x` (no uint8 clipping).
    """
    y = np.arange(height, dtype=np.int32)[:, None]
    x = np.arange(2 * width, dtype=np.int32)[None, :]
    vals = (10 + 2 * y + slope * x).astype(np.uint8)

    full = np.empty((height, 2 * width, 4), dtype=np.uint8)
    full[:, :, :3] = vals[:, :, None]
    full[:, :, 3] = 255

    frags = wrap_strips_as_fragments([full[:, :width], full[:, width:]])
    processed = pm.process_fragments(frags)
    return processed[0], processed[1]


def matches_ignoring_180(reconstructed: np.ndarray, doc: np.ndarray) -> bool:
    """Checks exact equality up to a global 180-degree rotation."""
    return np.array_equal(reconstructed, doc) or np.array_equal(
        reconstructed, cv2.rotate(doc, cv2.ROTATE_180)
    )


def zero_offset_scorer(
    _left: dict, _right: dict, return_offset: bool = False
) -> float | tuple[float, int]:
    return (0.0, 0) if return_offset else 0.0


# =====================
# 1. ANCHORING HELPERS
# =====================


class TestCountBlankColumns:
    def test_fully_blank_left_and_right(self):
        img = make_solid_bgra(40, 12, bgr=(200, 200, 200))
        assert pm.count_blank_columns(img, edge="left") == (12, True)
        assert pm.count_blank_columns(img, edge="right") == (12, True)

    def test_partial_margin_on_left_vs_right(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=2, left_margin=9, right_margin=7
        )
        assert pm.count_blank_columns(strips[0], edge="left") == (9, False)
        assert pm.count_blank_columns(strips[0], edge="right") == (0, False)
        assert pm.count_blank_columns(strips[1], edge="right") == (7, False)
        assert pm.count_blank_columns(strips[1], edge="left") == (0, False)

    def test_noise_tolerance_ratio_allows_small_specks(self):
        # Height 100, 5% tolerance => up to 5 outlier pixels per column allowed
        img = make_solid_bgra(100, 10, bgr=(240, 240, 240))
        img[:4, :6, :3] = 0  # 4 <= 5 -> blank
        img[:6, 6, :3] = 0   # 6 > 5 -> stops counting
        assert pm.count_blank_columns(
            img, color_diff_threshold=30, edge="left", noise_tolerance_ratio=0.05
        ) == (6, False)

    def test_color_diff_threshold_boundary(self):
        img = make_solid_bgra(50, 8, bgr=(150, 150, 150))
        # Diff of exactly 30 is not > 30, so still blank
        img[:20, :4, :3] = 180
        # Diff of 31 (> 30) on 20/50 rows (> 5%) stops counting
        img[:20, 4, :3] = 181
        assert pm.count_blank_columns(img, color_diff_threshold=30, edge="left") == (4, False)

    def test_ignores_transparent_pixels_and_columns(self):
        img = make_solid_bgra(40, 10, bgr=(200, 200, 200), alpha=255)
        # Fully transparent columns with hidden dark RGB still count as blank
        img[:, :4, :3] = 0
        img[:, :4, 3] = 0
        # Partially transparent columns with hidden dark RGB are ignored
        img[:20, 4:6, :3] = 0
        img[:20, 4:6, 3] = 0
        # Column 6 has opaque dark pixels exceeding 5% tolerance
        img[:10, 6, :3] = 0
        assert pm.count_blank_columns(img, edge="left") == (6, False)

    def test_zero_width_image_returns_zero_and_true(self):
        empty = np.zeros((20, 0, 4), dtype=np.uint8)
        assert pm.count_blank_columns(empty, edge="left") == (0, True)


class TestRankAndFindAnchors:
    def test_tier1_selects_widest_blank_margin(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=10, right_margin=8
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))

        idx, score, is_full, is_good, should_rotate = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5
        )
        assert (idx, score, is_full, is_good, should_rotate) == (0, 10.0, False, True, False)

        r_idx, r_score, r_full, r_good, r_rot = pm.find_best_anchor_idx(
            processed, edge="right", min_blank_cols=5
        )
        assert (r_idx, r_score, r_full, r_good, r_rot) == (2, 8.0, False, True, False)

    def test_tier1_with_rotation_selects_wider_opposite_edge(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=6, right_margin=12
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))

        idx, score, is_full, is_good, should_rotate = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5, allow_rotation=True
        )
        assert (idx, score, is_full, is_good, should_rotate) == (2, 12.0, False, True, True)

    def test_tier2_relaxed_noise_fallback(self):
        # 10% outlier pixels on first 10 cols -> fails Tier 1 (5%), passes Tier 2 (15%)
        noisy_margin = make_solid_bgra(100, 20, bgr=(200, 200, 200))
        noisy_margin[:10, :10, :3] = 100
        noisy_margin[:50, 10:, :3] = 0

        textured = make_solid_bgra(100, 20, bgr=(255, 255, 255))
        textured[:50, :, :3] = 0

        processed = pm.process_fragments(
            wrap_strips_as_fragments([textured, noisy_margin])
        )
        idx, score, is_full, is_good, should_rotate = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5
        )
        assert (idx, score, is_full, is_good, should_rotate) == (1, 10.0, False, True, False)

    def test_tier3_variance_fallback_when_no_blank_margins(self):
        high_var = make_solid_bgra(60, 12, bgr=(255, 255, 255))
        high_var[::2, :, :3] = 0  # var ~16256

        low_var = make_solid_bgra(60, 12, bgr=(180, 180, 180))
        low_var[:20, :, :3] = 120  # median 180, 20/60 (33%) diff 60 (>45), var 800

        processed = pm.process_fragments(wrap_strips_as_fragments([high_var, low_var]))
        idx, score, is_full, is_good, should_rotate = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5
        )
        assert idx == 1
        assert score == pytest.approx(-800.0)
        assert is_full is False
        assert is_good is False
        assert should_rotate is False

    def test_excluded_indices_and_empty_error(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=2, left_margin=10
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))

        idx, _, _, _, _ = pm.find_best_anchor_idx(
            processed, edge="left", excluded_indices={0}
        )
        assert idx == 1

        ranked, is_good = pm._rank_anchor_candidates(processed, excluded_indices={0, 1})
        assert ranked == []
        assert is_good is False

        with pytest.raises(ValueError, match="No eligible fragments"):
            pm.find_best_anchor_idx(processed, excluded_indices={0, 1})


class TestChooseBestAnchorSide:
    def test_prefers_side_with_good_anchor_or_higher_score(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=6, right_margin=11
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))
        assert pm.choose_best_anchor_side(processed) == "right"

        _, strips_l = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=11, right_margin=6
        )
        processed_l = pm.process_fragments(wrap_strips_as_fragments(strips_l))
        assert pm.choose_best_anchor_side(processed_l) == "left"

    def test_exact_tie_defaults_to_left(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))
        assert pm.choose_best_anchor_side(processed) == "left"


class TestExtractAnchorChain:
    def test_peels_fully_blank_pieces_until_content_for_left_and_right(self):
        blank_strip = make_solid_bgra(60, 24, bgr=(255, 255, 255))
        _, content_strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=2, left_margin=10, right_margin=10
        )

        unmatched_l = pm.process_fragments(
            wrap_strips_as_fragments([content_strips[1], content_strips[0], blank_strip])
        )
        chain_l = pm.extract_anchor_chain(unmatched_l, edge="left")
        assert len(chain_l) == 2
        assert len(unmatched_l) == 1
        assert np.array_equal(chain_l[0]["cropped_data"], blank_strip)
        assert np.array_equal(chain_l[1]["cropped_data"], content_strips[0])

        unmatched_r = pm.process_fragments(
            wrap_strips_as_fragments([blank_strip, content_strips[0], content_strips[1]])
        )
        chain_r = pm.extract_anchor_chain(unmatched_r, edge="right")
        assert len(chain_r) == 2
        assert len(unmatched_r) == 1
        assert np.array_equal(chain_r[0]["cropped_data"], content_strips[1])
        assert np.array_equal(chain_r[1]["cropped_data"], blank_strip)

    def test_rotates_upside_down_anchor_when_allowed(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=2, left_margin=10, right_margin=0
        )
        unmatched = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[1, 0], rotate_indices={0})
        )
        chain = pm.extract_anchor_chain(unmatched, edge="left", allow_rotation=True)
        assert len(chain) == 1
        assert np.array_equal(chain[0]["cropped_data"], strips[0])

    def test_all_blank_pieces_terminates_cleanly(self):
        blanks = [make_solid_bgra(40, 12, bgr=(255, 255, 255)) for _ in range(3)]
        unmatched = pm.process_fragments(wrap_strips_as_fragments(blanks))
        chain = pm.extract_anchor_chain(unmatched, edge="left")
        assert len(chain) == 3
        assert unmatched == []


class TestExtractBothSideAnchors:
    def test_empty_and_single_fragment(self):
        assert pm.extract_both_side_anchors([]) == ([], [])

        _, strips = make_synthetic_document(height=40, strip_width=16, num_strips=1)
        unmatched = pm.process_fragments(wrap_strips_as_fragments(strips))
        left, right = pm.extract_both_side_anchors(unmatched)
        assert len(left) == 1
        assert right == []
        assert unmatched == []

    def test_resolves_single_piece_conflict_by_combined_score(self):
        # p0: 15 blank left, 15 blank right (best on both sides)
        p0 = make_solid_bgra(60, 35, bgr=(255, 255, 255))
        p0[::2, 15:20, :3] = 0

        # p1: 12 blank left, 0 blank right
        p1 = make_solid_bgra(60, 35, bgr=(255, 255, 255))
        p1[::2, 12:, :3] = 0

        # p2: 6 blank left, 8 blank right
        p2 = make_solid_bgra(60, 35, bgr=(255, 255, 255))
        p2[::2, 6:27, :3] = 0

        # Option A (p0 left + p2 right) = 23; Option B (p1 left + p0 right) = 27
        unmatched = pm.process_fragments(wrap_strips_as_fragments([p0, p1, p2]))
        left, right = pm.extract_both_side_anchors(unmatched)

        assert len(left) == 1 and len(right) == 1 and len(unmatched) == 1
        assert np.array_equal(left[0]["cropped_data"], p1)
        assert np.array_equal(right[0]["cropped_data"], p0)
        assert np.array_equal(unmatched[0]["cropped_data"], p2)

    def test_orients_rotated_anchors_outward_when_allowed(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=12, right_margin=9
        )
        # Rotate both margin strips upside down; strip 0 has the wider margin so it becomes left
        unmatched = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 3, 1, 0], rotate_indices={0, 3})
        )
        left, right = pm.extract_both_side_anchors(unmatched, allow_rotation=True)

        assert len(left) == 1 and len(right) == 1 and len(unmatched) == 2
        assert np.array_equal(left[0]["cropped_data"], strips[0])
        assert np.array_equal(right[0]["cropped_data"], strips[3])


# =========================
# 2. FRAGMENT PREPROCESSING
# =========================


class TestRotateFragment180:
    def test_swaps_and_reverses_edges_and_is_involution(self):
        _, strips = make_synthetic_document(height=40, strip_width=16, num_strips=1)
        frag = pm.process_fragments(wrap_strips_as_fragments(strips))[0]

        rot = pm.rotate_fragment_180(frag)
        assert np.array_equal(rot["cropped_data"], cv2.rotate(strips[0], cv2.ROTATE_180))
        assert np.array_equal(rot["left_chain"], frag["right_chain"][::-1])
        assert np.array_equal(rot["right_chain"], frag["left_chain"][::-1])
        assert np.array_equal(rot["pred_left_chain"], frag["pred_right_chain"][::-1])
        assert np.array_equal(rot["pred_right_chain"], frag["pred_left_chain"][::-1])
        assert rot["mgc_left_mean"] == frag["mgc_right_mean"]
        assert rot["mgc_right_mean"] == frag["mgc_left_mean"]
        assert rot["fragment"] is frag["fragment"]

        rot2 = pm.rotate_fragment_180(rot)
        assert np.array_equal(rot2["cropped_data"], frag["cropped_data"])
        assert np.array_equal(rot2["left_chain"], frag["left_chain"])
        assert np.array_equal(rot2["right_chain"], frag["right_chain"])

    def test_reverses_and_rotates_nested_strips(self):
        _, strips = make_synthetic_document(height=40, strip_width=16, num_strips=2)
        p = pm.process_fragments(wrap_strips_as_fragments(strips))
        block = {**p[0], "strips": [p[0], p[1]]}

        rot = pm.rotate_fragment_180(block)
        assert len(rot["strips"]) == 2
        assert np.array_equal(
            rot["strips"][0]["cropped_data"], cv2.rotate(strips[1], cv2.ROTATE_180)
        )
        assert np.array_equal(
            rot["strips"][1]["cropped_data"], cv2.rotate(strips[0], cv2.ROTATE_180)
        )


class TestFilterByMedianHeight:
    def test_filters_outliers_and_keeps_exact_boundary(self):
        assert pm.filter_by_median_height([]) == []

        def _item(h: int):
            arr = np.zeros((h, 10, 4), dtype=np.uint8)
            return (ImageFragment(data=arr, original_x=0, original_y=0, rotation=0.0), arr, arr)

        # 0-height item is discarded before taking the median of [50, 60, 60, 70, 90] -> 60
        items = [_item(0), _item(50), _item(60), _item(60), _item(70), _item(90)]
        kept = pm.filter_by_median_height(items, max_height_diff=10)
        assert [item[1].shape[0] for item in kept] == [50, 60, 60, 70]


class TestCropAndVerticalize:
    def test_crops_all_four_sides_and_rotates_horizontal_strips(self):
        _, strips = make_synthetic_document(height=40, strip_width=16, num_strips=1)
        vertical = strips[0]
        horizontal = cv2.rotate(vertical, cv2.ROTATE_90_COUNTERCLOCKWISE)

        frags = wrap_strips_as_fragments(
            [vertical, horizontal], pad_left=3, pad_right=5, pad_top=4, pad_bottom=2
        )
        frags.append(
            ImageFragment(
                data=np.zeros((0, 0, 4), dtype=np.uint8),
                original_x=0,
                original_y=0,
                rotation=0.0,
            )
        )
        frags.append(
            ImageFragment(
                data=make_solid_bgra(20, 10, alpha=128),  # threshold is strictly > 128
                original_x=0,
                original_y=0,
                rotation=0.0,
            )
        )

        prepared = pm.crop_and_verticalize(frags)
        assert len(prepared) == 2
        assert np.array_equal(prepared[0][1], vertical)
        assert np.array_equal(prepared[1][1], vertical)
        assert prepared[0][2].shape == vertical.shape


class TestBlurFragmentPreserveAlpha:
    def test_preserves_alpha_and_prevents_transparent_bleed(self):
        img = make_solid_bgra(30, 16, bgr=(120, 120, 120), alpha=255)
        img[:, :6, :3] = (0, 0, 255)
        img[:, :6, 3] = 0

        blurred = pm.blur_fragment_preserve_alpha(img, ksize=(9, 9), sigma_x=10.0)

        assert blurred.shape == img.shape
        assert blurred.dtype == img.dtype
        assert np.array_equal(blurred[:, :, 3], img[:, :, 3])
        assert np.allclose(blurred[:, 6:, :3], 120, atol=1)

    def test_smooths_internal_opaque_variation(self):
        img = make_solid_bgra(30, 20, bgr=(200, 200, 200), alpha=255)
        img[::2, :, :3] = 50
        blurred = pm.blur_fragment_preserve_alpha(img, ksize=(7, 7), sigma_x=5.0)
        assert np.var(blurred[:, :, 0]) < np.var(img[:, :, 0])


class TestIsBlankEdge:
    def test_flat_vs_textured_edge(self):
        flat = np.full(50, 255.0, dtype=np.float32)
        noisy = np.array([0.0, 255.0] * 25, dtype=np.float32)

        assert pm.is_blank_edge(flat, variance_threshold=10.0) is True
        assert pm.is_blank_edge(noisy, variance_threshold=10.0) is False


class TestProcessFragments:
    def test_empty_and_fully_transparent_skipped(self):
        assert pm.process_fragments([]) == []

        transparent = ImageFragment(
            data=make_solid_bgra(20, 10, bgr=(100, 100, 100), alpha=0),
            original_x=0,
            original_y=0,
            rotation=0.0,
        )
        assert pm.process_fragments([transparent]) == []

    def test_crops_transparent_padding_and_extracts_all_features(self):
        _, strips = make_synthetic_document(height=40, strip_width=16, num_strips=1)
        frags = wrap_strips_as_fragments(strips, pad_left=5, pad_right=7, pad_top=3, pad_bottom=2)

        processed = pm.process_fragments(frags, mgc_cols=4)
        assert len(processed) == 1
        item = processed[0]

        expected_keys = {
            "fragment",
            "cropped_data",
            "left_chain",
            "right_chain",
            "pred_left_chain",
            "pred_right_chain",
            "left_chain_blurred",
            "right_chain_blurred",
            "pred_left_chain_blurred",
            "pred_right_chain_blurred",
            "mgc_left_mean",
            "mgc_left_var",
            "mgc_right_mean",
            "mgc_right_var",
        }
        assert expected_keys.issubset(item.keys())
        assert np.array_equal(item["cropped_data"], strips[0])
        assert item["left_chain"].shape == (40,)
        assert item["mgc_left_var"] > 0.0
        assert item["mgc_right_var"] > 0.0

    def test_single_pixel_wide_strip_handled_safely(self, monkeypatch):
        # Isolate process_fragments from straighten_fragments, which drops 0-area 1px strips
        monkeypatch.setattr(
            pm, "straighten_fragments", lambda frags, stop_callback=None: [(f, True) for f in frags]
        )
        thin = make_solid_bgra(30, 1, bgr=(100, 100, 100), alpha=255)
        frag = wrap_strips_as_fragments([thin], pad_left=2, pad_right=2)
        processed = pm.process_fragments(frag)

        assert len(processed) == 1
        item = processed[0]
        assert item["cropped_data"].shape == (30, 1, 4)
        assert np.allclose(item["pred_left_chain"], item["left_chain"])
        assert np.allclose(item["pred_right_chain"], item["right_chain"])

    def test_drops_strips_outside_median_height(self):
        normal = make_solid_bgra(60, 16, bgr=(120, 120, 120))
        outlier = make_solid_bgra(30, 16, bgr=(120, 120, 120))
        frags = wrap_strips_as_fragments([normal, normal, normal, outlier])

        processed = pm.process_fragments(frags, max_height_diff=10)
        assert len(processed) == 3
        assert all(p["cropped_data"].shape[0] == 60 for p in processed)


# ====================
# 3. SCORING FUNCTIONS
# ====================


class TestScoreCompareEdgePixels:
    def test_identical_edges_score_zero_and_prefer_zero_offset(self):
        s = make_solid_bgra(30, 10, bgr=(128, 128, 128))
        p = pm.process_fragments(wrap_strips_as_fragments([s, s]))
        assert pm.score_compare_edge_pixels(
            p[0], p[1], blur_weight=0.5, norm="L1", return_offset=True
        ) == (0.0, 0)
        assert pm.score_compare_edge_pixels(
            p[0], p[1], blur_weight=0.5, norm="L2", return_offset=True
        ) == (0.0, 0)

    def test_manual_mean_l1_l2_and_blur_weight(self):
        left = {
            "right_chain": np.array([10.0, 20.0], dtype=np.float32),
            "right_chain_blurred": np.array([12.0, 18.0], dtype=np.float32),
        }
        right = {
            "left_chain": np.array([13.0, 16.0], dtype=np.float32),
            "left_chain_blurred": np.array([12.0, 22.0], dtype=np.float32),
        }
        # Unblurred diffs: |3|, |4| -> mean L1=3.5, mean L2=12.5
        # Blurred diffs:   |0|, |4| -> mean L1=2.0, mean L2=8.0
        assert pm.score_compare_edge_pixels(
            left, right, blur_weight=0.0, norm="L1", max_vertical_offset=0
        ) == pytest.approx(3.5)
        assert pm.score_compare_edge_pixels(
            left, right, blur_weight=1.0, norm="L1", max_vertical_offset=0
        ) == pytest.approx(2.0)
        assert pm.score_compare_edge_pixels(
            left, right, blur_weight=0.25, norm="L1", max_vertical_offset=0
        ) == pytest.approx(0.25 * 2.0 + 0.75 * 3.5)
        assert pm.score_compare_edge_pixels(
            left, right, blur_weight=0.5, norm="L2", max_vertical_offset=0
        ) == pytest.approx(0.5 * 8.0 + 0.5 * 12.5)

    def test_finds_positive_and_negative_vertical_offset(self):
        base = np.array(
            [10, 45, 190, 20, 130, 75, 250, 5, 160, 90, 210, 30, 115, 60, 240, 15],
            dtype=np.float32,
        )
        # Left starts matching right at dy = +3 (left[3:] == right[:-3])
        left_pos = np.concatenate([np.array([0, 0, 0], dtype=np.float32), base[:-3]])
        score_p, dy_p = pm.score_compare_edge_pixels(
            {"right_chain": left_pos, "right_chain_blurred": left_pos},
            {"left_chain": base, "left_chain_blurred": base},
            blur_weight=0.0,
            max_vertical_offset=5,
            return_offset=True,
        )
        assert score_p == pytest.approx(0.0)
        assert dy_p == 3

        # Left starts matching right at dy = -2 (left[:-2] == right[2:])
        right_neg = np.concatenate([np.array([0, 0], dtype=np.float32), base[:-2]])
        score_n, dy_n = pm.score_compare_edge_pixels(
            {"right_chain": base, "right_chain_blurred": base},
            {"left_chain": right_neg, "left_chain_blurred": right_neg},
            blur_weight=0.0,
            max_vertical_offset=5,
            return_offset=True,
        )
        assert score_n == pytest.approx(0.0)
        assert dy_n == -2


class TestScoreLinearGradientExtrapolation:
    def test_perfect_linear_gradient_has_zero_unblurred_error(self):
        left, right = make_linear_ramp_strips(height=20, width=8, slope=5)

        # At dy=0, adjacent columns differ by exactly slope=5
        raw_l1_fixed = pm.score_compare_edge_pixels(
            left, right, blur_weight=0.0, norm="L1", max_vertical_offset=0
        )
        assert raw_l1_fixed == pytest.approx(5.0)

        # With vertical shifting, 10 + 2*y + 5*x aligns best at dy=+2 (|2*2 - 5| = 1)
        raw_l1_shifted, dy = pm.score_compare_edge_pixels(
            left, right, blur_weight=0.0, norm="L1", max_vertical_offset=5, return_offset=True
        )
        assert raw_l1_shifted == pytest.approx(1.0)
        assert dy == 2

        # Linear gradient extrapolation predicts the seam jump exactly at dy=0
        assert pm.score_linear_gradient_extrapolation(
            left, right, blur_weight=0.0, norm="L1", return_offset=True
        ) == (pytest.approx(0.0), 0)
        assert pm.score_linear_gradient_extrapolation(
            left, right, blur_weight=0.0, norm="L2", return_offset=True
        ) == (pytest.approx(0.0), 0)

    def test_true_neighbor_beats_false_neighbor(self):
        _, strips = make_synthetic_document(height=60, strip_width=24, num_strips=4)
        p = pm.process_fragments(wrap_strips_as_fragments(strips))

        true_score = pm.score_linear_gradient_extrapolation(p[0], p[1])
        false_score = pm.score_linear_gradient_extrapolation(p[0], p[3])
        assert true_score < false_score


class TestMahalanobisGradientCompatibility:
    def test_border_gradient_stats_single_col_and_flat_region(self):
        thin = make_solid_bgra(20, 1, bgr=(50, 50, 50))
        mean, var = pm.compute_border_gradient_stats(thin, edge="right", num_cols=4)
        # Dummy gradients [-1, 0, 1] -> mean=0, sample var=1 + 1e-6
        assert mean == pytest.approx(0.0)
        assert var == pytest.approx(1.0 + 1e-6)

        flat = make_solid_bgra(20, 6, bgr=(255, 255, 255))
        flat_mean, flat_var = pm.compute_border_gradient_stats(flat, edge="left", num_cols=4)
        assert flat_mean == pytest.approx(0.0)
        assert flat_var > 0.0

    def test_border_gradient_sign_convention(self):
        left, right = make_linear_ramp_strips(height=20, width=8, slope=5)
        # Right border measures left-to-right (+5); left border measures outward right-to-left (-5)
        assert left["mgc_right_mean"] > 4.0
        assert right["mgc_left_mean"] < -4.0

    def test_mgc_true_neighbor_scores_much_lower_than_wrong_neighbor(self):
        _, strips = make_synthetic_document(height=60, strip_width=24, num_strips=4)
        p = pm.process_fragments(wrap_strips_as_fragments(strips))

        true_score = pm.score_mahalanobis_gradient_compatibility(p[1], p[2])
        wrong_score = pm.score_mahalanobis_gradient_compatibility(p[1], p[0])
        assert true_score >= 0.0
        assert true_score * 5.0 < wrong_score


class TestNormalizeScoresRatio:
    def test_small_matrix_returns_copy_unchanged(self):
        mat = np.array([[0.0, 5.0], [3.0, 0.0]])
        out = pm.normalize_scores_ratio(mat)
        assert np.array_equal(out, mat)
        assert out is not mat

    def test_distinct_best_matches_and_zero_zero_ties(self):
        mat = np.array([
            [0.0, 1.0, 10.0],
            [10.0, 0.0, 1.0],
            [1.0, 10.0, 0.0],
        ])
        norm = pm.normalize_scores_ratio(mat, eps=0.0)
        assert np.all(np.diag(norm) == 0.0)
        assert norm[0, 1] == pytest.approx(0.1)
        assert norm[1, 2] == pytest.approx(0.1)
        assert norm[2, 0] == pytest.approx(0.1)
        assert norm[0, 2] == pytest.approx(1.0)

        zeros = np.zeros((4, 4), dtype=np.float64)
        norm_zeros = pm.normalize_scores_ratio(zeros)
        off_diag = norm_zeros[~np.eye(4, dtype=bool)]
        assert np.allclose(off_diag, 1.0)

    def test_respects_invalid_mask_and_falls_back_when_insufficient_finite(self):
        mat = np.full((4, 4), 10.0)
        # Two 2x2 blocks (simulating 2 oriented variants per fragment)
        ids = np.array([0, 0, 1, 1])
        invalid_mask = ids[:, None] == ids[None, :]
        mat[invalid_mask] = 999.0
        mat[0, 2] = 2.0
        mat[1, 3] = 2.0
        mat[2, 0] = 2.0
        mat[3, 1] = 2.0

        norm = pm.normalize_scores_ratio(mat, eps=0.0, invalid_mask=invalid_mask)
        assert np.all(norm[invalid_mask] == 0.0)
        assert norm[0, 2] == pytest.approx(0.2)
        assert norm[0, 3] == pytest.approx(1.0)

        # Row 0 has only 1 finite entry -> returns raw copy unchanged
        too_masked = invalid_mask.copy()
        too_masked[0, 3] = True
        fallback = pm.normalize_scores_ratio(mat, invalid_mask=too_masked)
        assert np.array_equal(fallback, mat)
        assert fallback is not mat


# ===========================================
# 4. COMBINING STRIPS & BEST-BUDDIES HELPERS
# ===========================================


class TestCombineVerticalStrips:
    def test_empty_raises_value_error(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            pm.combine_vertical_strips([], score_function=zero_offset_scorer)

    def test_combines_variable_width_strips_and_tracks_x(self):
        s0 = make_solid_bgra(20, 5, bgr=(10, 10, 10))
        s1 = make_solid_bgra(20, 12, bgr=(20, 20, 20))
        s2 = make_solid_bgra(20, 7, bgr=(30, 30, 30))

        strips = [{"cropped_data": s0}, {"cropped_data": s1}, {"cropped_data": s2}]
        img, frags = pm.combine_vertical_strips(strips, score_function=zero_offset_scorer)
        assert img.shape == (20, 24, 4)
        assert np.array_equal(img, np.hstack([s0, s1, s2]))
        assert [f.original_x for f in frags] == [0, 5, 17]
        assert all(f.original_y == 0 and f.rotation == 0.0 for f in frags)

    def test_applies_cumulative_vertical_offsets_and_normalizes_min_y(self):
        s0 = {"id": 0, "cropped_data": make_solid_bgra(10, 4, bgr=(10, 0, 0))}
        s1 = {"id": 1, "cropped_data": make_solid_bgra(10, 4, bgr=(0, 20, 0))}
        s2 = {"id": 2, "cropped_data": make_solid_bgra(10, 4, bgr=(0, 0, 30))}
        offsets = {(0, 1): 3, (1, 2): -5}  # raw y: [0, 3, -2] -> normalized: [2, 5, 0]

        def offset_scorer(a, b, return_offset=False):
            dy = offsets[(a["id"], b["id"])]
            return (0.0, dy) if return_offset else 0.0

        img, frags = pm.combine_vertical_strips([s0, s1, s2], score_function=offset_scorer)
        assert img.shape == (15, 12, 4)
        assert [(f.original_x, f.original_y) for f in frags] == [(0, 2), (4, 5), (8, 0)]
        assert np.array_equal(img[2:12, 0:4], s0["cropped_data"])
        assert np.array_equal(img[5:15, 4:8], s1["cropped_data"])
        assert np.array_equal(img[0:10, 8:12], s2["cropped_data"])


class TestBestBuddiesHelpers:
    def test_unpack_strips_handles_single_and_merged_blocks(self):
        s0 = make_solid_bgra(10, 4, bgr=(1, 1, 1))
        s1 = make_solid_bgra(10, 4, bgr=(2, 2, 2))
        s2 = make_solid_bgra(10, 4, bgr=(3, 3, 3))
        assembled = [
            {"cropped_data": s0},
            {"strips": [{"cropped_data": s1}, {"cropped_data": s2}]},
        ]
        unpacked = pm._unpack_strips(assembled)
        assert len(unpacked) == 3
        assert np.array_equal(unpacked[0]["cropped_data"], s0)
        assert np.array_equal(unpacked[1]["cropped_data"], s1)
        assert np.array_equal(unpacked[2]["cropped_data"], s2)

    def test_build_blocks_blank_edge_protection_and_merge_best_buddies(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 0, 3, 1])
        )
        blocks, scores, next_id = pm._build_blocks_and_scores(
            processed,
            score_function=pm.score_compare_edge_pixels,
            blank_edge_protection=True,
            variance_threshold=10.0,
        )

        # Index 1 is original strip 0 (blank left edge) -> nothing attaches to its left
        assert all(scores[(i, 0, 1, 0)] == float("inf") for i in range(4) if i != 1)
        # Index 2 is original strip 3 (blank right edge) -> nothing attaches to its right
        assert all(scores[(2, 0, j, 0)] == float("inf") for j in range(4) if j != 2)

        pm._merge_best_buddies(blocks, scores, next_id)
        assert len(blocks) == 1
        merged_block = next(iter(blocks.values()))
        assert np.array_equal(merged_block["cropped_data"], doc)
        assert len(merged_block["strips"]) == 4

    def test_build_blocks_and_merge_best_buddies_with_rotation(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 0, 3, 1], rotate_indices={1, 2})
        )
        blocks, scores, next_id = pm._build_blocks_and_scores(
            processed,
            score_function=pm.score_compare_edge_pixels,
            blank_edge_protection=True,
            variance_threshold=10.0,
            allow_rotation=True,
        )

        assert all(i != j for (i, _, j, _) in scores)
        assert len(scores) == 4 * 2 * 3 * 2

        pm._merge_best_buddies(blocks, scores, next_id, allow_rotation=True)
        assert len(blocks) == 1
        merged_block = next(iter(blocks.values()))
        assert matches_ignoring_180(merged_block["cropped_data"], doc)
        assert len(merged_block["strips"]) == 4


# ================================
# 5. PIECE-MATCHING ALGORITHMS
# ================================


class TestReconstructAppendFromSide:
    @pytest.mark.parametrize("side", ["left", "right", "auto"])
    @pytest.mark.parametrize(
        "score_fn",
        [
            pm.score_compare_edge_pixels,
            pm.score_linear_gradient_extrapolation,
            pm.score_mahalanobis_gradient_compatibility,
        ],
    )
    def test_reconstructs_shuffled_document(self, side, score_fn):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=9
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[3, 1, 4, 0, 2])
        )

        reconstructed, frags = pm.reconstruct_append_from_side(
            processed, score_function=score_fn, side=side
        )
        assert np.array_equal(reconstructed, doc)
        assert [f.original_x for f in frags] == [0, 24, 48, 72, 96]

    def test_reconstructs_with_rotated_strips(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=9
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[3, 1, 4, 0, 2], rotate_indices={0, 2, 4})
        )
        reconstructed, frags = pm.reconstruct_append_from_side(
            processed, side="auto", allow_rotation=True
        )
        assert matches_ignoring_180(reconstructed, doc)
        assert len(frags) == 5

    def test_single_strip(self):
        doc, strips = make_synthetic_document(height=40, strip_width=20, num_strips=1)
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))
        reconstructed, frags = pm.reconstruct_append_from_side(processed, side="auto")
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 1


class TestReconstructAppendFromBothSides:
    @pytest.mark.parametrize("blank_edge_protection", [False, True])
    def test_reconstructs_shuffled_document(self, blank_edge_protection):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 4, 0, 3, 1])
        )

        reconstructed, frags = pm.reconstruct_append_from_both_sides(
            processed,
            score_function=pm.score_compare_edge_pixels,
            blank_edge_protection=blank_edge_protection,
        )
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 5

    def test_reconstructs_with_rotated_strips(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 4, 0, 3, 1], rotate_indices={1, 3, 4})
        )
        reconstructed, frags = pm.reconstruct_append_from_both_sides(
            processed, blank_edge_protection=True, allow_rotation=True
        )
        assert matches_ignoring_180(reconstructed, doc)
        assert len(frags) == 5

    def test_single_strip_returns_directly(self):
        doc, strips = make_synthetic_document(height=40, strip_width=20, num_strips=1)
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))
        reconstructed, frags = pm.reconstruct_append_from_both_sides(processed)
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 1


class TestReconstructBestMatchesRecursively:
    @pytest.mark.parametrize("ratio_normalization", [False, True])
    @pytest.mark.parametrize("use_best_buddies", [False, True])
    def test_reconstructs_with_blank_edge_protection(
        self, ratio_normalization, use_best_buddies
    ):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[4, 2, 0, 3, 1])
        )

        reconstructed, frags = pm.reconstruct_best_matches_recursively(
            processed,
            score_function=pm.score_compare_edge_pixels,
            blank_edge_protection=True,
            ratio_normalization=ratio_normalization,
            use_best_buddies=use_best_buddies,
        )
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 5

    def test_reconstructs_with_rotated_strips(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[4, 2, 0, 3, 1], rotate_indices={0, 2, 3})
        )
        reconstructed, frags = pm.reconstruct_best_matches_recursively(
            processed,
            blank_edge_protection=True,
            use_best_buddies=True,
            allow_rotation=True,
        )
        assert matches_ignoring_180(reconstructed, doc)
        assert len(frags) == 5

    def test_reconstructs_without_blank_edge_protection_on_full_bleed_doc(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=0, right_margin=0
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[1, 4, 2, 0, 3])
        )

        reconstructed, _ = pm.reconstruct_best_matches_recursively(
            processed, blank_edge_protection=False
        )
        assert np.array_equal(reconstructed, doc)

    def test_fallback_when_blank_gutter_leaves_multiple_blocks(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=10, right_margin=10
        )
        blank_gutter = make_solid_bgra(60, 24, bgr=(255, 255, 255))
        processed = pm.process_fragments(
            wrap_strips_as_fragments([strips[2], blank_gutter, strips[0], strips[1]])
        )

        reconstructed, frags = pm.reconstruct_best_matches_recursively(
            processed, blank_edge_protection=True
        )
        assert reconstructed.shape == (60, 24 * 4, 4)
        assert len(frags) == 4


class TestReconstructAtspOrtools:
    @pytest.mark.parametrize("use_anchor", [False, True])
    @pytest.mark.parametrize("ratio_normalization", [False, True])
    @pytest.mark.parametrize("use_best_buddies", [False, True])
    def test_reconstructs_margined_doc_with_blank_protection(
        self, use_anchor, ratio_normalization, use_best_buddies
    ):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[3, 0, 4, 2, 1])
        )

        reconstructed, frags = pm.reconstruct_atsp_ortools(
            processed,
            time_limit_seconds=1,
            use_anchor=use_anchor,
            blank_edge_protection=True,
            ratio_normalization=ratio_normalization,
            use_best_buddies=use_best_buddies,
        )
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 5

    def test_reconstructs_with_rotated_strips(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 0, 3, 1], rotate_indices={0, 2})
        )
        reconstructed, frags = pm.reconstruct_atsp_ortools(
            processed,
            time_limit_seconds=1,
            use_anchor=True,
            blank_edge_protection=True,
            allow_rotation=True,
        )
        assert matches_ignoring_180(reconstructed, doc)
        assert len(frags) == 4

    def test_reconstructs_full_bleed_doc_unanchored_without_blank_protection(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=0, right_margin=0
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 0, 4, 1, 3])
        )

        reconstructed, _ = pm.reconstruct_atsp_ortools(
            processed,
            time_limit_seconds=1,
            use_anchor=False,
            blank_edge_protection=False,
        )
        assert np.array_equal(reconstructed, doc)

    def test_single_strip_skips_solver(self):
        doc, strips = make_synthetic_document(height=40, strip_width=20, num_strips=1)
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))
        reconstructed, frags = pm.reconstruct_atsp_ortools(processed, time_limit_seconds=1)
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 1

    def test_fallback_when_solver_returns_no_solution(self, monkeypatch):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 0, 3, 1])
        )

        class _NoSolutionRoutingModel:
            def __init__(self, manager):
                pass

            def RegisterTransitCallback(self, cb):
                return 0

            def SetArcCostEvaluatorOfAllVehicles(self, cb_idx):
                pass

            def SolveWithParameters(self, params):
                return None

        monkeypatch.setattr(pm.pywrapcp, "RoutingModel", _NoSolutionRoutingModel)

        reconstructed, frags = pm.reconstruct_atsp_ortools(
            processed, blank_edge_protection=True
        )
        assert np.array_equal(reconstructed, doc)
        assert len(frags) == 4


# ==============================
# 6. FULL PIPELINE ORCHESTRATION
# ==============================


class TestRunPairwise:
    @pytest.fixture(autouse=True)
    def _stub_orient_fragment(self, monkeypatch):
        """Avoids slow/text-dependent orientation guessing on synthetic sine-wave docs."""
        monkeypatch.setattr(pm, "orient_fragment", lambda frag, stop_callback=None: (frag, False))

    def test_empty_or_all_transparent_returns_none_tuple(self):
        assert pm.run_pairwise([]) == (None, [])

        transparent = ImageFragment(
            data=make_solid_bgra(20, 10, alpha=0),
            original_x=0,
            original_y=0,
            rotation=0.0,
        )
        assert pm.run_pairwise([transparent]) == (None, [])

    @pytest.mark.parametrize(
        "scoring_function",
        [
            "compare edge pixels",
            "linear gradient extrapolation",
            "mahalanobis gradient compatibility",
        ],
    )
    @pytest.mark.parametrize("scoring_norm", ["L1", "L2"])
    def test_greedy_recursive_pipeline_with_padded_fragments(
        self, scoring_function, scoring_norm
    ):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(
            strips, pad_left=4, pad_right=6, order=[4, 1, 3, 0, 2]
        )

        reconstructed, out_frags = pm.run_pairwise(
            frags,
            matching_algorithm="greedy recursive",
            scoring_function=scoring_function,
            scoring_norm=scoring_norm,
            blank_edge_protection=True,
        )
        assert reconstructed is not None
        assert matches_ignoring_180(reconstructed, doc)
        assert len(out_frags) == 5

    def test_append_to_anchor_both_sides_pipeline(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(
            strips, pad_left=3, pad_right=3, order=[2, 4, 1, 0, 3], rotate_indices={1, 4}
        )

        reconstructed, out_frags = pm.run_pairwise(
            frags,
            matching_algorithm="append to anchor",
            anchor="both",
            blank_edge_protection=True,
        )
        assert matches_ignoring_180(reconstructed, doc)
        assert len(out_frags) == 5

    def test_atsp_pipeline_end_to_end(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(
            strips, pad_left=2, pad_right=2, order=[3, 1, 0, 2], rotate_indices={0, 2}
        )

        reconstructed, out_frags = pm.run_pairwise(
            frags,
            matching_algorithm="atsp",
            use_anchor=True,
            blank_edge_protection=True,
        )
        assert matches_ignoring_180(reconstructed, doc)
        assert len(out_frags) == 4

    def test_allow_rotation_false_keeps_upright_orientation(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        # Rightmost strip appears before strip 0, so allow_rotation=True would flip on tie
        frags = wrap_strips_as_fragments(strips, order=[3, 1, 0, 2])

        reconstructed, _ = pm.run_pairwise(
            frags,
            matching_algorithm="append to anchor",
            anchor="both",
            allow_rotation=False,
        )
        assert np.array_equal(reconstructed, doc)

    def test_delegates_final_orientation_to_orient_fragment(self, monkeypatch):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, order=[2, 0, 1])
        called = False

        def flip_180(frag: ImageFragment, stop_callback=None):
            nonlocal called
            called = True
            return (
                ImageFragment(
                    data=cv2.rotate(frag.data, cv2.ROTATE_180),
                    original_x=0,
                    original_y=0,
                    rotation=180.0,
                ),
                True,
            )

        monkeypatch.setattr(pm, "orient_fragment", flip_180)
        reconstructed, _ = pm.run_pairwise(frags, allow_rotation=False)
        assert called is True
        assert np.array_equal(reconstructed, cv2.rotate(doc, cv2.ROTATE_180))

    def test_atsp_ends_at_once_after_stop(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, pad_left=2, pad_right=2, order=[3, 1, 0, 2])

        assert pm.run_pairwise(
            frags, matching_algorithm="atsp", stop_callback=lambda: True
        ) == (None, [])

    @pytest.mark.parametrize(
        "matching_algorithm, anchor, use_best_buddies",
        [
            ("greedy recursive", "single_side", False),
            ("greedy recursive", "single_side", True),
            ("append to anchor", "single_side", False),
            ("append to anchor", "both", False),
            ("atsp", "single_side", False),
            ("atsp", "single_side", True),
        ],
    )
    def test_stop_during_matching_ends_early(self, matching_algorithm, anchor, use_best_buddies):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, pad_left=2, pad_right=2, order=[4, 1, 3, 0, 2])
        calls = 0

        # the first checks come from straightening the 5 strips, Stop is pressed later - during the matching
        def stop_after_15_calls():
            nonlocal calls
            calls += 1
            return calls >= 15

        result = pm.run_pairwise(
            frags,
            matching_algorithm=matching_algorithm,
            anchor=anchor,
            use_best_buddies=use_best_buddies,
            stop_callback=stop_after_15_calls,
        )
        assert result == (None, [])
        # it stopped at the first check after Stop was pressed
        assert calls == 15

    def test_stop_never_pressed_gives_the_same_result(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, order=[4, 1, 3, 0, 2])

        without_stop, _ = pm.run_pairwise(frags)
        with_stop, out_frags = pm.run_pairwise(frags, stop_callback=lambda: False)

        assert np.array_equal(with_stop, without_stop)
        assert matches_ignoring_180(with_stop, doc)
        assert len(out_frags) == 5

    def test_unknown_algorithm_and_scoring_fall_back_gracefully(self, capsys):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, order=[2, 0, 3, 1])

        reconstructed, _ = pm.run_pairwise(
            frags,
            matching_algorithm="nonexistent algo",
            scoring_function="nonexistent scorer",
        )
        captured = capsys.readouterr()
        assert "Unknown matching algorithm" in captured.out
        assert "Unknown scoring function" in captured.out
        assert matches_ignoring_180(reconstructed, doc)

    def test_append_to_anchor_single_side_respects_left_margin_only(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=0
        )
        frags = wrap_strips_as_fragments(strips, order=[3, 1, 4, 0, 2])

        reconstructed, _ = pm.run_pairwise(
            frags,
            matching_algorithm="append to anchor",
            anchor="single_side",
        )
        assert np.array_equal(reconstructed, doc)