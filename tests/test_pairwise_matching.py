"""
Automated pytest suite for pairwise_matching.py (unrotated vertical strips).

Adjust `import pairwise_matching as pm` if your module lives in a package
(e.g., `from src import pairwise_matching as pm`).
"""

import numpy as np
import pytest

from reconstruction_algorithms import pairwise_matching as pm
from models import ImageFragment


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
    order: list[int] | None = None,
) -> list[ImageFragment]:
    """
    Wraps strip arrays in ImageFragment objects, optionally adding transparent
    side padding filled with hidden bright RGB noise to verify alpha masking.
    """
    indices = order if order is not None else list(range(len(strips)))
    fragments: list[ImageFragment] = []
    for idx in indices:
        strip = strips[idx]
        h = strip.shape[0]
        parts = []
        if pad_left > 0:
            # Deliberately put loud BGR values under alpha=0
            parts.append(make_solid_bgra(h, pad_left, bgr=(0, 0, 255), alpha=0))
        parts.append(strip.copy())
        if pad_right > 0:
            parts.append(make_solid_bgra(h, pad_right, bgr=(255, 0, 0), alpha=0))
        padded = np.hstack(parts)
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
        # Columns 0..5: 4 dark pixels (<= 5 allowed -> blank)
        img[:4, :6, :3] = 0
        # Column 6: 6 dark pixels (> 5 allowed -> stops counting)
        img[:6, 6, :3] = 0
        assert pm.count_blank_columns(
            img, color_diff_threshold=30, edge="left", noise_tolerance_ratio=0.05
        ) == (6, False)

    def test_color_diff_threshold_boundary(self):
        img = make_solid_bgra(50, 8, bgr=(150, 150, 150))
        # Half the column differs by exactly 30 (not > 30), so still blank
        img[:20, :4, :3] = 180
        # Column 4 differs by 31 (> 30) on 20 rows (> 5% of 50), so not blank
        img[:20, 4, :3] = 181
        assert pm.count_blank_columns(img, color_diff_threshold=30, edge="left") == (4, False)

    def test_zero_width_image_returns_zero_and_true(self):
        empty = np.zeros((20, 0, 4), dtype=np.uint8)
        assert pm.count_blank_columns(empty, edge="left") == (0, True)


class TestRankAndFindAnchors:
    def test_tier1_selects_widest_blank_margin(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=10, right_margin=8
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))

        idx, score, is_full, is_good = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5
        )
        assert idx == 0
        assert score == 10.0
        assert is_full is False
        assert is_good is True

        r_idx, r_score, r_full, r_good = pm.find_best_anchor_idx(
            processed, edge="right", min_blank_cols=5
        )
        assert r_idx == 2
        assert r_score == 8.0
        assert r_full is False
        assert r_good is True

    def test_tier2_relaxed_noise_fallback(self):
        # Strip 0: 10% outlier pixels on first 10 cols -> fails Tier 1 (5%), passes Tier 2 (15%)
        noisy_margin = make_solid_bgra(100, 20, bgr=(200, 200, 200))
        noisy_margin[:10, :10, :3] = 100  # 10/100 rows = 10% outliers, diff = 100
        noisy_margin[:50, 10:, :3] = 0    # textured content on right half

        # Strip 1: high-contrast pattern on every column (fails both tiers)
        textured = make_solid_bgra(100, 20, bgr=(255, 255, 255))
        textured[:50, :, :3] = 0

        processed = pm.process_fragments(
            wrap_strips_as_fragments([textured, noisy_margin])
        )
        idx, score, is_full, is_good = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5
        )
        assert idx == 1
        assert score == 10.0
        assert is_full is False
        assert is_good is True

    def test_tier3_variance_fallback_when_no_blank_margins(self):
        # Both strips have 0 blank columns in Tier 1 & Tier 2, but strip 1 has lower variance
        high_var = make_solid_bgra(60, 12, bgr=(255, 255, 255))
        high_var[::2, :, :3] = 0  # alternating 0 and 255 -> median 127, diff >= 127, var ~16256

        low_var = make_solid_bgra(60, 12, bgr=(180, 180, 180))
        low_var[:20, :, :3] = 120  # median 180, 20/60 (33%) rows have diff 60 (>45), var 800

        processed = pm.process_fragments(wrap_strips_as_fragments([high_var, low_var]))
        idx, score, is_full, is_good = pm.find_best_anchor_idx(
            processed, edge="left", min_blank_cols=5
        )
        assert idx == 1
        assert score == pytest.approx(-800.0)
        assert is_full is False
        assert is_good is False

    def test_excluded_indices_and_empty_error(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=2, left_margin=10
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))

        idx, _, _, _ = pm.find_best_anchor_idx(processed, edge="left", excluded_indices={0})
        assert idx == 1

        ranked, is_good = pm._rank_anchor_candidates(processed, excluded_indices={0, 1})
        assert ranked == []
        assert is_good is False

        with pytest.raises(ValueError, match="No eligible fragments"):
            pm.find_best_anchor_idx(processed, excluded_indices={0, 1})


class TestChooseBestAnchorSide:
    def test_prefers_side_with_good_anchor_or_higher_score(self):
        # Right margin wider than left margin -> picks "right"
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=3, left_margin=6, right_margin=11
        )
        processed = pm.process_fragments(wrap_strips_as_fragments(strips))
        assert pm.choose_best_anchor_side(processed) == "right"

        # Left margin wider than right margin -> picks "left"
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

        # Left side: blank_strip should come first, followed by content_strips[0]
        unmatched_l = pm.process_fragments(
            wrap_strips_as_fragments([content_strips[1], content_strips[0], blank_strip])
        )
        chain_l = pm.extract_anchor_chain(unmatched_l, edge="left")
        assert len(chain_l) == 2
        assert len(unmatched_l) == 1
        assert np.array_equal(chain_l[0]["cropped_data"], blank_strip)
        assert np.array_equal(chain_l[1]["cropped_data"], content_strips[0])

        # Right side: content_strips[1] should come first, followed by blank_strip on outer right
        unmatched_r = pm.process_fragments(
            wrap_strips_as_fragments([blank_strip, content_strips[0], content_strips[1]])
        )
        chain_r = pm.extract_anchor_chain(unmatched_r, edge="right")
        assert len(chain_r) == 2
        assert len(unmatched_r) == 1
        assert np.array_equal(chain_r[0]["cropped_data"], content_strips[1])
        assert np.array_equal(chain_r[1]["cropped_data"], blank_strip)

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
        # Piece 0: 15 blank cols left, 15 blank cols right (best on BOTH sides, not fully blank)
        p0 = make_solid_bgra(60, 35, bgr=(255, 255, 255))
        p0[::2, 15:20, :3] = 0

        # Piece 1: 12 blank cols left, 0 blank cols right
        p1 = make_solid_bgra(60, 35, bgr=(255, 255, 255))
        p1[::2, 12:, :3] = 0

        # Piece 2: 6 blank cols left, 8 blank cols right
        p2 = make_solid_bgra(60, 35, bgr=(255, 255, 255))
        p2[::2, 6:27, :3] = 0

        # Option A (p0 left + p2 right) = 15 + 8 = 23
        # Option B (p1 left + p0 right) = 12 + 15 = 27  <-- higher combined score
        unmatched = pm.process_fragments(wrap_strips_as_fragments([p0, p1, p2]))
        left, right = pm.extract_both_side_anchors(unmatched)

        assert len(left) == 1 and len(right) == 1 and len(unmatched) == 1
        assert np.array_equal(left[0]["cropped_data"], p1)
        assert np.array_equal(right[0]["cropped_data"], p0)
        assert np.array_equal(unmatched[0]["cropped_data"], p2)


# =========================
# 2. FRAGMENT PREPROCESSING
# =========================


class TestBlurFragmentPreserveAlpha:
    def test_preserves_alpha_and_prevents_transparent_bleed(self):
        # Left 6 cols transparent with bright red noise; right 10 cols opaque solid gray
        img = make_solid_bgra(30, 16, bgr=(120, 120, 120), alpha=255)
        img[:, :6, :3] = (0, 0, 255)
        img[:, :6, 3] = 0

        blurred = pm.blur_fragment_preserve_alpha(img, ksize=(9, 9), sigma_x=10.0)

        assert blurred.shape == img.shape
        assert blurred.dtype == img.dtype
        # Alpha channel strictly untouched
        assert np.array_equal(blurred[:, :, 3], img[:, :, 3])
        # Opaque uniform region stays uniform gray (no red or black halo at border)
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
        frags = wrap_strips_as_fragments(strips, pad_left=5, pad_right=7)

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

    def test_single_pixel_wide_strip_handled_safely(self):
        thin = make_solid_bgra(30, 1, bgr=(100, 100, 100), alpha=255)
        frag = wrap_strips_as_fragments([thin], pad_left=2, pad_right=2)
        processed = pm.process_fragments(frag)

        assert len(processed) == 1
        item = processed[0]
        assert item["cropped_data"].shape == (30, 1, 4)
        assert np.allclose(item["pred_left_chain"], item["left_chain"])
        assert np.allclose(item["pred_right_chain"], item["right_chain"])


# ====================
# 3. SCORING FUNCTIONS
# ====================


class TestScoreCompareEdgePixels:
    def test_identical_edges_score_zero(self):
        s = make_solid_bgra(30, 10, bgr=(128, 128, 128))
        p = pm.process_fragments(wrap_strips_as_fragments([s, s]))
        assert pm.score_compare_edge_pixels(p[0], p[1], blur_weight=0.5, norm="L1") == 0.0
        assert pm.score_compare_edge_pixels(p[0], p[1], blur_weight=0.5, norm="L2") == 0.0

    def test_manual_l1_l2_and_blur_weight(self):
        left = {
            "right_chain": np.array([10.0, 20.0], dtype=np.float32),
            "right_chain_blurred": np.array([12.0, 18.0], dtype=np.float32),
        }
        right = {
            "left_chain": np.array([13.0, 16.0], dtype=np.float32),
            "left_chain_blurred": np.array([12.0, 22.0], dtype=np.float32),
        }
        # Unblurred diffs: |3|, |4| -> L1=7, L2=25
        # Blurred diffs:   |0|, |4| -> L1=4, L2=16
        assert pm.score_compare_edge_pixels(left, right, blur_weight=0.0, norm="L1") == pytest.approx(7.0)
        assert pm.score_compare_edge_pixels(left, right, blur_weight=1.0, norm="L1") == pytest.approx(4.0)
        assert pm.score_compare_edge_pixels(left, right, blur_weight=0.25, norm="L1") == pytest.approx(
            0.25 * 4.0 + 0.75 * 7.0
        )
        assert pm.score_compare_edge_pixels(left, right, blur_weight=0.5, norm="L2") == pytest.approx(
            0.5 * 16.0 + 0.5 * 25.0
        )


class TestScoreLinearGradientExtrapolation:
    def test_perfect_linear_gradient_has_zero_unblurred_error(self):
        left, right = make_linear_ramp_strips(height=20, width=8, slope=5)

        # Raw pixel comparison is non-zero because adjacent columns differ by slope=5
        raw_l1 = pm.score_compare_edge_pixels(left, right, blur_weight=0.0, norm="L1")
        assert raw_l1 == pytest.approx(20 * 5.0)

        # Linear gradient extrapolation predicts the seam jump exactly
        assert pm.score_linear_gradient_extrapolation(
            left, right, blur_weight=0.0, norm="L1"
        ) == pytest.approx(0.0)
        assert pm.score_linear_gradient_extrapolation(
            left, right, blur_weight=0.0, norm="L2"
        ) == pytest.approx(0.0)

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
        # Falls back to dummy gradients [-1, 0, 1] -> mean=0, sample var=1 + 1e-6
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
        # Clear unique matches: 0->1 (cost 1), 1->2 (cost 1), 2->0 (cost 1); others cost 10
        mat = np.array([
            [0.0, 1.0, 10.0],
            [10.0, 0.0, 1.0],
            [1.0, 10.0, 0.0],
        ])
        norm = pm.normalize_scores_ratio(mat, eps=0.0)
        assert np.all(np.diag(norm) == 0.0)
        # Each best match is 1/10 in both row and col -> 0.1
        assert norm[0, 1] == pytest.approx(0.1)
        assert norm[1, 2] == pytest.approx(0.1)
        assert norm[2, 0] == pytest.approx(0.1)
        # Non-best matches are 10/10 -> 1.0
        assert norm[0, 2] == pytest.approx(1.0)

        # All-zero ambiguous matrix maps off-diagonals to 1.0 (not 0.0 or NaN)
        zeros = np.zeros((4, 4), dtype=np.float64)
        norm_zeros = pm.normalize_scores_ratio(zeros)
        off_diag = norm_zeros[~np.eye(4, dtype=bool)]
        assert np.allclose(off_diag, 1.0)


# ===========================================
# 4. COMBINING STRIPS & BEST-BUDDIES HELPERS
# ===========================================


class TestCombineHorizontalStrips:
    def test_empty_raises_value_error(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            pm.combine_horizontal_strips([])

    def test_combines_variable_width_strips_and_tracks_x(self):
        s0 = make_solid_bgra(20, 5, bgr=(10, 10, 10))
        s1 = make_solid_bgra(20, 12, bgr=(20, 20, 20))
        s2 = make_solid_bgra(20, 7, bgr=(30, 30, 30))

        img, frags = pm.combine_horizontal_strips([s0, s1, s2])
        assert img.shape == (20, 24, 4)
        assert np.array_equal(img, np.hstack([s0, s1, s2]))
        assert [f.original_x for f in frags] == [0, 5, 17]
        assert all(f.original_y == 0 and f.rotation == 0.0 for f in frags)


class TestBestBuddiesHelpers:
    def test_unpack_strips_handles_single_and_merged_blocks(self):
        s0 = make_solid_bgra(10, 4, bgr=(1, 1, 1))
        s1 = make_solid_bgra(10, 4, bgr=(2, 2, 2))
        s2 = make_solid_bgra(10, 4, bgr=(3, 3, 3))
        assembled = [{"cropped_data": s0}, {"strips": [s1, s2]}]
        unpacked = pm._unpack_strips(assembled)
        assert len(unpacked) == 3
        assert np.array_equal(unpacked[0], s0)
        assert np.array_equal(unpacked[1], s1)
        assert np.array_equal(unpacked[2], s2)

    def test_build_blocks_blank_edge_protection_and_merge_best_buddies(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        # Shuffled input
        processed = pm.process_fragments(
            wrap_strips_as_fragments(strips, order=[2, 0, 3, 1])
        )
        blocks, scores, next_id = pm._build_blocks_and_scores(
            processed,
            score_function=pm.score_compare_edge_pixels,
            blank_edge_protection=True,
            variance_threshold=10.0,
        )

        # Index 1 is original strip 0 (blank left edge) -> no block should attach to its left
        assert all(scores[(i, 1)] == float("inf") for i in range(4) if i != 1)
        # Index 2 is original strip 3 (blank right edge) -> no block should attach to its right
        assert all(scores[(2, j)] == float("inf") for j in range(4) if j != 2)

        # Mutual best buddies should merge the entire clean document into 1 block
        pm._merge_best_buddies(blocks, scores, next_id)
        assert len(blocks) == 1
        merged_block = next(iter(blocks.values()))
        assert np.array_equal(merged_block["cropped_data"], doc)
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
        # Insert an all-white gutter strip so blank_edge_protection cannot merge all blocks greedily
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

        # time_limit_seconds=1 keeps tests fast (GLS runs until time limit)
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
    def test_empty_or_all_transparent_returns_none(self):
        assert pm.run_pairwise([]) is None

        transparent = ImageFragment(
            data=make_solid_bgra(20, 10, alpha=0),
            original_x=0,
            original_y=0,
            rotation=0.0,
        )
        assert pm.run_pairwise([transparent]) is None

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

        result = pm.run_pairwise(
            frags,
            matching_algorithm="greedy recursive",
            scoring_function=scoring_function,
            scoring_norm=scoring_norm,
            blank_edge_protection=True,
        )
        assert result is not None
        reconstructed, out_frags = result
        assert np.array_equal(reconstructed, doc)
        assert len(out_frags) == 5

    def test_append_to_anchor_both_sides_pipeline(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(
            strips, pad_left=3, pad_right=3, order=[2, 4, 1, 0, 3]
        )

        reconstructed, _ = pm.run_pairwise(
            frags,
            matching_algorithm="append to anchor",
            anchor="both",
            blank_edge_protection=True,
        )
        assert np.array_equal(reconstructed, doc)

    def test_atsp_pipeline_end_to_end(self):
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, pad_left=2, pad_right=2, order=[3, 1, 0, 2])

        reconstructed, out_frags = pm.run_pairwise(
            frags,
            matching_algorithm="atsp",
            use_anchor=True,
            blank_edge_protection=True,
        )
        assert np.array_equal(reconstructed, doc)
        assert len(out_frags) == 4

    def test_atsp_ends_at_once_after_stop(self):
        _, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=4, left_margin=10, right_margin=10
        )
        frags = wrap_strips_as_fragments(strips, pad_left=2, pad_right=2, order=[3, 1, 0, 2])

        assert pm.run_pairwise(frags, matching_algorithm="atsp", stop_callback=lambda: True) == (None, [])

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
        assert np.array_equal(reconstructed, doc)

    def test_append_to_anchor_single_side_respects_left_margin_only(self):
        # Document with ONLY a left margin (right edge has no margin)
        doc, strips = make_synthetic_document(
            height=60, strip_width=24, num_strips=5, left_margin=10, right_margin=0
        )
        frags = wrap_strips_as_fragments(strips, order=[3, 1, 4, 0, 2])

        # Default anchor="left" should anchor from left (or "single_side" should pass side="auto")
        reconstructed, _ = pm.run_pairwise(
            frags,
            matching_algorithm="append to anchor",
            anchor="single_side",
        )
        assert np.array_equal(reconstructed, doc)