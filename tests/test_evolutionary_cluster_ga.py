import copy
import math
import random
from dataclasses import dataclass
import numpy as np
import pytest

import src.reconstruction_algorithms.evolutionary_cluster_ga as ga


@dataclass
class DummyFragment:
    data: np.ndarray
    original_x: int = 0
    original_y: int = 0
    rotation: float = 0.0


def make_rect_fragment(width=120, height=160, has_text_lines=True, dark_stripe_row=None):
    """Creates a synthetic BGRA fragment with a rectangular mask and optional horizontal text lines."""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    pad = min(10, width // 4, height // 4)

    # Opaque paper region surrounded by a transparent border (alpha = 0)
    img[pad : height - pad, pad : width - pad, :3] = 245
    img[pad : height - pad, pad : width - pad, 3] = 255

    if has_text_lines:
        # Horizontal dark stripes simulating text lines inside the opaque region
        for y in range(pad + 12, height - pad - 12, 18):
            img[y : y + 4, pad + 10 : width - pad - 10, :3] = 30

    if dark_stripe_row is not None and pad <= dark_stripe_row < height - pad:
        img[dark_stripe_row : dark_stripe_row + 6, pad : width - pad, :3] = 20

    return DummyFragment(data=img)


@pytest.fixture
def sample_fragments():
    """Set of 4 rectangular fragments of varying dimensions."""
    return [
        make_rect_fragment(120, 140, dark_stripe_row=40),
        make_rect_fragment(130, 140, dark_stripe_row=40),
        make_rect_fragment(120, 150, dark_stripe_row=80),
        make_rect_fragment(130, 150, dark_stripe_row=80),
    ]


# --------------------------------------------------------------------
# 1. JACCARD SIMILARITY AND TOURNAMENT SELECTION TESTS
# --------------------------------------------------------------------

def test_jaccard_similarity():
    a = frozenset({(0, 1), (1, 2)})
    b = frozenset({(1, 2), (2, 3)})

    assert ga.jaccard_similarity(frozenset(), frozenset()) == 1.0
    assert ga.jaccard_similarity(a, a) == 1.0
    assert ga.jaccard_similarity(a, frozenset({(2, 3)})) == 0.0
    # Intersection: {(1, 2)} (1), union: {(0, 1), (1, 2), (2, 3)} (3) -> 1/3
    assert math.isclose(ga.jaccard_similarity(a, b), 1.0 / 3.0)


def test_jaccard_tournament_selection_elitism_and_diversity():
    pop = [[{"frag_idx": i}] for i in range(6)]
    scores = np.array([10.0, 12.0, 15.0, 50.0, 60.0, 70.0])
    # Individuals 0, 1, and 2 are structurally identical (J = 1.0 > 0.85)
    same_graph = frozenset({(0, 1), (1, 2)})
    pair_sets = [
        same_graph,
        same_graph,
        same_graph,
        frozenset({(0, 2), (2, 3)}),
        frozenset({(0, 3), (1, 3)}),
        frozenset({(1, 2), (2, 3)}),
    ]

    selected_pop, selected_scores, _ = ga.jaccard_tournament_selection(
        pop, scores, pair_sets, pop_size=3, k=2, max_jaccard=0.85
    )

    assert len(selected_pop) == 3
    # Elitism: the single best individual (score=10.0) must be preserved
    assert selected_scores[0] == 10.0
    # Clones (12.0 and 15.0) should be rejected in favor of diverse layouts
    assert 12.0 not in selected_scores
    assert 15.0 not in selected_scores


# --------------------------------------------------------------------
# 2. GEOMETRY AND TREE DECODER TESTS
# --------------------------------------------------------------------

def test_transform_point_identity_and_90deg():
    (rx, ry), nw, nh = ga._transform_point((10, 20), orig_w=100, orig_h=200, angle_deg=0.0)
    assert nw == 100 and nh == 200
    assert math.isclose(rx, 10.0, abs_tol=1e-5)
    assert math.isclose(ry, 20.0, abs_tol=1e-5)

    # After a 90-degree rotation, bounding box width and height must swap
    (rx90, ry90), nw90, nh90 = ga._transform_point((50, 100), orig_w=100, orig_h=200, angle_deg=90.0)
    assert nw90 == 200 and nh90 == 100
    # The center point (50, 100) should remain at the center of the rotated box (100, 50)
    assert math.isclose(rx90, 100.0, abs_tol=1e-4)
    assert math.isclose(ry90, 50.0, abs_tol=1e-4)


def test_decode_path_to_layout_centers_on_board(sample_fragments):
    anchors = ga.extract_contour_anchors(sample_fragments, ocr_known=[True] * 4)
    chromosome = [
        {"frag_idx": 0, "base_rot": 0.0},
        {"frag_idx": 1, "parent_step": 0, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0, "slide_offset": 0.0},
        {"frag_idx": 2, "parent_step": 0, "parent_anchor_idx": 1, "child_anchor_idx": 1, "angle_offset": 0.0, "slide_offset": 0.0},
        {"frag_idx": 3, "parent_step": 1, "parent_anchor_idx": 2, "child_anchor_idx": 2, "angle_offset": 0.0, "slide_offset": 0.0},
    ]

    board_w, board_h = 1000, 1400
    layout = ga.decode_path_to_layout(chromosome, sample_fragments, anchors, board_w, board_h)

    assert len(layout) == 4
    for x, y, rot in layout:
        assert not math.isnan(x) and not math.isnan(y)
        assert 0.0 <= rot < 360.0
        # After centering, fragments should lie within the target board bounds
        assert 0 <= x < board_w
        assert 0 <= y < board_h


# --------------------------------------------------------------------
# 3. TEXT ORIENTATION, ANCHOR EXTRACTION, AND FUNKHOUSER MATCHING TESTS
# --------------------------------------------------------------------

def test_estimate_fragment_text_angle_horizontal_vs_blank():
    frag_text = make_rect_fragment(180, 180, has_text_lines=True)
    angle = ga.estimate_fragment_text_angle(frag_text.data)
    assert angle is not None
    # Horizontal lines should yield an angle close to 0 (or 180 due to symmetry)
    dist_to_horizontal = min(angle % 180.0, 180.0 - (angle % 180.0))
    assert dist_to_horizontal <= 4.0

    # A blank fragment without ink should return None
    frag_blank = make_rect_fragment(180, 180, has_text_lines=False)
    assert ga.estimate_fragment_text_angle(frag_blank.data) is None


def test_extract_contour_anchors_and_pairwise_cache(sample_fragments):
    anchors = ga.extract_contour_anchors(sample_fragments, ocr_known=[True] * 4)
    assert len(anchors) == 4
    for frag_anchors in anchors:
        assert len(frag_anchors) > 0
        sample = frag_anchors[0]
        assert "pt" in sample and "angle" in sample
        assert len(sample["strip_profile"]) == 33
        assert len(sample["grad_profile"]) == 32

    # Funkhouser mode: populate cache
    ga.precompute_pairwise_matches(anchors, top_k=3)
    assert len(ga.PAIRWISE_MATCH_CACHE) > 0

    chosen = ga.pick_compatible_child_anchor(
        anchors[0][0], anchors[1], p_frag=0, p_idx=0, c_frag=1
    )
    assert 0 <= chosen < len(anchors[1])

    # Non-Funkhouser mode: clear cache and verify dynamic fallback
    ga.PAIRWISE_MATCH_CACHE.clear()
    chosen_dynamic = ga.pick_compatible_child_anchor(
        anchors[0][0], anchors[1], p_frag=0, p_idx=0, c_frag=1
    )
    assert 0 <= chosen_dynamic < len(anchors[1])


# --------------------------------------------------------------------
# 4. GENETIC OPERATORS (MUTATION AND CROSSOVER) TESTS
# --------------------------------------------------------------------

def _assert_valid_tree_chromosome(chrom, num_frags):
    assert len(chrom) == num_frags
    frag_ids = [g["frag_idx"] for g in chrom]
    # Every fragment must appear exactly once (permutation of 0..N-1)
    assert sorted(frag_ids) == list(range(num_frags))
    assert "base_rot" in chrom[0]

    for step in range(1, num_frags):
        gene = chrom[step]
        assert 0 <= gene["parent_step"] < step
        assert "parent_anchor_idx" in gene
        assert "child_anchor_idx" in gene
        assert "angle_offset" in gene


def test_mutate_path_preserves_valid_tree(sample_fragments):
    random.seed(42)
    anchors = ga.extract_contour_anchors(sample_fragments, ocr_known=[True] * 4)
    ea = ga.EvolutionaryAlgorithm(
        objective_func=lambda c: (0.0, frozenset()),
        mutation_op=ga.mutate_path,
        crossover_op=ga.crossover_path,
        selection_op=ga.jaccard_tournament_selection,
        fragments=sample_fragments,
        contour_anchors=anchors,
        pop_size=5,
    )
    original = copy.deepcopy(ea.population[0])

    for progress in (0.0, 0.5, 0.95):
        mutated = ga.mutate_path(original, anchors, progress=progress)
        _assert_valid_tree_chromosome(mutated, len(sample_fragments))


def test_crossover_path_preserves_valid_tree(sample_fragments):
    random.seed(123)
    anchors = ga.extract_contour_anchors(sample_fragments, ocr_known=[True] * 4)
    ea = ga.EvolutionaryAlgorithm(
        objective_func=lambda c: (0.0, frozenset()),
        mutation_op=ga.mutate_path,
        crossover_op=ga.crossover_path,
        selection_op=ga.jaccard_tournament_selection,
        fragments=sample_fragments,
        contour_anchors=anchors,
        pop_size=6,
    )

    for _ in range(10):
        p1, p2 = random.sample(ea.population, 2)
        c1, c2 = ga.crossover_path(p1, p2, anchors)
        _assert_valid_tree_chromosome(c1, len(sample_fragments))
        _assert_valid_tree_chromosome(c2, len(sample_fragments))


# --------------------------------------------------------------------
# 5. FITNESS EVALUATOR AND END-TO-END PIPELINE TESTS
# --------------------------------------------------------------------

def test_fitness_evaluator_penalizes_overlap(sample_fragments):
    anchors = ga.extract_contour_anchors(sample_fragments, ocr_known=[True] * 4)
    evaluator = ga.FitnessEvaluator(
        fragments=sample_fragments,
        contour_anchors=anchors,
        width=800,
        height=1000,
        scale_factor=4.0,
    )

    # Chromosome stacking all pieces onto the same anchor (heavy overlap)
    overlapping_chrom = [
        {"frag_idx": 0, "base_rot": 0.0},
        {"frag_idx": 1, "parent_step": 0, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0},
        {"frag_idx": 2, "parent_step": 0, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0},
        {"frag_idx": 3, "parent_step": 0, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0},
    ]

    score, pairs = evaluator.evaluate_with_graph(overlapping_chrom)
    assert isinstance(score, float)
    assert isinstance(pairs, frozenset)
    assert score > 0  # overlap penalty dominates


@pytest.mark.parametrize("use_funkhouser", [False, True])
def test_run_evolution_cluster_end_to_end(monkeypatch, sample_fragments, use_funkhouser):
    # Mock OCR and straightening so the test does not depend on external tesseract.exe
    monkeypatch.setattr(ga, "straighten_fragments", lambda frags: [(f, True) for f in frags])
    monkeypatch.setattr(ga, "orient_fragments", lambda frags: [(f, True) for f in frags])

    # Shorten training for fast unit testing (2 generations, small population)
    orig_init = ga.EvolutionaryAlgorithm.__init__
    orig_train = ga.EvolutionaryAlgorithm.train

    def fast_init(self, *args, **kwargs):
        kwargs["pop_size"] = 8
        orig_init(self, *args, **kwargs)

    def fast_train(self, generations=300):
        return orig_train(self, generations=2)

    monkeypatch.setattr(ga.EvolutionaryAlgorithm, "__init__", fast_init)
    monkeypatch.setattr(ga.EvolutionaryAlgorithm, "train", fast_train)

    result_img, reconstructed_frags = ga.run_evolution_cluster(sample_fragments, funkhouser=use_funkhouser)

    assert isinstance(result_img, np.ndarray)
    assert result_img.ndim == 3
    assert result_img.shape[2] == 4  # BGRA output image
    assert result_img.dtype == np.uint8
    # Verify that fragments were actually rendered onto the canvas
    assert np.any(result_img[:, :, 3] > 0)

    assert len(reconstructed_frags) == len(sample_fragments)
    for orig, rec in zip(sample_fragments, reconstructed_frags):
        assert rec.data is orig.data
        assert 0 <= rec.original_x < result_img.shape[1]
        assert 0 <= rec.original_y < result_img.shape[0]
        assert 0.0 <= rec.rotation < 360.0

# --------------------------------------------------------------------
# 6. EDGE CASES
# --------------------------------------------------------------------

def test_blank_and_mixed_fragments_with_none_text_angle():
    """Fragments without ink (e.g., blank margins) yield text_angle=None and must still match safely."""
    frags = [
        make_rect_fragment(120, 140, has_text_lines=True),
        make_rect_fragment(120, 140, has_text_lines=False),  # blank margin, text_angle -> None
    ]
    anchors = ga.extract_contour_anchors(frags, ocr_known=[False, False])

    assert anchors[0][0]["text_angle"] is not None
    assert anchors[1][0]["text_angle"] is None

    # Both Funkhouser cache and dynamic mode must handle None text_angle without TypeError
    ga.precompute_pairwise_matches(anchors, top_k=3)
    idx_cached = ga.pick_compatible_child_anchor(anchors[0][0], anchors[1], p_frag=0, p_idx=0, c_frag=1)
    assert 0 <= idx_cached < len(anchors[1])

    ga.PAIRWISE_MATCH_CACHE.clear()
    idx_dynamic = ga.pick_compatible_child_anchor(anchors[0][0], anchors[1], p_frag=0, p_idx=0, c_frag=1)
    assert 0 <= idx_dynamic < len(anchors[1])


def test_tiny_and_fully_transparent_fragments_without_anchors():
    """Fragments with edges shorter than min_edge_len or alpha=0 produce empty anchors and use fallback layout."""
    tiny_frag = make_rect_fragment(25, 25, has_text_lines=False)  # all edges < 50 px
    transparent_img = np.zeros((100, 100, 4), dtype=np.uint8)
    transparent_frag = DummyFragment(data=transparent_img)
    normal_frag = make_rect_fragment(120, 140, has_text_lines=True)

    frags = [normal_frag, tiny_frag, transparent_frag]
    anchors = ga.extract_contour_anchors(frags, ocr_known=[True, True, True], min_edge_len=50.0)

    assert len(anchors[0]) > 0
    assert anchors[1] == []
    assert anchors[2] == []

    chrom = [
        {"frag_idx": 0, "base_rot": 0.0},
        {"frag_idx": 1, "parent_step": 0, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0},
        {"frag_idx": 2, "parent_step": 1, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0},
    ]

    layout = ga.decode_path_to_layout(chrom, frags, anchors, board_width=800, board_height=1000)
    assert len(layout) == 3
    for x, y, rot in layout:
        assert not math.isnan(x) and not math.isnan(y)

    # Rendering all-transparent fragments should fall back to DARK_BACKGROUND without crashing
    bg_only_canvas = ga.render_reconstruction([[10.0, 10.0, 0.0]], [transparent_frag], 200, 200)
    assert bg_only_canvas.shape == (200, 200, 4)


def test_fitness_evaluator_out_of_bounds_and_zero_contact(monkeypatch, sample_fragments):
    """Disconnected pieces (contact_length=0) and out-of-bounds coordinates must apply heavy penalties."""
    anchors = ga.extract_contour_anchors(sample_fragments, ocr_known=[True] * 4)
    evaluator = ga.FitnessEvaluator(
        fragments=sample_fragments,
        contour_anchors=anchors,
        width=800,
        height=800,
        scale_factor=4.0,
    )

    # Force pieces far apart so borders never touch (contact_length == 0 -> color_mismatch = 1e6)
    disconnected_layout = [
        [20.0, 20.0, 0.0],
        [500.0, 20.0, 0.0],
        [20.0, 500.0, 0.0],
        [500.0, 500.0, 0.0],
    ]
    monkeypatch.setattr(ga, "decode_path_to_layout", lambda *args, **kwargs: disconnected_layout)

    dummy_chrom = [{"frag_idx": i} for i in range(4)]
    score_disconnected, pairs_disconnected = evaluator.evaluate_with_graph(dummy_chrom)

    assert pairs_disconnected == frozenset()
    assert score_disconnected >= evaluator.w_color_diff * 1e6

    # Force pieces completely outside the board bounds
    outside_layout = [
        [-1000.0, -1000.0, 0.0],
        [2000.0, 2000.0, 0.0],
        [-1000.0, 2000.0, 0.0],
        [2000.0, -1000.0, 0.0],
    ]
    monkeypatch.setattr(ga, "decode_path_to_layout", lambda *args, **kwargs: outside_layout)
    score_outside, _ = evaluator.evaluate_with_graph(dummy_chrom)
    assert score_outside > score_disconnected


def test_render_reconstruction_expands_canvas_for_negative_coords(sample_fragments):
    """Pieces placed at negative coordinates must expand the dynamic canvas instead of clipping."""
    layout = [
        [-150.0, -200.0, 0.0],
        [100.0, 100.0, 45.0],
    ]
    canvas = ga.render_reconstruction(layout, sample_fragments[:2], board_width=500, board_height=500)

    # Expected width = 500 - (-150) = 650, expected height = 500 - (-200) = 700
    assert canvas.shape == (700, 650, 4)
    assert np.any(canvas[:, :, 3] > 0)


def test_jaccard_selection_fallback_when_population_is_identical():
    """When all individuals exceed max_jaccard, selection must still fill pop_size via fallback."""
    pop = [[{"frag_idx": i}] for i in range(5)]
    scores = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
    identical_pairs = [frozenset({(0, 1)}) for _ in range(5)]

    selected_pop, selected_scores, _ = ga.jaccard_tournament_selection(
        pop, scores, identical_pairs, pop_size=4, k=2, max_jaccard=0.0
    )

    assert len(selected_pop) == 4
    assert list(selected_scores) == [5.0, 5.0, 10.0, 15.0]


def test_fitness_evaluator_handles_more_than_63_fragments():
    """Bitmask border tracking (uint64) must not raise OverflowError when num_frags > 63."""
    num_frags = 65
    frags = [make_rect_fragment(20, 20, has_text_lines=False) for _ in range(num_frags)]
    anchors = [[] for _ in range(num_frags)]

    evaluator = ga.FitnessEvaluator(
        fragments=frags,
        contour_anchors=anchors,
        width=1200,
        height=1200,
        scale_factor=4.0,
    )

    chrom = [{"frag_idx": 0, "base_rot": 0.0}] + [
        {"frag_idx": i, "parent_step": 0, "parent_anchor_idx": 0, "child_anchor_idx": 0, "angle_offset": 0.0}
        for i in range(1, num_frags)
    ]

    score, pairs = evaluator.evaluate_with_graph(chrom)
    assert isinstance(score, float)
    assert isinstance(pairs, frozenset)

def test_build_reconstructed_fragments_offsets_and_rotation(sample_fragments):
    """Negative layout coordinates must be shifted by the canvas offset and rotations wrapped to [0, 360)."""
    f0 = DummyFragment(data=sample_fragments[0].data, original_x=5, original_y=10, rotation=30.0)
    f1 = DummyFragment(data=sample_fragments[1].data, original_x=20, original_y=40, rotation=350.0)

    layout = [
        [-150.0, -200.0, 45.0],
        [100.0, 100.0, 25.0],
    ]

    result = ga._build_reconstructed_fragments([f0, f1], layout)
    assert len(result) == 2

    # Canvas expands by (+150, +200), shifting (-150, -200) -> (0, 0) and (100, 100) -> (250, 300)
    assert result[0].data is f0.data
    assert result[0].original_x == 0
    assert result[0].original_y == 0
    assert math.isclose(result[0].rotation, 75.0)

    assert result[1].data is f1.data
    assert result[1].original_x == 250
    assert result[1].original_y == 300
    assert math.isclose(result[1].rotation, (350.0 + 25.0) % 360.0)


def test_single_fragment_operators_and_pipeline(monkeypatch):
    """Single-fragment input must not raise ValueError/IndexError in mutation, crossover, or pipeline."""
    single_frag = [make_rect_fragment(120, 140, has_text_lines=True)]
    anchors = ga.extract_contour_anchors(single_frag, ocr_known=[True])

    chrom1 = [{"frag_idx": 0, "base_rot": 0.0}]
    chrom2 = [{"frag_idx": 0, "base_rot": 180.0}]

    # Mutation and crossover on 1-gene chromosomes
    mutated = ga.mutate_path(chrom1, anchors, progress=0.2)
    _assert_valid_tree_chromosome(mutated, num_frags=1)

    c1, c2 = ga.crossover_path(chrom1, chrom2, anchors)
    _assert_valid_tree_chromosome(c1, num_frags=1)
    _assert_valid_tree_chromosome(c2, num_frags=1)

    # End-to-end pipeline with 1 fragment
    monkeypatch.setattr(ga, "straighten_fragments", lambda frags: [(f, True) for f in frags])
    monkeypatch.setattr(ga, "orient_fragments", lambda frags: [(f, True) for f in frags])

    orig_init = ga.EvolutionaryAlgorithm.__init__
    orig_train = ga.EvolutionaryAlgorithm.train

    def fast_init(self, *args, **kwargs):
        kwargs["pop_size"] = 4
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(ga.EvolutionaryAlgorithm, "__init__", fast_init)
    monkeypatch.setattr(
        ga.EvolutionaryAlgorithm, "train", lambda self, generations=300: orig_train(self, generations=2)
    )

    result_img, reconstructed_frags = ga.run_evolution_cluster(single_frag, funkhouser=True)
    assert isinstance(result_img, np.ndarray)
    assert result_img.ndim == 3 and result_img.shape[2] == 4
    assert np.any(result_img[:, :, 3] > 0)
    assert len(reconstructed_frags) == 1
    assert reconstructed_frags[0].data is single_frag[0].data
    assert 0 <= reconstructed_frags[0].original_x < result_img.shape[1]
    assert 0 <= reconstructed_frags[0].original_y < result_img.shape[0]
    assert 0.0 <= reconstructed_frags[0].rotation < 360.0


def test_empty_fragments_returns_blank_canvas():
    """Empty fragment list should safely return an empty transparent RGBA canvas and empty fragment list."""
    result_img, reconstructed_frags = ga.run_evolution_cluster([], width=400, height=600)
    assert result_img.shape == (600, 400, 4)
    assert result_img.dtype == np.uint8
    assert not np.any(result_img[:, :, 3] > 0)
    assert reconstructed_frags == []