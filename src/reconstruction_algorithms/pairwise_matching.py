import numpy as np
import cv2
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
from collections.abc import Callable
from functools import partial

from models import ImageFragment
from processing import straighten_fragments, orient_fragment

# ======================
# ANCHORING HELPERS
# ======================

def count_blank_columns(
    cropped_data: np.ndarray,
    color_diff_threshold: int = 30,
    edge: str = "left",
    noise_tolerance_ratio: float = 0.05,
) -> tuple[int, bool]:
    if cropped_data.shape[1] == 0:
        return 0, True

    gray = cv2.cvtColor(cropped_data[:, :, :3], cv2.COLOR_BGR2GRAY)
    alpha = cropped_data[:, :, 3] if cropped_data.shape[2] == 4 else None
    _, w = gray.shape
    blank_count = 0

    for col_idx in range(w):
        c = col_idx if edge == "left" else w - 1 - col_idx
        col_data = gray[:, c]

        if alpha is not None:
            col_data = col_data[alpha[:, c] > 0]
            if col_data.size == 0:
                blank_count += 1
                continue

        col_median = np.median(col_data)
        diff = np.abs(col_data.astype(np.int32) - int(col_median))
        outliers = np.count_nonzero(diff > color_diff_threshold)

        if outliers <= col_data.size * noise_tolerance_ratio:
            blank_count += 1
        else:
            break

    return blank_count, (blank_count == w)


def _rank_anchor_candidates(
    fragments: list[dict],
    edge: str = "left",
    min_blank_cols: int = 5,
    excluded_indices: set[int] | None = None,
) -> tuple[list[tuple[int, float, bool]], bool]:
    """
    Ranks candidate anchor pieces for a given edge from best to worst.
    Uses a 3-tier strategy:
      1. Standard blank-column count.
      2. Relaxed noise tolerance if no piece exceeds min_blank_cols.
      3. Lowest outer-edge variance (returned as negative variance so higher = better).

    Returns:
      - ranked: list of (idx, score, is_fully_blank) sorted descending by score
      - is_good_anchor: True if a genuine blank margin was found (Tier 1 or 2)
    """
    excluded = excluded_indices or set()
    valid_indices = [i for i in range(len(fragments)) if i not in excluded]
    if not valid_indices:
        return [], False

    # Tier 1 & Tier 2: blank-column detection (strict, then relaxed)
    for noise_ratio, diff_thresh in ((0.05, 30), (0.15, 45)):
        candidates = []
        for i in valid_indices:
            blank_cols, is_full = count_blank_columns(
                fragments[i]['cropped_data'],
                color_diff_threshold=diff_thresh,
                edge=edge,
                noise_tolerance_ratio=noise_ratio,
            )
            candidates.append((i, float(blank_cols), is_full))

        candidates.sort(key=lambda x: x[1], reverse=True)
        if candidates[0][1] > min_blank_cols:
            return candidates, True

    # Tier 3: no blank margin found -> fall back to lowest outer-edge variance
    chain_key = 'left_chain' if edge == "left" else 'right_chain'
    candidates = [
        (i, -float(np.var(fragments[i][chain_key])), False)
        for i in valid_indices
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates, False


def find_best_anchor_idx(
    processed_fragments: list[dict],
    edge: str = "left",
    excluded_indices: set[int] | None = None,
    min_blank_cols: int = 5,
) -> tuple[int, float, bool, bool]:
    """
    Returns (best_idx, best_score, is_fully_blank, is_good_anchor).
    """
    ranked, is_good = _rank_anchor_candidates(
        processed_fragments,
        edge=edge,
        min_blank_cols=min_blank_cols,
        excluded_indices=excluded_indices,
    )
    if not ranked:
        raise ValueError("No eligible fragments available to select an anchor.")
    best_idx, best_score, is_full = ranked[0]
    return best_idx, best_score, is_full, is_good


def choose_best_anchor_side(
    processed_fragments: list[dict],
    min_blank_cols: int = 5,
) -> str:
    """
    Chooses 'left' or 'right' based on which side has the strongest anchor.
    Chooses left in case of ties. 
    """
    _, left_score, _, left_good = find_best_anchor_idx(
        processed_fragments, edge="left", min_blank_cols=min_blank_cols
    )
    _, right_score, _, right_good = find_best_anchor_idx(
        processed_fragments, edge="right", min_blank_cols=min_blank_cols
    )

    if left_good != right_good:
        return "left" if left_good else "right"
    if left_score >= right_score:
        return "left"
    return "right"


def extract_anchor_chain(
    unmatched: list[dict],
    edge: str = "left",
    min_blank_cols: int = 5,
) -> list[dict]:
    """
    Pops the best anchor from `unmatched` for `edge`. If the chosen anchor is
    completely blank, continues anchoring onto that side until a piece with
    non-empty columns is reached (or `unmatched` is exhausted).
    """
    chain: list[dict] = []
    while unmatched:
        idx, _, is_full, _ = find_best_anchor_idx(
            unmatched, edge=edge, min_blank_cols=min_blank_cols
        )
        piece = unmatched.pop(idx)
        if edge == "left":
            chain.append(piece)
        else:
            chain.insert(0, piece)

        if not is_full:
            break

    return chain


def extract_both_side_anchors(
    unmatched: list[dict],
    min_blank_cols: int = 5,
) -> tuple[list[dict], list[dict]]:
    """
    Selects and pops anchors for both left and right sides simultaneously.
    Resolves single-piece conflicts by maximizing combined anchor quality
    (comparing best_L + second_R vs second_L + best_R), and peels off any
    fully blank pieces on either side until each frontier has content.
    """
    if not unmatched:
        return [], []
    if len(unmatched) == 1:
        return [unmatched.pop(0)], []

    left_ranked, left_good = _rank_anchor_candidates(
        unmatched, edge="left", min_blank_cols=min_blank_cols
    )
    right_ranked, right_good = _rank_anchor_candidates(
        unmatched, edge="right", min_blank_cols=min_blank_cols
    )

    best_l_idx, best_l_score, best_l_full = left_ranked[0]
    best_r_idx, best_r_score, best_r_full = right_ranked[0]

    if best_l_idx == best_r_idx:
        # Conflict: evaluate both valid assignments using second-best candidates
        sec_l_idx, sec_l_score, sec_l_full = left_ranked[1]
        sec_r_idx, sec_r_score, sec_r_full = right_ranked[1]

        if left_good != right_good:
            pick_option_a = left_good
        else:
            pick_option_a = (best_l_score + sec_r_score) >= (sec_l_score + best_r_score)

        if pick_option_a:
            chosen_l_idx, chosen_l_full = best_l_idx, best_l_full
            chosen_r_idx, chosen_r_full = sec_r_idx, sec_r_full
        else:
            chosen_l_idx, chosen_l_full = sec_l_idx, sec_l_full
            chosen_r_idx, chosen_r_full = best_r_idx, best_r_full
    else:
        chosen_l_idx, chosen_l_full = best_l_idx, best_l_full
        chosen_r_idx, chosen_r_full = best_r_idx, best_r_full

    # Pop higher index first so the lower index doesn't shift
    if chosen_l_idx > chosen_r_idx:
        left_piece = unmatched.pop(chosen_l_idx)
        right_piece = unmatched.pop(chosen_r_idx)
    else:
        right_piece = unmatched.pop(chosen_r_idx)
        left_piece = unmatched.pop(chosen_l_idx)

    assembled_left = [left_piece]
    assembled_right = [right_piece]

    # If either side's anchor is entirely blank, keep anchoring until we hit content
    if chosen_l_full and unmatched:
        assembled_left.extend(
            extract_anchor_chain(unmatched, edge="left", min_blank_cols=min_blank_cols)
        )
    if chosen_r_full and unmatched:
        assembled_right = (
            extract_anchor_chain(unmatched, edge="right", min_blank_cols=min_blank_cols)
            + assembled_right
        )

    return assembled_left, assembled_right


def _unpack_strips(assembled: list[dict]) -> list[dict]:
    strips: list[dict] = []
    for block in assembled:
        if 'strips' in block:
            strips.extend(block['strips'])
        else:
            strips.append(block)
    return strips

# ======================
# FRAGMENT PREPROCESSING
# ======================

def filter_by_median_height(
    prepared_fragments: list[tuple[ImageFragment, np.ndarray, np.ndarray]],
    max_height_diff: int = 10,
) -> list[tuple[ImageFragment, np.ndarray, np.ndarray]]:
    """
    Discards any (fragment, cropped_data, cropped_blurred_data) tuple whose
    cropped/verticalized height differs from the median by more than
    `max_height_diff` pixels.
    """
    valid = [item for item in prepared_fragments if item[1].shape[0] > 0]
    if not valid:
        return []

    median_height = float(np.median([item[1].shape[0] for item in valid]))
    kept = [
        item for item in valid
        if abs(item[1].shape[0] - median_height) <= max_height_diff
    ]

    dropped = len(valid) - len(kept)
    if dropped > 0:
        print(
            f"Discarded {dropped} strip(s) more than {max_height_diff}px "
            f"from median height ({median_height:.1f}px)."
        )
    return kept

def blur_fragment_preserve_alpha(
    bgra_data: np.ndarray,
    ksize: tuple[int, int] = (5, 5),
    sigma_x: float = 0.0
) -> np.ndarray:
    """
    Applies a Gaussian blur to the BGR channels of a BGRA image while keeping
    the alpha channel untouched and preventing transparent padding from
    bleeding into visible borders.
    """
    bgr = bgra_data[:, :, :3].astype(np.float32)
    alpha = bgra_data[:, :, 3]

    # mask of visible pixels: weight by opacity (the more transparent, the lower)
    mask = alpha.astype(np.float32) / 255.0

    # Zero out transparent pixels so any hidden RGB noise doesn't bleed in
    weighted_bgr = bgr * mask[:, :, np.newaxis]

    # Blur both the masked color data and the mask with the exact same kernel
    blurred_bgr = cv2.GaussianBlur(weighted_bgr, ksize, sigma_x)
    blurred_mask = cv2.GaussianBlur(mask, ksize, sigma_x)

    # Normalize blurred colors by the blurred mask weight to remove dark halos
    normalized_bgr = np.zeros_like(bgr)
    valid = blurred_mask > 1e-6
    normalized_bgr[valid] = blurred_bgr[valid] / blurred_mask[valid, np.newaxis]

    # Recombine blurred BGR with the original, sharp alpha channel
    result = np.empty_like(bgra_data)
    result[:, :, :3] = np.clip(normalized_bgr, 0, 255).astype(bgra_data.dtype)
    result[:, :, 3] = alpha

    return result


def is_blank_edge(edge_chain: np.ndarray, variance_threshold: float = 10.0) -> bool:
    """Returns True if an edge has low pixel variance (likely a blank margin)."""
    return float(np.var(edge_chain)) < variance_threshold


def to_gray_chain(col_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        col_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY
    ).flatten().astype(np.float32)


def crop_and_verticalize(
    fragments_list: list[ImageFragment],
) -> list[tuple[ImageFragment, np.ndarray, np.ndarray]]:
    """
    Crops transparent padding on all four sides of each fragment (and its
    alpha-safe blurred copy) and rotates any horizontal strip 90 degrees
    clockwise so height >= width.
    Returns a list of (fragment, cropped_data, cropped_blurred_data).
    """
    results: list[tuple[ImageFragment, np.ndarray, np.ndarray]] = []

    for fragment in fragments_list:
        # worked well but took a ton of time
        # fragment, _ = orient_fragment(fragment)
        
        data = fragment.data
        if data is None or data.size == 0:
            continue

        # Find visible bounds first so entirely transparent fragments are skipped before blurring
        alpha = data[:, :, 3]
        valid_cols = np.where(np.any(alpha > 128, axis=0))[0]
        valid_rows = np.where(np.any(alpha > 128, axis=1))[0]
        if len(valid_cols) == 0:
            continue

        left_col_idx, right_col_idx = valid_cols[0], valid_cols[-1]
        up_row_idx, down_row_idx = valid_rows[0], valid_rows[-1]

        # Blur before cropping so transparent padding stays zero-weighted at borders
        blurred_data = blur_fragment_preserve_alpha(
            data, ksize=(11, 11), sigma_x=50
        )

        # Crop both regular and blurred images on all four sides
        cropped_data = data[up_row_idx:down_row_idx + 1, left_col_idx:right_col_idx + 1, :]
        cropped_blurred_data = blurred_data[up_row_idx:down_row_idx + 1, left_col_idx:right_col_idx + 1, :]

        # Rotate 90 degrees clockwise if width > height
        if cropped_data.shape[1] > cropped_data.shape[0]:
            cropped_data = cv2.rotate(cropped_data, cv2.ROTATE_90_CLOCKWISE)
            cropped_blurred_data = cv2.rotate(cropped_blurred_data, cv2.ROTATE_90_CLOCKWISE)

        results.append((fragment, cropped_data, cropped_blurred_data))

    return results


def process_fragments(
    fragments_list: list[ImageFragment],
    mgc_cols: int = 5,
    max_height_diff: int = 10,
) -> list[dict]:
    """
    Pre-processes strip fragments by:
    1. straightening their alignment (in case of rotation at an angle != k*90)
    2. cropping transparent padding on all four sides and rotating horizontal
       strips 90 degrees clockwise into vertical strips (height >= width)
    3. filtering out strips whose height deviates too far from the median
    4. extracting edge brightness chains, gradient extrapolations, and MGC statistics.
    """
    if not fragments_list:
        return []

    straightened_fragments_list = straighten_fragments(fragments_list)
    rectangle_fragments = [
        fragment for fragment, is_rectangle in straightened_fragments_list if is_rectangle
    ]
    if not rectangle_fragments:
        return []

    prepared_fragments = crop_and_verticalize(rectangle_fragments)
    prepared_fragments = filter_by_median_height(
        prepared_fragments, max_height_diff=max_height_diff
    )
    if not prepared_fragments:
        return []

    processed_fragments = []
    for fragment, cropped_data, cropped_blurred_data in prepared_fragments:
        # Extract left and right edge pixels (ignoring alpha for matching)
        left_edge_bgr = cropped_data[:, 0, :3]
        right_edge_bgr = cropped_data[:, -1, :3]
        left_inner_bgr = cropped_data[:, 1, :3] if cropped_data.shape[1] > 1 else left_edge_bgr
        right_inner_bgr = cropped_data[:, -2, :3] if cropped_data.shape[1] > 1 else right_edge_bgr

        left_edge_blurred_bgr = cropped_blurred_data[:, 0, :3]
        right_edge_blurred_bgr = cropped_blurred_data[:, -1, :3]
        left_inner_blurred_bgr = cropped_blurred_data[:, 1, :3] if cropped_blurred_data.shape[1] > 1 else left_edge_blurred_bgr
        right_inner_blurred_bgr = cropped_blurred_data[:, -2, :3] if cropped_blurred_data.shape[1] > 1 else right_edge_blurred_bgr

        # Convert edges to 1D grayscale brightness chains
        left_chain = to_gray_chain(left_edge_bgr)
        right_chain = to_gray_chain(right_edge_bgr)
        left_chain_blurred = to_gray_chain(left_edge_blurred_bgr)
        right_chain_blurred = to_gray_chain(right_edge_blurred_bgr)

        # Linear gradient extrapolation: 2 * edge - inner_neighbor
        pred_left_chain = 2.0 * left_chain - to_gray_chain(left_inner_bgr)
        pred_right_chain = 2.0 * right_chain - to_gray_chain(right_inner_bgr)
        pred_left_chain_blurred = 2.0 * left_chain_blurred - to_gray_chain(left_inner_blurred_bgr)
        pred_right_chain_blurred = 2.0 * right_chain_blurred - to_gray_chain(right_inner_blurred_bgr)

        # MGC stats
        mgc_left_mean, mgc_left_var = compute_border_gradient_stats(
            cropped_data, edge="left", num_cols=mgc_cols
        )
        mgc_right_mean, mgc_right_var = compute_border_gradient_stats(
            cropped_data, edge="right", num_cols=mgc_cols
        )

        processed_fragments.append({
            'fragment': fragment,
            'cropped_data': cropped_data,
            'left_chain': left_chain,
            'right_chain': right_chain,
            'pred_left_chain': pred_left_chain,
            'pred_right_chain': pred_right_chain,
            'left_chain_blurred': left_chain_blurred,
            'right_chain_blurred': right_chain_blurred,
            'pred_left_chain_blurred': pred_left_chain_blurred,
            'pred_right_chain_blurred': pred_right_chain_blurred,
            'mgc_left_mean': mgc_left_mean,
            'mgc_left_var': mgc_left_var,
            'mgc_right_mean': mgc_right_mean,
            'mgc_right_var': mgc_right_var,
        })

    return processed_fragments

# =================
# SCORING FUNCTIONS
# =================

def _best_vertical_shift_score(
    h1: int,
    h2: int,
    eval_overlap: Callable[[int, int, int], float],
    max_offset: int = 5,
) -> tuple[float, int]:
    """
    Evaluates `eval_overlap(start_left, start_right, overlap_len)` for every
    vertical offset `dy` in [-max_offset, +max_offset], where:
      - dy = +5: left strip is 5px higher than right strip
      - dy = -5: left strip is 5px lower than right strip
    Returns (best_score, best_dy).
    """
    best_score = float('inf')
    best_dy = 0

    for dy in sorted(range(-max_offset, max_offset + 1), key=abs):
        start_l = max(0, dy)
        start_r = max(0, -dy)
        overlap = min(h1 - start_l, h2 - start_r)
        if overlap <= 0:
            continue

        score = eval_overlap(start_l, start_r, overlap)
        if score < best_score:
            best_score = score
            best_dy = dy

    return best_score, best_dy

def score_compare_edge_pixels(
    left_frag: dict,
    right_frag: dict,
    blur_weight: float = 0.5,
    norm: str = "L1",
    max_vertical_offset: int = 5,
    return_offset: bool = False,
) -> float | tuple[float, int]:
    edge1 = left_frag['right_chain']
    edge2 = right_frag['left_chain']
    edge1_blurred = left_frag['right_chain_blurred']
    edge2_blurred = right_frag['left_chain_blurred']

    def eval_overlap(sl: int, sr: int, ov: int) -> float:
        e1 = edge1[sl:sl + ov]
        e2 = edge2[sr:sr + ov]
        eb1 = edge1_blurred[sl:sl + ov]
        eb2 = edge2_blurred[sr:sr + ov]
        if norm == "L2":
            unblurred = float(np.mean((e1 - e2) ** 2))
            blurred = float(np.mean((eb1 - eb2) ** 2))
        else:
            unblurred = float(np.mean(np.abs(e1 - e2)))
            blurred = float(np.mean(np.abs(eb1 - eb2)))
        return blur_weight * blurred + (1.0 - blur_weight) * unblurred

    best_score, best_dy = _best_vertical_shift_score(
        len(edge1), len(edge2), eval_overlap, max_offset=max_vertical_offset
    )
    return (best_score, best_dy) if return_offset else best_score


def score_linear_gradient_extrapolation(
    left_frag: dict,
    right_frag: dict,
    blur_weight: float = 0.5,
    norm: str = "L1",
    max_vertical_offset: int = 5,
    return_offset: bool = False,
) -> float | tuple[float, int]:
    pr = left_frag['pred_right_chain']
    ar = right_frag['left_chain']
    pl = right_frag['pred_left_chain']
    al = left_frag['right_chain']

    pr_b = left_frag['pred_right_chain_blurred']
    ar_b = right_frag['left_chain_blurred']
    pl_b = right_frag['pred_left_chain_blurred']
    al_b = left_frag['right_chain_blurred']

    def eval_overlap(sl: int, sr: int, ov: int) -> float:
        err = np.abs(pr[sl:sl + ov] - ar[sr:sr + ov]) + np.abs(pl[sr:sr + ov] - al[sl:sl + ov])
        err_b = np.abs(pr_b[sl:sl + ov] - ar_b[sr:sr + ov]) + np.abs(pl_b[sr:sr + ov] - al_b[sl:sl + ov])
        if norm == "L2":
            unblurred = float(np.mean(err ** 2))
            blurred = float(np.mean(err_b ** 2))
        else:
            unblurred = float(np.mean(err))
            blurred = float(np.mean(err_b))
        return blur_weight * blurred + (1.0 - blur_weight) * unblurred

    best_score, best_dy = _best_vertical_shift_score(
        len(al), len(ar), eval_overlap, max_offset=max_vertical_offset
    )
    return (best_score, best_dy) if return_offset else best_score


# 1D equivalent of Gallagher's dummy gradients to regularize completely flat margins
_MGC_DUMMY_GRADIENTS_1D = np.array([-1.0, 0.0, 1.0], dtype=np.float32)


def compute_border_gradient_stats(
    cropped_data: np.ndarray,
    edge: str = "right",
    num_cols: int = 4,
) -> tuple[float, float]:
    """
    Computes the scalar mean and variance of horizontal grayscale gradients
    near the specified border of a strip (1D MGC).
    """
    gray = cv2.cvtColor(cropped_data[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    cols_to_use = min(w, max(2, num_cols))

    if w < 2:
        grads = _MGC_DUMMY_GRADIENTS_1D
    else:
        if edge == "right":
            # Left-to-right gradients near the right border
            window = gray[:, -cols_to_use:]
            local_grads = window[:, 1:] - window[:, :-1]
        else:
            # Right-to-left gradients near the left border (outward toward the seam)
            window = gray[:, :cols_to_use]
            local_grads = window[:, :-1] - window[:, 1:]

        grads = np.concatenate([local_grads.ravel(), _MGC_DUMMY_GRADIENTS_1D])

    mean_grad = float(np.mean(grads))
    # ddof=1 for sample variance; small epsilon prevents division by zero
    var_grad = float(np.var(grads, ddof=1)) + 1e-6

    return mean_grad, var_grad


def score_mahalanobis_gradient_compatibility(
    left_frag: dict,
    right_frag: dict,
    max_vertical_offset: int = 5,
    return_offset: bool = False,
) -> float | tuple[float, int]:
    left_border = left_frag['right_chain']
    right_border = right_frag['left_chain']

    def eval_overlap(sl: int, sr: int, ov: int) -> float:
        lb = left_border[sl:sl + ov]
        rb = right_border[sr:sr + ov]
        seam_lr = rb - lb
        dist_lr = float(np.mean(((seam_lr - left_frag['mgc_right_mean']) ** 2) / left_frag['mgc_right_var']))
        seam_rl = lb - rb
        dist_rl = float(np.mean(((seam_rl - right_frag['mgc_left_mean']) ** 2) / right_frag['mgc_left_var']))
        return dist_lr + dist_rl

    best_score, best_dy = _best_vertical_shift_score(
        len(left_border), len(right_border), eval_overlap, max_offset=max_vertical_offset
    )
    return (best_score, best_dy) if return_offset else best_score

def normalize_scores_ratio(raw_matrix: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Applies symmetric Pomeranz (2011) ratio normalization to an (n, n)
    dissimilarity matrix (lower = better). Diagonal entries are ignored.
    Score for each left-right pairing is the mean of the ratio-normalized 
    scores for both of those pieces (ie. left against right + right against left). 
    """
    n = raw_matrix.shape[0]
    if n <= 2:
        # With 2 fragments there is no second-best candidate
        return raw_matrix.copy()

    work = raw_matrix.astype(np.float64, copy=True)
    np.fill_diagonal(work, np.inf)

    # Second-smallest dissimilarity for each row (left_frag -> right candidates)
    # and each column (left candidates -> right_frag)
    row_second_best = np.partition(work, 1, axis=1)[:, 1]
    col_second_best = np.partition(work, 1, axis=0)[1, :]

    # (D + eps) / (d2 + eps) maps ambiguous 0/0 ties to 1.0 instead of 0.0
    row_ratios = (work + eps) / (row_second_best[:, np.newaxis] + eps)
    col_ratios = (work + eps) / (col_second_best[np.newaxis, :] + eps)

    normalized = 0.5 * (row_ratios + col_ratios)
    np.fill_diagonal(normalized, 0.0)
    return normalized


# ====================================
# COMBINING PIECES INTO FINAL DOCUMENT
# ====================================

def combine_vertical_strips(
    strips_to_combine: list[dict],
    score_function: Callable[..., float | tuple[float, int]],
) -> tuple[np.ndarray, list[ImageFragment]]:
    """
    Combines vertical strips left-to-right on a transparent canvas, placing each
    strip at the vertical offset that minimized its seam score with its neighbor.
    """
    if not strips_to_combine:
        raise ValueError("strips_to_combine cannot be empty.")

    # Compute cumulative y-positions from pairwise best vertical offsets
    y_positions = [0]
    for prev_frag, curr_frag in zip(strips_to_combine, strips_to_combine[1:]):
        _, dy = score_function(prev_frag, curr_frag, return_offset=True)
        y_positions.append(y_positions[-1] + dy)

    # Shift all y-positions so the topmost strip starts at y = 0
    min_y = min(y_positions)
    y_positions = [y - min_y for y in y_positions]

    images = [s['cropped_data'] for s in strips_to_combine]
    total_w = sum(img.shape[1] for img in images)
    total_h = max(y + img.shape[0] for y, img in zip(y_positions, images))
    channels = images[0].shape[2]

    reconstructed_image = np.zeros((total_h, total_w, channels), dtype=images[0].dtype)
    reconstructed_fragments: list[ImageFragment] = []
    current_x = 0

    for img, y in zip(images, y_positions):
        h, w = img.shape[:2]
        reconstructed_image[y:y + h, current_x:current_x + w] = img
        reconstructed_fragments.append(
            ImageFragment(
                data=img,
                original_x=current_x,
                original_y=y,
                rotation=0.0,
            )
        )
        current_x += w

    return reconstructed_image, reconstructed_fragments

# ====================
# BEST-BUDDIES HELPERS
# ====================

def _build_blocks_and_scores(
    processed_fragments: list[dict],
    score_function: Callable[[dict, dict], float],
    blank_edge_protection: bool = True,
    variance_threshold: float = 10.0,
    ratio_normalization: bool = False,
) -> tuple[dict[int, dict], dict[tuple[int, int], float], int]:
    n = len(processed_fragments)
    blocks = {
        i: {**frag, 'strips': frag.get('strips', [frag])}
        for i, frag in enumerate(processed_fragments)
    }

    raw_matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                raw_matrix[i, j] = score_function(blocks[i], blocks[j])

    score_matrix = normalize_scores_ratio(raw_matrix) if ratio_normalization else raw_matrix

    scores: dict[tuple[int, int], float] = {}
    for i in range(n):
        right_blank = blank_edge_protection and is_blank_edge(blocks[i]['right_chain'], variance_threshold)
        for j in range(n):
            if i == j:
                continue
            left_blank = blank_edge_protection and is_blank_edge(blocks[j]['left_chain'], variance_threshold)
            scores[(i, j)] = float('inf') if (right_blank or left_blank) else float(score_matrix[i, j])

    return blocks, scores, n

def _hstack_pad_height(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    h = max(img1.shape[0], img2.shape[0])
    canvas = np.zeros((h, img1.shape[1] + img2.shape[1], img1.shape[2]), dtype=img1.dtype)
    canvas[:img1.shape[0], :img1.shape[1]] = img1
    canvas[:img2.shape[0], img1.shape[1]:] = img2
    return canvas

def _merge_block_pair(
    blocks: dict[int, dict],
    scores: dict[tuple[int, int], float],
    left_id: int,
    right_id: int,
    next_id: int,
) -> tuple[dict[tuple[int, int], float], int]:
    left_block = blocks.pop(left_id)
    right_block = blocks.pop(right_id)

    new_block = {
        'cropped_data': _hstack_pad_height(left_block['cropped_data'], right_block['cropped_data']),
        'strips': left_block['strips'] + right_block['strips'],
        'left_chain': left_block['left_chain'],
        'right_chain': right_block['right_chain'],
        'pred_left_chain': left_block['pred_left_chain'],
        'pred_right_chain': right_block['pred_right_chain'],
        'left_chain_blurred': left_block['left_chain_blurred'],
        'right_chain_blurred': right_block['right_chain_blurred'],
        'pred_left_chain_blurred': left_block['pred_left_chain_blurred'],
        'pred_right_chain_blurred': right_block['pred_right_chain_blurred'],
        'mgc_left_mean': left_block['mgc_left_mean'],
        'mgc_left_var': left_block['mgc_left_var'],
        'mgc_right_mean': right_block['mgc_right_mean'],
        'mgc_right_var': right_block['mgc_right_var'],
    }

    new_id = next_id
    for other_id in blocks.keys():
        scores[(new_id, other_id)] = scores[(right_id, other_id)]
        scores[(other_id, new_id)] = scores[(other_id, left_id)]

    scores = {
        pair: score
        for pair, score in scores.items()
        if pair[0] not in (left_id, right_id) and pair[1] not in (left_id, right_id)
    }
    blocks[new_id] = new_block
    return scores, next_id + 1


def _merge_best_buddies(
    blocks: dict[int, dict],
    scores: dict[tuple[int, int], float],
    next_id: int,
) -> tuple[dict[tuple[int, int], float], int]:
    """Iteratively merges mutual best-match pairs (lowest score first)."""
    while len(blocks) > 1:
        best_right: dict[int, tuple[int, float]] = {}
        best_left: dict[int, tuple[int, float]] = {}

        for (i, j), score in scores.items():
            if score == float('inf'):
                continue
            if i not in best_right or score < best_right[i][1]:
                best_right[i] = (j, score)
            if j not in best_left or score < best_left[j][1]:
                best_left[j] = (i, score)

        best_buddy_pair = None
        best_buddy_score = float('inf')

        for i, (j, score) in best_right.items():
            if j in best_left and best_left[j][0] == i and score < best_buddy_score:
                best_buddy_score = score
                best_buddy_pair = (i, j)

        if best_buddy_pair is None:
            break

        scores, next_id = _merge_block_pair(
            blocks, scores, best_buddy_pair[0], best_buddy_pair[1], next_id
        )

    return scores, next_id


# ====================================
# PIECE-MATCHING ALGORITHMS
# ====================================


def reconstruct_append_from_side(
    processed_fragments: list[dict],
    score_function: Callable[[dict, dict], float] = score_compare_edge_pixels,
    side: str = "auto",
) -> tuple[np.ndarray, list[ImageFragment]]:
    """
    Anchors from 'left', 'right', or 'auto' (picks the side with the strongest
    anchor margin, in case of a tie always chooses left) and greedily appends remaining pieces.
    """
    unmatched = list(processed_fragments)
    chosen_side = choose_best_anchor_side(unmatched) if side == "auto" else side

    assembled = extract_anchor_chain(unmatched, edge=chosen_side)

    while unmatched:
        best_match_score = float('inf')
        best_match_idx = 0

        for i, cand in enumerate(unmatched):
            if chosen_side == "left":
                score = score_function(assembled[-1], cand)
            else:
                score = score_function(cand, assembled[0])

            if score < best_match_score:
                best_match_score = score
                best_match_idx = i

        best_candidate = unmatched.pop(best_match_idx)
        if chosen_side == "left":
            assembled.append(best_candidate)
        else:
            assembled.insert(0, best_candidate)

    return combine_vertical_strips(_unpack_strips(assembled), score_function=score_function)


def reconstruct_append_from_both_sides(
    processed_fragments: list[dict],
    score_function: Callable[[dict, dict], float] = score_compare_edge_pixels,
    blank_edge_protection: bool = False,
    variance_threshold: float = 10.0,
) -> tuple[np.ndarray, list[ImageFragment]]:
    unmatched = list(processed_fragments)
    assembled_left, assembled_right = extract_both_side_anchors(unmatched)

    if not assembled_right:
        return combine_vertical_strips(_unpack_strips(assembled_left), score_function=score_function)

    while unmatched:
        best_key = (True, float('inf'))
        best_match_idx = 0
        attach_to_left = True

        left_frontier_blank = (
            blank_edge_protection
            and is_blank_edge(assembled_left[-1]['right_chain'], variance_threshold)
        )
        right_frontier_blank = (
            blank_edge_protection
            and is_blank_edge(assembled_right[0]['left_chain'], variance_threshold)
        )

        for i, cand in enumerate(unmatched):
            left_blank = left_frontier_blank or (
                blank_edge_protection
                and is_blank_edge(cand['left_chain'], variance_threshold)
            )
            right_blank = right_frontier_blank or (
                blank_edge_protection
                and is_blank_edge(cand['right_chain'], variance_threshold)
            )

            key_left = (left_blank, score_function(assembled_left[-1], cand))
            key_right = (right_blank, score_function(cand, assembled_right[0]))

            if key_left < key_right:
                curr_key, curr_attach_left = key_left, True
            else:
                curr_key, curr_attach_left = key_right, False

            if curr_key < best_key:
                best_key = curr_key
                best_match_idx = i
                attach_to_left = curr_attach_left

        best_candidate = unmatched.pop(best_match_idx)
        if attach_to_left:
            assembled_left.append(best_candidate)
        else:
            assembled_right.insert(0, best_candidate)

    return combine_vertical_strips(_unpack_strips(assembled_left + assembled_right), score_function=score_function)


def reconstruct_best_matches_recursively(
        processed_fragments: list[dict], 
        variance_threshold: float = 10.0,
        score_function: Callable[[dict, dict], float] = score_compare_edge_pixels,
        blank_edge_protection: bool = True,
        ratio_normalization: bool = False,
        use_best_buddies: bool = False,
    ) -> tuple[np.ndarray, list[ImageFragment]]:
    blocks, scores, next_id = _build_blocks_and_scores(
        processed_fragments,
        score_function=score_function,
        blank_edge_protection=blank_edge_protection,
        variance_threshold=variance_threshold,
        ratio_normalization=ratio_normalization,
    )

    # optional best buddies pass
    if use_best_buddies:
        scores, next_id = _merge_best_buddies(blocks, scores, next_id)

    # standard greedy merge on remaining blocks
    while len(blocks) > 1:
        best_pair = None
        best_score = float('inf')

        for pair, score in scores.items():
            if score < best_score:
                best_score = score
                best_pair = pair

        if best_pair is None:
            break

        scores, next_id = _merge_block_pair(
            blocks, scores, best_pair[0], best_pair[1], next_id
        )

    remaining_blocks = list(blocks.values())
    if len(remaining_blocks) == 1:
        return combine_vertical_strips(remaining_blocks[0]['strips'], score_function=score_function)
    else:
        # return reconstruct_append_from_left(remaining_blocks, score_function=score_function)
        return reconstruct_append_from_side(
            remaining_blocks, score_function=score_function, side="auto"
        )


def reconstruct_atsp_ortools(
    processed_fragments: list[dict],
    time_limit_seconds: int = 5,
    use_anchor: bool = False,
    score_function: Callable[[dict, dict], float] = score_compare_edge_pixels,
    blank_edge_protection: bool = False,
    variance_threshold: float = 10.0,
    ratio_normalization: bool = False,
    use_best_buddies: bool = False,
    stop_callback=None,
) -> tuple[np.ndarray, list[ImageFragment]]:
    """
    Reconstructs strips by solving an Asymmetric TSP with a dummy node
    using Google OR-Tools.
    """
    active_fragments = processed_fragments

    # optional hard pre-merging of mutual best buddies into super-strips
    if use_best_buddies and len(active_fragments) > 1:
        blocks, scores, next_id = _build_blocks_and_scores(
            active_fragments,
            score_function=score_function,
            blank_edge_protection=blank_edge_protection,
            variance_threshold=variance_threshold,
            ratio_normalization=ratio_normalization,
        )
        _merge_best_buddies(blocks, scores, next_id)
        active_fragments = list(blocks.values())
    
    n = len(active_fragments)
    if n == 1:
        strips = active_fragments[0].get('strips', [active_fragments[0]])
        return combine_vertical_strips(strips, score_function=score_function)

    # Node n is the dummy node representing the open ends of the image
    dummy_idx = n
    num_nodes = n + 1

    # compute raw pairwise dissimilarities
    raw_matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                raw_matrix[i, j] = score_function(active_fragments[i], active_fragments[j])

    # optional ratio normalization (scale by 1000 to preserve float precision in int64)
    raw_scores = normalize_scores_ratio(raw_matrix) if ratio_normalization else raw_matrix
    raw_scores = np.nan_to_num(raw_scores, nan=1e8, posinf=1e8, neginf=0.0)
    score_matrix = np.clip(raw_scores, 0.0, 1e8) * 1000.0  # caps entries at 1e11

    # build integer cost matrix for OR-Tools (OR-Tools requires int costs)
    cost_matrix = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    cost_matrix[:n, :n] = np.rint(score_matrix).astype(np.int64)
    np.fill_diagonal(cost_matrix, 0)

    if blank_edge_protection:
        right_blank = [is_blank_edge(f['right_chain'], variance_threshold) for f in active_fragments]
        left_blank = [is_blank_edge(f['left_chain'], variance_threshold) for f in active_fragments]
        blank_penalty = max(1, int(cost_matrix.max())) + 1

        for i in range(n):
            for j in range(n):
                if i != j and (right_blank[i] or left_blank[j]):
                    cost_matrix[i, j] += blank_penalty

    if use_anchor:
        # left_anchor_idx, _ = find_best_anchor_idx(active_fragments, edge="left")
        # big_cost = max(1, int(cost_matrix.max())) * n + 1
        # for j in range(n):
        #     if j != left_anchor_idx:
        #         cost_matrix[dummy_idx, j] = big_cost
        anchor_side = choose_best_anchor_side(active_fragments)
        anchor_idx, _, _, _ = find_best_anchor_idx(active_fragments, edge=anchor_side)
        big_cost = max(1, int(cost_matrix.max())) * n + 1
        for idx in range(n):
            if idx != anchor_idx:
                if anchor_side == "left":
                    cost_matrix[dummy_idx, idx] = big_cost
                else:
                    cost_matrix[idx, dummy_idx] = big_cost

    # Set up OR-Tools routing model (1 vehicle starting/ending at dummy_idx)
    manager = pywrapcp.RoutingIndexManager(num_nodes, 1, dummy_idx)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(cost_matrix[from_node, to_node])

    transit_cb = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.seconds = time_limit_seconds
    if stop_callback is not None:
        # the solver checks it during the search and ends with the best order found so far
        routing.AddSearchMonitor(routing.solver().CustomLimit(stop_callback))

    solution = routing.SolveWithParameters(search_params)
    if not solution and stop_callback is not None and stop_callback():
        return None, []
    if not solution:
        # Fallback if solver fails to find a solution within the time limit
        print("failed to find an ATSP solution within the time limit; using fallback instead")
        return reconstruct_best_matches_recursively(
            active_fragments.copy(),
            score_function=score_function,
            blank_edge_protection=blank_edge_protection,
            variance_threshold=variance_threshold,
            ratio_normalization=ratio_normalization,
            use_best_buddies=False,  # already pre-merged
        )

    # Extract strip order, unpacking any pre-merged super-strips
    order = []
    index = routing.Start(0)
    while not routing.IsEnd(index):
        node = manager.IndexToNode(index)
        if node != dummy_idx:
            order.append(node)
        index = solution.Value(routing.NextVar(index))

    strips_to_combine = []
    for i in order:
        block = active_fragments[i]
        if 'strips' in block:
            strips_to_combine.extend(block['strips'])
        else:
            strips_to_combine.append(block)
    
    return combine_vertical_strips(strips_to_combine, score_function=score_function)


# ====================================
# FULL PIPELINE ORCHESTRATION
# ====================================


def run_pairwise(
    fragments: list[ImageFragment],
    matching_algorithm: str = "greedy recursive",
    scoring_function: str = "compare edge pixels",
    use_anchor: bool = False,
    anchor: str = "single_side",
    blur_fraction: float = 0.5,
    scoring_norm: str = "L1",
    mgc_cols: int = 5,
    blank_edge_protection: bool = True,
    variance_threshold: float = 10.0,
    ratio_normalization: bool = False,
    use_best_buddies: bool = False,
    max_height_diff: int = 10,
    max_vertical_offset: int = 5,
    stop_callback=None,
):
    processed_fragments = process_fragments(
        fragments, mgc_cols=mgc_cols, max_height_diff=max_height_diff
    )
    if not processed_fragments:
        return None, []
    if stop_callback is not None and stop_callback():
        return None, []

    match matching_algorithm:
        case "atsp":
            reconstruction_function = partial(
                reconstruct_atsp_ortools,
                use_anchor=use_anchor,
                blank_edge_protection=blank_edge_protection,
                variance_threshold=variance_threshold,
                ratio_normalization=ratio_normalization,
                use_best_buddies=use_best_buddies,
                stop_callback=stop_callback,
            )
        case "greedy recursive":
            reconstruction_function = partial(
                reconstruct_best_matches_recursively,
                blank_edge_protection=blank_edge_protection,
                variance_threshold=variance_threshold,
                ratio_normalization=ratio_normalization,
                use_best_buddies=use_best_buddies
            )
        case "append to anchor":
            match anchor:
                case "single_side":
                    reconstruction_function = partial(
                        reconstruct_append_from_side, side="auto"
                    )
                case "both":
                    reconstruction_function = partial(
                        reconstruct_append_from_both_sides,
                        blank_edge_protection=blank_edge_protection,
                        variance_threshold=variance_threshold,
                    )
                case _:
                    print(f"Unknown anchor '{anchor}'. Defaulting to single side.")
                    reconstruction_function = partial(
                        reconstruct_append_from_side, side="auto"
                    )
        case _:
            print(f"Unknown matching algorithm '{matching_algorithm}'. Defaulting to greedy recursive.")
            reconstruction_function = partial(
                reconstruct_best_matches_recursively,
                blank_edge_protection=blank_edge_protection,
                variance_threshold=variance_threshold,
                ratio_normalization=ratio_normalization,
                use_best_buddies=use_best_buddies
            )

    match scoring_function:
        case "compare edge pixels":
            score_function = partial(
                score_compare_edge_pixels, blur_weight=blur_fraction, norm=scoring_norm, max_vertical_offset=max_vertical_offset
            )
        case "linear gradient extrapolation":
            score_function = partial(
                score_linear_gradient_extrapolation, blur_weight=blur_fraction, norm=scoring_norm, max_vertical_offset=max_vertical_offset
            )
        case "mahalanobis gradient compatibility":
            score_function = partial(score_mahalanobis_gradient_compatibility, max_vertical_offset=max_vertical_offset)
        case _:
            print(f"Unknown scoring function '{scoring_function}'. Defaulting to exact match.")
            score_function = partial(
                score_compare_edge_pixels, blur_weight=0.0, norm=scoring_norm, max_vertical_offset=max_vertical_offset
            )

    reconstructed_image, reconstructed_fragments = reconstruction_function(
        processed_fragments, score_function=score_function
    )

    oriented_document, was_rotated = orient_fragment(reconstructed_image)

    return oriented_document, reconstructed_fragments