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
from reconstruction_algorithms import emd_matching, run_evolution_cluster, run_pairwise
from src.processing import mask_generator, image_splitter
from utils import read_image

from scipy.optimize import linear_sum_assignment
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
from rapidfuzz.distance import Levenshtein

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
            "combined_score": float("inf"),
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
        "combined_score": total_combined / n,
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
            "combined_score": float("inf"),
        }

    rec_id_to_idx = {id(frag): idx for idx, frag in enumerate(reconstructed_fragments)}
    best_breakdown = {
        "loc_err_px": float("inf"),
        "rot_err_deg": float("inf"),
        "combined_score": float("inf"),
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
        if breakdown["combined_score"] < best_breakdown["combined_score"]:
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


def run_single_benchmark(
    image_path: Path,
    splitting_method: SplittingMethod,
    splitting_params: dict[str, Any],
    extraction_method: ExtractionMethod,
    reconstruct_name: str,
    reconstruct_fn: Callable[..., tuple[np.ndarray, list[ImageFragment]]],
    reconstruct_params: dict[str, Any] | None = None,
    edge_pixel_option: str = EdgePixelAttributionOption.DISAPPEAR.value,
    rotation_option: str = RotationOption.NO_ROTATION.value,
    seed: int = 42,
    w_loc: float = 1.0,
    w_rot: float = 2.0,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Runs a full cut -> scatter -> extract -> reconstruct benchmark and returns a flat metric row."""
    random.seed(seed)
    np.random.seed(seed)

    reconstruct_params = reconstruct_params or {}
    image = read_image(image_path)
    height, width = image.shape[:2]

    # Cut and scatter fragments
    result_mask = mask_generator.generate_mask(splitting_method, height, width, **splitting_params)
    original_fragments, pieces_on_background = image_splitter.fragment_image(
        image, result_mask, edge_pixel_option, rotation_option
    )

    # Extract fragments
    t_ext_start = time.perf_counter()
    extraction_mask, _ = get_fragment_contours(pieces_on_background, extraction_method)
    extracted_fragments = extract_fragments(pieces_on_background, extraction_mask)
    extract_time_s = time.perf_counter() - t_ext_start

    # Reconstruct document
    t_rec_start = time.perf_counter()
    reconstructed_image, reconstructed_fragments = reconstruct_fn(extracted_fragments, **reconstruct_params)
    reconstruct_time_s = time.perf_counter() - t_rec_start

    # Evaluate metrics
    # Cap location error at half the page diagonal (~maximum meaningful shift within a page)
    max_loc_err = 0.5 * math.hypot(width, height)
    pose_metrics = full_location_and_rotation(
        original_fragments,
        reconstructed_fragments,
        w_loc=w_loc,
        w_rot=w_rot,
        max_loc_error=max_loc_err,
    )
    ocr_metrics = ocr_edit_distance_metric(
        image,
        reconstructed_image,
        orig_cache_key=image_path,
    )

    n_orig = len(original_fragments)
    n_ext = len(extracted_fragments)
    frag_ratio = (n_ext / n_orig) if n_orig > 0 else 0.0

    row_dict = {
        "doc_id": image_path.stem,
        "seed": seed,
        "splitting": f"{splitting_method.value} ({_format_params(splitting_params)})",
        "rotation_opt": rotation_option,
        "extraction": extraction_method.value,
        "reconstruct": reconstruct_name,
        "rec_params": _format_params(reconstruct_params),
        "orig_frags": n_orig,
        "ext_frags": n_ext,
        "frag_ratio": round(frag_ratio, 3),
        "extract_time": round(extract_time_s, 2),
        "reconstruct_time": round(reconstruct_time_s, 2),
        "loc_err_px": round(pose_metrics["loc_err_px"], 2),
        "rot_err_deg": round(pose_metrics["rot_err_deg"], 2),
        "combined_score": round(pose_metrics["combined_score"], 2),
        "ocr_edit_dist": ocr_metrics["ocr_edit_dist"],
        "ocr_cer": round(ocr_metrics["ocr_cer"], 4),
    }

    ocr_debug = {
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
        f.write("=== ORIGINAL OCR TEXT ===\n")
        f.write(f"(length: {len(ocr_logs[0]['orig_text'])})\n")
        f.write(ocr_logs[0]["orig_text"] + "\n\n")

        for log in ocr_logs:
            f.write(
                f"=== {log['reconstruct']} | "
                f"edit_dist={log['ocr_edit_dist']} | cer={log['ocr_cer']} | "
                f"length={len(log['rec_text'])} ===\n"
            )
            f.write(log["rec_text"] + "\n\n")


def save_results_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Saves benchmark result rows to a CSV file (column names match dict keys)."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path.as_posix(), mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    # TODO: add more documents and scenarios
    doc_path = DATA_DIR / "full_docs" / "0000009966.tif"

    scenarios = [
        {
            "reconstruct_name": "Pairwise MGC+ATSP",
            "reconstruct_fn": run_pairwise,
            "reconstruct_params": {"matching_algorithm": "ortools", 
                                    "scoring_function": "mahalanobis gradient compatibility", 
                                    "use_anchor": False,
                                    "blank_edge_protection": True,
                                    "ratio_normalization": False,
                                    "use_best_buddies": False,}
        },
        {
            "reconstruct_name": "Pairwise compare_edge_pixels+greedy_recursive",
            "reconstruct_fn": run_pairwise,
            "reconstruct_params": {"matching_algorithm": "greedy recursive", 
                                    "scoring_function": "compare edge pixels", 
                                    "blur_fraction": 0.5,
                                    "scoring_norm": "L1",
                                    "blank_edge_protection": True,
                                    "ratio_normalization": False,
                                    "use_best_buddies": False,}
        },
        # {
        #     "reconstruct_name": "Partial EMD",
        #     "reconstruct_fn": emd_matching.run_emd,
        #     "reconstruct_params": {"cut_mode": "auto"},
        # },
        # {
        #     "reconstruct_name": "Evolutionary GA",
        #     "reconstruct_fn": run_evolution_cluster,
        #     "reconstruct_params": {"generations": 300, 
        #                            "pop_size": 150},
        # },
    ]

    results: list[dict[str, Any]] = []
    result_images = []
    ocr_logs: list[dict[str, Any]] = []
    for cfg in scenarios:
        row, result_image, ocr_debug = run_single_benchmark(
            image_path=doc_path,
            splitting_method=SplittingMethod.EVEN_VERTICAL,
            splitting_params={"strips_vertical_n": 10},
            extraction_method=ExtractionMethod.FLOOD_FILL,
            reconstruct_name=cfg["reconstruct_name"],
            reconstruct_fn=cfg["reconstruct_fn"],
            reconstruct_params=cfg["reconstruct_params"],
            edge_pixel_option=EdgePixelAttributionOption.DISAPPEAR.value,
            rotation_option=RotationOption.NO_ROTATION.value,
            seed=42,
        )
        results.append(row)
        ocr_logs.append(ocr_debug)

        label = f"Algorithm {cfg["reconstruct_name"]} | Score: {row["combined_score"]}"
        result_images.append((label, result_image))

    # Display images
    cv2.namedWindow("Test Viewer", cv2.WINDOW_NORMAL) 
    cv2.resizeWindow("Test Viewer", 800, 1000)
    
    for label, image in result_images:
        cv2.setWindowTitle("Test Viewer", label)
        cv2.imshow("Test Viewer", image)
        cv2.waitKey(0) # wait indefinitely for a keystroke
    
    cv2.destroyAllWindows() # close the window once a key is pressed

    print("\n" + format_results_table(results))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # save_ocr_debug(ocr_logs, RESULTS_DIR / f"ocr_debug_{timestamp}.txt")
    # save_results_csv(results, RESULTS_DIR / f"benchmark_results_{timestamp}.csv")