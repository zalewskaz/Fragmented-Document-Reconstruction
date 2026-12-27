import os

# Cap internal library threads BEFORE importing cv2/numpy/scipy/rapidocr/torch
# so multiple worker processes do not oversubscribe CPU cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from pathlib import Path
import sys
import inspect
import threading

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

for _path in (ROOT_DIR, ROOT_DIR / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
import multiprocessing as mp
import random
import re
import socket
import time
from typing import Any, Callable
import zlib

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
from reconstruction_algorithms.auto import Shape, _classify_rectangular_layout, get_shape
from src.processing import image_splitter, mask_generator
from src.reconstruction_algorithms.nn_models import default_device, load_edge_model
from src.ui.main_window import EDGE_WEIGHTS_PATH
from utils import read_image

from rapidfuzz.distance import Levenshtein
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from tqdm import tqdm

_OCR_ENGINE: RapidOCR | None = None
_ORIG_OCR_CACHE: dict[Path, str] = {}
_WORKER_EDGE_MODEL: Any | None = None
_WORKER_PROGRESS_QUEUE: Any | None = None


def _imread_unicode(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def _imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True


def _fragment_invariant_features(frag: ImageFragment) -> tuple[float, np.ndarray]:
    """Extracts translation- and rotation-invariant shape + ink descriptors from a BGRA fragment."""
    alpha = frag.data[:, :, 3]
    mask = (alpha > 127).astype(np.uint8)
    area = float(np.count_nonzero(mask))
    if area == 0:
        # Length matches concatenated vector below: 1 + 2 + 3 + 3 + 16 = 25
        return 0.0, np.zeros(25, dtype=np.float64)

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
            "loc_rot_error": float("inf"),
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
        "loc_rot_error": score,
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
            "loc_rot_error": float("inf"),
        }

    rec_id_to_idx = {id(frag): idx for idx, frag in enumerate(reconstructed_fragments)}
    best_breakdown = {
        "loc_err_px": float("inf"),
        "rot_err_deg": float("inf"),
        "loc_rot_error": float("inf"),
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
        if breakdown["loc_rot_error"] < best_breakdown["loc_rot_error"]:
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
                # Prevent ONNX Runtime from spawning extra threads inside each worker process
                "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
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
        "ocr_cer": cer,
        "orig_text": orig_text,
        "rec_text": rec_text,
    }


def _format_param_value(val: Any) -> str:
    if isinstance(val, (int, float, str, bool)) or val is None:
        return str(val)
    return type(val).__name__


def _format_params(params: dict[str, Any] | None) -> str:
    if not params:
        return "default"
    parts = []
    for k, v in sorted(params.items()):
        if k == "model" and v is not None and not isinstance(v, str):
            val_str = "__EDGE_MODEL__"
        else:
            val_str = _format_param_value(v)
        parts.append(f"{k}={val_str}")
    return ", ".join(parts)


def _to_project_rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _from_project_rel_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return ROOT_DIR / p


def _save_fragments_npz(fragments: list[ImageFragment], npz_path: Path) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "count": np.array(len(fragments), dtype=np.int32),
    }
    for idx, frag in enumerate(fragments):
        arrays[f"data_{idx}"] = frag.data
        arrays[f"x_{idx}"] = np.array(frag.original_x, dtype=np.int32)
        arrays[f"y_{idx}"] = np.array(frag.original_y, dtype=np.int32)
        arrays[f"rot_{idx}"] = np.array(frag.rotation, dtype=np.float64)
    np.savez_compressed(npz_path, **arrays)


def _load_fragments_npz(npz_path: Path) -> list[ImageFragment]:
    with np.load(npz_path, allow_pickle=False) as archive:
        count = int(archive["count"])
        fragments: list[ImageFragment] = []
        for idx in range(count):
            fragments.append(
                ImageFragment(
                    data=archive[f"data_{idx}"],
                    original_x=int(archive[f"x_{idx}"]),
                    original_y=int(archive[f"y_{idx}"]),
                    rotation=float(archive[f"rot_{idx}"]),
                )
            )
    return fragments


def _save_manifest_atomic(manifest_path: Path, entries: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with open(tmp_path, mode="w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())

    for attempt in range(5):
        try:
            os.replace(tmp_path, manifest_path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def _get_run_tag() -> str:
    host = re.sub(r"[^a-zA-Z0-9_-]", "_", socket.gethostname())
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{host}_{ts}_p{os.getpid()}"


def _load_all_manifests(manifests_dir: Path) -> list[dict[str, Any]]:
    if not manifests_dir.is_dir():
        return []
    merged: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for path in sorted(manifests_dir.glob("manifest_*.json")):
        with open(path, mode="r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            continue
        for entry in data:
            key = (
                entry["doc_id"],
                entry["split_method"],
                entry["split_params_str"],
                entry["rotation_opt"],
                entry["edge_pixel_opt"],
            )
            merged[key] = entry
    return list(merged.values())


def _load_all_csv_rows(runs_dir: Path) -> list[dict[str, str]]:
    if not runs_dir.is_dir():
        return []
    all_rows: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for path in sorted(runs_dir.glob("results_*.csv")):
        with open(path, mode="r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (
                    row["cut_id"],
                    row["reconstruct"],
                    row["rec_params"],
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_rows.append(row)
    return all_rows


def merge_all_results(runs_dir: Path, merged_csv_path: Path) -> list[dict[str, str]]:
    """Combines all per-machine/per-run CSV files from `runs_dir` into one deduplicated CSV."""
    rows = _load_all_csv_rows(runs_dir)
    if rows:
        save_results_csv(rows, merged_csv_path)
    return rows


def _append_csv_row(csv_path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.is_file() and csv_path.stat().st_size > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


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
    cut_id: str = ""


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


def load_prepared_case_from_manifest_entry(
    entry: dict[str, Any],
    extraction_method: ExtractionMethod = ExtractionMethod.FLOOD_FILL,
) -> PreparedBenchmarkCase:
    """Loads a pre-cut document from disk, extracts its fragments and detects their global shape."""
    image_path = _from_project_rel_path(entry["image_path"])
    cut_image_path = _from_project_rel_path(entry["cut_image_path"])
    gt_fragments_path = _from_project_rel_path(entry["gt_fragments_path"])

    image = read_image(image_path)
    pieces_on_background = _imread_unicode(cut_image_path, cv2.IMREAD_UNCHANGED)
    if pieces_on_background is None:
        raise FileNotFoundError(f"Cut document image missing: {cut_image_path}")

    original_fragments = _load_fragments_npz(gt_fragments_path)

    t_ext_start = time.perf_counter()
    extraction_mask, _ = get_fragment_contours(pieces_on_background, extraction_method)
    extracted_fragments = extract_fragments(pieces_on_background, extraction_mask)
    extract_time_s = time.perf_counter() - t_ext_start

    detected_shape = get_shape(extracted_fragments)

    return PreparedBenchmarkCase(
        image_path=image_path,
        image=image,
        splitting_method=SplittingMethod(entry["split_method"]),
        splitting_params=dict(entry["split_params"]),
        rotation_option=entry["rotation_opt"],
        extraction_method=extraction_method,
        seed=int(entry.get("seed", 42)),
        original_fragments=original_fragments,
        extracted_fragments=extracted_fragments,
        detected_shape=detected_shape,
        extract_time_s=extract_time_s,
        cut_id=entry["cut_id"],
    )


def evaluate_reconstruction(
    case: PreparedBenchmarkCase,
    reconstruct_name: str,
    reconstruct_fn: Callable[..., tuple[np.ndarray, list[ImageFragment]]],
    reconstruct_params: dict[str, Any] | None = None,
    w_loc: float = 1.0,
    w_rot: float = 2.0,
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Runs a single reconstruction algorithm on a prepared case and computes metrics."""
    random.seed(case.seed)
    np.random.seed(case.seed)

    reconstruct_params = reconstruct_params or {}
    call_params = dict(reconstruct_params)
    if progress_callback is not None:
        sig = inspect.signature(reconstruct_fn)
        if "progress_callback" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            call_params["progress_callback"] = progress_callback
    
    height, width = case.image.shape[:2]

    t_rec_start = time.perf_counter()
    reconstructed_image, reconstructed_fragments = reconstruct_fn(
        list(case.extracted_fragments), **call_params
    )
    reconstruct_time_s = time.perf_counter() - t_rec_start

    if progress_callback is not None:
        progress_callback(1.0, "Scoring & OCR...")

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

    features = {
        k: (round(v, 4) if isinstance(v, float) else v)
        for k, v in get_features(case).items()
        if k not in {"n_frag", "shape"}
    }

    row_dict = {
        "cut_id": case.cut_id,
        "doc_id": case.image_path.stem,
        "detected_shape": case.detected_shape.value,
        "reconstruct": reconstruct_name,
        "rec_params": _format_params(reconstruct_params),
        "ext_frags": n_ext,
        "extract_time": round(case.extract_time_s, 2),
        "reconstruct_time": round(reconstruct_time_s, 2),
        "loc_err_px": round(pose_metrics["loc_err_px"], 2),
        "rot_err_deg": round(pose_metrics["rot_err_deg"], 2),
        "loc_rot_error": round(pose_metrics["loc_rot_error"], 2),
        "ocr_cer": round(ocr_metrics["ocr_cer"], 4),
        **features,
    }

    ocr_debug = {
        "doc_id": case.image_path.stem,
        "split_method": case.splitting_method.value,
        "detected_shape": case.detected_shape.value,
        "reconstruct": reconstruct_name,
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
                f"{log['reconstruct']} | cer={log['ocr_cer']} ===\n"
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
        f"Cut: {row.get('cut_id', row['doc_id'])} ({row['detected_shape']}) | "
        f"Method: {row['reconstruct']}"
    )
    line_2 = (
        f"Loc err: {row['loc_err_px']} px | Rot err: {row['rot_err_deg']} deg | "
        f"Error: {row['loc_rot_error']} | Time: {row['reconstruct_time']}s"
    )
    line_3 = f"OCR CER: {row['ocr_cer']}"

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


def _sample_strips_scenario(rng: random.Random) -> dict[str, Any]:
    method = rng.choice([
        SplittingMethod.EVEN_VERTICAL,
        SplittingMethod.EVEN_HORIZONTAL,
        SplittingMethod.RANDOM_VERTICAL,
        SplittingMethod.RANDOM_HORIZONTAL,
    ])
    # Sidebar range: 2..40 (capped at 30 to avoid sub-10px strips on narrow pages)
    n_strips = rng.randint(2, 30)
    if method in (SplittingMethod.EVEN_VERTICAL, SplittingMethod.RANDOM_VERTICAL):
        params = {"strips_vertical_n": n_strips}
    else:
        params = {"strips_horizontal_n": n_strips}

    return {
        "splitting_method": method,
        "splitting_params": params,
        "rotation_option": rng.choice([opt.value for opt in RotationOption]),
    }


def _sample_rectangles_scenario(rng: random.Random) -> dict[str, Any]:
    method = rng.choice([
        SplittingMethod.EVEN_RECTANGLES,
        SplittingMethod.RANDOM_RECTANGLES,
        SplittingMethod.SEGMENTED_STRIPS,
    ])
    # Sidebar range: 2..40 (capped at 2..7 so grid size stays within 4..49 pieces)
    v_n = rng.randint(2, 7)
    h_n = rng.randint(2, 7)

    if method == SplittingMethod.SEGMENTED_STRIPS:
        params: dict[str, Any] = {
            "strips_vertical_n": v_n,
            "strips_horizontal_n": h_n,
            "even_width": rng.choice([True, False]),
            "equal_segments": rng.choice([True, False]),
        }
    else:
        params = {
            "strips_vertical_n": v_n,
            "strips_horizontal_n": h_n,
        }

    return {
        "splitting_method": method,
        "splitting_params": params,
        "rotation_option": rng.choice([opt.value for opt in RotationOption]),
    }


def _sample_polygons_scenario(rng: random.Random) -> dict[str, Any]:
    method = rng.choice([
        SplittingMethod.STRAIGHT_POLYGONS,
        SplittingMethod.POLYLINE_POLYGONS,
        SplittingMethod.VORONOI_POLYGONS,
    ])

    if method == SplittingMethod.STRAIGHT_POLYGONS:
        # Sidebar range: lines_n in 2..100, hierarchical in {False, True}
        hierarchical = rng.choice([False, True])
        lines_n = rng.randint(2, 6) if hierarchical else rng.randint(2, 14)
        params: dict[str, Any] = {
            "lines_n": lines_n,
            "hierarchical": hierarchical,
        }
    elif method == SplittingMethod.POLYLINE_POLYGONS:
        # Sidebar range: lines_n in 2..10, points_k in 0..5
        params = {
            "lines_n": rng.randint(2, 7),
            "points_k": rng.randint(1, 4),
        }
    else:  # SplittingMethod.VORONOI_POLYGONS
        # Sidebar range: points_n in 2..150
        params = {
            "points_n": rng.randint(3, 25),
        }

    return {
        "splitting_method": method,
        "splitting_params": params,
        "rotation_option": rng.choice([opt.value for opt in RotationOption]),
    }


def _sample_curves_scenario(rng: random.Random) -> dict[str, Any]:
    # Sidebar range: lines_n in 1..15, points_k in 1..5
    params = {
        "lines_n": rng.randint(2, 6),
        "points_k": rng.randint(1, 4),
    }
    return {
        "splitting_method": SplittingMethod.BEZIER_CURVES,
        "splitting_params": params,
        "rotation_option": rng.choice([opt.value for opt in RotationOption]),
    }


def create_splitting_scenarios(
    per_group: int = 3,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """
    Generates `per_group` distinct random splitting scenarios for each of the 4 shape groups:
    strips, rectangles, polygons, and curved shapes.
    """
    rng = random.Random(seed)
    samplers = [
        _sample_strips_scenario,
        _sample_rectangles_scenario,
        _sample_polygons_scenario,
        _sample_curves_scenario,
    ]

    scenarios: list[dict[str, Any]] = []
    for sampler in samplers:
        group_scenarios: list[dict[str, Any]] = []
        seen_keys: set[tuple[Any, ...]] = set()

        for _ in range(per_group * 15):
            if len(group_scenarios) >= per_group:
                break
            candidate = sampler(rng)
            key = (
                candidate["splitting_method"],
                tuple(sorted(candidate["splitting_params"].items())),
                candidate["rotation_option"],
            )
            if key not in seen_keys:
                seen_keys.add(key)
                group_scenarios.append(candidate)

        scenarios.extend(group_scenarios)

    return scenarios


def generate_cut_cases(
    doc_paths: list[Path],
    manifests_dir: Path,
    cuts_dir: Path,
    splitting_scenarios: list[dict[str, Any]] | None = None,
    scenarios_per_group: int = 3,
    same_scenarios_for_all_docs: bool = False,
    edge_pixel_option: str = EdgePixelAttributionOption.NON_RANDOM_ATTRIBUTION.value,
    base_seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Phase 1: Cuts documents and saves each session's manifest to `manifests/manifest_<host>_<timestamp>.json`
    so parallel runs across multiple machines never cause Git merge conflicts.
    """
    cuts_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    all_entries = _load_all_manifests(manifests_dir)
    existing_by_key: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for entry in all_entries:
        cut_img = _from_project_rel_path(entry["cut_image_path"])
        gt_npz = _from_project_rel_path(entry["gt_fragments_path"])
        if cut_img.is_file() and gt_npz.is_file():
            key = (
                entry["doc_id"],
                entry["split_method"],
                entry["split_params_str"],
                entry["rotation_opt"],
                entry["edge_pixel_opt"],
            )
            existing_by_key[key] = entry

    session_manifest_path = manifests_dir / f"manifest_{_get_run_tag()}.json"
    session_entries: list[dict[str, Any]] = []

    shared_scenarios = (
        splitting_scenarios
        if splitting_scenarios is not None
        else (create_splitting_scenarios(per_group=scenarios_per_group, seed=base_seed) if same_scenarios_for_all_docs else None)
    )

    newly_created = 0
    skipped = 0

    try:
        for doc_path in doc_paths:
            doc_id = doc_path.stem
            if shared_scenarios is not None:
                doc_scenarios = shared_scenarios
            else:
                doc_seed = base_seed + (zlib.crc32(doc_id.encode("utf-8")) & 0xFFFFFFFF)
                doc_scenarios = create_splitting_scenarios(per_group=scenarios_per_group, seed=doc_seed)

            image: np.ndarray | None = None

            for split_cfg in doc_scenarios:
                method: SplittingMethod = split_cfg["splitting_method"]
                params: dict[str, Any] = dict(split_cfg.get("splitting_params", {}))
                rot_opt: str = split_cfg["rotation_option"]
                params_str = _format_params(params)

                cut_key = (doc_id, method.value, params_str, rot_opt, edge_pixel_option)
                if cut_key in existing_by_key:
                    skipped += 1
                    continue

                if image is None:
                    image = read_image(doc_path)
                height, width = image.shape[:2]

                random.seed(base_seed)
                np.random.seed(base_seed)

                result_mask = mask_generator.generate_mask(method, height, width, **params)
                original_fragments, pieces_on_background = image_splitter.fragment_image(
                    image, result_mask, edge_pixel_option, rot_opt
                )

                sig = f"{doc_id}|{method.name}|{params_str}|{rot_opt}|{edge_pixel_option}|{base_seed}"
                short_hash = f"{zlib.crc32(sig.encode('utf-8')) & 0xFFFFFFFF:08x}"
                cut_id = f"{doc_id}__{method.name}__{short_hash}"

                cut_image_path = cuts_dir / f"{cut_id}.png"
                gt_fragments_path = cuts_dir / f"{cut_id}_gt.npz"

                if not _imwrite_unicode(cut_image_path, pieces_on_background):
                    raise IOError(f"Failed to write cut image: {cut_image_path}")
                _save_fragments_npz(original_fragments, gt_fragments_path)

                new_entry = {
                    "cut_id": cut_id,
                    "doc_id": doc_id,
                    "image_path": _to_project_rel_path(doc_path),
                    "cut_image_path": _to_project_rel_path(cut_image_path),
                    "gt_fragments_path": _to_project_rel_path(gt_fragments_path),
                    "split_method": method.value,
                    "split_method_name": method.name,
                    "split_params": params,
                    "split_params_str": params_str,
                    "rotation_opt": rot_opt,
                    "edge_pixel_opt": edge_pixel_option,
                    "seed": base_seed,
                    "n_orig_frags": len(original_fragments),
                }

                session_entries.append(new_entry)
                existing_by_key[cut_key] = new_entry
                _save_manifest_atomic(session_manifest_path, session_entries)

                newly_created += 1
                print(f"[CUT] Saved {cut_id} (new={newly_created}, skipped={skipped})")

    except KeyboardInterrupt:
        print(f"\n[CUT INTERRUPTED] Saved {newly_created} new cuts in {session_manifest_path.name}.")

    total = len(existing_by_key)
    print(f"[CUT SUMMARY] New: {newly_created}, skipped: {skipped}, total across all manifests: {total}")
    return list(existing_by_key.values())


RECONSTRUCT_FN_MAP: dict[str, Callable[..., tuple[np.ndarray, list[ImageFragment]]]] = {
    "run_pairwise": run_pairwise,
    "run_rectangles": run_rectangles,
    "run_emd": run_emd,
    "run_evolution_cluster": run_evolution_cluster,
}


def _load_default_edge_model() -> Any:
    device = default_device()
    if not EDGE_WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"The weights of the network are missing: {EDGE_WEIGHTS_PATH}")
    return load_edge_model(EDGE_WEIGHTS_PATH, device)


def _worker_init(
    needs_edge_model: bool,
    slot_queue: Any | None = None,
    progress_queue: Any | None = None,
) -> None:
    """Initializes each worker process with single-threaded libraries, a fixed slot, and optional edge model."""
    global _WORKER_EDGE_MODEL, _WORKER_PROGRESS_QUEUE
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except ImportError:
        pass

    if slot_queue is not None:
        os.environ["WORKER_SLOT"] = str(slot_queue.get())
    if progress_queue is not None:
        _WORKER_PROGRESS_QUEUE = progress_queue
        # Prevent stray worker tqdm bars from colliding with the main process display
        os.environ["TQDM_DISABLE"] = "1"

    if needs_edge_model:
        _WORKER_EDGE_MODEL = _load_default_edge_model()


def _run_benchmark_task(task: dict[str, Any]) -> dict[str, Any]:
    """Executes one (cut, reconstruction algorithm) pair inside a worker process."""
    entry = task["entry"]
    rec_name = task["reconstruct_name"]
    fn_name = task["fn_name"]
    params = dict(task["reconstruct_params"])
    supported_shapes = task["supported_shapes"]

    if params.get("model") == "__EDGE_MODEL__":
        params["model"] = _WORKER_EDGE_MODEL

    slot = int(os.environ.get("WORKER_SLOT", "0"))
    cut_hash = entry["cut_id"].rsplit("__", 1)[-1]  # e.g. "a3f91c02"
    split_name = entry.get("split_method_name", entry["split_method"])
    label = f"W{slot:02d} {entry['doc_id'][:10]} {split_name[:12]} #{cut_hash[:6]} | {rec_name}"
    
    PROGRESS_STEP_PCT = 0.1
    step_tenths = max(1, round(PROGRESS_STEP_PCT * 10))
    last_tenths = 0
    last_msg = ""

    def _emit(event: str, frac: float = 0.0, msg: str = "") -> None:
        if _WORKER_PROGRESS_QUEUE is not None and slot > 0:
            try:
                _WORKER_PROGRESS_QUEUE.put((event, slot, label, frac, msg))
            except Exception:
                pass

    def _progress_cb(frac: float, msg: str = "") -> None:
        nonlocal last_tenths, last_msg
        raw_tenths = min(1000, max(0, round(float(frac) * 1000)))
        tenths = 1000 if raw_tenths == 1000 else (raw_tenths // step_tenths) * step_tenths
        if tenths >= last_tenths + step_tenths or (
            tenths == 1000 and (last_tenths < 1000 or msg != last_msg)
        ):
            last_tenths = tenths
            last_msg = msg
            _emit("update", tenths / 1000.0, msg)

    _emit("start", 0.0, "Loading fragments...")

    try:
        case = load_prepared_case_from_manifest_entry(
            entry, extraction_method=task["extraction_method"]
        )
        if case.detected_shape not in supported_shapes:
            return {"status": "unsupported", "run_key": task["run_key"]}

        _emit("update", 0.0, "Running...")
        row, result_image, _ = evaluate_reconstruction(
            case=case,
            reconstruct_name=rec_name,
            reconstruct_fn=RECONSTRUCT_FN_MAP[fn_name],
            reconstruct_params=params,
            progress_callback=_progress_cb if _WORKER_PROGRESS_QUEUE is not None else None,
        )

        # Optional: uncomment to save reconstructed images directly from workers
        # safe_rec = rec_name.replace(" ", "_").replace("+", "_")
        # cut_id = entry.get("cut_id", f"{entry['doc_id']}__{case.splitting_method.name}")
        # _imwrite_unicode(task["images_out_dir"] / f"{cut_id}__{safe_rec}.png", result_image)

        preview = None
        if task["collect_previews"]:
            title = f"{entry['doc_id']} | {case.splitting_method.value} | {rec_name}"
            preview = (title, render_benchmark_preview(result_image, row))

        return {
            "status": "ok",
            "run_key": task["run_key"],
            "entry": entry,
            "rec_name": rec_name,
            "row": row,
            "preview": preview,
        }
    except Exception as exc:
        return {
            "status": "error",
            "run_key": task["run_key"],
            "entry": entry,
            "rec_name": rec_name,
            "error": str(exc),
        }
    finally:
        _emit("idle", 0.0, "")

BAR_DESC_WIDTH = 52
BAR_POSTFIX_WIDTH = 24
BAR_TOTAL_WIDTH = 112

def _progress_listener(
    progress_queue: Any,
    worker_bars: dict[int, tqdm],
    render_lock: threading.Lock,
) -> None:
    """Consumes worker progress events and updates the fixed per-worker tqdm rows."""
    while True:
        item = progress_queue.get()
        if item is None:
            break
        event, slot, label, frac, msg = item
        bar = worker_bars.get(slot)
        if bar is None:
            continue
        with render_lock:
            if event == "start":
                bar.reset(total=100)
                bar.set_description_str(label[:BAR_DESC_WIDTH].ljust(BAR_DESC_WIDTH), refresh=False)
                bar.set_postfix_str(msg[:BAR_POSTFIX_WIDTH], refresh=False)
                bar.n = 0
            elif event == "update":
                bar.set_postfix_str(msg[:BAR_POSTFIX_WIDTH], refresh=False)
                bar.n = min(100.0, max(0.0, round(float(frac) * 100.0, 1)))
            elif event == "idle":
                bar.reset(total=100)
                bar.set_description_str(f"W{slot:02d} idle".ljust(BAR_DESC_WIDTH), refresh=False)
                bar.set_postfix_str("", refresh=False)
                bar.n = 0
            bar.refresh()


def run_reconstruction_benchmark(
    manifests_dir: Path,
    reconstruct_scenarios: list[dict[str, Any]],
    runs_dir: Path,
    images_out_dir: Path,
    doc_paths: list[Path] | None = None,
    extraction_method: ExtractionMethod = ExtractionMethod.FLOOD_FILL,
    collect_previews: bool = False,
    max_workers: int = 1,
) -> tuple[list[dict[str, Any]], list[tuple[str, np.ndarray]]]:
    """
    Phase 2: Loads all manifests from `manifests_dir`, skips combinations already present in ANY
    `runs/results_*.csv` file, and writes new results to `runs/results_<host>_<timestamp>_p<pid>.csv`.
    When `max_workers > 1`, executes pending (cut, algorithm) tasks in parallel using separate
    processes, pinning each worker's tqdm bar to its own row while keeping all CSV writes in the
    main process.
    """
    manifest_entries = _load_all_manifests(manifests_dir)
    if not manifest_entries:
        print(f"[RECONSTRUCT] No manifest entries found in {manifests_dir}")
        return [], []

    allowed_doc_ids = {p.stem for p in doc_paths} if doc_paths is not None else None
    if allowed_doc_ids is not None:
        manifest_entries = [e for e in manifest_entries if e["doc_id"] in allowed_doc_ids]

    existing_rows = _load_all_csv_rows(runs_dir)
    completed_keys: set[tuple[str, str, str]] = {
        (
            r["cut_id"],
            r["reconstruct"],
            r["rec_params"],
        )
        for r in existing_rows
    }

    runs_dir.mkdir(parents=True, exist_ok=True)
    images_out_dir.mkdir(parents=True, exist_ok=True)
    session_csv_path = runs_dir / f"results_{_get_run_tag()}.csv"
    csv_fieldnames: list[str] | None = None

    all_rows: list[dict[str, Any]] = list(existing_rows)
    result_previews: list[tuple[str, np.ndarray]] = []

    newly_evaluated = 0
    skipped = 0
    unsupported = 0
    total = len(manifest_entries) * len(reconstruct_scenarios)
    done = 0

    if total == 0:
        print("[RECONSTRUCT] No matching manifest entries or scenarios to evaluate.")
        return all_rows, result_previews

    fn_to_name = {fn: name for name, fn in RECONSTRUCT_FN_MAP.items()}
    tasks: list[dict[str, Any]] = []
    needs_edge_model = False

    for entry in manifest_entries:
        cut_id = entry["cut_id"]
        for rec_cfg in reconstruct_scenarios:
            rec_name = rec_cfg["reconstruct_name"]
            rec_params = dict(rec_cfg.get("reconstruct_params") or {})
            rec_params_str = _format_params(rec_params)
            run_key = (cut_id, rec_name, rec_params_str)

            if run_key in completed_keys:
                skipped += 1
                done += 1
                continue

            model_val = rec_params.get("model")
            if model_val == "__EDGE_MODEL__":
                needs_edge_model = True
            elif model_val is not None and max_workers > 1:
                raise ValueError(
                    "Pass load_model=False to load_reconstruct_scenarios() when running with "
                    "max_workers > 1 so each worker loads the edge model instead of pickling it."
                )

            tasks.append({
                "entry": entry,
                "reconstruct_name": rec_name,
                "fn_name": fn_to_name[rec_cfg["reconstruct_fn"]],
                "reconstruct_params": rec_params,
                "supported_shapes": rec_cfg["supported_shapes"],
                "extraction_method": extraction_method,
                "collect_previews": collect_previews,
                "images_out_dir": images_out_dir,
                "run_key": run_key,
            })

    def _record_result(
            res: dict[str, Any],
            log_fn: Callable[[str], None] = print,
            ) -> None:
        nonlocal csv_fieldnames, newly_evaluated, unsupported
        if res["status"] == "unsupported":
            unsupported += 1
            e = res["entry"]
            log_fn(
                f"  [UNSUPPORTED] {e['doc_id']} | {res['rec_name']}"
            )
            return
        if res["status"] == "error":
            e = res["entry"]
            log_fn(
                f"  [ERROR] {e['doc_id']} | {e['split_method']} | {res['rec_name']}: {res['error']}"
            )
            return

        row = res["row"]
        if csv_fieldnames is None:
            csv_fieldnames = list(row.keys())

        _append_csv_row(session_csv_path, row, csv_fieldnames)
        completed_keys.add(res["run_key"])
        all_rows.append(row)
        if res["preview"] is not None:
            result_previews.append(res["preview"])

        newly_evaluated += 1
        e = res["entry"]
        log_fn(
            f"[RECONSTRUCT] {e['doc_id']} | {e['split_method']} | {res['rec_name']} "
            f"-> loc_rot_error={row['loc_rot_error']}, cer={row['ocr_cer']} "
            f"(new={newly_evaluated}, skipped={skipped}, unsupported={unsupported}) "
            f"[{done}/{total} | {done / total * 100:.1f}% | {total - done} to go]"
        )

    if not tasks:
        print(
            f"[RECONSTRUCT SUMMARY] New: 0, skipped: {skipped}, "
            f"total across all runs: {len(all_rows)}"
        )
        return all_rows, result_previews

    if max_workers <= 1:
        # Sequential execution (best for exact, uncontended reconstruct_time measurements)
        _worker_init(needs_edge_model)
        try:
            for task in tasks:
                done += 1
                _record_result(_run_benchmark_task(task))
        except KeyboardInterrupt:
            print(
                f"\n[RECONSTRUCT INTERRUPTED] Saved {newly_evaluated} new results "
                f"({unsupported} unsupported) to {session_csv_path.name} "
                f"(total across all runs: {len(all_rows)})."
            )
    else:
        if os.name == "nt":
            os.system("")  # Enable ANSI cursor positioning in Windows cmd/PowerShell

        actual_workers = min(max_workers, len(tasks))
        print(
            f"[RECONSTRUCT] Starting {len(tasks)} pending tasks across "
            f"{actual_workers} worker processes..."
        )

        render_lock = threading.Lock()

        def _locked_log(msg: str) -> None:
            with render_lock:
                tqdm.write(msg)

        with mp.Manager() as manager:
            slot_queue = manager.Queue()
            progress_queue = manager.Queue()
            for slot in range(1, actual_workers + 1):
                slot_queue.put(slot)

            overall_bar = tqdm(
                total=total,
                initial=done,
                position=0,
                desc="Overall".ljust(BAR_DESC_WIDTH),
                leave=True,
                ncols=BAR_TOTAL_WIDTH,
            )
            worker_bars = {
                slot: tqdm(
                    total=100,
                    position=slot,
                    desc=f"W{slot:02d} idle".ljust(BAR_DESC_WIDTH),
                    leave=True,
                    ncols=BAR_TOTAL_WIDTH,
                    bar_format="{desc} |{bar:15}| {percentage:5.1f}% [{elapsed}]{postfix}",
                )
                for slot in range(1, actual_workers + 1)
            }

            listener = threading.Thread(
                target=_progress_listener,
                args=(progress_queue, worker_bars, render_lock),
                daemon=True,
            )
            listener.start()

            executor = ProcessPoolExecutor(
                max_workers=actual_workers,
                initializer=_worker_init,
                initargs=(needs_edge_model, slot_queue, progress_queue),
            )
            completed_normally = False
            try:
                futures = [executor.submit(_run_benchmark_task, t) for t in tasks]
                for future in as_completed(futures):
                    done += 1
                    res = future.result()
                    _record_result(res, log_fn=_locked_log)
                    with render_lock:
                        overall_bar.set_postfix_str(
                            f"new={newly_evaluated}, unsup={unsupported}",
                            refresh=False,
                        )
                        overall_bar.update(1)
                completed_normally = True
            except KeyboardInterrupt:
                _locked_log(
                    f"\n[RECONSTRUCT INTERRUPTED] Saved {newly_evaluated} new results "
                    f"({unsupported} unsupported) to {session_csv_path.name} "
                    f"(total across all runs: {len(all_rows)})."
                )
            finally:
                if completed_normally:
                    executor.shutdown(wait=True)
                else:
                    _terminate_executor(executor)
                try:
                    progress_queue.put(None, timeout=1.0)
                except Exception:
                    pass
                listener.join(timeout=2.0)
                with render_lock:
                    for bar in worker_bars.values():
                        bar.close()
                    overall_bar.close()

    print(
        f"[RECONSTRUCT SUMMARY] New: {newly_evaluated}, skipped: {skipped}, "
        f"unsupported: {unsupported}, total across all runs: {len(all_rows)}"
    )
    return all_rows, result_previews


def _terminate_executor(executor: ProcessPoolExecutor, timeout: float = 2.0) -> None:
    procs = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    deadline = time.monotonic() + timeout
    for proc in procs:
        if proc.is_alive():
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
        if proc.is_alive():
            proc.kill()


def load_reconstruct_scenarios(
    scenarios_json_path: Path,
    edge_model: Any | None = None,
    include_disabled: bool = False,
    load_model: bool = True,
) -> list[dict[str, Any]]:
    """Loads reconstruction scenarios from JSON and resolves function names, Shape enums, and model weights."""
    with open(scenarios_json_path, mode="r", encoding="utf-8") as f:
        raw_scenarios = json.load(f)

    all_shapes = {Shape.STRIPS, Shape.GRID, Shape.SEGMENTS, Shape.RECTANGLES, Shape.POLYGONS, Shape.CURVES}
    loaded: list[dict[str, Any]] = []

    for item in raw_scenarios:
        if not include_disabled and not item.get("enabled", True):
            continue

        fn_name = item["reconstruct_fn"]
        if fn_name not in RECONSTRUCT_FN_MAP:
            raise ValueError(f"Unknown reconstruct_fn '{fn_name}' in {scenarios_json_path}")

        raw_shapes = item.get("supported_shapes", "ALL")
        if raw_shapes == "ALL":
            supported_shapes = set(all_shapes)
        else:
            supported_shapes = {
                Shape[s.upper()] if s.upper() in Shape.__members__ else Shape(s)
                for s in raw_shapes
            }

        params = dict(item.get("reconstruct_params", {}))
        if params.get("model") == "__EDGE_MODEL__" and load_model:
            if edge_model is None:
                edge_model = _load_default_edge_model()
            params["model"] = edge_model

        loaded.append({
            "reconstruct_name": item["reconstruct_name"],
            "supported_shapes": supported_shapes,
            "reconstruct_fn": RECONSTRUCT_FN_MAP[fn_name],
            "reconstruct_params": params,
        })

    return loaded


if __name__ == "__main__":
    bench_type = "LONG"  # "LONG"

    # Change into test images
    docs_dir = DATA_DIR / "full_docs"
    doc_paths = sorted(
        p for p in docs_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png"}
    )[:10]

    benchmark_dir = RESULTS_DIR / f"benchmark_{bench_type.lower()}"
    manifests_dir = benchmark_dir / "manifests"
    cuts_dir = benchmark_dir / "cuts"
    runs_dir = benchmark_dir / "runs"
    images_out_dir = benchmark_dir / "images"

    ALL_SHAPES = {Shape.STRIPS, Shape.GRID, Shape.SEGMENTS, Shape.RECTANGLES, Shape.POLYGONS, Shape.CURVES}

    SHOW_PREVIEW = False

    MAX_WORKERS = max(1, os.cpu_count() - 3)

    # splitting_scenarios = [
    #     {
    #         "splitting_method": SplittingMethod.RANDOM_VERTICAL,
    #         "splitting_params": {"strips_vertical_n": 8},
    #         "rotation_option": RotationOption.NO_ROTATION.value,
    #     },
    #     {
    #         "splitting_method": SplittingMethod.RANDOM_RECTANGLES,
    #         "splitting_params": {"strips_vertical_n": 2, "strips_horizontal_n": 3},
    #         "rotation_option": RotationOption.ROTATION_RANDOM.value,
    #     },
    #     {
    #         "splitting_method": SplittingMethod.SEGMENTED_STRIPS,
    #         "splitting_params": {"strips_vertical_n": 4, "strips_horizontal_n": 4,
    #                              "even_width": True, "equal_segments": True},
    #         "rotation_option": RotationOption.NO_ROTATION.value,
    #     },
    #     {
    #         "splitting_method": SplittingMethod.VORONOI_POLYGONS,
    #         "splitting_params": {"points_n": 6},
    #         "rotation_option": RotationOption.NO_ROTATION.value,
    #     },
    #     {
    #         "splitting_method": SplittingMethod.BEZIER_CURVES,
    #         "splitting_params": {"lines_n": 2, "points_k": 1},
    #         "rotation_option": RotationOption.ROTATION_RANDOM.value,
    #     },
    # ]

    reconstruct_scenarios_path = DATA_DIR / "reconstruct_scenarios_strips.json"
    reconstruct_scenarios = load_reconstruct_scenarios(
        reconstruct_scenarios_path,
        load_model=False,
    )

    # generate_cut_cases(
    #     doc_paths=doc_paths,
    #     manifests_dir=manifests_dir,
    #     cuts_dir=cuts_dir,
    #     splitting_scenarios=splitting_scenarios if bench_type == "SHORT" else None,
    #     scenarios_per_group=3,
    #     same_scenarios_for_all_docs=False,
    #     edge_pixel_option=EdgePixelAttributionOption.NON_RANDOM_ATTRIBUTION.value,
    #     base_seed=42,
    # )

    results, result_previews = run_reconstruction_benchmark(
        manifests_dir=manifests_dir,
        reconstruct_scenarios=reconstruct_scenarios,
        runs_dir=runs_dir,
        images_out_dir=images_out_dir,
        doc_paths=None,
        extraction_method=ExtractionMethod.FLOOD_FILL,
        collect_previews=SHOW_PREVIEW,
        max_workers=MAX_WORKERS,
    )

    # print("\n" + format_results_table(results))

    if SHOW_PREVIEW:
        show_benchmark_viewer(result_previews)

    # merge_all_results(runs_dir, benchmark_dir / "benchmark_results_merged.csv")