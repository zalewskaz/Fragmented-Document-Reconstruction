from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

for _path in (ROOT_DIR, ROOT_DIR / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import csv
import itertools
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidocr import RapidOCR

from models import (
    EdgePixelAttributionOption,
    ExtractionMethod,
    ImageFragment,
    RotationOption,
    SplittingMethod,
)
from processing import extract_fragments, get_fragment_contours
from reconstruction_algorithms import run_pairwise
from src.processing import image_splitter, mask_generator
from utils import read_image

# # =============================================================================
# # SMOKE-TEST CONFIGURATION (~1–3 min)
# # =============================================================================

# DOCS_DIR = DATA_DIR / "full_docs"
# IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
# MAX_DOCS = 1

# STRIP_COUNTS = [5, 15]
# SEED = 42

# PARAM_GRID = {
#     "matching_algorithm": ["greedy recursive", "atsp", "append to anchor"],
#     "scoring_function": [
#         "compare edge pixels",
#         "linear gradient extrapolation",
#         "mahalanobis gradient compatibility",
#     ],
#     "use_anchor": [False],
#     "anchor": ["single_side", "both"],
#     "blur_fraction": [0.5],
#     "scoring_norm": ["L1"],
#     "mgc_cols": [5],
#     "blank_edge_protection": [True],
#     "variance_threshold": [10.0],
#     "ratio_normalization": [False],
#     "use_best_buddies": [False],
#     "max_height_diff": [10],
#     "max_vertical_offset": [5],
# }


# =============================================================================
# CONFIGURATION
# =============================================================================

DOCS_DIR = DATA_DIR / "full_docs"
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
MAX_DOCS = 10

STRIP_COUNTS = [5, 10, 15, 20, 25, 30]
SEED = 42

# Parameter search space — adjust values to control total runtime
PARAM_GRID = {
    "matching_algorithm": ["greedy recursive", "atsp", "append to anchor"],
    "scoring_function": [
        "compare edge pixels",
        "linear gradient extrapolation",
        "mahalanobis gradient compatibility",
    ],
    # Only used by "atsp"
    "use_anchor": [False, True],
    # Only used by "append to anchor"
    "anchor": ["single_side", "both"],
    # Only used by "compare edge pixels" & "linear gradient extrapolation"
    "blur_fraction": [0.0, 0.5],
    "scoring_norm": ["L1", "L2"],
    # Only used by "mahalanobis gradient compatibility"
    "mgc_cols": [5],
    # Used by "atsp", "greedy recursive", and "append to anchor" (anchor="both")
    "blank_edge_protection": [True, False],
    "variance_threshold": [10.0],  # Only varied when blank_edge_protection=True
    # Used by "atsp" and "greedy recursive"
    "ratio_normalization": [False, True],
    "use_best_buddies": [False, True],
    # Global processing / scoring params
    "max_height_diff": [10],
    "max_vertical_offset": [5],
}

# =============================================================================
# OCR SCORING (reused from original script)
# =============================================================================

_OCR_ENGINE: RapidOCR | None = None
_ORIG_OCR_CACHE: dict[Path, str] = {}


def _get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR(
            params={
                "Global.use_cls": False,
                "Global.text_score": 0.2,
                "Det.limit_side_len": 1600,
                "Det.box_thresh": 0.3,
                "Det.thresh": 0.25,
                "Det.unclip_ratio": 1.8,
            }
        )
    return _OCR_ENGINE


def _prepare_image_for_ocr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        white_bg = np.full_like(rgb, 255.0)
        return (rgb * alpha + white_bg * (1.0 - alpha)).astype(np.uint8)
    return image


def extract_ocr_text(image: np.ndarray) -> str:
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
    if orig_cache_key is not None and orig_cache_key in _ORIG_OCR_CACHE:
        orig_text = _ORIG_OCR_CACHE[orig_cache_key]
    else:
        orig_text = extract_ocr_text(original_image)
        if orig_cache_key is not None:
            _ORIG_OCR_CACHE[orig_cache_key] = orig_text

    rec_text = extract_ocr_text(reconstructed_image)
    edit_dist = Levenshtein.distance(orig_text, rec_text)
    cer = (edit_dist / len(orig_text)) if orig_text else (0.0 if not rec_text else 1.0)

    return {
        "ocr_edit_dist": edit_dist,
        "ocr_cer": cer,
    }


# =============================================================================
# SMART GRID GENERATION
# =============================================================================

def generate_pairwise_configs(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """
    Builds valid parameter combinations for run_pairwise, avoiding redundant runs
    for parameters that have no effect on the selected algorithm/scoring function.
    """
    configs: list[dict[str, Any]] = []

    for alg in grid["matching_algorithm"]:
        # Algorithm-specific parameter subsets
        if alg == "atsp":
            alg_space = {
                "use_anchor": grid["use_anchor"],
                "anchor": [None],
                "blank_edge_protection": grid["blank_edge_protection"],
                "ratio_normalization": grid["ratio_normalization"],
                "use_best_buddies": grid["use_best_buddies"],
            }
        elif alg == "greedy recursive":
            alg_space = {
                "use_anchor": [None],
                "anchor": [None],
                "blank_edge_protection": grid["blank_edge_protection"],
                "ratio_normalization": grid["ratio_normalization"],
                "use_best_buddies": grid["use_best_buddies"],
            }
        elif alg == "append to anchor":
            alg_space = {
                "use_anchor": [None],
                "anchor": grid["anchor"],
                "blank_edge_protection": grid["blank_edge_protection"],
                "ratio_normalization": [None],
                "use_best_buddies": [None],
            }
        else:
            raise ValueError(f"Unsupported matching_algorithm: {alg}")

        for score_fn in grid["scoring_function"]:
            # Scoring-specific parameter subsets
            if score_fn == "mahalanobis gradient compatibility":
                score_space = {
                    "blur_fraction": [None],
                    "scoring_norm": [None],
                    "mgc_cols": grid["mgc_cols"],
                }
            else:
                score_space = {
                    "blur_fraction": grid["blur_fraction"],
                    "scoring_norm": grid["scoring_norm"],
                    "mgc_cols": [None],
                }

            combined = {
                **alg_space,
                **score_space,
                "max_height_diff": grid["max_height_diff"],
                "max_vertical_offset": grid["max_vertical_offset"],
            }
            keys = list(combined.keys())
            for values in itertools.product(*(combined[k] for k in keys)):
                cfg = dict(zip(keys, values))
                cfg["matching_algorithm"] = alg
                cfg["scoring_function"] = score_fn

                # "single_side" ignores blank_edge_protection
                if alg == "append to anchor" and cfg["anchor"] == "single_side":
                    if cfg["blank_edge_protection"] is not grid["blank_edge_protection"][0]:
                        continue
                    cfg["blank_edge_protection"] = None

                # Only vary variance_threshold when blank_edge_protection is True
                if cfg["blank_edge_protection"] is True:
                    for vt in grid["variance_threshold"]:
                        configs.append({**cfg, "variance_threshold": vt})
                else:
                    configs.append({**cfg, "variance_threshold": None})

    return configs


def _to_run_pairwise_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Strips None placeholders so run_pairwise falls back to its defaults."""
    return {k: v for k, v in cfg.items() if v is not None}


# =============================================================================
# BENCHMARK CASE PREPARATION & EXECUTION
# =============================================================================

@dataclass
class PreparedSplit:
    image_path: Path
    image: np.ndarray
    strips_n: int
    original_fragments: list[ImageFragment]
    extracted_fragments: list[ImageFragment]
    extract_time_s: float


def prepare_vertical_split(
    image_path: Path,
    image: np.ndarray,
    strips_n: int,
    seed: int = SEED,
) -> PreparedSplit:
    random.seed(seed)
    np.random.seed(seed)

    height, width = image.shape[:2]
    result_mask = mask_generator.generate_mask(
        SplittingMethod.EVEN_VERTICAL,
        height,
        width,
        strips_vertical_n=strips_n,
    )
    original_fragments, pieces_on_background = image_splitter.fragment_image(
        image,
        result_mask,
        EdgePixelAttributionOption.DISAPPEAR.value,
        RotationOption.NO_ROTATION.value,
    )

    t0 = time.perf_counter()
    extraction_mask, _ = get_fragment_contours(
        pieces_on_background, ExtractionMethod.FLOOD_FILL
    )
    extracted_fragments = extract_fragments(pieces_on_background, extraction_mask)
    extract_time_s = time.perf_counter() - t0

    return PreparedSplit(
        image_path=image_path,
        image=image,
        strips_n=strips_n,
        original_fragments=original_fragments,
        extracted_fragments=extracted_fragments,
        extract_time_s=extract_time_s,
    )


def format_duration(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))


# =============================================================================
# MAIN BENCHMARK LOOP
# =============================================================================

CSV_FIELDS = [
    "doc_id",
    "strips_n",
    "orig_frags",
    "ext_frags",
    "extract_time_s",
    "reconstruct_time_s",
    "ocr_edit_dist",
    "ocr_cer",
    "status",
    "error",
    # Parameter columns
    "matching_algorithm",
    "scoring_function",
    "use_anchor",
    "anchor",
    "blur_fraction",
    "scoring_norm",
    "mgc_cols",
    "blank_edge_protection",
    "variance_threshold",
    "ratio_normalization",
    "use_best_buddies",
    "max_height_diff",
    "max_vertical_offset",
]


def main() -> None:
    doc_paths = sorted(
        p for p in DOCS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:MAX_DOCS]

    if not doc_paths:
        raise FileNotFoundError(f"No images found in {DOCS_DIR}")

    configs = generate_pairwise_configs(PARAM_GRID)
    total_runs = len(doc_paths) * len(STRIP_COUNTS) * len(configs)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RESULTS_DIR / f"pairwise_grid_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "results.csv"

    print(f"Documents found : {len(doc_paths)}")
    print(f"Strip counts    : {STRIP_COUNTS}")
    print(f"Grid configs    : {len(configs)}")
    print(f"Total runs      : {total_runs}")
    print(f"Output CSV      : {csv_path}\n")

    completed_runs = 0
    global_start = time.perf_counter()

    with open(csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        csv_file.flush()

        try:
            for doc_idx, doc_path in enumerate(doc_paths, start=1):
                doc_start = time.perf_counter()
                print(f"{'=' * 72}")
                print(f"[Doc {doc_idx}/{len(doc_paths)}] {doc_path.name}")
                print(f"{'=' * 72}")

                image = read_image(doc_path)
                # Pre-warm OCR cache for this document once
                _ORIG_OCR_CACHE[doc_path] = extract_ocr_text(image)

                for strip_idx, strips_n in enumerate(STRIP_COUNTS, start=1):
                    split = prepare_vertical_split(doc_path, image, strips_n, seed=SEED)
                    print(
                        f"  -> Split {strip_idx}/{len(STRIP_COUNTS)}: "
                        f"{strips_n} strips (extracted {len(split.extracted_fragments)}/{len(split.original_fragments)} "
                        f"in {split.extract_time_s:.2f}s)"
                    )

                    for cfg_idx, cfg in enumerate(configs, start=1):
                        kwargs = _to_run_pairwise_kwargs(cfg)
                        row: dict[str, Any] = {
                            "doc_id": doc_path.stem,
                            "strips_n": strips_n,
                            "orig_frags": len(split.original_fragments),
                            "ext_frags": len(split.extracted_fragments),
                            "extract_time_s": round(split.extract_time_s, 3),
                            **{k: ("" if v is None else v) for k, v in cfg.items()},
                        }

                        t0 = time.perf_counter()
                        try:
                            random.seed(SEED)
                            np.random.seed(SEED)
                            rec_img, _ = run_pairwise(
                                list(split.extracted_fragments), **kwargs
                            )
                            rec_time = time.perf_counter() - t0

                            if rec_img is None:
                                row.update(
                                    reconstruct_time_s=round(rec_time, 3),
                                    ocr_edit_dist="",
                                    ocr_cer="",
                                    status="empty_output",
                                    error="run_pairwise returned None",
                                )
                            else:
                                ocr = ocr_edit_distance_metric(
                                    split.image, rec_img, orig_cache_key=doc_path
                                )
                                row.update(
                                    reconstruct_time_s=round(rec_time, 3),
                                    ocr_edit_dist=ocr["ocr_edit_dist"],
                                    ocr_cer=round(ocr["ocr_cer"], 4),
                                    status="ok",
                                    error="",
                                )
                        except Exception as exc:
                            rec_time = time.perf_counter() - t0
                            row.update(
                                reconstruct_time_s=round(rec_time, 3),
                                ocr_edit_dist="",
                                ocr_cer="",
                                status="error",
                                error=str(exc),
                            )

                        writer.writerow(row)
                        csv_file.flush()
                        completed_runs += 1

                        # Progress output
                        elapsed = time.perf_counter() - global_start
                        avg_per_run = elapsed / completed_runs
                        eta = avg_per_run * (total_runs - completed_runs)
                        cer_str = f"CER={row['ocr_cer']}" if row["status"] == "ok" else f"STATUS={row['status']}"

                        print(
                            f"     [{cfg_idx:3d}/{len(configs)}] "
                            f"({completed_runs}/{total_runs}, {100.0 * completed_runs / total_runs:5.1f}%) "
                            f"{cfg['matching_algorithm']} + {cfg['scoring_function']} | "
                            f"{cer_str} | {row['reconstruct_time_s']:.2f}s | ETA {format_duration(eta)}"
                        )

                doc_elapsed = time.perf_counter() - doc_start
                print(
                    f"[Doc {doc_idx}/{len(doc_paths)} DONE] {doc_path.name} "
                    f"finished in {format_duration(doc_elapsed)}. Results saved to {csv_path}\n"
                )

        except KeyboardInterrupt:
            print(
                f"\n[INTERRUPTED] Stopped after {completed_runs}/{total_runs} runs. "
                f"All completed results are safely saved in:\n  {csv_path}"
            )
            return

    total_elapsed = time.perf_counter() - global_start
    print(f"Benchmark complete in {format_duration(total_elapsed)}. Results saved to:\n  {csv_path}")


if __name__ == "__main__":
    main()