"""
Compares OCR engines for the two uses of OCR in the project:

1. reading:     how well each engine reads scanned forms with a known transcription (FUNSD, test part),
2. metric:      whether the OCR metric of the benchmark grows with the damage of a reconstruction (our val pages),
3. orientation: how often fragments are turned upright, and how MIN_LINES changes that (our val pages).

data/final_test is never used. The OCR results are cached in experiments/ocr/cache, so a second run is fast.

Usage (from the repository root):
    python experiments/ocr/ocr_experiment.py reading|metric|orientation|grid|fragments [--pages N]
"""
import argparse
import collections
import csv
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from models import ImageFragment  # noqa: E402

OUT = ROOT / "experiments" / "ocr"
CACHE = OUT / "cache"
FUNSD = ROOT / "data" / "archives" / "funsd" / "dataset" / "testing_data"
VAL = ROOT / "data" / "train_docs" / "val"

# the settings of RapidOCR used by the OCR metric of the benchmark (src/reconstruction_algorithms/benchmarking.py)
BENCHMARK_PARAMS = {
    "Global.use_cls": False, "Global.text_score": 0.2, "Det.limit_side_len": 1600,
    "Det.box_thresh": 0.3, "Det.thresh": 0.25, "Det.unclip_ratio": 1.8,
}


# ---------------------------------------------------------------------
# engines: every one returns a list of (text, (x0, y0, x1, y1), confidence) for the lines or words it read


# the settings chosen on the grid (experiment 4), now in benchmarking.py
NEW_BENCHMARK_PARAMS = {**BENCHMARK_PARAMS, "Global.text_score": 0.5, "Det.thresh": 0.3, "Det.unclip_ratio": 1.5}


def rapidocr_engine(extra: dict):
    from rapidocr import RapidOCR
    engine = RapidOCR(params={"Global.log_level": "error", **extra})

    def read(image: np.ndarray):
        out = engine(image)
        if not out.txts:
            return []
        return [(t, (*b.min(axis=0), *b.max(axis=0)), float(s)) for t, b, s in zip(out.txts, out.boxes, out.scores)]
    return read


def rapid_variant(version: str, model: str, lang: str) -> dict:
    from rapidocr import LangRec, ModelType, OCRVersion
    v, m = OCRVersion(version), ModelType(model)
    return {"Det.ocr_version": v, "Det.model_type": m, "Rec.ocr_version": v, "Rec.model_type": m,
            "Rec.lang_type": LangRec(lang)}


def tesseract_engine(_):
    def read(image: np.ndarray):
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            cv2.imwrite(f.name, image)
            tsv = subprocess.run(["tesseract", f.name, "stdout", "-l", "eng", "--psm", "3", "tsv"],
                                 capture_output=True, text=True).stdout
        words = []
        for row in list(csv.reader(tsv.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))[1:]:
            if len(row) == 12 and row[0] == "5" and row[11].strip() and float(row[10]) >= 0:
                x, y, w, h = map(int, row[6:10])
                words.append((row[11], (x, y, x + w, y + h), float(row[10]) / 100))
        return words
    return read


_easyocr_reader = None


def easyocr_engine(_):
    global _easyocr_reader
    import easyocr
    if _easyocr_reader is None:
        _easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read(image: np.ndarray):
        return [(t, (*np.min(b, axis=0), *np.max(b, axis=0)), float(s)) for b, t, s in _easyocr_reader.readtext(image)]
    return read


_doctr = {}


def doctr_engine(_):
    """docTR (Mindee) with its default models: FAST detector + CRNN VGG16 recognizer."""
    if "ocr" not in _doctr:
        from doctr.models import ocr_predictor
        _doctr["ocr"] = ocr_predictor(pretrained=True)

    def read(image: np.ndarray):
        h, w = image.shape[:2]
        page = _doctr["ocr"]([cv2.cvtColor(image, cv2.COLOR_BGR2RGB)]).pages[0]
        return [(word.value, (word.geometry[0][0] * w, word.geometry[0][1] * h,
                              word.geometry[1][0] * w, word.geometry[1][1] * h), float(word.confidence))
                for block in page.blocks for line in block.lines for word in line.words]
    return read


ENGINES = {
    "RapidOCR v6 small (app default)": (rapidocr_engine, {}),
    "RapidOCR v6 small, benchmark settings": (rapidocr_engine, BENCHMARK_PARAMS),
    "RapidOCR v6 small, new benchmark settings": (rapidocr_engine, NEW_BENCHMARK_PARAMS),
    "RapidOCR v6 medium": (rapidocr_engine, "v6-medium"),
    "RapidOCR v5 server": (rapidocr_engine, "v5-server"),
    "RapidOCR v4 mobile en": (rapidocr_engine, "v4-mobile-en"),
    "Tesseract 5 (LSTM)": (tesseract_engine, None),
    "EasyOCR": (easyocr_engine, None),
    "docTR (FAST + CRNN)": (doctr_engine, None),
}
VARIANTS = {"v6-medium": ("PP-OCRv6", "medium", "ch"), "v5-server": ("PP-OCRv5", "server", "ch"),
            "v4-mobile-en": ("PP-OCRv4", "mobile", "en")}


def make_engine(name: str):
    factory, extra = ENGINES[name]
    if isinstance(extra, str):
        extra = rapid_variant(*VARIANTS[extra])
    return factory(extra)


def cached_read(engine_name: str, engine, image: np.ndarray, times: list):
    """Reads the image with the engine, or takes the result read before for the same pixels."""
    key = hashlib.sha1(engine_name.encode() + image.tobytes() + str(image.shape).encode()).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        start = time.perf_counter()
        result = engine(image)
        data = {"seconds": time.perf_counter() - start,
                "items": [[t, [float(v) for v in b], c] for t, b, c in result]}
        path.write_text(json.dumps(data))
    times.append(data["seconds"])
    return [(t, tuple(b), c) for t, b, c in data["items"]]


# ---------------------------------------------------------------------
# text from the readings


def words_of(items) -> list[tuple[str, tuple]]:
    """Splits the lines into words; a word gets the part of its line's box that its characters take."""
    words = []
    for text, (x0, y0, x1, y1), _ in items:
        position, length = 0, max(len(text), 1)
        for word in text.split():
            start = text.index(word, position)
            position = start + len(word)
            wx0 = x0 + (x1 - x0) * start / length
            wx1 = x0 + (x1 - x0) * position / length
            words.append((word, (wx0, y0, wx1, y1)))
    return words


def reading_order(words) -> str:
    """The words top to bottom in lines, left to right in a line - the same rule for the reference and every engine."""
    if not words:
        return ""
    heights = [b[3] - b[1] for _, b in words]
    tolerance = 0.5 * max(np.median(heights), 1)
    lines = []
    for word, box in sorted(words, key=lambda w: (w[1][1] + w[1][3]) / 2):
        centre = (box[1] + box[3]) / 2
        if lines and abs(centre - lines[-1][0]) <= tolerance:
            lines[-1][1].append((word, box))
            lines[-1][0] = np.mean([(b[1] + b[3]) / 2 for _, b in lines[-1][1]])
        else:
            lines.append([centre, [(word, box)]])
    return " ".join(" ".join(w for w, _ in sorted(line, key=lambda w: w[1][0])) for _, line in lines)


def engine_order(items) -> str:
    """The text in the order the engine gives it, as the benchmark joins it."""
    return " ".join(" ".join(t for t, _, _ in items).split())


def cer(reference: str, text: str) -> float:
    if not reference:
        return 0.0 if not text else 1.0
    return Levenshtein.distance(reference, text) / len(reference)


def word_f1(reference: list[str], text: list[str]) -> tuple[float, float, float]:
    ref, got = collections.Counter(reference), collections.Counter(text)
    common = sum((ref & got).values())
    precision = common / max(sum(got.values()), 1)
    recall = common / max(sum(ref.values()), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


# ---------------------------------------------------------------------
# 1. reading


def experiment_reading(pages: int):
    images = sorted((FUNSD / "images").glob("*.png"))[:pages]
    rows = []
    for name in ENGINES:
        engine, times, scores = make_engine(name), [], []
        for path in images:
            annotation = json.loads((FUNSD / "annotations" / f"{path.stem}.json").read_text())
            reference = [(w["text"], tuple(w["box"])) for entity in annotation["form"] for w in entity["words"]
                         if w["text"].strip()]
            items = cached_read(name, engine, cv2.imread(str(path)), times)
            words = words_of(items)
            ref_text, got_text = reading_order(reference), reading_order(words)
            p, r, f = word_f1([w for w, _ in reference], [w for w, _ in words])
            scores.append((cer(ref_text, got_text), cer(ref_text.lower(), got_text.lower()), p, r, f))
        s = np.array(scores)
        rows.append({"engine": name, "pages": len(images),
                     "CER": s[:, 0].mean(), "CER (case-insensitive)": s[:, 1].mean(),
                     "word precision": s[:, 2].mean(), "word recall": s[:, 3].mean(), "word F1": s[:, 4].mean(),
                     "seconds per page": float(np.mean(times))})
        print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in rows[-1].items()},
              flush=True)
    save("reading", rows)


# ---------------------------------------------------------------------
# 2. metric: damaged reconstructions of our val pages


def val_pages(pages: int) -> list[Path]:
    paths = sorted(p for p in VAL.iterdir() if p.suffix.lower() in (".png", ".tif", ".tiff", ".jpg"))
    return random.Random(0).sample(paths, min(pages, len(paths)))


def read_page(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return image


def tiles_of(image: np.ndarray, grid: int = 4):
    h, w = image.shape[:2]
    ys, xs = np.linspace(0, h, grid + 1).astype(int), np.linspace(0, w, grid + 1).astype(int)
    return [(ys[r], ys[r + 1], xs[c], xs[c + 1]) for r in range(grid) for c in range(grid)]


def fit(tile: np.ndarray, height: int, width: int) -> np.ndarray:
    """The tile cut or filled with white to the given size (tiles of one grid differ by a pixel at most);
    cv2.resize crashed here."""
    out = np.full((height, width, 3), 255, np.uint8)
    h, w = min(height, tile.shape[0]), min(width, tile.shape[1])
    out[:h, :w] = tile[:h, :w]
    return out


def damaged(image: np.ndarray, kind: str, k: int, rng: random.Random) -> np.ndarray:
    """A reconstruction with k mistakes: k pairs of tiles swapped (cut to the size of the place they land in) or
    k tiles turned upside down; every version is put on a white margin, like a reconstruction on a new canvas."""
    out = image.copy()
    tiles = tiles_of(image)
    if kind == "swap":
        for _ in range(k):
            a, b = rng.sample(range(len(tiles)), 2)
            (ay0, ay1, ax0, ax1), (by0, by1, bx0, bx1) = tiles[a], tiles[b]
            ta, tb = out[ay0:ay1, ax0:ax1].copy(), out[by0:by1, bx0:bx1].copy()
            out[ay0:ay1, ax0:ax1] = fit(tb, ay1 - ay0, ax1 - ax0)
            out[by0:by1, bx0:bx1] = fit(ta, by1 - by0, bx1 - bx0)
    elif kind == "rotate":
        for t in rng.sample(range(len(tiles)), k):
            y0, y1, x0, x1 = tiles[t]
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1][::-1, ::-1]
    return cv2.copyMakeBorder(out, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def experiment_metric(pages: int):
    levels = [("none", 0), ("swap", 1), ("swap", 2), ("swap", 4), ("swap", 8),
              ("rotate", 1), ("rotate", 2), ("rotate", 4), ("rotate", 8)]
    paths = val_pages(pages)
    rows = []
    for name in ENGINES:
        engine, times = make_engine(name), []
        per_level = collections.defaultdict(lambda: collections.defaultdict(list))
        for path in paths:
            image = read_page(path)
            original = cached_read(name, engine, image, times)
            ref_engine, ref_order = engine_order(original), reading_order(words_of(original))
            ref_words = [w for w, _ in words_of(original)]
            for kind, k in levels:
                items = cached_read(name, engine, damaged(image, kind, k, random.Random(f"{path.name}{kind}{k}")),
                                    times)
                per_level[(kind, k)]["CER, engine order (benchmark)"].append(cer(ref_engine, engine_order(items)))
                per_level[(kind, k)]["CER, reading order"].append(cer(ref_order, reading_order(words_of(items))))
                per_level[(kind, k)]["1 - word F1"].append(1 - word_f1(ref_words, [w for w, _ in words_of(items)])[2])
        for metric in ("CER, engine order (benchmark)", "CER, reading order", "1 - word F1"):
            row = {"engine": name, "metric": metric, "pages": len(paths)}
            for kind, k in levels:
                row[f"{kind} {k}" if k else "no damage"] = float(np.mean(per_level[(kind, k)][metric]))
            # how often one mistake already scores worse than no mistake, page by page
            clean = per_level[("none", 0)][metric]
            row["1 swap worse than none"] = float(np.mean(np.array(per_level[("swap", 1)][metric]) > np.array(clean)))
            row["1 rotation worse than none"] = float(
                np.mean(np.array(per_level[("rotate", 1)][metric]) > np.array(clean)))
            # does the score grow with the number of mistakes (Spearman over all pages and levels of one kind)
            for kind in ("swap", "rotate"):
                xs = [k for (kd, k) in levels if kd in (kind, "none") for _ in paths]
                ys = [v for (kd, k) in levels if kd in (kind, "none") for v in per_level[(kd, k)][metric]]
                row[f"Spearman, {kind}"] = spearman(xs, ys)
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        print(f"  {name}: {np.mean(times):.2f} s per page", flush=True)
    save("metric", rows)


def spearman(xs, ys) -> float:
    rx, ry = (np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float) for v in (xs, ys))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------
# 3. orientation of fragments


def orientation_tiles(pages: int):
    """4 x 4 tiles of the val pages, each turned by a known number of quarter turns (the same number of each)."""
    tiles = []
    for path in val_pages(pages):
        image = read_page(path)
        for y0, y1, x0, x1 in tiles_of(image):
            tiles.append((path.name, image[y0:y1, x0:x1]))
    turns = [i % 4 for i in range(len(tiles))]
    random.Random(1).shuffle(turns)
    # turned k quarters counter-clockwise, it needs (4 - k) % 4 more to be upright
    return [(name, np.ascontiguousarray(np.rot90(tile, k)), (4 - k) % 4, ink(tile))
            for (name, tile), k in zip(tiles, turns)]


def ink(tile: np.ndarray) -> float:
    return float((cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY) < 128).mean())


def rapid_orientation(tile: np.ndarray):
    """The app's method: votes of the lines RapidOCR's direction classifier is sure about (fragment_orientation)."""
    from processing.fragment_orientation import direction_votes
    bgra = cv2.cvtColor(tile, cv2.COLOR_BGR2BGRA)
    votes, lines = direction_votes(ImageFragment(data=bgra, original_x=0, original_y=0, rotation=0.0))
    return (int(np.argmax(votes)) if votes.sum() > 0 else None), lines


def tesseract_orientation(tile: np.ndarray):
    """Tesseract OSD: 'Rotate: R' is how many degrees clockwise make the text upright."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        cv2.imwrite(f.name, tile)
        out = subprocess.run(["tesseract", f.name, "stdout", "--psm", "0"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Rotate:"):
            return (4 - int(line.split()[1]) // 90) % 4, None
    return None, None


def easyocr_orientation(tile: np.ndarray):
    """EasyOCR has no direction classifier: the quarter turn whose reading is the most confident (confidence x
    characters) wins."""
    read = easyocr_engine(None)
    scores = [sum(c * len(t) for t, _, c in read(np.ascontiguousarray(np.rot90(tile, r)))) for r in range(4)]
    return (int(np.argmax(scores)) if max(scores) > 0 else None), None


def doctr_orientation(tile: np.ndarray):
    """docTR's page orientation classifier: class k = the page was turned k quarter turns counterclockwise."""
    if "orientation" not in _doctr:
        from doctr.models import page_orientation_predictor
        _doctr["orientation"] = page_orientation_predictor(pretrained=True)
    (k,), _, _ = _doctr["orientation"]([cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)])
    return (4 - int(k)) % 4, None


def experiment_orientation(pages: int):
    tiles = orientation_tiles(pages)
    methods = {"RapidOCR direction classifier (app)": rapid_orientation, "Tesseract OSD": tesseract_orientation,
               "EasyOCR, best of 4 turns": easyocr_orientation, "docTR page orientation": doctr_orientation}
    has_text = np.array([share >= 0.01 for *_, share in tiles])
    rows = []
    for method, find in methods.items():
        cache = CACHE / f"orientation_{hashlib.sha1(method.encode()).hexdigest()[:8]}_{pages}.json"
        if cache.exists():
            found = json.loads(cache.read_text())
        else:
            found = []
            for _, tile, _, _ in tiles:
                start = time.perf_counter()
                turns, lines = find(tile)
                found.append([turns, lines, time.perf_counter() - start])
            cache.write_text(json.dumps(found))
        truth = np.array([t for _, _, t, _ in tiles])
        turns = np.array([-1 if f[0] is None else f[0] for f in found])
        lines = np.array([f[1] or 0 for f in found])
        # MIN_LINES matters only where the number of lines is known (RapidOCR); 1 = orient_fragment
        thresholds = range(1, 7) if method.startswith("RapidOCR") else [None]
        for threshold in thresholds:
            decided = turns >= 0 if threshold is None else (turns >= 0) & (lines >= threshold)
            for subset, mask in (("all tiles", np.ones(len(tiles), bool)), ("tiles with text", has_text)):
                d = decided & mask
                rows.append({
                    "method": method, "MIN_LINES": threshold if threshold is not None else "-", "tiles": subset,
                    "count": int(mask.sum()),
                    "decided": float(d.sum() / mask.sum()),
                    "right among decided": float((turns[d] == truth[d]).mean()) if d.any() else float("nan"),
                    "wrong among all": float(((turns != truth) & d).sum() / mask.sum()),
                    "seconds per tile": float(np.mean([f[2] for f in found])),
                })
                print(rows[-1], flush=True)
    save("orientation", rows)


# ---------------------------------------------------------------------
# 4. grid of RapidOCR settings, with values taken from the literature and the defaults of the libraries
#
#   Det.thresh          binarization of the probability map: 0.2 in the DB paper (Liao et al. 2020), 0.3 in
#                       PaddleOCR and RapidOCR
#   Det.box_thresh      mean score a box needs: 0.6 PaddleOCR, 0.5 RapidOCR, 0.3 our benchmark
#   Det.unclip_ratio    how much a box grows (r' of the DB paper): 1.5 DB paper and PaddleOCR, 1.6 RapidOCR,
#                       1.8 our benchmark, 2.0 the upper end RapidOCR's docs give
#   Det.limit_side_len  the shorter side is scaled up to it: 736 RapidOCR (and a DB test size), 1024 a DB test size,
#                       1600 our benchmark
#   Global.text_score   lines read with a lower confidence are dropped: 0.5 PaddleOCR and RapidOCR, 0.2 our
#                       benchmark - applied afterwards to the lines read with 0, so it costs no extra runs
#
# Tuned on FUNSD's training part, then the best settings are checked once on its test part.

GRID = {
    "Det.thresh": [0.2, 0.3],
    "Det.box_thresh": [0.3, 0.5, 0.6],
    "Det.unclip_ratio": [1.5, 1.6, 1.8, 2.0],
    "Det.limit_side_len": [736, 1024, 1600],
}
TEXT_SCORES = [0.2, 0.5]
FUNSD_TRAIN = ROOT / "data" / "archives" / "funsd" / "dataset" / "training_data"


def funsd_scores(folder: Path, images: list[Path], name: str, engine, text_score: float, times: list):
    """CER in reading order and word F1 of the engine on FUNSD pages, keeping the lines read with >= text_score."""
    scores = []
    for path in images:
        annotation = json.loads((folder / "annotations" / f"{path.stem}.json").read_text())
        reference = [(w["text"], tuple(w["box"])) for entity in annotation["form"] for w in entity["words"]
                     if w["text"].strip()]
        items = [i for i in cached_read(name, engine, cv2.imread(str(path)), times) if i[2] >= text_score]
        words = words_of(items)
        scores.append((cer(reading_order(reference), reading_order(words)),
                       word_f1([w for w, _ in reference], [w for w, _ in words])[2]))
    return np.array(scores).mean(axis=0)


def grid_engine(settings: dict, use_cls: bool = True):
    name = "RapidOCR grid " + json.dumps({**settings, "use_cls": use_cls}, sort_keys=True)
    params = {**settings, "Global.text_score": 0.0, "Global.use_cls": use_cls}
    return name, rapidocr_engine(params)


def experiment_grid(pages: int):
    import itertools
    tune = random.Random(0).sample(sorted((FUNSD_TRAIN / "images").glob("*.png")), pages)
    rows = []
    for values in itertools.product(*GRID.values()):
        settings = dict(zip(GRID, values))
        name, engine = grid_engine(settings)
        times = []
        for text_score in TEXT_SCORES:
            c, f = funsd_scores(FUNSD_TRAIN, tune, name, engine, text_score, times)
            rows.append({**settings, "Global.text_score": text_score, "use_cls": True,
                         "CER": float(c), "word F1": float(f), "seconds per page": float(np.mean(times))})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    # the direction classifier on and off, for the best settings
    best = min(rows, key=lambda r: r["CER"])
    settings = {k: best[k] for k in GRID}
    name, engine = grid_engine(settings, use_cls=False)
    times = []
    c, f = funsd_scores(FUNSD_TRAIN, tune, name, engine, best["Global.text_score"], times)
    rows.append({**settings, "Global.text_score": best["Global.text_score"], "use_cls": False,
                 "CER": float(c), "word F1": float(f), "seconds per page": float(np.mean(times))})
    print(rows[-1], flush=True)
    save("grid_tuning", rows)

    # once on the test part: the defaults, the benchmark settings and the 3 best settings of the tuning
    test = sorted((FUNSD / "images").glob("*.png"))
    defaults = {"Det.thresh": 0.3, "Det.box_thresh": 0.5, "Det.unclip_ratio": 1.6, "Det.limit_side_len": 736}
    benchmark = {"Det.thresh": 0.25, "Det.box_thresh": 0.3, "Det.unclip_ratio": 1.8, "Det.limit_side_len": 1600}
    candidates = [("RapidOCR defaults", defaults, 0.5, True), ("benchmark settings", benchmark, 0.2, False)]
    for rank, row in enumerate(sorted(rows, key=lambda r: r["CER"])[:3], start=1):
        candidates.append((f"tuning best {rank}", {k: row[k] for k in GRID}, row["Global.text_score"], row["use_cls"]))
    final = []
    for label, settings, text_score, use_cls in candidates:
        name, engine = grid_engine(settings, use_cls)
        times = []
        c, f = funsd_scores(FUNSD, test, name, engine, text_score, times)
        final.append({"settings": label, **settings, "Global.text_score": text_score, "use_cls": use_cls,
                      "CER": float(c), "word F1": float(f), "seconds per page": float(np.mean(times))})
        print(final[-1], flush=True)
    save("grid_test", final)


# ---------------------------------------------------------------------
# 5. reading of fragments cut with the methods of module 1 (FUNSD test pages, the fragments upright)
#
# A word of the transcription is "whole" in a fragment when >= 95% of its box is inside the fragment, and "cut"
# when only a part is. Recall: the whole words that were read. Precision: the words read that are a whole word or
# a piece of a cut word (a cut word can only be read in part). CER: the whole words in reading order against the
# words read that are not pieces of cut words.

CUTS = {
    "even vertical strips": ("EVEN_VERTICAL", {"strips_vertical_n": 6}),
    "even rectangles 4x3": ("EVEN_RECTANGLES", {"strips_vertical_n": 3, "strips_horizontal_n": 4}),
    "segmented strips": ("SEGMENTED_STRIPS", {"strips_vertical_n": 4, "strips_horizontal_n": 3}),
    "straight polygons": ("STRAIGHT_POLYGONS", {"lines_n": 5}),
    "polyline polygons": ("POLYLINE_POLYGONS", {"lines_n": 5, "points_k": 3}),
    "bezier curves": ("BEZIER_CURVES", {"lines_n": 5, "points_k": 3}),
    "voronoi polygons": ("VORONOI_POLYGONS", {"points_n": 12}),
}
PADDING = 10  # split_image puts the piece 10 px from the border of its fragment


def cut_fragments(image: np.ndarray, cut: str, seed: int):
    from models.parameters_enums import SplittingMethod
    from processing.image_splitter import split_image
    from processing.mask_generator import generate_mask
    method, params = CUTS[cut]
    random.seed(seed)
    np.random.seed(seed)
    mask = generate_mask(SplittingMethod[method], *image.shape[:2], **params)
    return split_image(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA), mask, "Non-random")  # the app cuts BGRA images


def fragment_reference(fragment, words):
    """The whole and the cut words of the transcription in the fragment, in the fragment's coordinates."""
    alpha = fragment.data[..., 3] > 0
    shift_x, shift_y = PADDING - fragment.original_x, PADDING - fragment.original_y
    whole, cut = [], []
    for text, (x0, y0, x1, y1) in words:
        box = (x0 + shift_x, y0 + shift_y, x1 + shift_x, y1 + shift_y)
        c0, r0 = max(int(box[0]), 0), max(int(box[1]), 0)
        c1, r1 = min(int(box[2]) + 1, alpha.shape[1]), min(int(box[3]) + 1, alpha.shape[0])
        area = max((int(x1) + 1 - int(x0)) * (int(y1) + 1 - int(y0)), 1)
        inside = alpha[r0:r1, c0:c1].sum() / area if c1 > c0 and r1 > r0 else 0.0
        if inside >= 0.95:
            whole.append((text, box))
        elif inside > 0:
            cut.append((text, box))
    return whole, cut


def experiment_fragments(pages: int):
    images = sorted((FUNSD / "images").glob("*.png"))[:pages]
    rows = []
    # the earlier benchmark settings are left out: the grid replaced them
    for name in [n for n in ENGINES if n != "RapidOCR v6 small, benchmark settings"]:
        engine, times = make_engine(name), []
        per_cut = collections.defaultdict(list)
        for page_index, path in enumerate(images):
            annotation = json.loads((FUNSD / "annotations" / f"{path.stem}.json").read_text())
            words = [(w["text"], tuple(w["box"])) for entity in annotation["form"] for w in entity["words"]
                     if w["text"].strip()]
            image = cv2.imread(str(path))
            for cut in CUTS:
                for fragment in cut_fragments(image, cut, seed=page_index):
                    whole, partial = fragment_reference(fragment, words)
                    if not whole and not partial:
                        continue
                    # the fragment on white, as OCR sees it after the extraction in module 2
                    alpha = fragment.data[..., 3:] > 0
                    upright = np.where(alpha, fragment.data[..., :3], 255).astype(np.uint8)
                    read = words_of(cached_read(name, engine, upright, times))
                    remaining = collections.Counter(w for w, _ in whole)
                    right, kept = 0, []
                    for text, box in read:
                        if remaining[text] > 0:
                            remaining[text] -= 1
                            right += 1
                            kept.append((text, box))
                        elif any(text in p for p, _ in partial):
                            right += 1
                        else:
                            kept.append((text, box))
                    per_cut[cut].append((len(whole), sum(1 for _ in whole) - sum(remaining.values()), len(read),
                                         right, len(reading_order(whole)),
                                         cer(reading_order(whole), reading_order(kept)) * len(reading_order(whole))))
        for cut, counts in list(per_cut.items()) + [("all cuts", sum(per_cut.values(), []))]:
            c = np.array(counts, dtype=float).sum(axis=0)
            precision, recall = c[3] / max(c[2], 1), c[1] / max(c[0], 1)
            rows.append({"engine": name, "cut": cut, "fragments": len(counts), "whole words": int(c[0]),
                         "word recall": recall, "word precision": precision,
                         "word F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                         "CER (whole words)": c[5] / max(c[4], 1),
                         "seconds per fragment": float(np.mean(times))})
            print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in rows[-1].items()},
                  flush=True)
    save("fragments", rows)


def save(name: str, rows: list[dict]):
    path = OUT / "results" / f"{name}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["reading", "metric", "orientation", "grid", "fragments"])
    parser.add_argument("--pages", type=int, default=50)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    {"reading": experiment_reading, "metric": experiment_metric, "orientation": experiment_orientation,
     "grid": experiment_grid, "fragments": experiment_fragments}[
        args.experiment](args.pages)
