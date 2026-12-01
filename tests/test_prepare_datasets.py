import random
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts import prepare_datasets
from scripts.prepare_datasets import (
    MAX_COPY_DISTANCE, Chooser, dark_on_light, document_name, image_names, page_hash, shuffled, split_documents, take,
)


def make_page(seed: int) -> np.ndarray:
    """A white page with black rectangles in random places, different for every seed."""
    rng = np.random.default_rng(seed)
    page = np.full((320, 272), 255, dtype=np.uint8)
    for y, x in zip(rng.integers(0, 300, 30), rng.integers(0, 230, 30)):
        page[y:y + 14, x:x + 36] = 0
    return page


def encoded(page: np.ndarray) -> bytes:
    return cv2.imencode(".png", page)[1].tobytes()


def make_zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def distance(first: np.ndarray, second: np.ndarray) -> int:
    return int((page_hash(first) != page_hash(second)).sum())


@pytest.fixture
def chooser(tmp_path):
    """A chooser with one evaluation document, aah97e00 (page 1000)."""
    folder = tmp_path / "evaluation"
    folder.mkdir()
    (folder / "aah97e00-page02_1.png").write_bytes(encoded(make_page(1000)))
    return Chooser(folder)


# ---------------------------------------------------------------------
# division into sets


def test_documents_are_never_shared_between_the_sets():
    paths = [Path(f"{k}.png") for k in range(20)]
    sets = split_documents(paths)
    assert {part: len(pages) for part, pages in sets.items()} == {"train": 14, "val": 3, "test": 3}
    assert set().union(*sets.values()) == set(paths)
    assert split_documents(paths) == sets


def test_pages_of_one_document_stay_together():
    endings = ("", "_1", "-page02_1", "-page02_2")
    paths = [Path(f"aa{chr(97 + k)}97e00{ending}.png") for k in range(10) for ending in endings]
    sets = [{document_name(path) for path in pages} for pages in split_documents(paths).values()]
    assert sum(len(documents) for documents in sets) == len(set().union(*sets)) == 10


def test_too_few_documents():
    with pytest.raises(ValueError):
        split_documents([])


def test_rvl_names_are_separate_documents():
    assert len({document_name(Path(name)) for name in ("00722917_2924.tif", "00722917_2925.tif")}) == 2


@pytest.mark.parametrize("ending", ["", "_1", "-page02_1", "-page2-full_5", "-page02-var_2", "-var", "-full_2",
                                    "-first_3", "-page02-variant_1", "page02-first_1"])
@pytest.mark.parametrize("document", ["aah97e00", "nda6aa00"])
def test_every_ending_belongs_to_the_document(document, ending):
    assert document_name(Path(f"{document}{ending}.png")) == document


def test_document_with_unusual_names_is_in_one_set():
    documents = [f"aa{chr(97 + k)}97e00" for k in range(20)]
    paths = [Path(f"{name}{end}.png") for name in documents for end in ("_1", "-var", "-full_1", "-full_2")]
    sets = split_documents(paths)
    assert sorted(path for pages in sets.values() for path in pages) == sorted(paths)
    names = [{document_name(path) for path in pages} for pages in sets.values()]
    assert sum(len(part) for part in names) == len(set().union(*names)) == 20


def test_page_drawn_for_training_never_leaves_it():
    """The document goes to the training set as a whole if any of its pages was drawn for it."""
    paths = [Path(f"aa{chr(97 + k)}97e00{end}.png") for k in range(20) for end in ("", "-var", "-full")]
    names = [path.stem for path in paths]
    random.Random(0).shuffle(order := sorted(names))
    drawn_for_training = set(order[2 * round(0.15 * len(order)):])
    assert drawn_for_training <= {path.stem for path in split_documents(paths)["train"]}


# ---------------------------------------------------------------------
# page_hash


def test_hash_has_256_bits():
    assert page_hash(make_page(0)).shape == (256,)


def test_hash_hardly_depends_on_resolution_and_contrast():
    page = make_page(0)
    assert distance(page, cv2.resize(page, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)) <= MAX_COPY_DISTANCE
    assert distance(page, (page * 0.8 + 20).astype(np.uint8)) <= MAX_COPY_DISTANCE


def test_hashes_of_different_pages_differ():
    pages = [make_page(seed) for seed in range(12)]
    assert min(distance(a, b) for k, a in enumerate(pages) for b in pages[:k]) > MAX_COPY_DISTANCE


# ---------------------------------------------------------------------
# dark_on_light


def test_negative_is_inverted_and_a_normal_page_is_not():
    page = make_page(0)
    assert np.array_equal(dark_on_light(255 - page), page)
    assert np.array_equal(dark_on_light(page), page)


# ---------------------------------------------------------------------
# Chooser


def with_ink(share: float) -> np.ndarray:
    """A page with the given share of black pixels (a black part from the top)."""
    page = np.full((1000, 100), 255, dtype=np.uint8)
    page[:round(1000 * share)] = 0
    return page


def test_usual_page_is_taken(chooser):
    assert chooser.why_not("a.png", encoded(make_page(1))) is None


@pytest.mark.parametrize("share, reason", [(0.0, "blank or black"), (0.004, "blank or black"), (0.006, None),
                                           (0.39, None), (0.41, "blank or black")])
def test_limits_of_blank_and_black(chooser, share, reason):
    chooser.hashes.clear()
    assert chooser.why_not("a.png", encoded(with_ink(share))) == reason


def test_negative_is_judged_after_inverting(chooser):
    assert chooser.why_not("a.png", encoded(255 - make_page(1))) is None
    assert chooser.why_not("b.png", encoded(255 - with_ink(0.0))) == "blank or black"


def test_near_copy_is_left_out(chooser):
    page = make_page(1)
    assert chooser.why_not("a.png", encoded(page)) is None
    assert chooser.why_not("b.png", encoded(cv2.resize(page, None, fx=2, fy=2))) == "copy of another page"
    assert chooser.why_not("c.png", encoded(255 - page)) == "copy of another page"


def test_page_left_out_is_not_remembered(chooser):
    known = len(chooser.hashes)
    chooser.why_not("a.png", encoded(with_ink(0.0)))
    assert len(chooser.hashes) == known


def test_evaluation_documents_are_left_out(chooser):
    # another page of the document, recognised by the name
    assert chooser.why_not("folder/aah97e00-var_2.png", encoded(make_page(1))) == "used in the evaluation"
    # the same page under another name, recognised by the look
    assert chooser.why_not("12345.png", encoded(make_page(1000))) == "copy of another page"


def test_file_that_is_not_an_image(chooser):
    assert chooser.why_not("a.png", b"not an image") == "can't be read"


def test_reasons_are_counted(chooser):
    pages = [make_page(1), make_page(1), with_ink(0.0)]
    assert [chooser.takes(f"{k}.png", encoded(page)) for k, page in enumerate(pages)] == [True, False, False]
    assert chooser.reasons == {"taken": 1, "copy of another page": 1, "blank or black": 1}


# ---------------------------------------------------------------------
# take and the names in the archive


def test_only_images_are_read_in_constant_order(tmp_path):
    path = make_zip(tmp_path / "a.zip", {"d/b.TIF": b"", "readme.txt": b"", "d/a.png": b""})
    with zipfile.ZipFile(path) as archive:
        assert image_names(archive) == ["d/a.png", "d/b.TIF"]


def test_shuffling_is_repeatable_and_leaves_the_list_alone():
    names = [str(k) for k in range(20)]
    assert shuffled(names, 0) == shuffled(names, 0) != shuffled(names, 1)
    assert names == [str(k) for k in range(20)]


def test_takes_the_given_number_of_pages(tmp_path, chooser):
    path = make_zip(tmp_path / "a.zip", {f"{k}.png": encoded(make_page(k)) for k in range(6)})
    with zipfile.ZipFile(path) as archive:
        names = image_names(archive)
        assert take(archive, names, 4, tmp_path / "out", chooser) == ["0.png", "1.png", "2.png", "3.png"]
        assert names == ["4.png", "5.png"]
        assert take(archive, names, None, tmp_path / "out", chooser) == ["4.png", "5.png"]
    assert len(list((tmp_path / "out").iterdir())) == 6


def test_page_left_out_is_replaced_by_the_next_one(tmp_path, chooser):
    path = make_zip(tmp_path / "a.zip", {"0.png": encoded(with_ink(0.0)), "1.png": encoded(make_page(1))})
    with zipfile.ZipFile(path) as archive:
        assert take(archive, image_names(archive), 1, tmp_path / "out", chooser) == ["1.png"]


def test_saved_files_are_the_same_as_in_the_archive(tmp_path, chooser):
    data = encoded(make_page(1))
    with zipfile.ZipFile(make_zip(tmp_path / "a.zip", {"0.png": data})) as archive:
        take(archive, ["0.png"], None, tmp_path / "out", chooser)
    assert (tmp_path / "out" / "0.png").read_bytes() == data


def test_damaged_file_in_the_archive_is_skipped(tmp_path, chooser):
    damaged, good = encoded(make_page(1)), encoded(make_page(2))
    path = make_zip(tmp_path / "a.zip", {"0.png": damaged, "1.png": good})
    path.write_bytes(path.read_bytes().replace(damaged[100:120], bytes(20), 1))
    with zipfile.ZipFile(path) as archive:
        assert take(archive, image_names(archive), None, tmp_path / "out", chooser) == ["1.png"]
    assert chooser.reasons["can't be read"] == 1


def test_nothing_is_written_outside_of_the_folder(tmp_path, chooser):
    path = make_zip(tmp_path / "a.zip", {"../../evil.png": encoded(make_page(1))})
    with zipfile.ZipFile(path) as archive:
        take(archive, image_names(archive), None, tmp_path / "x" / "out", chooser)
    assert [file.relative_to(tmp_path) for file in tmp_path.rglob("evil.png")] == [Path("x/out/evil.png")]


# ---------------------------------------------------------------------
# the whole script


CLASSES = ("email", "form")


@pytest.fixture
def archives(tmp_path):
    tobacco = {f"set/aa{chr(97 + k)}97e00{end}.png": encoded(make_page(10 * k + e))
               for k in range(10) for e, end in enumerate(("_1", "-var"))}
    rvl = {f"test/{label}/{c}{k:03}.tif": encoded(make_page(5000 + 100 * c + k))
           for c, label in enumerate(CLASSES) for k in range(14)}
    return make_zip(tmp_path / "tobacco.zip", tobacco), make_zip(tmp_path / "rvl.zip", rvl)


def run(monkeypatch, archives, out: Path):
    monkeypatch.setattr("sys.argv", [
        "prepare_datasets.py", "--tobacco", str(archives[0]), "--rvl", str(archives[1]), "--out", str(out),
        "--train-per-class", "5", "--final-per-class", "3", "--extra-per-class", "4",
    ])
    prepare_datasets.main()


def contents(out: Path) -> dict[str, bytes]:
    return {
            path.relative_to(out).as_posix(): path.read_bytes()
            for path in out.rglob("*")
            if path.is_file()
        }


def test_script_makes_all_the_sets(monkeypatch, tmp_path, archives):
    run(monkeypatch, archives, tmp_path / "out")
    folders = {name: list((tmp_path / "out" / name).iterdir())
               for name in ("train_docs/train", "train_docs/val", "train_docs/test", "final_test")}
    # 20 pages of Tobacco800, 2 x 5 of RVL-CDIP and 2 x 4 added later
    assert sum(len(pages) for name, pages in folders.items() if name != "final_test") == 20 + 10 + 8
    assert all(folders.values())
    # 3 pages of every class; the first digit of the name is the class
    assert sorted(path.name[0] for path in folders["final_test"]) == ["0"] * 3 + ["1"] * 3
    # nothing else is left in train_docs
    assert sorted(path.name for path in (tmp_path / "out" / "train_docs").iterdir()) == ["test", "train", "val"]

    documents = {name: {document_name(path) for path in pages} for name, pages in folders.items()}
    assert sum(len(names) for names in documents.values()) == len(set().union(*documents.values()))


def test_script_makes_the_same_sets_every_time(monkeypatch, tmp_path, archives):
    run(monkeypatch, archives, tmp_path / "first")
    run(monkeypatch, archives, tmp_path / "second")
    assert contents(tmp_path / "first") == contents(tmp_path / "second")


@pytest.mark.parametrize("folder", ["train_docs", "final_test"])
def test_script_never_overwrites_the_sets(monkeypatch, tmp_path, archives, folder):
    (tmp_path / "out" / folder).mkdir(parents=True)
    (tmp_path / "out" / folder / "page.png").write_bytes(b"old")
    with pytest.raises(SystemExit):
        run(monkeypatch, archives, tmp_path / "out")
    assert contents(tmp_path / "out") == {f"{folder}/page.png": b"old"}


def test_script_starts_the_way_the_readme_says():
    """Outside of pytest the main folder of the repository isn't on the path, so the imports can fail only there."""
    script = Path(prepare_datasets.__file__)
    result = subprocess.run(
        [sys.executable, str(script), "--help"], cwd=script.parent.parent, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
