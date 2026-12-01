# Fragmented-Document-Reconstruction

## Documentation

- [Background processing and the Stop button](docs/background_processing.md) - how long computations run in a worker thread, how they work with the UI, and how to add new ones

## Datasets

The images for training and testing aren't in the repository. They are made from two archives by
`scripts/prepare_datasets.py`. About 5 GB of free space and a (free) Kaggle account are needed.

### 1. Download the archives

| dataset | link | size | save as |
|---|---|---|---|
| Tobacco800 | https://www.kaggle.com/datasets/sprytte/tobacco-800-dataset | 81 MB | `data/archives/tobacco.zip` |
| RVL-CDIP (test part) | https://www.kaggle.com/datasets/pdavpoojan/the-rvlcdip-dataset-test | 3.9 GB | `data/archives/rvl.zip` |

- Create the folder `data/archives` yourself.
- Click *Download* -> *Download dataset as zip*. Kaggle calls both files `archive.zip`, so change their names.
- **Don't unpack the files.**

### 2. Run the script

In the main folder of the repository (with [uv](https://docs.astral.sh/uv/) installed):

```
uv sync
uv run python scripts/prepare_datasets.py --tobacco data/archives/tobacco.zip --rvl data/archives/rvl.zip
```

It takes a few minutes.

### 3. Check the result

| folder | pages | what it's for |
|---|---|---|
| `data/train_docs/train` | 6542 | training |
| `data/train_docs/val` | 415 | choosing methods and settings |
| `data/train_docs/test` | 343 | checking after training |
| `data/final_test` | 400 | **only the final results, used once, at the very end** |

Different numbers mean different archives. To check them, compare the checksums (`shasum -a 256 <file>`, on Windows
`certutil -hashfile <file> SHA256`):

```
36f88b1e908cebfefd3a63020d7d6f1ced0fb416b810a277183bff127cdde70a  tobacco.zip
9b2cbb574cbdac806f36674ba468332d732995ad3a4740f0bdcddecf931a42b5  rvl.zip
```

Then the archives can be deleted.

### Problems

- `... isn't empty - the sets are chosen only once`: the sets are already there. To make them again, remove
  `data/train_docs` and `data/final_test`.
- `No such file or directory`: the paths after `--tobacco` and `--rvl` must lead to the zip files.
- `File is not a zip file`: the download was interrupted or the file was unpacked - download it again.
