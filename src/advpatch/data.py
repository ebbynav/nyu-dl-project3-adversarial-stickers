"""ImageNetV2 (matched-frequency) data: download, a fixed class-stratified split, and cached tensors.

ImageNetV2 (Recht et al., 2019) has 10 images for each of the 1,000 ImageNet classes, labelled with
ImageNet class indices, so every ImageNet classifier can be evaluated on it as is. We split each class's
10 images into 6 train / 1 val / 3 test:

* train (6,000 images): the images that patches are optimized on;
* val (1,000): early stopping and hyperparameter choices;
* test (3,000): every number we report.

Every image is resized (shorter side 256, bicubic) and center-cropped to 224x224, the standard ImageNet
evaluation transform (crop fraction 0.875), and stored as uint8. Downstream code works on float pixels
in [0, 1]; each model applies its own mean/std normalization (see ``models.py``), so the same patched
pixels reach every model.
"""

from __future__ import annotations

import json
import random
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
IMAGE_DIR = DATA_DIR / "imagenetv2-matched-frequency-format-val"
CACHE_DIR = DATA_DIR / "cache"
SPLIT_FILE = REPO_ROOT / "splits" / "imagenetv2_seed0.json"

ARCHIVE_URL = (
    "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/"
    "imagenetv2-matched-frequency.tar.gz"
)
ARCHIVE_SHA256 = "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c"

SPLIT_SIZES = {"train": 6, "val": 1, "test": 3}
IMAGE_SIZE = 224
RESIZE_SIZE = 256
NUM_CLASSES = 1000
TOASTER = 859  # ImageNet class index of "toaster", the target class of Brown et al. (2017)


def download(data_dir: Path = DATA_DIR) -> Path:
    """Download and extract ImageNetV2 matched-frequency (1.26 GB) unless it is already there."""
    image_dir = data_dir / IMAGE_DIR.name
    if image_dir.is_dir():
        return image_dir
    import hashlib

    archive = data_dir / "raw" / "imagenetv2-matched-frequency.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {ARCHIVE_URL} -> {archive}")
        urllib.request.urlretrieve(ARCHIVE_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise RuntimeError(f"Checksum mismatch for {archive}: {digest}")
    with tarfile.open(archive) as tar:
        tar.extractall(data_dir, filter="data")  # "data" filter rejects absolute and ../ paths
    return image_dir


def make_splits(seed: int = 0, image_dir: Path = IMAGE_DIR) -> dict[str, list[tuple[str, int]]]:
    """Split each class's images into train/val/test with a fixed seed.

    File names are sorted before shuffling, so the split depends only on the seed and the dataset.
    """
    rng = random.Random(seed)
    per_class = sum(SPLIT_SIZES.values())
    splits: dict[str, list[tuple[str, int]]] = {name: [] for name in SPLIT_SIZES}
    for label in range(NUM_CLASSES):
        files = sorted(p.name for p in (image_dir / str(label)).glob("*.jpeg"))
        if len(files) != per_class:
            raise ValueError(f"class {label}: expected {per_class} images, found {len(files)}")
        rng.shuffle(files)
        start = 0
        for name, n in SPLIT_SIZES.items():
            splits[name].extend((f"{label}/{f}", label) for f in files[start : start + n])
            start += n
    return splits


def load_splits(path: Path = SPLIT_FILE) -> dict[str, list[tuple[str, int]]]:
    """Read the committed split file, creating it (seed 0) if it does not exist yet."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_splits(seed=0), indent=0))
    raw = json.loads(path.read_text())
    return {name: [(rel, int(label)) for rel, label in items] for name, items in raw.items()}


def preprocess(path: Path) -> torch.Tensor:
    """Load one image as uint8 3x224x224: resize the shorter side to 256 (bicubic), center-crop 224."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = TF.resize(img, RESIZE_SIZE, interpolation=InterpolationMode.BICUBIC)
        img = TF.center_crop(img, IMAGE_SIZE)
        array = np.asarray(img, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def load_split_tensors(split: str, workers: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images uint8 Nx3x224x224, labels int64 N) for a split, cached in data/cache/."""
    cache = CACHE_DIR / f"{split}.pt"
    if cache.exists():
        blob = torch.load(cache)
        return blob["images"], blob["labels"]
    items = load_splits()[split]
    image_dir = download()
    with ThreadPoolExecutor(workers) as pool:  # PIL releases the GIL while decoding
        images = list(pool.map(lambda item: preprocess(image_dir / item[0]), items))
    images_t = torch.stack(images)
    labels_t = torch.tensor([label for _, label in items], dtype=torch.long)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images_t, "labels": labels_t}, cache)
    return images_t, labels_t


def to_float(images_u8: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """uint8 [0, 255] -> float32 [0, 1] on ``device``."""
    return images_u8.to(device, non_blocking=True).float().div_(255.0)
