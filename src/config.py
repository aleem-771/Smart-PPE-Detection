"""Shared paths, class names and dataset-discovery helpers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
ORIGINAL_DIR = DATASET_DIR / "original"
CLS_DIR = DATASET_DIR / "classification"
DATA_YAML = DATASET_DIR / "data.yaml"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"

CLASS_NAMES = ["person", "hardhat", "safety_vest"]   # YOLO ids 0, 1, 2
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASSIFIER_PATH = MODELS_DIR / "resnet18_ppe.pt"
DETECTOR_PATH = MODELS_DIR / "yolo11n_ppe.pt"

SPLIT_ALIASES = {
    "train": {"train", "training"},
    "val": {"val", "valid", "validation"},
    "test": {"test", "testing"},
}


def _alias_of(name: str):
    for split, names in SPLIT_ALIASES.items():
        if name.lower() in names:
            return split
    return None


def find_splits(root: Path = ORIGINAL_DIR) -> dict:
    """Return {'train': [image_dir, ...], 'val': [...], 'test': [...]}.

    Supports both  <split>/images  and  images/<split>  layouts anywhere under `root`.
    """
    splits = {"train": [], "val": [], "test": []}
    for img_dir in root.rglob("images"):
        if not img_dir.is_dir():
            continue
        sub = [d for d in img_dir.iterdir() if d.is_dir() and _alias_of(d.name)]
        if sub:                                   # layout: images/<split>
            for d in sub:
                splits[_alias_of(d.name)].append(d)
        elif _alias_of(img_dir.parent.name):      # layout: <split>/images
            splits[_alias_of(img_dir.parent.name)].append(img_dir)
    return {k: sorted(set(v)) for k, v in splits.items()}


def list_images(img_dir: Path):
    return sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_path_for(img_path: Path) -> Path:
    """Replace the last 'images' path component with 'labels' and use .txt."""
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_labels(label_file: Path):
    """Parse YOLO box lines -> [(cls, cx, cy, w, h)] (normalised)."""
    rows = []
    if not label_file.exists():
        return rows
    for line in label_file.read_text().splitlines():
        p = line.split()
        if len(p) != 5:           # skip empty / polygon lines
            continue
        try:
            rows.append((int(float(p[0])), *map(float, p[1:])))
        except ValueError:
            continue
    return rows


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
