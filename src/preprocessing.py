"""Phase 2 - build the YOLO data.yaml and the classification crop dataset.

The ORIGINAL train/val/test split is kept, so crops from one image never
end up in different splits (no data leakage).
"""
import shutil
import cv2
import pandas as pd
from config import *

PAD = 0.05       # extra context around each box (fraction of box size)
MIN_SIZE = 10    # skip crops smaller than this (pixels)


def write_data_yaml(splits):
    lines = [f"path: {DATASET_DIR.as_posix()}"]
    for key in ("train", "val", "test"):
        if splits[key]:
            lines.append(f"{key}: {splits[key][0].as_posix()}")
    lines.append(f"nc: {len(CLASS_NAMES)}")
    lines.append("names: [" + ", ".join(f"'{n}'" for n in CLASS_NAMES) + "]")
    DATA_YAML.write_text("\n".join(lines) + "\n")
    print(f"Wrote {DATA_YAML}")
    for key in ("train", "val", "test"):
        if len(splits[key]) > 1:
            print(f"  note: several '{key}' folders found; YOLO yaml uses the first. Edit data.yaml to list all.")


def extract_crops(splits):
    if CLS_DIR.exists():
        shutil.rmtree(CLS_DIR)
    counts, corrupted, skipped = [], [], 0
    for split, dirs in splits.items():
        for d in dirs:
            for img_path in list_images(d):
                img = cv2.imread(str(img_path))
                if img is None:
                    corrupted.append(str(img_path)); continue
                H, W = img.shape[:2]
                for i, (c, cx, cy, w, h) in enumerate(read_labels(label_path_for(img_path))):
                    if not 0 <= c < len(CLASS_NAMES):
                        continue
                    bw, bh = w * W, h * H
                    x1 = max(int(cx * W - bw / 2 - PAD * bw), 0)
                    y1 = max(int(cy * H - bh / 2 - PAD * bh), 0)
                    x2 = min(int(cx * W + bw / 2 + PAD * bw), W)
                    y2 = min(int(cy * H + bh / 2 + PAD * bh), H)
                    if (x2 - x1) < MIN_SIZE or (y2 - y1) < MIN_SIZE:
                        skipped += 1; continue
                    out = CLS_DIR / split / CLASS_NAMES[c]
                    out.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / f"{img_path.stem}_{i}.jpg"), img[y1:y2, x1:x2])
                    counts.append(dict(split=split, cls=CLASS_NAMES[c]))
    return pd.DataFrame(counts), corrupted, skipped


def main():
    splits = find_splits()
    if not any(splits.values()):
        raise SystemExit(f"No dataset found in {ORIGINAL_DIR}.\nDownload it first (README step 4).")
    for k, v in splits.items():
        print(f"{k}: {[str(x) for x in v]}")
    write_data_yaml(splits)
    df, corrupted, skipped = extract_crops(splits)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary = df.groupby(["split", "cls"]).size().unstack(fill_value=0)
    summary.to_csv(RESULTS_DIR / "classification_dataset_summary.csv")
    print("\nClassification crops:\n", summary)
    print(f"\nCorrupted images: {len(corrupted)} | tiny crops skipped: {skipped}")


if __name__ == "__main__":
    main()
