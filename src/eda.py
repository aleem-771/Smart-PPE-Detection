"""Phase 1 - dataset exploration: counts, image sizes, class distribution, corrupt files."""
import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *


def main():
    splits = find_splits()
    if not any(splits.values()):
        raise SystemExit(f"No dataset found in {ORIGINAL_DIR}. See README step 4.")
    RESULTS_DIR.mkdir(exist_ok=True)
    box_rows, img_rows, corrupted = [], [], []
    for split, dirs in splits.items():
        for d in dirs:
            for img_path in list_images(d):
                img = cv2.imread(str(img_path))
                if img is None:
                    corrupted.append(str(img_path)); continue
                h, w = img.shape[:2]
                boxes = read_labels(label_path_for(img_path))
                img_rows.append(dict(split=split, file=img_path.name, width=w, height=h, n_boxes=len(boxes)))
                for c, *_ in boxes:
                    box_rows.append(dict(split=split, cls=CLASS_NAMES[c] if 0 <= c < 3 else f"id{c}"))
    imgs, boxes = pd.DataFrame(img_rows), pd.DataFrame(box_rows)
    imgs.to_csv(RESULTS_DIR / "eda_images.csv", index=False)
    dist = boxes.groupby(["split", "cls"]).size().unstack(fill_value=0)
    dist.to_csv(RESULTS_DIR / "eda_class_distribution.csv")
    print("Images per split:\n", imgs.groupby("split").size(), "\n")
    print("Boxes per split/class:\n", dist, "\n")
    print("Image size stats:\n", imgs[["width", "height", "n_boxes"]].describe().round(1), "\n")
    print(f"Corrupted images: {len(corrupted)}")
    dist.T.plot(kind="bar", figsize=(7, 4), title="Bounding boxes per class")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "eda_class_distribution.png", dpi=150)


if __name__ == "__main__":
    main()
