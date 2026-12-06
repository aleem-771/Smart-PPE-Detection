"""Phase 5 - fine-tune YOLO11n on the original YOLO-format dataset."""
import argparse, shutil
from ultralytics import YOLO
from config import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4, help="lower if you run out of GPU memory")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    if not DATA_YAML.exists():
        raise SystemExit("Run `python src/preprocessing.py` first (creates dataset/data.yaml).")

    model = YOLO("yolo11n.pt")                     # pretrained COCO weights (auto-downloaded)
    model.train(data=str(DATA_YAML), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                device=0 if pick_device() == "cuda" else pick_device(),
                project=str(RUNS_DIR), name="yolo11n_ppe", exist_ok=True, workers=2, plots=True)
    best = RUNS_DIR / "yolo11n_ppe" / "weights" / "best.pt"
    MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy(best, DETECTOR_PATH)
    print(f"Best weights copied to {DETECTOR_PATH}")


if __name__ == "__main__":
    main()
