"""Phase 6 - evaluate YOLO11n on the test split and save sample predictions."""
import json
from ultralytics import YOLO
from config import *


def main():
    if not DETECTOR_PATH.exists():
        raise SystemExit("Train first: python src/train_detector.py")
    model = YOLO(str(DETECTOR_PATH))
    split = "test" if find_splits()["test"] else "val"
    m = model.val(data=str(DATA_YAML), split=split, imgsz=640, plots=True,
                  project=str(RUNS_DIR), name="eval", exist_ok=True)
    metrics = dict(split=split, precision=float(m.box.mp), recall=float(m.box.mr),
                   mAP50=float(m.box.map50), mAP50_95=float(m.box.map),
                   per_class_mAP50_95={n: float(v) for n, v in zip(m.names.values(), m.box.maps)})
    print(json.dumps(metrics, indent=2))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "detector_metrics.json").write_text(json.dumps(metrics, indent=2))

    imgs = list_images(find_splits()[split][0])[:20]
    model.predict([str(p) for p in imgs], conf=0.25, save=True,
                  project=str(RESULTS_DIR), name="predictions", exist_ok=True)
    print(f"Sample predictions saved to {RESULTS_DIR/'predictions'}")
    print(f"Confusion matrix + curves: {RUNS_DIR/'eval'}")


if __name__ == "__main__":
    main()
