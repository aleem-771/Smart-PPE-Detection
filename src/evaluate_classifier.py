"""Phase 4 - evaluate the ResNet18 classifier on the held-out test crops."""
import json
import numpy as np, torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from train_classifier import build_model, get_transforms


def main():
    if not CLASSIFIER_PATH.exists():
        raise SystemExit("Train first: python src/train_classifier.py")
    device = pick_device()
    ckpt = torch.load(CLASSIFIER_PATH, map_location=device)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"]); model.to(device).eval()

    ds = datasets.ImageFolder(CLS_DIR / "test", get_transforms()[1])
    dl = DataLoader(ds, 32, num_workers=2)
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in dl:
            y_pred += model(x.to(device)).argmax(1).cpu().tolist(); y_true += y.tolist()

    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    metrics = dict(accuracy=acc, precision_macro=p, recall_macro=r, f1_macro=f, n_test=len(y_true))
    print(json.dumps(metrics, indent=2))
    report = classification_report(y_true, y_pred, target_names=ds.classes, zero_division=0)
    print(report)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "classifier_metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS_DIR / "classifier_report.txt").write_text(report)
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=ds.classes).plot(cmap="Blues")
    plt.title("Classifier confusion matrix (test)"); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "classifier_confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
