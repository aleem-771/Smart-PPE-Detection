"""Phase 3 - ResNet18 transfer learning on the crop dataset."""
import argparse, json, time
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet stats


def get_transforms(size=224):
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return train_tf, eval_tf


def build_model(num_classes=3, pretrained=True):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    loss_sum = correct = n = 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return loss_sum / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()

    if not (CLS_DIR / "train").exists():
        raise SystemExit("Run `python src/preprocessing.py` first.")
    device = pick_device()
    print("Device:", device)
    train_tf, eval_tf = get_transforms()
    train_ds = datasets.ImageFolder(CLS_DIR / "train", train_tf)
    val_ds = datasets.ImageFolder(CLS_DIR / "val", eval_tf)
    assert train_ds.classes == sorted(CLASS_NAMES), train_ds.classes
    train_dl = DataLoader(train_ds, a.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, a.batch, num_workers=2)

    model = build_model(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    MODELS_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)
    best = 0.0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_dl, criterion, device, optimizer)
        vl, va = run_epoch(model, val_dl, criterion, device)
        for k, v in zip(hist, (tl, ta, vl, va)):
            hist[k].append(v)
        if va > best:
            best = va
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, CLASSIFIER_PATH)
        print(f"Epoch {ep:02d}/{a.epochs} | train loss {tl:.4f} acc {ta:.3f} | "
              f"val loss {vl:.4f} acc {va:.3f} | {time.time()-t0:.0f}s")

    (RESULTS_DIR / "classifier_history.json").write_text(json.dumps(hist, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, m in enumerate(("loss", "acc")):
        ax[i].plot(hist[f"train_{m}"], label="train"); ax[i].plot(hist[f"val_{m}"], label="val")
        ax[i].set_title(m); ax[i].set_xlabel("epoch"); ax[i].legend()
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "classifier_training_curves.png", dpi=150)
    print(f"Best val acc {best:.3f}. Model saved to {CLASSIFIER_PATH}")


if __name__ == "__main__":
    main()
