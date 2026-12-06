# Smart PPE Detection System
### AI-based workplace safety monitoring using computer vision and deep learning
## Author
##  – Aleem - / AI Student

## GitHub: https://github.com/aleem-771

Detects **Person**, **Hardhat** and **Safety Vest** in construction-site images using two models:

1. **ResNet18** (transfer learning) – classifies individual crops into the 3 classes.
2. **YOLO11n** – detects and localises the objects in full images.

A **Streamlit** app lets you upload an image and view/download the annotated result.

## Project structure
```
Smart-PPE-Detection/
├── app/Pics.py                  # Streamlit web app
├── src/
│   ├── config.py               # paths, class names, dataset discovery
│   ├── eda.py                  # Phase 1: dataset exploration
│   ├── preprocessing.py        # Phase 2: data.yaml + crop dataset
│   ├── train_classifier.py     # Phase 3: ResNet18
│   ├── evaluate_classifier.py  # Phase 4
│   ├── train_detector.py       # Phase 5: YOLO11n
│   └── evaluate_detector.py    # Phase 6
├── dataset/original/           # put the dataset here
├── models/                     # trained weights are saved here
├── results/                    # metrics, plots, sample predictions
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```
For GPU training, install the CUDA build of PyTorch first from https://pytorch.org.

## Dataset
Download **`atharion-v1.0-public.zip`** (94 MB) from the
[v1.0 release](https://github.com/atharion-team/ppe-dataset-v1/releases/tag/v1.0)
(the git repo itself holds only metadata, not the images) and unzip it into `dataset/original/`:
```bash
unzip atharion-v1.0-public.zip -d dataset/original
```
SHA-256: `f5f6f1966c4bdfff4151ee68fa0da21f446e1b788d15280e5f70028c69ec88c5`

1,130 images (train 791 / valid 170 / test 169), 5,355 boxes, YOLO format.
**Licence:** mixed AGPL-3.0 and CC BY 4.0. Keep the dataset's `NOTICE.md` and attribute both sources.
The splits are leakage-free (assigned by scene group); the pipeline keeps the original splits, so crops
from one image never land in different splits.

## Run the pipeline
```bash
python src/eda.py                  # optional: dataset statistics + plots
python src/preprocessing.py        # creates dataset/data.yaml and dataset/classification/
python src/train_classifier.py     # ResNet18: 15 epochs, batch 16, Adam, lr 1e-4
python src/evaluate_classifier.py
python src/train_detector.py       # YOLO11n: 50 epochs, 640px, batch 4
python src/evaluate_detector.py
streamlit run app/Pics.py
```
Options: `--epochs`, `--batch`, `--lr` (classifier) and `--epochs`, `--batch`, `--imgsz` (detector).
If YOLO runs out of GPU memory keep `--batch 4` or lower; on CPU try `--epochs 20`.

## Outputs
| File | Content |
|---|---|
| `models/resnet18_ppe.pt` | best classifier (by val accuracy) |
| `models/yolo11n_ppe.pt` | best detector weights |
| `results/classifier_*` | metrics JSON, report, confusion matrix, training curves |
| `results/detector_metrics.json` | precision, recall, mAP50, mAP50-95 |
| `results/predictions/` | annotated test images |
| `runs/` | full Ultralytics logs, curves, confusion matrix |

## Results
### Classification (ResNet18, test crops)

| Metric | Result |
|---|---|
| Accuracy | 0.00 |
| Precision (macro) | 0.00 |
| Recall (macro) | 0.00 |
| F1-score (macro) | 0.00 |

### Object detection (YOLO11n, test split: 169 images)

| Metric | Result |
|---|---|
| Precision | 0.888 |
| Recall | 0.761 |
| mAP50 | 0.840 |
| mAP50-95 | 0.484 |

Per-class mAP50-95:

| Class | mAP50-95 |
|---|---|
| Person | 0.429 |
| Hardhat | 0.474 |
| Safety Vest | 0.550 |

## Limitations
- The detector finds PPE **independently**; a detected hardhat is not verified to be worn by a detected person.
- The dataset has no "no-hardhat" class and is mostly staged photos, not CCTV – expect a drop on real site cameras.
- Small/occluded objects may be missed.
- Educational prototype – not for real-world safety decisions.

## Future improvements
Associate PPE with each worker (geometric rules) to flag violations, webcam/video mode, worker tracking,
violation reports, detection history database, admin dashboard.

## Author
**Arslan Haider** – Computer Science / Cybersecurity student

## Acknowledgements
Atharion PPE Detection Dataset, PyTorch, Ultralytics, OpenCV, Streamlit.
(Note: Ultralytics YOLO is AGPL-3.0 licensed.)
