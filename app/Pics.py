"""Phase 7 - Streamlit demo: upload an image, run YOLO11n, view/download results."""
import io, sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import DETECTOR_PATH, CLASS_NAMES  # noqa: E402

st.set_page_config(page_title="Pics - Smart PPE Detection", page_icon="🖼️", layout="wide")
st.title("🦺 Smart PPE Detection System")
st.caption("YOLO11n detects persons, hardhats and safety vests in construction-site images.")


@st.cache_resource
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


with st.sidebar:
    st.header("Settings")
    weights = st.text_input("Model weights", str(DETECTOR_PATH))
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)

if not Path(weights).exists():
    st.error(f"Weights not found at `{weights}`. Train the detector first: `python src/train_detector.py`")
    st.stop()

model = load_model(weights)
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    left, right = st.columns(2)
    left.subheader("Uploaded image"); left.image(image, use_container_width=True)

    with st.spinner("Detecting..."):
        res = model.predict(np.array(image), conf=conf, iou=iou, verbose=False)[0]
    annotated = Image.fromarray(res.plot()[..., ::-1])       # BGR -> RGB
    right.subheader("Detections"); right.image(annotated, use_container_width=True)

    names = res.names
    cls_ids = res.boxes.cls.int().tolist()
    confs = res.boxes.conf.tolist()
    counts = {n: sum(1 for c in cls_ids if names[c] == n) for n in CLASS_NAMES}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total objects", len(cls_ids))
    c2.metric("Persons", counts["person"])
    c3.metric("Hardhats", counts["hardhat"])
    c4.metric("Safety vests", counts["safety_vest"])

    if cls_ids:
        df = pd.DataFrame({"class": [names[c] for c in cls_ids], "confidence": np.round(confs, 3),
                           "box (x1,y1,x2,y2)": [list(map(int, b)) for b in res.boxes.xyxy.tolist()]})
        st.dataframe(df, use_container_width=True)

    buf = io.BytesIO(); annotated.save(buf, format="PNG")
    st.download_button("⬇️ Download annotated image", buf.getvalue(), "ppe_detection.png", "image/png")
    st.info("Note: objects are detected independently. A detected hardhat is not verified to be worn by a detected person.")
else:
    st.info("Upload a construction-site image to begin.")
