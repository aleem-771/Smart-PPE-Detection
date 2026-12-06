"""Live webcam PPE detection in the browser (streamlit-webrtc) with a live detections table."""
import sys, threading, time
from pathlib import Path

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from config import DETECTOR_PATH, CLASS_NAMES  # noqa: E402

st.set_page_config(page_title="Live Webcam - PPE Detection", page_icon="📹", layout="wide")
st.title("📹 Live Webcam PPE Detection")
st.caption("Your browser sends webcam frames to the YOLO11n model, which draws the detections live.")

with st.sidebar:
    st.header("Settings")
    weights = st.text_input("Model weights", str(DETECTOR_PATH))
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
    imgsz = st.select_slider("Inference size (smaller = faster)", options=[320, 416, 480, 640], value=480)

if not Path(weights).exists():
    st.error(f"Weights not found at `{weights}`. Train the detector first.")
    st.stop()


@st.cache_resource
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource
def shared_state():
    """State shared between the Streamlit script and the video thread."""
    return {"lock": threading.Lock(), "conf": 0.35, "imgsz": 480,
            "counts": {n: 0 for n in CLASS_NAMES}, "detections": []}


model = load_model(weights)
state = shared_state()
with state["lock"]:
    state["conf"], state["imgsz"] = conf, int(imgsz)


def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    with state["lock"]:
        c, s = state["conf"], state["imgsz"]
    res = model.predict(img, conf=c, imgsz=s, verbose=False)[0]
    ids = res.boxes.cls.int().tolist()
    confs = res.boxes.conf.tolist()
    boxes = res.boxes.xyxy.tolist()
    rows = [{"class": res.names[i], "confidence": round(cf, 3),
             "box (x1,y1,x2,y2)": [int(v) for v in b]}
            for i, cf, b in zip(ids, confs, boxes)]
    with state["lock"]:
        for n in CLASS_NAMES:
            state["counts"][n] = sum(1 for i in ids if res.names[i] == n)
        state["detections"] = rows
    return av.VideoFrame.from_ndarray(res.plot(), format="bgr24")


ctx = webrtc_streamer(
    key="ppe-live",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": {"width": 960, "height": 540}, "audio": False},
    video_frame_callback=video_frame_callback,
    async_processing=True,
)

c1, c2, c3, c4 = st.columns(4)
t_slot, p_slot, h_slot, v_slot = c1.empty(), c2.empty(), c3.empty(), c4.empty()
st.subheader("Detections in current frame")
table_slot = st.empty()

if ctx.state.playing:
    while ctx.state.playing:
        with state["lock"]:
            counts = dict(state["counts"])
            rows = list(state["detections"])
        t_slot.metric("Total objects", len(rows))
        p_slot.metric("Persons", counts["person"])
        h_slot.metric("Hardhats", counts["hardhat"])
        v_slot.metric("Safety vests", counts["safety_vest"])
        if rows:
            table_slot.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            table_slot.info("No objects detected in the current frame.")
        time.sleep(0.5)
else:
    st.info("Click **START** above and allow camera access in your browser.")