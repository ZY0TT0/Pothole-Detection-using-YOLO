# app.py — Clean UI, colored buttons, removed demo, fixed deprecation warning
import os
import tempfile
import cv2
import numpy as np
import streamlit as st
from collections import deque

# --- Model imports ---
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except Exception:
    ONNX_AVAILABLE = False

# ---------- Config ----------
PT_MODEL_PATH = r"D:\\GPU\\Major\\runs\\segment\\train\\weights\\best.pt"
ONNX_MODEL_PATH = r"D:\\GPU\\Major\\runs\\segment\\train\\weights\\best.onnx"
INPUT_SIZE = 640

# tuned defaults
CONF_THRESH = 0.10
MASK_THRESH = 0.30
IOU_THRESH = 0.45
FRAME_SKIP_DEFAULT = 1

# ---------- Page config ----------
st.set_page_config(page_title="Pothole Detection and Damage Assessment", layout="wide", initial_sidebar_state="collapsed")

# ---------- CSS (simplified background, colored buttons) ----------
st.markdown(
    """
    <style>
      /* simple dark background, less colorful */
      .stApp { background-color: #0b0f14; color: #e6eef8; }

      /* card style */
      .card {
        background: rgba(255,255,255,0.02);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.6);
        margin-bottom: 12px;
      }

      /* header */
      .page-title { font-size: 30px; font-weight:800; color:#ffffff; margin-bottom:6px; }
      .subtitle { color:#9fb0d5; margin-bottom:12px; }

      /* Buttons: Process (green), Clear (red), Download (purple) */
      /* Streamlit renders buttons as <button> inside the component; this targets generic buttons */
      div.stButton > button:first-child {
        background: linear-gradient(90deg,#16a34a,#059669);
        color: white;
        border-radius: 8px;
        padding: 8px 14px;
        font-weight:700;
      }
      /* Clear button (second button in same container) -- use nth-of-type selector */
      div.stButton > button:nth-of-type(2) {
        background: linear-gradient(90deg,#ef4444,#dc2626);
        color: white;
        border-radius: 8px;
        padding: 8px 14px;
        font-weight:700;
      }
      /* Download buttons (download_button) - use specific class if available */
      button[kind="secondary"] {
        background: linear-gradient(90deg,#7c3aed,#a78bfa) !important;
        color:white !important;
      }

      /* status box style */
      .status-box {
        background: rgba(46,125,50,0.15);
        border-left: 4px solid rgba(46,125,50,0.8);
        padding: 10px;
        border-radius: 6px;
        color: #cfeee0;
      }

      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
col1, col2 = st.columns([4,1])
with col1:
    st.markdown('<div class="page-title">🚧 Pothole Detection and Damage Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload a video or image → press Process → download the annotated output</div>', unsafe_allow_html=True)
with col2:
    # keep small logo or nothing
    st.write("")

# ---------- Layout: left (upload) / right (output) ----------
left, right = st.columns([1, 1.2])

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Upload")
    uploaded = st.file_uploader("Choose image or video (JPG / PNG / MP4 / AVI / MOV)", type=["jpg","jpeg","png","mp4","avi","mov"])
    st.markdown("You can process large videos; processing happens server-side.")
    st.write("")  # spacing

    # Buttons (styled via CSS above)
    process_btn = st.button("Process ▶")
    clear_btn = st.button("Clear")

    # Advanced (hidden by default)
    with st.expander("Advanced (for developers)", expanded=False):
        st.write("These are developer options. Leave closed for regular users.")
        CONF = st.number_input("Confidence threshold", 0.01, 0.9, value=CONF_THRESH, step=0.01, format="%.2f")
        MASK = st.number_input("Mask threshold", 0.01, 0.9, value=MASK_THRESH, step=0.01, format="%.2f")
        NMS_IOU = st.number_input("NMS IoU", 0.01, 0.95, value=IOU_THRESH, step=0.01, format="%.2f")
        FRAME_SKIP = st.number_input("Frame skip (1 = all frames)", min_value=1, max_value=30, value=FRAME_SKIP_DEFAULT)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    status_area = st.empty()
    output_area = st.empty()
    download_area = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# ---------- Load models quietly ----------
use_pt = False
model_pt = None
session_onnx = None
if ULTRALYTICS_AVAILABLE and os.path.isfile(PT_MODEL_PATH):
    try:
        model_pt = YOLO(PT_MODEL_PATH)
        use_pt = True
    except Exception:
        use_pt = False

if not use_pt and ONNX_AVAILABLE and os.path.isfile(ONNX_MODEL_PATH):
    try:
        providers = ["CUDAExecutionProvider","CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        session_onnx = ort.InferenceSession(ONNX_MODEL_PATH, providers=providers)
    except Exception:
        session_onnx = None

# ---------- Helpers ----------
_sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))

def preprocess_image_bgr(img_bgr, target=INPUT_SIZE):
    img = cv2.resize(img_bgr, (target, target))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    blob = img.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2,0,1))[None, ...]
    return blob

def contour_mask_area_from_binary(binary_mask):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = sum(cv2.contourArea(c) for c in contours)
    return total, contours

def draw_color_outline_and_fill(img, contours, fill_color=(200,190,255), outline_color=(35,120,255)):
    out = img.copy()
    overlay = out.copy()
    cv2.drawContours(overlay, contours, -1, fill_color, thickness=-1)
    cv2.addWeighted(overlay, 0.36, out, 0.64, 0, out)
    cv2.drawContours(out, contours, -1, outline_color, thickness=3, lineType=cv2.LINE_AA)
    return out

def annotate_image_from_ultralytics(result, orig_bgr):
    out = orig_bgr.copy()
    masks = getattr(result, "masks", None)
    total_mask = 0.0
    if masks is None:
        return out, 0.0
    try:
        mask_arrs = masks.data.cpu().numpy()
    except Exception:
        mask_arrs = np.array(masks.data)
    h, w = orig_bgr.shape[:2]
    for mask in mask_arrs:
        mask_bin = (mask > 0.5).astype(np.uint8) * 255
        if mask_bin.shape[:2] != (h, w):
            mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
        area, contours = contour_mask_area_from_binary(mask_bin)
        total_mask += area
        out = draw_color_outline_and_fill(out, contours, fill_color=(255,220,200), outline_color=(255,90,80))
    pct = (total_mask / (h * w)) * 100.0 if h * w > 0 else 0.0
    return out, pct

def decode_onnx_and_annotate(frame_bgr, session, conf_th=CONF_THRESH, mask_th=MASK_THRESH):
    h, w = frame_bgr.shape[:2]
    blob = preprocess_image_bgr(frame_bgr, target=INPUT_SIZE).astype(np.float32)
    input_name = session.get_inputs()[0].name
    preds = session.run(None, {input_name: blob})
    if len(preds) < 2:
        return frame_bgr, 0.0
    pred0, proto = preds[0], preds[1]
    arr = np.array(pred0)[0].T
    if arr.shape[1] < 36:
        return frame_bgr, 0.0
    mask_coeffs = arr[:, -32:]
    xywh = arr[:, 0:4]
    obj = arr[:, 4]
    cls_scores = arr[:, 5: arr.shape[1]-32] if arr.shape[1] > 36 else None
    if cls_scores is not None and cls_scores.size > 0:
        class_idx = np.argmax(cls_scores, axis=1)
        class_conf = cls_scores[np.arange(len(cls_scores)), class_idx]
        scores = obj * class_conf
    else:
        scores = obj.copy()
    keep = np.where(scores > conf_th)[0]
    out = frame_bgr.copy()
    total_mask = 0.0
    for i in keep:
        coeff = mask_coeffs[i]
        p = np.array(proto)
        if p.ndim == 4 and p.shape[0] == 1:
            p = p[0]
        C, Hm, Wm = p.shape
        proto_flat = p.reshape(C, -1)
        mask_flat = np.dot(coeff.reshape(1, -1), proto_flat).reshape(Hm, Wm)
        mask_sig = _sigmoid(mask_flat)
        mask_bin = (mask_sig > mask_th).astype(np.uint8) * 255
        mask_up = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
        area, contours = contour_mask_area_from_binary(mask_up)
        total_mask += area
        if contours:
            out = draw_color_outline_and_fill(out, contours, fill_color=(200,230,255), outline_color=(30,120,240))
    pct = (total_mask / (h * w)) * 100.0 if h * w > 0 else 0.0
    return out, pct

# ---------- Processing functions ----------
def process_image_bytes(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Could not decode image.")
    if use_pt and model_pt is not None:
        res = model_pt.predict(source=frame, imgsz=INPUT_SIZE, conf=CONF_THRESH)[0]
        annotated, pct = annotate_image_from_ultralytics(res, frame)
    elif session_onnx is not None:
        annotated, pct = decode_onnx_and_annotate(frame, session_onnx, conf_th=CONF_THRESH, mask_th=MASK_THRESH)
    else:
        raise RuntimeError("No model loaded.")
    return annotated, pct

def process_video_file(tmp_path):
    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4"); out_path = tmp_out.name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v"); writer = cv2.VideoWriter(out_path, fourcc, fps, (w,h))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    progress = st.progress(0)
    i = 0; first_thumb = None; dq = deque(maxlen=10)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        i += 1
        # process every frame (no skip by default)
        if use_pt and model_pt is not None:
            res = model_pt.predict(source=frame, imgsz=INPUT_SIZE, conf=CONF_THRESH)[0]
            annotated, pct = annotate_image_from_ultralytics(res, frame)
        elif session_onnx is not None:
            annotated, pct = decode_onnx_and_annotate(frame, session_onnx, conf_th=CONF_THRESH, mask_th=MASK_THRESH)
        else:
            writer.release(); cap.release(); raise RuntimeError("No model loaded.")
        dq.append(pct); sm = sum(dq) / len(dq)
        text = f"Road Damage: {sm:.2f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(annotated, (10,10), (20 + tw, 30 + th), (0,0,255), thickness=-1)
        cv2.putText(annotated, text, (15, 30 + th//2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2, cv2.LINE_AA)
        writer.write(annotated)
        if i == 1:
            first_thumb = annotated.copy()
        if frame_count > 0:
            progress.progress(min(i / frame_count, 1.0))
    writer.release(); cap.release(); progress.empty()
    return out_path, first_thumb

# ---------- UI actions ----------
if process_btn:
    status_area.info("Processing — please wait...")
    try:
        if uploaded is None:
            status_area.error("No file selected. Please upload an image or video.")
        else:
            data = uploaded.read()
            ext = os.path.splitext(uploaded.name.lower())[1]
            tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp_file.write(data); tmp_file.flush(); tmp_file.close()
            if ext in [".jpg", ".jpeg", ".png"]:
                annotated, pct = process_image_bytes(data)
                status_area.markdown(f'<div class="status-box">Done — Road damage: {pct:.2f}%</div>', unsafe_allow_html=True)
                # use_container_width to avoid deprecation warning
                output_area.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                _, enc = cv2.imencode(".jpg", annotated)
                download_area.download_button("⬇️ Download annotated image", enc.tobytes(), file_name="annotated.jpg", mime="image/jpeg")
            else:
                outpath, thumb = process_video_file(tmp_file.name)
                status_area.markdown('<div class="status-box">Done — video processed</div>', unsafe_allow_html=True)
                if thumb is not None:
                    output_area.image(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB), use_container_width=True, caption="Annotated — first frame")
                with open(outpath, "rb") as f:
                    vid_bytes = f.read()
                download_area.download_button("⬇️ Download annotated video", data=vid_bytes, file_name="annotated_pothole_video.mp4", mime="video/mp4")
                try: os.remove(outpath)
                except: pass
            try: os.remove(tmp_file.name)
            except: pass
    except Exception as e:
        status_area.error(f"Processing failed: {e}")

if clear_btn:
    status_area.empty(); output_area.empty(); download_area.empty(); st.success("Cleared results")

# ---------- footer ----------
st.markdown("---")
st.markdown('<div style="text-align:center;color:#9fb0d5">Made with YOLOv8n-seg and Streamlit</div>', unsafe_allow_html=True)
