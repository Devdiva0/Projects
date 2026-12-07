import csv
import io
import threading
import time
from datetime import datetime
from pathlib import Path

import av
import dlib
import face_recognition_models
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

BASE_DIR = Path(__file__).resolve().parent
KNOWN_FACES = [
    ("Devangi", BASE_DIR / "devangi.jpeg"),
    ("Devid", BASE_DIR / "devid.jpg"),
    ("Shivi", BASE_DIR / "Shivi.jpg"),
]


@st.cache_resource
def load_models():
    """Load dlib face detector, 5-point landmark predictor, and ResNet face encoder."""
    detector = dlib.get_frontal_face_detector()
    pose_predictor = dlib.shape_predictor(
        face_recognition_models.pose_predictor_five_point_model_location()
    )
    face_encoder = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )
    return detector, pose_predictor, face_encoder


def compute_face_encodings(image_rgb: np.ndarray):
    """Return (rects, 128-D face encodings) for all detected faces in an RGB numpy array."""
    detector, pose_predictor, face_encoder = load_models()
    rects = detector(image_rgb, 1)
    encodings = []
    for rect in rects:
        landmarks = pose_predictor(image_rgb, rect)
        descriptor = face_encoder.compute_face_descriptor(image_rgb, landmarks, 1)
        encodings.append(np.array(descriptor))
    return rects, encodings


@st.cache_resource
def load_known_faces():
    """Load and encode reference face images once per app session."""
    encodings = []
    names = []
    for name, path in KNOWN_FACES:
        if not path.exists():
            continue
        image = np.array(Image.open(path).convert("RGB"))
        _, face_encs = compute_face_encodings(image)
        if face_encs:
            encodings.append(face_encs[0])
            names.append(name)
    return encodings, names


class AttendanceState:
    """Thread-safe attendance store shared between the WebRTC callback and Streamlit UI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.records = []
        self.present_names = set()
        self.last_status = None  # ("success" | "info" | "error", message)

    def record_detections(self, labels):
        now_str = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            if not labels:
                return
            if "Unauthorized User" in labels:
                self.last_status = ("error", "Unauthorized User detected!")
            registered = [lbl for lbl in labels if lbl != "Unauthorized User"]
            newly_marked = []
            for name in registered:
                if name not in self.present_names:
                    self.present_names.add(name)
                    self.records.append({"Name": name, "Time": now_str})
                    newly_marked.append(name)
            if newly_marked:
                self.last_status = ("success", f"Marked present: {', '.join(newly_marked)}")
            elif registered and "Unauthorized User" not in labels:
                unique = list(dict.fromkeys(registered))
                self.last_status = ("info", f"Already marked present: {', '.join(unique)}")

    def snapshot(self):
        with self.lock:
            return list(self.records), self.last_status

    def reset(self):
        with self.lock:
            self.records.clear()
            self.present_names.clear()
            self.last_status = None


@st.cache_resource
def get_attendance_state():
    return AttendanceState()


class FaceAttendanceProcessor(VideoProcessorBase):
    """Automatically detects faces in live camera frames and marks attendance."""

    def __init__(self, known_encodings, known_names, state: AttendanceState, tolerance: float = 0.6):
        self.known_encodings = known_encodings
        self.known_names = known_names
        self.state = state
        self.tolerance = tolerance
        self.last_check_ts = 0.0
        self.cached_boxes = []  # list of (left, top, right, bottom, label, color)
        self.font = ImageFont.load_default()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_rgb = frame.to_ndarray(format="rgb24")
        now = time.monotonic()

        if now - self.last_check_ts >= 0.6:
            self.last_check_ts = now
            pil_full = Image.fromarray(img_rgb)
            small_w = max(1, pil_full.width // 4)
            small_h = max(1, pil_full.height // 4)
            small_frame = np.array(pil_full.resize((small_w, small_h)))

            rects, face_encodings = compute_face_encodings(small_frame)
            boxes = []
            detected_labels = []

            for rect, face_encoding in zip(rects, face_encodings):
                label = "Unauthorized User"
                if self.known_encodings:
                    distances = np.linalg.norm(
                        np.array(self.known_encodings) - face_encoding, axis=1
                    )
                    best_idx = int(np.argmin(distances))
                    if distances[best_idx] <= self.tolerance:
                        label = self.known_names[best_idx]

                detected_labels.append(label)
                top = max(0, rect.top() * 4)
                right = min(pil_full.width, rect.right() * 4)
                bottom = min(pil_full.height, rect.bottom() * 4)
                left = max(0, rect.left() * 4)
                color = (0, 200, 0) if label != "Unauthorized User" else (220, 50, 50)
                boxes.append((left, top, right, bottom, label, color))

            self.cached_boxes = boxes
            if detected_labels:
                self.state.record_detections(detected_labels)

        if self.cached_boxes:
            pil_out = Image.fromarray(img_rgb)
            draw = ImageDraw.Draw(pil_out)
            for left, top, right, bottom, label, color in self.cached_boxes:
                draw.rectangle([left, top, right, bottom], outline=color, width=3)
                text = f"{label} Present" if label != "Unauthorized User" else "Unauthorized User"
                draw.text((left, max(top - 16, 4)), text, fill=color, font=self.font)
            img_rgb = np.array(pil_out)

        return av.VideoFrame.from_ndarray(img_rgb, format="rgb24")


def build_csv_bytes(records):
    """Serialize attendance records to UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Name", "Time"])
    for row in records:
        writer.writerow([row["Name"], row["Time"]])
    return buf.getvalue().encode("utf-8")


st.set_page_config(page_title="Face Recognition & Image Resizer", layout="centered")
st.title("Face Recognition Attendance & Image Resizer")

tab_attendance, tab_resizer = st.tabs(["Face Recognition Attendance", "Image Resizer"])

with tab_attendance:
    known_encodings, known_names = load_known_faces()
    attendance_state = get_attendance_state()

    st.caption(
        f"Registered users: {', '.join(known_names) if known_names else 'None'} | "
        "Stand in front of the camera for automatic attendance."
    )

    webrtc_streamer(
        key="face-attendance",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: FaceAttendanceProcessor(
            known_encodings, known_names, attendance_state
        ),
        async_processing=True,
    )

    @st.fragment(run_every=2)
    def render_attendance_panel():
        records, last_status = attendance_state.snapshot()
        if last_status:
            kind, msg = last_status
            if kind == "success":
                st.success(msg)
            elif kind == "error":
                st.error(msg)
            else:
                st.info(msg)

        st.subheader("Attendance Log")
        if records:
            st.table(records)
            today = datetime.now().strftime("%Y-%m-%d")
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    "Download Attendance CSV",
                    data=build_csv_bytes(records),
                    file_name=f"{today}.csv",
                    mime="text/csv",
                )
            with col2:
                if st.button("Reset Attendance"):
                    attendance_state.reset()
                    st.rerun()
        else:
            st.write("No attendance recorded yet.")

    render_attendance_panel()

with tab_resizer:
    st.subheader("Image Resizer")
    resize_upload = st.file_uploader(
        "Upload an image to resize (or leave empty to use Lily.jpg)",
        type=["jpg", "jpeg", "png"],
        key="resizer_upload",
    )
    scale_percent = st.slider("Scale (%)", min_value=10, max_value=200, value=50, step=5)

    sample_path = BASE_DIR / "Lily.jpg"
    img_source = resize_upload if resize_upload is not None else (sample_path if sample_path.exists() else None)

    if img_source is not None:
        orig_img = Image.open(img_source).convert("RGB")
        new_width = max(1, int(scale_percent * orig_img.width / 100))
        new_height = max(1, int(scale_percent * orig_img.height / 100))
        resized_pil = orig_img.resize((new_width, new_height), Image.Resampling.LANCZOS)

        st.caption(f"Original: {orig_img.width}x{orig_img.height} -> Resized: {new_width}x{new_height}")
        st.image(resized_pil, caption="Resized Image", width="stretch")

        out_buf = io.BytesIO()
        resized_pil.save(out_buf, format="JPEG")
        st.download_button(
            "Download Resized Image",
            data=out_buf.getvalue(),
            file_name="New_imag.jpg",
            mime="image/jpeg",
        )
    else:
        st.info("Upload an image to resize.")
