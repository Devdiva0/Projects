import csv
import io
from datetime import datetime
from pathlib import Path

import dlib
import face_recognition_models
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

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


def compute_face_encodings(image_rgb: np.ndarray, rects=None):
    """Return (rects, 128-D face encodings) for all detected faces in an RGB numpy array."""
    detector, pose_predictor, face_encoder = load_models()
    if rects is None:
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


def recognize_faces(image_rgb: np.ndarray, known_encodings, known_names, tolerance: float = 0.6):
    """Detect and match faces in an RGB image, returning annotated image and matched names."""
    pil_full = Image.fromarray(image_rgb)
    small_w = max(1, pil_full.width // 4)
    small_h = max(1, pil_full.height // 4)
    small_frame = np.array(pil_full.resize((small_w, small_h)))

    rects, face_encodings = compute_face_encodings(small_frame)

    annotated = pil_full.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    recognized_names = []

    for rect, face_encoding in zip(rects, face_encodings):
        name = "Unknown"
        if known_encodings:
            distances = np.linalg.norm(np.array(known_encodings) - face_encoding, axis=1)
            best_idx = int(np.argmin(distances))
            if distances[best_idx] <= tolerance:
                name = known_names[best_idx]
                recognized_names.append(name)

        top = max(0, rect.top() * 4)
        right = min(pil_full.width, rect.right() * 4)
        bottom = min(pil_full.height, rect.bottom() * 4)
        left = max(0, rect.left() * 4)

        color = (0, 200, 0) if name != "Unknown" else (220, 50, 50)
        draw.rectangle([left, top, right, bottom], outline=color, width=3)
        label = f"{name} Present" if name != "Unknown" else "Unknown"
        draw.text((left, max(top - 16, 4)), label, fill=color, font=font)

    return np.array(annotated), recognized_names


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

    if "attendance" not in st.session_state:
        st.session_state["attendance"] = []
    if "present_names" not in st.session_state:
        st.session_state["present_names"] = set()

    st.caption(f"Loaded reference faces: {', '.join(known_names) if known_names else 'None'}")

    source_mode = st.radio("Input source", ["Camera", "Upload Image"], horizontal=True)
    uploaded = (
        st.camera_input("Take a photo for attendance")
        if source_mode == "Camera"
        else st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    )

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        rgb_img = np.array(pil_img)

        with st.spinner("Recognizing faces..."):
            annotated_img, matched = recognize_faces(rgb_img, known_encodings, known_names)

        st.image(annotated_img, caption="Detection Result", width="stretch")

        if matched:
            now_str = datetime.now().strftime("%H:%M:%S")
            newly_marked = []
            for name in matched:
                if name not in st.session_state["present_names"]:
                    st.session_state["present_names"].add(name)
                    st.session_state["attendance"].append({"Name": name, "Time": now_str})
                    newly_marked.append(name)
            if newly_marked:
                st.success(f"Marked present: {', '.join(newly_marked)}")
            else:
                st.info(f"Already marked present: {', '.join(dict.fromkeys(matched))}")
        else:
            st.warning("No known faces recognized in this image.")

    st.subheader("Attendance Log")
    if st.session_state["attendance"]:
        st.table(st.session_state["attendance"])
        today = datetime.now().strftime("%Y-%m-%d")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Attendance CSV",
                data=build_csv_bytes(st.session_state["attendance"]),
                file_name=f"{today}.csv",
                mime="text/csv",
            )
        with col2:
            if st.button("Reset Attendance"):
                st.session_state["attendance"] = []
                st.session_state["present_names"] = set()
                st.rerun()
    else:
        st.write("No attendance recorded yet.")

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
