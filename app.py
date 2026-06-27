from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from multi_face_detection_studio.detections import detections_to_rows
from multi_face_detection_studio.detector import YuNetFaceDetector
from multi_face_detection_studio.model_assets import (
    DEFAULT_MODEL_PATH,
    validate_model,
)
from multi_face_detection_studio.rendering import (
    annotate_faces,
    encode_jpeg,
    resize_to_max_dimension,
)
from multi_face_detection_studio.video import process_video


st.set_page_config(page_title="Multi-Face Detection Studio", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; max-width: 1220px; }
    [data-testid="stMetricValue"] { font-size: 1.25rem; }
    div[data-testid="stDataFrame"] { border: 1px solid #dce3df; border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_detector(
    model_path: str,
    score_threshold: float,
    nms_threshold: float,
    top_k: int,
) -> YuNetFaceDetector:
    return YuNetFaceDetector(
        model_path=model_path,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        top_k=top_k,
    )


def image_to_bgr(image: Image.Image) -> np.ndarray:
    image_rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(image_rgb[..., ::-1])


def render_detection_table(
    rows: list[dict[str, float | int]],
    stem: str,
) -> None:
    if not rows:
        st.info("No faces detected at the current threshold.")
        return

    dataframe = pd.DataFrame(rows)
    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True,
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "confidence",
                min_value=0,
                max_value=1,
                format="%.2f",
            ),
        },
    )

    json_col, csv_col = st.columns(2)
    json_col.download_button(
        "Download JSON",
        data=json.dumps(rows, indent=2),
        file_name=f"{stem}_faces.json",
        mime="application/json",
        use_container_width=True,
    )
    csv_col.download_button(
        "Download CSV",
        data=dataframe.to_csv(index=False),
        file_name=f"{stem}_faces.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_image_result(
    image: Image.Image,
    detector: YuNetFaceDetector,
    max_dimension: int,
    show_landmarks: bool,
    show_labels: bool,
    privacy_mode: str,
    stem: str,
) -> None:
    image_bgr = resize_to_max_dimension(
        image_to_bgr(image),
        max_dimension=max_dimension,
    )
    faces = detector.detect(image_bgr)
    rows = detections_to_rows(faces)
    annotated_bgr = annotate_faces(
        image_bgr,
        faces,
        show_landmarks=show_landmarks,
        show_labels=show_labels,
        privacy_mode=privacy_mode,
    )

    average_confidence = (
        sum(face.confidence for face in faces) / len(faces)
        if faces
        else 0.0
    )
    metrics = st.columns(3)
    metrics[0].metric("Faces", len(faces))
    metrics[1].metric("Average confidence", f"{average_confidence:.2f}")
    metrics[2].metric(
        "Image size",
        f"{image_bgr.shape[1]} x {image_bgr.shape[0]}",
    )

    input_col, result_col = st.columns(2)
    input_col.image(
        image_bgr[..., ::-1],
        caption="Input",
        use_container_width=True,
    )
    result_col.image(
        annotated_bgr[..., ::-1],
        caption="Detected faces",
        use_container_width=True,
    )
    result_col.download_button(
        "Download annotated image",
        data=encode_jpeg(annotated_bgr),
        file_name=f"{stem}_annotated.jpg",
        mime="image/jpeg",
        use_container_width=True,
    )
    render_detection_table(rows, stem=stem)


def main() -> None:
    st.title("Multi-Face Detection Studio")

    with st.sidebar:
        score_threshold = st.slider(
            "Confidence",
            min_value=0.10,
            max_value=0.95,
            value=0.65,
            step=0.05,
        )
        nms_threshold = st.slider(
            "NMS IoU",
            min_value=0.10,
            max_value=0.90,
            value=0.30,
            step=0.05,
        )
        max_dimension = st.select_slider(
            "Maximum image dimension",
            options=[640, 960, 1280, 1600, 2048],
            value=1280,
        )
        show_landmarks = st.toggle("Show landmarks", value=True)
        show_labels = st.toggle("Show labels", value=False)
        privacy_label = st.selectbox(
            "Privacy",
            ["No anonymization", "Blur faces", "Pixelate faces"],
        )
        source_type = st.radio(
            "Source",
            ["Image", "Camera", "Video"],
            horizontal=True,
        )

    privacy_mode = {
        "No anonymization": "none",
        "Blur faces": "blur",
        "Pixelate faces": "pixelate",
    }[privacy_label]

    if not validate_model(DEFAULT_MODEL_PATH):
        st.error(
            "The YuNet model is missing or invalid. "
            "Run `python scripts/download_model.py`."
        )
        st.stop()

    try:
        detector = cached_detector(
            str(DEFAULT_MODEL_PATH),
            score_threshold,
            nms_threshold,
            5000,
        )
    except Exception as exc:
        st.error(f"Could not load YuNet: {exc}")
        st.stop()

    if source_type == "Image":
        upload = st.file_uploader(
            "Image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if upload is not None:
            render_image_result(
                Image.open(upload),
                detector,
                max_dimension,
                show_landmarks,
                show_labels,
                privacy_mode,
                Path(upload.name).stem,
            )

    elif source_type == "Camera":
        capture = st.camera_input("Camera")
        if capture is not None:
            render_image_result(
                Image.open(capture),
                detector,
                max_dimension,
                show_landmarks,
                show_labels,
                privacy_mode,
                "camera",
            )

    else:
        upload = st.file_uploader(
            "Video",
            type=["mp4", "mov", "avi", "mkv"],
        )
        frame_stride = st.slider("Frame stride", 1, 10, 1)
        if upload is not None and st.button("Run detection", type="primary"):
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                input_path = temp_path / upload.name
                output_path = temp_path / "faces_annotated.mp4"
                input_path.write_bytes(upload.getbuffer())

                with st.spinner("Processing video"):
                    rows = process_video(
                        detector=detector,
                        input_path=input_path,
                        output_path=output_path,
                        frame_stride=frame_stride,
                        show_landmarks=show_landmarks,
                        show_labels=show_labels,
                        privacy_mode=privacy_mode,
                    )

                output_bytes = output_path.read_bytes()
                st.video(output_bytes)
                st.download_button(
                    "Download annotated video",
                    data=output_bytes,
                    file_name=f"{Path(upload.name).stem}_annotated.mp4",
                    mime="video/mp4",
                )
                render_detection_table(
                    rows,
                    stem=Path(upload.name).stem,
                )


if __name__ == "__main__":
    main()
