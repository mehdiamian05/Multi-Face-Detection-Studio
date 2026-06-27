from __future__ import annotations

from pathlib import Path
from typing import Any

from .detections import detections_to_rows
from .rendering import annotate_faces


def _load_cv2() -> Any:
    import cv2

    return cv2


def process_video(
    detector: Any,
    input_path: str | Path,
    output_path: str | Path,
    frame_stride: int = 1,
    show_landmarks: bool = True,
    show_labels: bool = False,
    privacy_mode: str = "none",
) -> list[dict[str, float | int]]:
    cv2 = _load_cv2()
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 24.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"Could not create video: {output_path}")

    rows: list[dict[str, float | int]] = []
    current_faces = []
    frame_index = 0
    stride = max(1, frame_stride)

    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break

            if frame_index % stride == 0:
                current_faces = detector.detect(frame_bgr)
                timestamp = frame_index / fps
                for row in detections_to_rows(current_faces):
                    row["frame"] = frame_index
                    row["time_sec"] = round(timestamp, 3)
                    rows.append(row)

            annotated = annotate_faces(
                frame_bgr,
                current_faces,
                show_landmarks=show_landmarks,
                show_labels=show_labels,
                privacy_mode=privacy_mode,
            )
            writer.write(annotated)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    return rows
