from __future__ import annotations

from typing import Any

import numpy as np

from .detections import FaceDetection


PRIVACY_MODES = ("none", "blur", "pixelate")
BOX_COLOR = (45, 190, 125)
LANDMARK_COLORS = (
    (255, 145, 60),
    (80, 170, 255),
    (90, 220, 220),
    (210, 110, 220),
    (100, 220, 120),
)


def _load_cv2() -> Any:
    import cv2

    return cv2


def resize_to_max_dimension(
    image_bgr: np.ndarray,
    max_dimension: int,
) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    largest_dimension = max(height, width)
    if largest_dimension <= max_dimension:
        return image_bgr.copy()

    scale = max_dimension / largest_dimension
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    cv2 = _load_cv2()
    return cv2.resize(
        image_bgr,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )


def _anonymize_face(
    image_bgr: np.ndarray,
    face: FaceDetection,
    privacy_mode: str,
) -> None:
    if privacy_mode == "none":
        return
    if privacy_mode not in PRIVACY_MODES:
        raise ValueError(f"Unknown privacy mode: {privacy_mode}")

    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = face.clipped_bounds(width, height)
    if x2 <= x1 or y2 <= y1:
        return

    cv2 = _load_cv2()
    region = image_bgr[y1:y2, x1:x2]
    if privacy_mode == "blur":
        kernel = max(11, (min(region.shape[:2]) // 3) | 1)
        image_bgr[y1:y2, x1:x2] = cv2.GaussianBlur(
            region,
            (kernel, kernel),
            0,
        )
        return

    small_width = max(1, region.shape[1] // 12)
    small_height = max(1, region.shape[0] // 12)
    pixelated = cv2.resize(
        region,
        (small_width, small_height),
        interpolation=cv2.INTER_LINEAR,
    )
    image_bgr[y1:y2, x1:x2] = cv2.resize(
        pixelated,
        (region.shape[1], region.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )


def annotate_faces(
    image_bgr: np.ndarray,
    detections: list[FaceDetection],
    show_landmarks: bool = True,
    show_labels: bool = False,
    privacy_mode: str = "none",
) -> np.ndarray:
    annotated = image_bgr.copy()
    cv2 = _load_cv2()

    for face in detections:
        _anonymize_face(annotated, face, privacy_mode)

    image_height, image_width = annotated.shape[:2]
    for face_id, face in enumerate(detections, start=1):
        x1, y1, x2, y2 = face.clipped_bounds(image_width, image_height)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR, 2)

        if show_landmarks:
            for point, color in zip(
                face.landmarks,
                LANDMARK_COLORS,
                strict=True,
            ):
                cv2.circle(
                    annotated,
                    (int(round(point[0])), int(round(point[1]))),
                    3,
                    color,
                    -1,
                    lineType=cv2.LINE_AA,
                )

        if show_labels:
            label = f"#{face_id} {face.confidence:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                1,
            )
            label_height = text_height + baseline + 6
            label_y1 = y1 - label_height if y1 >= label_height else y1
            label_y2 = min(image_height, label_y1 + label_height)
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (min(image_width, x1 + text_width + 8), label_y2),
                BOX_COLOR,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, label_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (20, 25, 22),
                1,
                cv2.LINE_AA,
            )

    return annotated


def encode_jpeg(image_bgr: np.ndarray, quality: int = 92) -> bytes:
    cv2 = _load_cv2()
    ok, encoded = cv2.imencode(
        ".jpg",
        image_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not ok:
        raise ValueError("Could not encode annotated image.")
    return encoded.tobytes()
