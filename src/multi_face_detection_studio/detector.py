from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .detections import FaceDetection


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV could not load. Reinstall compatible versions with "
            '`python -m pip install --force-reinstall "numpy>=1.26,<2" '
            '"opencv-python==4.9.0.80"`.'
        ) from exc
    return cv2


class YuNetFaceDetector:
    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.65,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"YuNet model not found at {model_path}. "
                "Run `python scripts/download_model.py`."
            )

        self.cv2 = _load_cv2()
        self.detector = self.cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def detect(self, image_bgr: np.ndarray) -> list[FaceDetection]:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected a BGR image with three color channels.")

        height, width = image_bgr.shape[:2]
        if width == 0 or height == 0:
            return []

        self.detector.setInputSize((width, height))
        _, raw_faces = self.detector.detect(image_bgr)
        if raw_faces is None:
            return []

        return [
            FaceDetection.from_yunet_row(row)
            for row in raw_faces
        ]
