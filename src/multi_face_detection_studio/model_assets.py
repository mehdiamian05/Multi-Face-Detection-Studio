from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / MODEL_FILENAME
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    f"models/face_detection_yunet/{MODEL_FILENAME}"
)
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model(path: str | Path = DEFAULT_MODEL_PATH) -> bool:
    model_path = Path(path)
    return model_path.is_file() and file_sha256(model_path) == MODEL_SHA256


def download_model(path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")

    with urlopen(MODEL_URL, timeout=60) as response:
        temporary.write_bytes(response.read())

    if file_sha256(temporary) != MODEL_SHA256:
        temporary.unlink(missing_ok=True)
        raise ValueError("Downloaded YuNet model failed its SHA-256 check.")

    temporary.replace(destination)
    return destination
