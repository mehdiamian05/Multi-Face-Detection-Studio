from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multi_face_detection_studio.model_assets import (
    DEFAULT_MODEL_PATH,
    download_model,
)


def main() -> None:
    destination = download_model(DEFAULT_MODEL_PATH)
    print(f"Downloaded and verified YuNet model: {destination}")


if __name__ == "__main__":
    main()
