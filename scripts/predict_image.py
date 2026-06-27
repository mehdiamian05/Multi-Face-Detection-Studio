from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multi_face_detection_studio.detections import detections_to_rows
from multi_face_detection_studio.detector import YuNetFaceDetector
from multi_face_detection_studio.model_assets import DEFAULT_MODEL_PATH
from multi_face_detection_studio.rendering import (
    PRIVACY_MODES,
    annotate_faces,
    resize_to_max_dimension,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect every visible face in one image.",
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("examples/output_images"))
    parser.add_argument("--score-threshold", type=float, default=0.65)
    parser.add_argument("--nms-threshold", type=float, default=0.3)
    parser.add_argument("--max-dimension", type=int, default=1280)
    parser.add_argument("--privacy", choices=PRIVACY_MODES, default="none")
    parser.add_argument("--hide-landmarks", action="store_true")
    parser.add_argument("--show-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_bgr = cv2.imread(str(args.image))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {args.image}")

    image_bgr = resize_to_max_dimension(image_bgr, args.max_dimension)
    detector = YuNetFaceDetector(
        args.model,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
    )
    faces = detector.detect(image_bgr)
    rows = detections_to_rows(faces)
    annotated = annotate_faces(
        image_bgr,
        faces,
        show_landmarks=not args.hide_landmarks,
        show_labels=args.show_labels,
        privacy_mode=args.privacy,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_image = args.output_dir / f"{args.image.stem}_faces.jpg"
    output_json = args.output_dir / f"{args.image.stem}_faces.json"
    output_csv = args.output_dir / f"{args.image.stem}_faces.csv"

    cv2.imwrite(str(output_image), annotated)
    output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with output_csv.open("w", newline="", encoding="utf-8") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        output_csv.write_text("", encoding="utf-8")

    print(f"Detected faces: {len(faces)}")
    print(f"Saved annotated image: {output_image}")
    print(f"Saved detections: {output_json}")
    print(f"Saved detections: {output_csv}")


if __name__ == "__main__":
    main()
