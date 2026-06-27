from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multi_face_detection_studio.detector import YuNetFaceDetector
from multi_face_detection_studio.model_assets import DEFAULT_MODEL_PATH
from multi_face_detection_studio.rendering import PRIVACY_MODES
from multi_face_detection_studio.video import process_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect faces in a video and save frame-level results.",
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("examples/output_images"))
    parser.add_argument("--score-threshold", type=float, default=0.65)
    parser.add_argument("--nms-threshold", type=float, default=0.3)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--privacy", choices=PRIVACY_MODES, default="none")
    parser.add_argument("--hide-landmarks", action="store_true")
    parser.add_argument("--show-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = YuNetFaceDetector(
        args.model,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_video = args.output_dir / f"{args.video.stem}_faces.mp4"
    output_csv = args.output_dir / f"{args.video.stem}_faces.csv"
    rows = process_video(
        detector=detector,
        input_path=args.video,
        output_path=output_video,
        frame_stride=args.frame_stride,
        show_landmarks=not args.hide_landmarks,
        show_labels=args.show_labels,
        privacy_mode=args.privacy,
    )

    if rows:
        with output_csv.open("w", newline="", encoding="utf-8") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        output_csv.write_text("", encoding="utf-8")

    print(f"Saved annotated video: {output_video}")
    print(f"Saved detections: {output_csv}")


if __name__ == "__main__":
    main()
