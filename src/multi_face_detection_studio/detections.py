from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


LANDMARK_NAMES = (
    "right_eye",
    "left_eye",
    "nose",
    "right_mouth",
    "left_mouth",
)


@dataclass(frozen=True)
class FaceDetection:
    x: float
    y: float
    width: float
    height: float
    confidence: float
    landmarks: tuple[tuple[float, float], ...]

    @classmethod
    def from_yunet_row(cls, row: Sequence[float]) -> "FaceDetection":
        if len(row) < 15:
            raise ValueError("A YuNet detection row must contain at least 15 values.")

        landmarks = tuple(
            (float(row[index]), float(row[index + 1]))
            for index in range(4, 14, 2)
        )
        return cls(
            x=float(row[0]),
            y=float(row[1]),
            width=max(0.0, float(row[2])),
            height=max(0.0, float(row[3])),
            confidence=float(row[14]),
            landmarks=landmarks,
        )

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def area(self) -> float:
        return self.width * self.height

    def clipped_bounds(
        self,
        image_width: int,
        image_height: int,
    ) -> tuple[int, int, int, int]:
        x1 = min(max(0, int(round(self.x))), image_width)
        y1 = min(max(0, int(round(self.y))), image_height)
        x2 = min(max(x1, int(round(self.x2))), image_width)
        y2 = min(max(y1, int(round(self.y2))), image_height)
        return x1, y1, x2, y2

    def to_row(self, face_id: int) -> dict[str, float | int]:
        row: dict[str, float | int] = {
            "face_id": face_id,
            "confidence": round(self.confidence, 6),
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "width": round(self.width, 3),
            "height": round(self.height, 3),
            "area": round(self.area, 3),
        }
        for name, (x_coord, y_coord) in zip(
            LANDMARK_NAMES,
            self.landmarks,
            strict=True,
        ):
            row[f"{name}_x"] = round(x_coord, 3)
            row[f"{name}_y"] = round(y_coord, 3)
        return row


def detections_to_rows(
    detections: Iterable[FaceDetection],
) -> list[dict[str, float | int]]:
    return [
        detection.to_row(face_id=index)
        for index, detection in enumerate(detections, start=1)
    ]
