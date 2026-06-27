from __future__ import annotations

import unittest

from multi_face_detection_studio.detections import (
    FaceDetection,
    detections_to_rows,
)


class FaceDetectionTests(unittest.TestCase):
    def test_yunet_row_parsing(self) -> None:
        raw = [
            10,
            20,
            100,
            80,
            35,
            45,
            75,
            45,
            55,
            60,
            40,
            80,
            70,
            80,
            0.94,
        ]

        face = FaceDetection.from_yunet_row(raw)

        self.assertEqual(face.x2, 110)
        self.assertEqual(face.y2, 100)
        self.assertEqual(face.area, 8000)
        self.assertEqual(len(face.landmarks), 5)
        self.assertAlmostEqual(face.confidence, 0.94)

    def test_rows_include_ids_and_landmarks(self) -> None:
        face = FaceDetection(
            x=1,
            y=2,
            width=30,
            height=40,
            confidence=0.8,
            landmarks=((3, 4), (5, 6), (7, 8), (9, 10), (11, 12)),
        )

        rows = detections_to_rows([face, face])

        self.assertEqual(rows[0]["face_id"], 1)
        self.assertEqual(rows[1]["face_id"], 2)
        self.assertEqual(rows[0]["right_eye_x"], 3)
        self.assertEqual(rows[0]["left_mouth_y"], 12)

    def test_bounds_are_clipped_to_image(self) -> None:
        face = FaceDetection(
            x=-5,
            y=10,
            width=50,
            height=100,
            confidence=0.8,
            landmarks=((0, 0),) * 5,
        )

        self.assertEqual(face.clipped_bounds(40, 80), (0, 10, 40, 80))

    def test_short_yunet_row_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FaceDetection.from_yunet_row([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
