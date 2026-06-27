from __future__ import annotations

import unittest

from multi_face_detection_studio.model_assets import (
    DEFAULT_MODEL_PATH,
    validate_model,
)


class ModelAssetTests(unittest.TestCase):
    def test_bundled_model_checksum(self) -> None:
        self.assertTrue(validate_model(DEFAULT_MODEL_PATH))


if __name__ == "__main__":
    unittest.main()
