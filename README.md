# Multi-Face Detection Studio

A laptop-friendly project for detecting every visible face in images, camera
captures, and videos. It uses OpenCV YuNet, displays five facial landmarks,
exports structured results, and can blur or pixelate detected faces.

This is face detection, not face recognition. It does not identify people or
compare identities.

## Features

- Detect multiple faces in one image or video frame.
- Display bounding boxes, confidence scores, and five facial landmarks.
- Process uploaded images, browser camera captures, and video files.
- Export detections as JSON or CSV.
- Save annotated images and videos from the UI or CLI.
- Blur or pixelate faces for local anonymization.
- Run entirely on a laptop without PyTorch or a GPU.

## Model

The project includes the 2023 YuNet ONNX model from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
YuNet is a compact face detector evaluated on the WIDER Face dataset. OpenCV
documents the `FaceDetectorYN` output as a face box, five landmarks, and a
confidence score.

The bundled model is verified with SHA-256 at startup and is distributed under
its original MIT license in `models/YUNET_LICENSE.txt`.

## Quickstart

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501` if Streamlit does not open it automatically.

## App Controls

| Control | Effect |
| --- | --- |
| Confidence | Removes detections below the selected score |
| NMS IoU | Controls suppression of overlapping face boxes |
| Maximum image dimension | Downscales large images for faster inference |
| Landmarks | Shows eyes, nose, and mouth corners |
| Labels | Shows compact face IDs and scores when needed |
| Privacy | Leaves faces visible, blurs them, or pixelates them |
| Frame stride | Runs video detection every N frames |

## CLI

Detect faces in one image:

```bash
python scripts/predict_image.py path/to/group_photo.jpg
```

Anonymize detected faces:

```bash
python scripts/predict_image.py path/to/group_photo.jpg \
  --privacy blur \
  --score-threshold 0.60
```

Process a video:

```bash
python scripts/predict_video.py path/to/video.mp4 \
  --privacy pixelate \
  --frame-stride 2
```

Generated media and detection tables are written to
`examples/output_images/`.

## Detection Output

Each row contains:

- A one-based `face_id`.
- Confidence score.
- Bounding box as `x`, `y`, `width`, and `height`.
- Bounding-box area in pixels.
- Coordinates for the right eye, left eye, nose, and both mouth corners.
- For videos, the frame number and timestamp.

Example:

```json
{
  "face_id": 1,
  "confidence": 0.9462,
  "x": 121.4,
  "y": 73.2,
  "width": 118.6,
  "height": 151.9,
  "area": 18015.34,
  "right_eye_x": 154.2,
  "right_eye_y": 126.1,
  "left_eye_x": 207.5,
  "left_eye_y": 124.8
}
```

## Architecture

```mermaid
flowchart LR
    A["Image, camera, or video"] --> B["Resize and BGR conversion"]
    B --> C["OpenCV FaceDetectorYN"]
    C --> D["Face boxes, landmarks, scores"]
    D --> E["Annotation or anonymization"]
    E --> F["Streamlit, JSON, CSV, image, video"]
```

## Project Structure

```text
.
|-- app.py
|-- models/
|   |-- face_detection_yunet_2023mar.onnx
|   `-- YUNET_LICENSE.txt
|-- scripts/
|   |-- download_model.py
|   |-- predict_image.py
|   `-- predict_video.py
|-- src/multi_face_detection_studio/
|   |-- detections.py
|   |-- detector.py
|   |-- model_assets.py
|   |-- rendering.py
|   `-- video.py
`-- tests/
    |-- test_detections.py
    `-- test_model_assets.py
```

## Testing

```bash
make test
```

The tests cover YuNet output parsing, geometry, landmark serialization,
boundary clipping, and the bundled model checksum.

## Troubleshooting

### OpenCV and NumPy import error

If OpenCV reports `numpy.core.multiarray failed to import`, reinstall the
compatible versions inside the active environment:

```bash
python -m pip install --force-reinstall --no-cache-dir \
  "numpy>=1.26,<2" "opencv-python==4.9.0.80"
```

### Missing or invalid model

Restore the official model and verify its checksum:

```bash
python scripts/download_model.py
```

## Privacy

Uploaded files are processed locally by Streamlit. The project does not
perform identity recognition, create face embeddings, or store a biometric
database. Detection and anonymization are not guarantees of privacy: review
the output before publishing sensitive media.

## License

No license has been selected for the project code yet. The bundled YuNet model
retains its original MIT license. OpenCV is distributed under its own license.
