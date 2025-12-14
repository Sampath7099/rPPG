"""Face ROI extraction: forehead / left-cheek / right-cheek patches."""
from __future__ import annotations

import numpy as np

ROI_FRACTIONS = {
    # (x0, y0, x1, y1) as fraction of the face bounding box
    "forehead": (0.30, 0.05, 0.70, 0.25),
    "left_cheek": (0.15, 0.45, 0.40, 0.70),
    "right_cheek": (0.60, 0.45, 0.85, 0.70),
}
PATCH_SIZE = 32       # ROI crops
FACE_SIZE = 64        # whole-face crop (TS-CAN input)

# Official Google-hosted asset for the mediapipe Tasks FaceLandmarker model.
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def create_face_landmarker(model_path: str):
    """Builds a FaceLandmarker in video mode (needs monotonically increasing
    timestamps per call -- see detect_landmarks). Use as a context manager.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_landmarks(frame_rgb: np.ndarray, landmarker, timestamp_ms: int):
    """Returns (N, 2) normalized [0,1] landmark coords, or None if no face found.
    frame_rgb must already be in RGB order (frames come from PyAV as rgb24).
    """
    import mediapipe as mp

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    if not result.face_landmarks:
        return None
    lm = result.face_landmarks[0]
    return np.array([[p.x, p.y] for p in lm])


def face_bbox_from_landmarks(landmarks_xy: np.ndarray, frame_shape: tuple) -> tuple:
    h, w = frame_shape[:2]
    xs, ys = landmarks_xy[:, 0] * w, landmarks_xy[:, 1] * h
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def extract_rois(frame: np.ndarray, bbox: tuple) -> dict:
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    rois = {}
    for name, (fx0, fy0, fx1, fy1) in ROI_FRACTIONS.items():
        rx0 = max(x0 + int(fx0 * bw), 0)
        ry0 = max(y0 + int(fy0 * bh), 0)
        rx1 = min(x0 + int(fx1 * bw), frame.shape[1])
        ry1 = min(y0 + int(fy1 * bh), frame.shape[0])
        rois[name] = frame[ry0:ry1, rx0:rx1]
    return rois


def extract_face(frame: np.ndarray, bbox: tuple) -> np.ndarray:
    """The whole face bbox as one crop -- TS-can's input, which must see everything
    the 3-patch model sees and more, or beating it proves nothing.
    """
    x0, y0, x1, y1 = bbox
    return frame[max(y0, 0):min(y1, frame.shape[0]),
                 max(x0, 0):min(x1, frame.shape[1])]


def resize_roi(patch: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    import cv2

    if patch.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


def _self_check():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100, 50, 400, 450)
    rois = extract_rois(frame, bbox)
    assert set(rois) == {"forehead", "left_cheek", "right_cheek"}
    for name, patch in rois.items():
        assert patch.shape[0] > 0 and patch.shape[1] > 0, name
        resized = resize_roi(patch)
        assert resized.shape == (PATCH_SIZE, PATCH_SIZE, 3)

    # whole-face crop covers the bbox and is bigger than any single ROI
    face = extract_face(frame, bbox)
    assert face.shape[0] == 400 and face.shape[1] == 300, face.shape
    assert resize_roi(face, 64).shape == (64, 64, 3)

    print("roi_extraction.py self-check passed")


if __name__ == "__main__":
    _self_check()
