"""Preprocessing: raw UBFC-rPPG video -> compact per-window ROI + GT arrays."""
from __future__ import annotations

import glob
import os

import numpy as np

from ground_truth import load_gt
from roi_extraction import (
    FACE_SIZE,
    ROI_FRACTIONS,
    detect_landmarks,
    extract_face,
    extract_rois,
    face_bbox_from_landmarks,
    resize_roi,
)

T = 160  # window length in frames (~5.3s @ 30fps), matches PhysNet-style clips
STRIDE = 80  # 50% overlap between consecutive windows

# Derived from ROI_FRACTIONS rather than re-listed, and asserted below, so the saved
# `rois` stack order can never drift from the patch definitions.
ROI_NAMES = tuple(ROI_FRACTIONS.keys())
assert ROI_NAMES == ("forehead", "left_cheek", "right_cheek"), ROI_NAMES
# `face` is required by the whole-face competitors (TS-can's appearance branch
# computes spatial attention over a face, so 32x32 skin patches are not TS-CAN).
BUFFER_NAMES = ROI_NAMES + ("face",)

# Minimum PPG samples per window: Nyquist for the 4 Hz top of the HR band over
# 5.33 s is ~43; use 2x for margin. UBFC gives ~333 per window.
MIN_PPG_SAMPLES = 86


def iter_frames(vid_path: str):
    """Yields (frame_idx, rgb_frame, fps) for every frame, decoded via PyAV."""
    import av

    container = av.open(vid_path)
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 30.0
    for i, frame in enumerate(container.decode(video=0)):
        yield i, frame.to_ndarray(format="rgb24"), fps
    container.close()


def find_subjects(dataset_root: str, dataset: str) -> list:
    """Return subject directories that contain both a video and a gt file."""
    gt_name = "gtdump.xmp" if dataset == "dataset1" else "ground_truth.txt"
    subjects = []
    for gt_path in glob.glob(os.path.join(dataset_root, "**", gt_name), recursive=True):
        subj_dir = os.path.dirname(gt_path)
        if glob.glob(os.path.join(subj_dir, "*.avi")):
            subjects.append(subj_dir)
    return sorted(subjects)


def process_subject(subj_dir: str, dataset: str, out_dir: str, landmarker) -> int:
    """Stream one subject's video into windowed .npz files. Returns #windows written."""
    vid_path = glob.glob(os.path.join(subj_dir, "*.avi"))[0]
    gt = load_gt(subj_dir, dataset)
    subj_id = os.path.basename(subj_dir)

    buffer = {name: [] for name in BUFFER_NAMES}
    n_windows = 0
    last_bbox = None

    os.makedirs(out_dir, exist_ok=True)

    for frame_idx, frame, fps in iter_frames(vid_path):
        timestamp_ms = int(frame_idx * 1000 / fps)  # video mode needs strictly increasing timestamps
        landmarks = detect_landmarks(frame, landmarker, timestamp_ms)
        if landmarks is not None:
            last_bbox = face_bbox_from_landmarks(landmarks, frame.shape)
        if last_bbox is None:
            continue  # skip frames until the first successful face detection

        rois = extract_rois(frame, last_bbox)
        for name in ROI_NAMES:
            buffer[name].append(resize_roi(rois[name]))
        # whole-face crop for TS-CAN, which needs the full face rather than skin patches
        buffer["face"].append(resize_roi(extract_face(frame, last_bbox), FACE_SIZE))

        if len(buffer["forehead"]) == T:
            t_start_sec = (frame_idx + 1 - T) / fps
            t_end_sec = (frame_idx + 1) / fps
            mask = (gt["timestep_sec"] >= t_start_sec) & (gt["timestep_sec"] < t_end_sec)
            # skip windows without enough PPG samples to resolve a heartbeat
            if mask.sum() >= MIN_PPG_SAMPLES:
                window = np.stack([np.stack(buffer[n]) for n in ROI_NAMES])  # (3, T, 32, 32, 3)
                np.savez_compressed(
                    os.path.join(out_dir, f"{subj_id}_w{n_windows:04d}.npz"),
                    rois=window.astype(np.uint8),
                    face=np.stack(buffer["face"]).astype(np.uint8),   # (T, 64, 64, 3)
                    ppg=gt["ppg"][mask].astype(np.float32),
                    hr=gt["hr"][mask].astype(np.float32),
                    subject=subj_id,
                )
                n_windows += 1
            for name in BUFFER_NAMES:
                buffer[name] = buffer[name][STRIDE:]

    return n_windows


def process_dataset(dataset_root: str, dataset: str, out_dir: str, model_path: str) -> None:
    from roi_extraction import create_face_landmarker

    subjects = find_subjects(dataset_root, dataset)
    print(f"found {len(subjects)} subjects in {dataset_root}")
    for subj_dir in subjects:
        # a fresh landmarker per subject -- video mode tracks timestamps as one
        # continuous stream internally, and each subject's video restarts at t=0
        with create_face_landmarker(model_path) as landmarker:
            n = process_subject(subj_dir, dataset, out_dir, landmarker)
        print(f"{os.path.basename(subj_dir)}: {n} windows")


def _self_check():
    """Sanity-checks the sliding-window bookkeeping without needing cv2/mediapipe/real video."""
    fps = 30.0
    n_frames = 400
    gt_timestep = np.arange(0, n_frames) / fps

    windows_found = 0
    frame_idx = 0
    buf_len = 0
    while frame_idx < n_frames:
        buf_len += 1
        frame_idx += 1
        if buf_len == T:
            t_start, t_end = (frame_idx - T) / fps, frame_idx / fps
            mask = (gt_timestep >= t_start) & (gt_timestep < t_end)
            assert mask.sum() >= 2
            windows_found += 1
            buf_len -= STRIDE
    expected = 1 + (n_frames - T) // STRIDE
    assert windows_found == expected, (windows_found, expected)

    # all buffered streams advance together so frames stay aligned with the PPG
    assert set(BUFFER_NAMES) == set(ROI_NAMES) | {"face"}, BUFFER_NAMES
    bufs = {name: list(range(T)) for name in BUFFER_NAMES}
    for name in BUFFER_NAMES:
        bufs[name] = bufs[name][STRIDE:]
    lengths = {len(v) for v in bufs.values()}
    assert lengths == {T - STRIDE}, lengths

    # the saved-field contract the training notebooks rely on
    from roi_extraction import extract_face, resize_roi
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100, 50, 400, 450)
    assert resize_roi(extract_face(frame, bbox), FACE_SIZE).shape == (FACE_SIZE, FACE_SIZE, 3)

    print("preprocess.py self-check passed")


if __name__ == "__main__":
    _self_check()
