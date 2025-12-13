"""Ground-truth PPG/HR parsers for UBFC-rPPG DATASET_1 and DATASET_2."""
from __future__ import annotations

import os
import numpy as np


def parse_dataset1_gt(path: str) -> dict:
    data = np.loadtxt(path, delimiter=",")
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return {
        "timestep_sec": data[:, 0] / 1000.0,
        "hr": data[:, 1],
        "spo2": data[:, 2],
        "ppg": data[:, 3],
    }


def parse_dataset2_gt(path: str) -> dict:
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    if len(lines) < 3:
        raise ValueError(f"expected 3 lines in {path}, got {len(lines)}")
    ppg = np.fromstring(lines[0], sep=" ")
    hr = np.fromstring(lines[1], sep=" ")
    timestep_sec = np.fromstring(lines[2], sep=" ")
    return {"timestep_sec": timestep_sec, "hr": hr, "ppg": ppg}


def load_gt(subject_dir: str, dataset: str) -> dict:
    if dataset == "dataset1":
        return parse_dataset1_gt(os.path.join(subject_dir, "gtdump.xmp"))
    elif dataset == "dataset2":
        return parse_dataset2_gt(os.path.join(subject_dir, "ground_truth.txt"))
    raise ValueError(dataset)


def _self_check():
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, "gtdump.xmp")
        # real sample lines pulled from downloaded DATASET_1/6-gt/gtdump.xmp
        with open(p1, "w") as f:
            f.write("7,78,96,56\n23,78,96,54\n39,78,96,54\n55,78,96,52\n71,78,96,50\n")
        g1 = parse_dataset1_gt(p1)
        assert g1["hr"].tolist() == [78.0, 78.0, 78.0, 78.0, 78.0]
        assert g1["spo2"].tolist() == [96.0, 96.0, 96.0, 96.0, 96.0]
        assert np.allclose(g1["timestep_sec"], [0.007, 0.023, 0.039, 0.055, 0.071])

        p2 = os.path.join(d, "ground_truth.txt")
        with open(p2, "w") as f:
            f.write("0.51 0.49 0.55\n")
            f.write("72.0 72.5 73.0\n")
            f.write("0.0e+00 3.3e-02 6.6e-02\n")
        g2 = parse_dataset2_gt(p2)
        assert g2["ppg"].tolist() == [0.51, 0.49, 0.55]
        assert g2["hr"].tolist() == [72.0, 72.5, 73.0]
        assert abs(g2["timestep_sec"][1] - 0.033) < 1e-3

    print("ground_truth.py self-check passed")


if __name__ == "__main__":
    _self_check()
