"""Build the processed windows from UBFC-rPPG as downloaded from Google Drive: split zips (parts
holding a single video arrive as a bare `vid-NNN.avi` instead). Finds each subject's
video + ground truth across all of them, extracts one subject at a time, runs
preprocess.process_subject, deletes the extract. Resume-safe: skips subjects whose
windows already exist in the output.

    python scripts/build_dataset.py data/raw      (any dirs holding the zips)
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

OUT = os.path.join(ROOT, "data", "rPPG_v2")
TMP = os.path.join(ROOT, "data", "raw_tmp")
GT_NAMES = {"gtdump.xmp", "ground_truth.txt"}
# bare videos Drive delivered un-zipped, identified by exact ROI-pixel match against
# the old processed windows (mean abs diff 0.0 vs >29 for every other subject)
LOOSE = {"vid-011.avi": ("DATASET_1", "after-exercise"), "vid-012.avi": ("DATASET_1", "12-gt"),
         "vid-017.avi": ("DATASET_1", "6-gt"), "vid-018.avi": ("DATASET_1", "7-gt"), "vid-001.avi": ("DATASET_1", "5-gt")}


def inventory(dirs):
    """{(dataset, subject): {"vid.avi": source, "gtdump.xmp": source, ...}}, where a
    source is (zip_path, member) or (loose_path, None).
    """
    inv = {}
    for d in dirs:
        for z in sorted(glob.glob(os.path.join(d, "*.zip"))):
            try:
                names = zipfile.ZipFile(z).namelist()
            except zipfile.BadZipFile:
                continue
            for n in names:
                p = n.split("/")
                if not (len(p) >= 2 and (p[-1] == "vid.avi" or p[-1] in GT_NAMES)):
                    continue
                if len(p) >= 3 and p[-3].startswith("DATASET_"):
                    ds = p[-3]
                elif p[-2].startswith("subject"):   # single-subject zip: `subjectN/...`
                    ds = "DATASET_2"                  # only DATASET_2 names subjects this way
                elif p[-2].endswith("-gt") or p[-2] == "after-exercise":
                    ds = "DATASET_1"                  # single-subject zip: `11-gt/...`
                else:
                    continue
                inv.setdefault((ds, p[-2]), {}).setdefault(p[-1], (z, n))
        for f, key in LOOSE.items():
            if os.path.exists(os.path.join(d, f)):
                inv.setdefault(key, {}).setdefault("vid.avi", (os.path.join(d, f), None))
    return inv


def complete(files):
    return "vid.avi" in files and bool(GT_NAMES & set(files))


def _materialize(files, dst):
    os.makedirs(dst, exist_ok=True)
    for name, (src, member) in files.items():
        if member is None:
            shutil.copyfile(src, os.path.join(dst, name))
        else:
            with zipfile.ZipFile(src) as z, z.open(member) as fi, open(os.path.join(dst, name), "wb") as fo:
                shutil.copyfileobj(fi, fo, 16 << 20)


def main(dirs):
    from preprocess import process_subject
    from roi_extraction import create_face_landmarker

    inv = inventory(dirs)
    todo = sorted(k for k, v in inv.items() if complete(v))
    missing = sorted(k for k, v in inv.items() if not complete(v))
    print(f"{len(todo)} complete subjects; incomplete: {missing}", flush=True)
    for ds, subj in todo:
        out_dir = os.path.join(OUT, ds.lower().replace("_", ""))
        name = f"tmp_{subj}"   # same names as the old npz -> identical subject folds
        if glob.glob(os.path.join(out_dir, f"{name}_w*.npz")):
            print(f"  skip {ds}/{subj} (done)", flush=True)
            continue
        work = os.path.join(TMP, name)
        try:
            _materialize(inv[(ds, subj)], work)
            n = process_subject(work, ds.lower().replace("_", ""), out_dir,
                                create_face_landmarker(os.path.join(ROOT, "face_landmarker.task")))
            print(f"  OK {ds}/{subj}: {n} windows", flush=True)
        except Exception as e:                     # one bad subject must not kill the run
            print(f"  FAILED {ds}/{subj}: {type(e).__name__}: {e}", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _self_check():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(os.path.join(d, "a.zip"), "w") as z:
            z.writestr("UBFC/DATASET_2/subject1/vid.avi", b"x")
            z.writestr("UBFC/DATASET_2/subject1/ground_truth.txt", b"1")
            z.writestr("UBFC/DATASET_2/subject2/vid.avi", b"x")
        with zipfile.ZipFile(os.path.join(d, "b.zip"), "w") as z:   # single-subject layout
            z.writestr("subject2/ground_truth.txt", b"1")
            z.writestr("11-gt/gtdump.xmp", b"1")
            z.writestr("11-gt/vid.avi", b"x")
        open(os.path.join(d, "vid-011.avi"), "wb").write(b"y")
        inv = inventory([d])
        assert complete(inv[("DATASET_2", "subject1")])
        assert complete(inv[("DATASET_2", "subject2")])     # vid + gt from two zips
        assert complete(inv[("DATASET_1", "11-gt")])
        assert inv[("DATASET_1", "after-exercise")]["vid.avi"][1] is None
        _materialize(inv[("DATASET_2", "subject1")], os.path.join(d, "w"))
        assert sorted(os.listdir(os.path.join(d, "w"))) == ["ground_truth.txt", "vid.avi"]
    print("build_dataset.py self-check OK")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        _self_check()
    else:
        main(sys.argv[1:])
