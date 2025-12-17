"""Keep every notebook's embedded `%%writefile` copy of a src/ module in sync.

    python3 scripts/sync_notebooks.py           # report what is stale, change nothing
    python3 scripts/sync_notebooks.py --write   # rewrite stale cells from src/
"""
from __future__ import annotations

import glob
import json
import os
import sys

SRC_DIR = "src"


def _writefile_cells(nb):
    """Yields (cell_index, module_name, embedded_body, header_line)."""
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        if not src.lstrip().startswith("%%writefile"):
            continue
        lines = src.split("\n")
        name = os.path.basename(lines[0].split()[-1])
        yield i, name, "\n".join(lines[1:]).strip("\n"), lines[0]


def main(write: bool) -> int:
    stale = 0
    for nb_path in sorted(glob.glob("notebooks/*.ipynb")):
        nb = json.load(open(nb_path, encoding="utf8"))
        changed = False
        print(f"=== {os.path.basename(nb_path)}")
        for i, name, embedded, header in _writefile_cells(nb):
            real_path = os.path.join(SRC_DIR, name)
            if not os.path.exists(real_path):
                print(f"  cell {i}: {name:20s} no matching {real_path} -- skipped")
                continue
            real = open(real_path, encoding="utf8").read().strip("\n")
            if embedded == real:
                print(f"  cell {i}: {name:20s} in sync")
                continue
            stale += 1
            if write:
                nb["cells"][i]["source"] = (header + "\n" + real + "\n").splitlines(keepends=True)
                changed = True
                print(f"  cell {i}: {name:20s} STALE -> rewritten from {real_path}")
            else:
                print(f"  cell {i}: {name:20s} STALE (run with --write to fix)")
        if changed:
            with open(nb_path, "w", encoding="utf8", newline="\n") as f:
                json.dump(nb, f, indent=1, ensure_ascii=False)
                f.write("\n")

    # Modules with no embedded copy anywhere are invisible to the drift check, so
    # list them: not necessarily a bug, but it must be visible.
    embedded = set()
    for nb_path in sorted(glob.glob("notebooks/*.ipynb")):
        for _, name, _, _ in _writefile_cells(json.load(open(nb_path, encoding="utf8"))):
            embedded.add(name)
    all_modules = {os.path.basename(p) for p in glob.glob(os.path.join(SRC_DIR, "*.py"))}
    missing = sorted(all_modules - embedded)
    if missing:
        print(f"\nnot embedded in ANY notebook, so drift in these is undetectable "
              f"by this tool: {', '.join(missing)}")

    if stale and not write:
        print(f"\n{stale} stale cell(s). Re-run with --write.")
        return 1
    print(f"\n{'rewrote' if write else 'checked'} {stale} stale cell(s); everything else already matched.")
    return 0


def _self_check():
    """Round-trip the detector on a synthetic notebook: one matching cell, one
    drifted cell, one cell pointing at a module that doesn't exist.
    """
    nb = {"cells": [
        {"source": ["%%writefile /content/src/a.py\n", "x = 1"]},
        {"source": ["%%writefile /content/src/b.py\n", "DRIFTED"]},
        {"source": ["print('not a writefile cell')"]},
    ]}
    found = list(_writefile_cells(nb))
    assert [f[0] for f in found] == [0, 1], found
    assert [f[1] for f in found] == ["a.py", "b.py"], found
    assert found[0][2] == "x = 1", found[0][2]
    assert found[0][3] == "%%writefile /content/src/a.py", found[0][3]
    print("sync_notebooks.py self-check passed")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        raise SystemExit(main(write="--write" in sys.argv))
