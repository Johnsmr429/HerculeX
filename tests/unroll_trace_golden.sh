#!/bin/sh
set -eu
./run.sh unroll fixture scan build
python3 - <<'PY'
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "unroll/atlas_cuda")
from benchmark import check_face_coverage, compare_faces, trace_fixture

with tempfile.TemporaryDirectory() as d:
    run = Path(d)
    lanes = [(name, ["--no-cuda", "--draw-jobs", jobs]) for name, jobs in (("cpu", "1"), ("batched", "2"))]
    rows = trace_fixture(run, lanes)
    a, p, metrics, _ = rows["cpu"]
    b, k, other, _ = rows["batched"]
    assert np.array_equal(a, b) and p == k and metrics == other and len(a) > 100
    graphs = [(run / "fixture" / lane / "surfels.bin").read_bytes() for lane, _ in lanes]
    assert graphs[0] == graphs[1]
    level = Path("test/scan")
    root = run / "root" / level
    (root / "sheet").mkdir(parents=True)
    pieces = [{"unit": "band-a", "piece": 1}, {"unit": "band-b", "piece": 2}]
    (root / "sheet/layout.json").write_text(json.dumps({"pieces": pieces}))
    faces = root / "faces/level-0"
    for piece in pieces:
        dest = faces / piece["unit"] / f"piece-{piece['piece']:04d}.png"
        dest.parent.mkdir(parents=True)
        Image.new("L", (2, 3), 13).save(dest)
    assert check_face_coverage(run, level) == 2
    archived = run / "archive/band-a"
    archived.mkdir(parents=True)
    Image.new("L", (2, 3), 13).save(archived / "piece-0001.png")
    original = compare_faces(faces, archived.parent)
    assert original["reference"] == 1 and original["candidate"] == 2 and original["mask_mae"] == 0
    dest.unlink()
    try:
        check_face_coverage(run, level)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete candidate reader coverage")
PY
