import json
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def call(args, log=None):
    start = time.monotonic()
    subprocess.run(
        list(map(str, args)),
        cwd=REPO,
        stdout=log,
        stderr=subprocess.STDOUT if log else None,
        check=True,
    )
    return time.monotonic() - start


def graph(path):
    with path.open("rb") as stream:
        nodes, pieces = struct.unpack("=qq", stream.read(16))
    if nodes < 0 or not 0 <= pieces <= nodes or path.stat().st_size != 16 + 64 * nodes:
        raise ValueError(f"incomplete graph {path}")
    if not nodes:
        return np.empty(0, dtype="int32"), pieces
    records = np.memmap(
        path,
        offset=16,
        mode="r",
        dtype=np.dtype(
            [
                ("geometry", "<f4", 11),
                ("cell", "<i4"),
                ("support", "<i4"),
                ("component", "<i4"),
                ("winding", "<i4"),
            ]
        ),
        shape=(nodes,),
    )
    return np.unique(records["cell"]), pieces


def solve_metrics(folder):
    text = (folder / "logs/shell.log").read_text()
    match = re.search(r"order_ge=(\d+)/(\d+), same=(\d+)/(\d+), energy=(\d+)", text)
    if not match:
        raise ValueError(f"missing winding statistics in {folder}")
    a, b, c, d, energy = map(int, match.groups())
    return {"order": a / max(1, b), "same": c / max(1, d), "energy": energy}


def trace_fixture(out, lanes):
    z, y, x = np.indices((72, 96, 104))
    radius = np.hypot(x - 51.5, y - 47.5)
    probability = np.maximum.reduce(
        [
            np.exp(-0.5 * ((radius - r - 1.8 * np.sin(z / 11)) / 1.3) ** 2)
            for r in (12, 23, 35)
        ]
    )
    fixture = out / "fixture"
    fixture.mkdir()
    np.save(fixture / "surface.npy", np.rint(probability * 250).astype(np.uint8))
    (fixture / "axis.json").write_text("[[0,51.5,47.5],[72,51.5,47.5]]")
    runs = {}
    for lane, flags in lanes:
        work = fixture / lane
        (work / "logs").mkdir(parents=True)
        with (work / "logs/shell.log").open("w") as log:
            seconds = call(
                [
                    REPO / "runtime/bin/unroll-trace",
                    "--surface",
                    fixture / "surface.npy",
                    "--axis",
                    fixture / "axis.json",
                    "--box",
                    "0:72,0:96,0:104",
                    "--stride",
                    "8",
                    "--curl",
                    "1",
                    "--min-nodes",
                    "4",
                    "--tile-yx",
                    "48",
                    "--tile-z",
                    "32",
                    "--timings",
                    "--skip-emit",
                    "--save-graph",
                    work,
                    "--out",
                    work,
                    *flags,
                ],
                log,
            )
        cells, pieces = graph(work / "surfels.bin")
        if not len(cells) or not pieces:
            raise ValueError("empty synthetic crest or pieces")
        runs[lane] = (cells, pieces, solve_metrics(work), seconds)
    return runs


def faces(path):
    return {
        file.relative_to(path)
        for file in path.rglob("piece-*.png")
        if re.fullmatch(r"piece-\d+\.png", file.name)
    }


def compare_faces(candidate, reference):
    a, b = faces(reference), faces(candidate)
    if not a or not b:
        raise ValueError("reader-v3 face images missing")
    error = pixels = aligned = 0
    for path in sorted(a & b):
        with Image.open(candidate / path) as image, Image.open(reference / path) as expected:
            if image.size != expected.size:
                continue
            x = np.asarray(image.convert("L"), dtype=np.int16)
            y = np.asarray(expected.convert("L"), dtype=np.int16)
            error += int(np.abs(x - y).sum(dtype=np.int64))
            pixels += x.size
            aligned += 1
    return {
        "reference": len(a),
        "candidate": len(b),
        "matching_paths": len(a & b),
        "same_size": aligned,
        "pixels": pixels,
        "mask_mae": error / (255 * pixels) if pixels else None,
    }


def check_face_coverage(run, scan_level):
    path = run / "root" / scan_level
    layout = json.loads((path / "sheet/layout.json").read_text())
    planned = {
        Path(piece["unit"]) / f"piece-{piece['piece']:04d}.png"
        for piece in layout["pieces"]
    }
    present = faces(path / "faces/level-0")
    if not planned or len(planned) != len(layout["pieces"]) or present != planned:
        raise ValueError(
            f"reader output coverage: {len(planned - present)} missing, "
            f"{len(present - planned)} unexpected, {len(planned)} planned"
        )
    return len(present)
