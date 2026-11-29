import json
import re
import struct
from pathlib import Path

import numpy as np


def graph(path):
    with path.open("rb") as f:
        n, k = struct.unpack("=qq", f.read(16))
    if n < 0 or not 0 <= k <= n or path.stat().st_size != 16 + 64 * n:
        raise ValueError(f"incomplete graph {path}")
    if not n:
        return np.empty(0, dtype="int32"), k
    rec = np.memmap(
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
        shape=(n,),
    )
    return np.unique(rec["cell"]), k


def solve_metrics(folder, unit):
    for ext in (".trace.log", ".log"):
        path = folder / "logs" / (unit + ext)
        if path.exists():
            break
    txt = path.read_text()
    pattern = r"order_ge=(\d+)/(\d+), same=(\d+)/(\d+), energy=(\d+)"
    match = re.search(pattern, txt)
    if not match:
        raise ValueError(f"missing winding statistics in {path}")
    a, b, c, d, energy = map(int, match.groups())
    return {"order": a / max(1, b), "same": c / max(1, d), "energy": energy}


def compare(ref_set, new_set, ref_run, new_run, units, same_lattice):
    slabs = []
    failures = []
    for name in units:
        a, pa = graph(ref_set / "graphs" / name / "surfels.bin")
        b, pb = graph(new_set / "graphs" / name / "surfels.bin")
        overlap = len(np.intersect1d(a, b, assume_unique=True))
        total = len(a) + len(b) - overlap
        iou = overlap / total if total else 1.0
        sa, sb = solve_metrics(ref_set, name), solve_metrics(new_set, name)
        delta = {
            "crest_cell_iou": iou,
            "pieces_reference": pa,
            "pieces_candidate": pb,
            "winding_reference": sa,
            "winding_candidate": sb,
        }
        if (
            iou < 0.995
            or abs(pa - pb) > max(1, 0.005 * pa)
            or any(abs(sa[k] - sb[k]) > 0.0005 for k in ("order", "same"))
            or (same_lattice and sb["energy"] > sa["energy"])
        ):
            failures.append(name)
        log = new_set / "logs" / (name + ".trace.log")
        if not log.exists():
            log = new_set / "logs" / (name + ".log")
        delta["trace_timings"] = {
            stage: float(sec)
            for stage, sec in re.findall(
                r"trace timing: (\w+) ([0-9.]+)", log.read_text()
            )
        }
        slabs.append(dict(unit=name, **delta))
    layouts = [
        json.loads((p / "layout/layout_stats.json").read_text())
        for p in (ref_run, new_run)
    ]

    def stats(l):
        return {
            k: l[k]
            for k in (
                "pieces",
                "area_cm2",
                "unrolled_once_cm2",
                "largest_group_cm2",
                "joint_resid_mm",
            )
        }

    a, b = map(stats, layouts)
    for run, measured in ((ref_run, a), (new_run, b)):
        pieces = json.loads((run / "pieces/record.json").read_text())
        measured["isometric_fraction"] = pieces["isometric_pass"] / max(
            1, pieces["piece_count"]
        )
    if a["isometric_fraction"] - b["isometric_fraction"] > 0.0005:
        failures.append("isometric_fraction")
    for metric, tol in (
        ("pieces", 0.005),
        ("area_cm2", 0.002),
        ("unrolled_once_cm2", 0.01),
        ("largest_group_cm2", 0.01),
    ):
        if abs(b[metric] - a[metric]) > tol * max(a[metric], 1):
            failures.append(metric)
    if len(a["joint_resid_mm"]) != len(b["joint_resid_mm"]) or (
        len(a["joint_resid_mm"]) > 1
        and b["joint_resid_mm"][1]
        > max(1.01 * a["joint_resid_mm"][1], a["joint_resid_mm"][1] + 0.001)
    ):
        failures.append("p90_joint_residual")
    return dict(units=slabs, reference=a, candidate=b, failures=failures)
