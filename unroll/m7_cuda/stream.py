import argparse
import fcntl
import json
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_plan import CT
from trace_stream import Published, Trace, digest, graph_size_ok, native_log


def run(args):
    cfg = json.loads((args.work / "scan.json").read_text())
    units = json.loads((args.work / "units_plan.json").read_text())
    by_name = {u["name"]: u for u in units}
    names = list(dict.fromkeys(args.names or by_name))
    if any(n not in by_name or Path(n).name != n for n in names):
        raise ValueError("unknown or invalid unit name")
    chosen = [u for u in units if u["name"] in names]
    bins = HERE.parents[1] / "runtime" / "bin"
    native = bins / "libunroll-stream.so"
    ctlib = bins / "libatlas-ct.so"
    trace_args = shlex.split(os.getenv("UNROLL_TRACE_ARGS", ""))
    if (
        any(
            x in trace_args
            for x in (
                "--tile-z",
                "--tile-yx",
                "--tile-pad",
                "--stride",
                "--no-cuda",
                "--no-cuda-crest",
                "--no-cuda-graph",
                "--surface",
                "--field",
                "--anchor",
                "--box",
                "--axis",
                "--out",
                "--save-graph",
            )
        )
        or os.getenv("UNROLL_ANCHOR", "0") != "0"
    ):
        raise ValueError("streaming needs fixed trace tiles and independent planned units")
    mask_path = args.work / "papyrus_mask_L4.npy"
    if not mask_path.exists():
        mask_path = args.work / "papyrus_mask_L4.npz"
    signature = digest(
        [
            native,
            ctlib,
            Path(__file__),
            HERE.parent / "atlas_plan.py",
            HERE.parent / "trace_stream.py",
            mask_path,
            args.work / "axis.json",
        ],
        ["m7", cfg["m7_url"], trace_args, cfg, units],
    )
    pending = []
    for unit in chosen:
        record = args.set_dir / "units" / unit["name"] / "record.json"
        graph = args.set_dir / "graphs" / unit["name"] / "surfels.bin"
        if record.exists() and graph_size_ok(graph):
            try:
                if json.loads(record.read_text()).get("prediction_method") == signature:
                    continue
            except ValueError:
                pass
        pending.append(unit)
    if not pending:
        return
    if mask_path.suffix == ".npz":
        with np.load(mask_path) as packed:
            mask = np.unpackbits(
                packed["mask"], axis=-1, count=int(packed["shape"][-1])
            ).view(bool)
    else:
        mask = np.load(mask_path, mmap_mode="r").astype(bool, copy=False)
    scan = CT(ctlib, cfg["m7_url"], 16)
    predictor = None
    try:
        boxes = [tuple((u[a + "0"], u[a + "1"]) for a in "zyx") for u in pending]
        if any(
            lo < 0 or lo >= hi or hi > n
            for box in boxes
            for (lo, hi), n in zip(box, scan.shape, strict=True)
        ):
            raise ValueError("planned unit lies outside m7 shape")
        predictor = Published(scan, boxes, mask)
        trace = Trace(native, predictor)
        for unit, box in zip(pending, boxes, strict=True):
            name = unit["name"]
            log = args.set_dir / "logs" / f"{name}.trace.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            with tempfile.TemporaryDirectory(dir=args.set_dir) as tmp:
                stage = Path(tmp)
                command = [
                    "unroll-trace",
                    "--axis",
                    args.work / "axis.json",
                    "--box",
                    ",".join(f"{lo}:{hi}" for lo, hi in box),
                    "--curl",
                    str(cfg["curl"]),
                    "--stride",
                    "8",
                    "--voxel",
                    str(cfg["voxel_um"]),
                    "--min-nodes",
                    "200",
                    "--sample",
                    cfg["scroll"],
                    "--scan",
                    cfg["scan"],
                    "--timings",
                    *trace_args,
                    "--save-graph",
                    stage,
                    "--skip-emit",
                    "--out",
                    stage,
                ]
                with native_log(log):
                    trace.run(command, box)
                    print(
                        f"trace timing: surface_source {trace.source_seconds:.2f}",
                        flush=True,
                    )
                if not graph_size_ok(stage / "surfels.bin"):
                    raise ValueError(f"incomplete graph for {name}")
                record = json.loads((stage / "record.json").read_text())
                record["prediction_method"] = signature
                (stage / "record.json").write_text(json.dumps(record) + "\n")
                dest = args.set_dir / "units" / name
                graph = args.set_dir / "graphs" / name
                dest.mkdir(parents=True, exist_ok=True)
                graph.mkdir(parents=True, exist_ok=True)
                (dest / "record.json").unlink(missing_ok=True)
                (stage / "surfels.bin").replace(graph / "surfels.bin")
                (stage / "record.json").replace(dest / "record.json")
            print(
                f"{name} {time.monotonic() - start:.2f}s cumulative m7 chunks {scan.fetched}",
                flush=True,
            )
        if scan.count or predictor.requests:
            raise RuntimeError("trace ended before consuming the planned m7 stream")
    finally:
        if predictor is not None:
            predictor.pool.shutdown()
        scan.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--set-dir", required=True, type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    args.set_dir.mkdir(parents=True, exist_ok=True)
    with (args.set_dir / ".m7.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
