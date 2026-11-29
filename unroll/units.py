import fcntl
import json
import os
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_stream import ct_url, digest, graph_size_ok


def run(names):
    work = Path(os.environ["UNROLL_WORK"])
    out = work / "sets" / os.environ["UNROLL_SET"] if os.getenv("UNROLL_SET") else work
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((work / "scan.json").read_text())
    plan = {u["name"]: u for u in json.loads((work / "units_plan.json").read_text())}
    if any(n not in plan or n != Path(n).name or n in (".", "..") for n in names):
        raise ValueError("unknown or invalid trace unit")
    model = os.getenv("UNROLL_MODE", "m7")
    infer = model == "atlas" or os.getenv("UNROLL_M7_SOURCE") == "ct"
    trace = Path("runtime/bin/unroll-trace")
    fetch_args, predict_args = [], []
    trace_args = shlex.split(os.getenv("UNROLL_TRACE_ARGS", ""))
    if os.getenv("UNROLL_ANCHOR") == "1":
        trace_args.extend(["--anchor", str(out / "graphs")])
    inputs = [
        trace,
        HERE / "units.py",
        HERE / "fetch.py",
        work / "axis.json",
        work / "papyrus_mask_L4.npz",
    ]
    if infer:
        library = Path(subprocess.check_output(["./run.sh", "paths", "library"], text=True).strip())
        url = os.getenv("UNROLL_ATLAS_CT") or ct_url(library / "catalog/metadata.json", cfg)
        fetch_args = ["--url", url, "--chunks-only"]
        lane = "apple" if sys.platform == "darwin" else "cuda"
        inputs += sorted((HERE / f"{model}_{lane}").glob("*.*")) + [
            HERE / "predict.sh",
            HERE / "volume_u8.h",
        ]
        if model == "atlas":
            weights = library / "weights/atlas"
            inputs.extend(
                [
                    Path(
                        os.getenv("UNROLL_ATLAS_WEIGHTS", weights / "atlas-mini-h-full.safetensors")
                    ),
                    Path(
                        os.getenv("UNROLL_ATLAS_ROPE", weights / "atlas-mini-h-rope16.safetensors")
                    ),
                ]
            )
            dims = ",".join(map(str, np.load(work / "papyrus_mask_L4.npz")["shape"]))
            predict_args = [
                "--mask",
                str(work / "papyrus_mask_L4.u8"),
                "--mask-dims",
                dims,
                "--stride",
                os.getenv("UNROLL_ATLAS_STRIDE", "120"),
                "--batch",
                os.getenv("UNROLL_ATLAS_BATCH", "2"),
            ]
            inputs.append(work / "papyrus_mask_L4.u8")
        else:
            inputs.extend(
                [
                    HERE / "m7.h",
                    library / "weights/surface/m7.json",
                    library / "weights/surface/m7.safetensors",
                ]
            )
    signature = digest(inputs, [cfg, plan, model, fetch_args, predict_args, trace_args])
    failures = 0
    with (
        (out / ".trace.lock").open("a") as lock,
        tempfile.TemporaryDirectory(dir=out) as tmp,
        ThreadPoolExecutor(1) as pool,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = []
        for name in dict.fromkeys(names):
            record = out / "units" / name / "record.json"
            if graph_size_ok(out / "graphs" / name / "surfels.bin") and record.exists():
                try:
                    if json.loads(record.read_text()).get("prediction_method") == signature:
                        print(f"SKIP {name}", flush=True)
                        continue
                except ValueError:
                    pass
            pending.append(name)

        def command(args, log):
            with log.open("w") as stream:
                subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True)

        def fetch(name):
            return pool.submit(
                command,
                [
                    "python3",
                    "-I",
                    HERE / "fetch.py",
                    "unit",
                    name,
                    Path(tmp) / f"{name}.npy",
                    "--work",
                    work,
                    *fetch_args,
                ],
                logs / f"{name}.fetch.log",
            )

        future = fetch(pending[0]) if pending else None
        for i, name in enumerate(pending):
            current = future
            future = fetch(pending[i + 1]) if i + 1 < len(pending) else None
            slab = Path(tmp) / f"{name}.npy"
            surface = Path(tmp) / "surface.npy" if infer else slab
            unit = plan[name]
            box = ",".join(f"{unit[a + '0']}:{unit[a + '1']}" for a in "zyx")
            stage = Path(tmp) / name
            stage.mkdir()
            log = logs / f"{name}.fetch.log"
            print(f"START {name} {box}", flush=True)
            try:
                current.result()
                if infer:
                    log = logs / f"{name}.predict.log"
                    command(
                        [
                            HERE / "predict.sh",
                            model,
                            "--ct",
                            slab,
                            "--box",
                            box,
                            "--out",
                            surface,
                            *predict_args,
                        ],
                        log,
                    )
                    slab.unlink()
                    if model == "m7":
                        volume = np.load(surface, mmap_mode="r+")
                        packed = np.load(work / "papyrus_mask_L4.npz")
                        mask = np.unpackbits(packed["mask"], axis=-1, count=int(packed["shape"][2]))
                        y, x = (
                            np.minimum(np.arange(unit[a + "0"], unit[a + "1"]) // 16, n - 1)
                            for a, n in zip("yx", mask.shape[1:], strict=True)
                        )
                        for z, plane in enumerate(volume):
                            plane *= mask[min((unit["z0"] + z) // 16, len(mask) - 1)][np.ix_(y, x)]
                        del volume
                log = logs / f"{name}.log"
                command(
                    [
                        trace,
                        "--surface",
                        surface,
                        "--axis",
                        work / "axis.json",
                        "--box",
                        box,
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
                        *trace_args,
                        "--save-graph",
                        stage,
                        "--skip-emit",
                        "--out",
                        stage,
                    ],
                    log,
                )
                if not graph_size_ok(stage / "surfels.bin"):
                    raise ValueError("incomplete trace graph")
                result = json.loads((stage / "record.json").read_text())
                result["prediction_method"] = signature
                (stage / "record.json").write_text(json.dumps(result) + "\n")
                graph = out / "graphs" / name
                dest = out / "units" / name
                graph.mkdir(parents=True, exist_ok=True)
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "record.json").unlink(missing_ok=True)
                (stage / "surfels.bin").replace(graph / "surfels.bin")
                (stage / "record.json").replace(dest / "record.json")
                print(f"DONE {name}", flush=True)
            except (subprocess.CalledProcessError, OSError, ValueError) as exc:
                print(f"FAIL {name}: {exc}; see {log}", file=sys.stderr)
                failures += 1
            finally:
                slab.unlink(missing_ok=True)
                surface.unlink(missing_ok=True)
        if failures:
            sys.exit(f"{failures} unit(s) failed; rerun the trace stage to retry them.")


if __name__ == "__main__":
    run(sys.argv[1:])
