import argparse
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from quality import compare, graph, solve_metrics

REPO = Path(__file__).resolve().parents[2]


def call(args, env=None, log=None):
    start = time.monotonic()
    subprocess.run(
        list(map(str, args)),
        cwd=REPO,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT if log else None,
        check=True,
    )
    return time.monotonic() - start


def separate_cuda_process(function, *args):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(function, *args).result()


def gpu_info():
    import torch

    prop = torch.cuda.get_device_properties(0)
    uuid = str(getattr(prop, "uuid", "")).removeprefix("GPU-").lower()
    fields = "--query-gpu=uuid,name,memory.total,driver_version"
    table = subprocess.check_output(
        ["nvidia-smi", fields, "--format=csv,noheader"], text=True
    ).splitlines()
    rows = [[s.strip() for s in line.split(",")] for line in table]
    selected = [r for r in rows if r[0].removeprefix("GPU-").lower() == uuid]
    if not selected and len(rows) == 1:
        selected = rows
    if len(selected) != 1:
        raise ValueError("unable to identify the CUDA device in nvidia-smi")
    return dict(zip(("uuid", "name", "memory", "driver"), selected[0], strict=True))


def measure_stage(args, env, log, gpu):
    stop = threading.Event()
    command = [
        "nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ]

    def used():
        return int(subprocess.check_output(command, text=True, timeout=10).strip())

    samples = [used()]

    def watch():
        while not stop.wait(0.5):
            samples.append(used())

    with ThreadPoolExecutor(max_workers=1) as pool:
        monitor = pool.submit(watch)
        try:
            seconds = call(args, env, log)
        finally:
            stop.set()
            monitor.result()
    samples.append(used())
    return seconds, dict(initial_mib=samples[0], peak_mib=max(samples), samples=len(samples))


def root(name):
    return Path(
        subprocess.check_output(
            ["./run.sh", "paths", name], cwd=REPO, text=True
        ).strip()
    )


def fixtures(out):
    shared = REPO / "runtime/bin/libunroll-stream.so"
    call([sys.executable, "tests/atlas_stream_fixture.py", "--cuda"])
    sampler = out / "libstack.so"
    call(
        [
            "nvcc",
            "-O3",
            "--fmad=false",
            "-std=c++17",
            "-arch=native",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "sampling/sample_cuda/stack.cu",
            "-o",
            sampler,
        ]
    )
    exe = out / "backend-parity"
    call(
        [
            "cc",
            "-O2",
            "-ffp-contract=off",
            "tests/trace_backend_parity.c",
            shared,
            sampler,
            "-lm",
            f"-Wl,-rpath,{shared.parent}",
            f"-Wl,-rpath,{out}",
            "-o",
            exe,
        ]
    )
    call([exe])
    return trace_fixture(out)


def trace_fixture(out, lanes=None):
    z, y, x = np.indices((72, 96, 104))
    radius = np.hypot(x - 51.5, y - 47.5)
    prob = np.maximum.reduce(
        [
            np.exp(-0.5 * ((radius - r - 1.8 * np.sin(z / 11)) / 1.3) ** 2)
            for r in (12, 23, 35)
        ]
    )
    fixture = out / "fixture"
    fixture.mkdir()
    np.save(fixture / "surface.npy", np.rint(prob * 250).astype(np.uint8))
    (fixture / "axis.json").write_text("[[0,51.5,47.5],[72,51.5,47.5]]")
    runs = {}
    variants = (
        (
            ("cpu", ["--no-cuda"]),
            ("cuda_crest", ["--no-cuda-graph", "--no-cuda-flow"]),
            ("cuda", ["--require-device"]),
        )
        if lanes is None
        else lanes
    )
    for lane, flags in variants:
        work = fixture / lane
        (work / "logs").mkdir(parents=True)
        with (work / "logs/shell.log").open("w") as f:
            sec = call(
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
                log=f,
            )
        cells, pieces = graph(work / "surfels.bin")
        if not len(cells) or not pieces:
            raise ValueError("empty synthetic crest or pieces")
        runs[lane] = (cells, pieces, solve_metrics(work, "shell"), sec)
    if lanes is not None:
        return runs
    import torch
    from stream import Predictor
    from trace_stream import Published, Trace, native_log

    surface = np.load(fixture / "surface.npy")

    class Host(Published):
        def __init__(self):
            pass

        def read(self, box):
            return np.ascontiguousarray(surface[tuple(slice(lo, hi) for lo, hi in box)])

    class Device(Predictor):
        def __init__(self):
            pass

        def read(self, box):
            return torch.from_numpy(Host().read(box)).cuda()

    for label, provider in (("host_stream", Host()), ("device_stream", Device())):
        dest = fixture / label
        (dest / "logs").mkdir(parents=True)
        trace = Trace(REPO / "runtime/bin/libunroll-stream.so", provider)
        tic = time.monotonic()
        with native_log(dest / "logs/shell.log"):
            trace.run(
                [
                    "unroll-trace",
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
                    dest,
                    "--out",
                    dest,
                ],
                tuple((0, n) for n in surface.shape),
            )
        cells, pc = graph(dest / "surfels.bin")
        metrics = solve_metrics(dest, "shell")
        if (
            not np.array_equal(cells, runs["cuda"][0])
            or pc != runs["cuda"][1]
            or metrics != runs["cuda"][2]
        ):
            raise ValueError(f"{label} has different geometry or winding")
        runs[label] = (cells, pc, metrics, time.monotonic() - tic)
    a, n, ref, _ = runs["cuda_crest"]
    b, m, new, _ = runs["cuda"]
    c = runs["cpu"][0]
    iou = len(np.intersect1d(c, b)) / len(np.union1d(c, b))
    if not np.array_equal(a, b) or n != m or ref != new or iou < 0.995:
        raise ValueError(
            f"synthetic graph mismatch: pieces {n}/{m}, winding {ref}/{new}, CPU crest IoU {iou}"
        )
    return {
        "crest_cell_iou_cpu_cuda": iou,
        "pieces": m,
        "winding": new,
        "seconds": {k: v[3] for k, v in runs.items()},
    }


def faces(path):
    return {
        f.relative_to(path)
        for f in path.rglob("piece-*.png")
        if re.fullmatch(r"piece-\d+\.png", f.name)
    }


def compare_faces(candidate, reference):
    a, b = faces(reference), faces(candidate)
    if not a or not b:
        raise ValueError("reader-v3 face images missing")
    sum_error = pixels = aligned = 0
    for p in sorted(a & b):
        with Image.open(candidate / p) as im, Image.open(reference / p) as ref:
            if im.size != ref.size:
                continue
            x, y = (
                np.asarray(im.convert("L"), dtype=np.int16),
                np.asarray(ref.convert("L"), dtype=np.int16),
            )
            sum_error += int(np.abs(x - y).sum(dtype=np.int64))
            pixels += x.size
            aligned += 1
    return {
        "reference": len(a),
        "candidate": len(b),
        "matching_paths": len(a & b),
        "same_size": aligned,
        "pixels": pixels,
        "mask_mae": sum_error / (255 * pixels) if pixels else None,
    }


def check_face_coverage(run, scan_level):
    path = run / "root" / scan_level
    layout = json.loads((path / "sheet/layout.json").read_text())
    planned = {
        Path(p["unit"]) / f"piece-{p['piece']:04d}.png" for p in layout["pieces"]
    }
    present = faces(path / "faces/level-0")
    if not planned or len(planned) != len(layout["pieces"]) or present != planned:
        raise ValueError(
            f"reader output coverage: {len(planned - present)} missing, "
            f"{len(present - planned)} unexpected, {len(planned)} planned"
        )
    return len(present)


def verify_reader(run, env, scroll, scan):
    level = Path("unwrapping/level") / scroll / scan
    source = run / "root" / level
    isolated = run.parent / "reader-parity"
    dest = isolated / level
    (dest / "sheet").mkdir(parents=True)
    for p in [source / "curl.json", *sorted((source / "sheet").glob("*.json"))]:
        if p.name != "layout.json":
            (dest / p.relative_to(source)).symlink_to(p)
    (dest / "pieces").symlink_to(source / "pieces", target_is_directory=True)
    layout = json.loads((source / "sheet/layout.json").read_text())
    ordered = sorted(layout["pieces"], key=lambda p: (p["area"], p["unit"], p["piece"]))
    if not ordered:
        raise ValueError("empty reference reader layout")
    indices = sorted({round((len(ordered) - 1) * f) for f in (0.25, 0.50, 0.90)})
    layout["pieces"] = [ordered[i] for i in indices]
    layout["record"]["pieces"] = len(indices)
    (dest / "sheet/layout.json").write_text(json.dumps(layout))
    oracle = dict(
        env,
        HERCULEX_OUTPUTS=str(isolated),
        HERCULEX_BRICKS=str(run / "bricks"),
        HERCULEX_INK_MODEL="reader-v3",
        HERCULEX_STACK_SAMPLER="cpu",
        HERCULEX_KEEP_STACKS="0",
        HERCULEX_UNITS="",
    )
    with (isolated / "read.log").open("w") as log:
        call(["./run.sh", "ink", scroll, scan], oracle, log)
    result = compare_faces(source / "faces/level-0", dest / "faces/level-0")
    result["pieces"] = [(p["unit"], p["piece"]) for p in layout["pieces"]]
    if result["reference"] != len(indices) or result["same_size"] != len(indices):
        raise ValueError("fixed-mesh reader comparison is missing faces")
    return result


def verify_tiles(scan, plan, env, out):
    import torch
    from model_runner import Engine, torch_model

    sys.path.insert(0, str(REPO / "unroll"))
    from atlas_plan import CT, Schedule
    from trace_stream import ct_url

    cfg = json.loads((scan / "scan.json").read_text())
    with np.load(scan / "papyrus_mask_L4.npz") as packed:
        mask = np.unpackbits(
            packed["mask"], axis=-1, count=int(packed["shape"][-1])
        ).view(bool)
    url = env.get("UNROLL_ATLAS_CT") or ct_url(
        root("library") / "catalog/metadata.json", cfg
    )
    ct = CT(REPO / "runtime/bin/libatlas-ct.so", url, 8)
    try:
        unit = plan[len(plan) // 2]
        box = tuple((unit[a + "0"], unit[a + "1"]) for a in "zyx")
        unit_grid = env.get("UNROLL_ATLAS_GRID", "unit") == "unit"
        all_keys = list(Schedule([box], ct.shape, mask, 128, 120, unit_grid).uses)
        if not all_keys:
            raise ValueError("validation slab has no CT tiles")
        keys = [
            all_keys[int(i)]
            for i in np.linspace(
                0, len(all_keys) - 1, min(32, len(all_keys)), dtype=int
            )
        ]
        ct.plan(keys, mask)
        batch = int(env.get("UNROLL_ATLAS_BATCH", "2"))
        weights = env["UNROLL_ATLAS_WEIGHTS"]
        precision = env.get("UNROLL_ATLAS_PRECISION", "bf16")
        compile_model = env.get("UNROLL_ATLAS_COMPILE") == "1"
        reference = torch_model(weights, precision="bf16")
        if env.get("UNROLL_ATLAS_ENGINE"):
            candidate = Engine(env["UNROLL_ATLAS_ENGINE"], batch, 128)
        elif precision != "bf16" or compile_model:
            candidate = torch_model(weights, precision=precision, compile_model=compile_model)
        else:
            candidate = reference
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        results = []
        with torch.inference_mode():
            for i in range(0, len(keys), batch):
                raw = np.empty((batch, 128, 128, 128), np.uint8)
                valid = ct.prepare(keys[i : i + batch], raw)
                if not valid:
                    continue
                raw[len(valid) :] = raw[len(valid) - 1]
                x = torch.from_numpy(raw).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ref = reference(x).float().flatten(1)
                with torch.autocast("cuda", dtype=dtype):
                    pred = candidate(x).float().flatten(1)
                for k in range(len(valid)):
                    err = (pred[k] - ref[k]).abs().mean().item()
                    cor = torch.corrcoef(torch.stack((ref[k], pred[k])))[0, 1].item()
                    results.append(dict(box=valid[k], mae=err, pearson=cor))
        if not results or any(
            not (r["mae"] < 0.008 and r["pearson"] > 0.999) for r in results
        ):
            raise ValueError(f"Atlas tile parity failed: {results}")
        return results
    finally:
        ct.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scroll")
    ap.add_argument("scan")
    ap.add_argument("--fixture-only", action="store_true")
    ap.add_argument(
        "--predictor", choices=("m7", "atlas-mini-h", "both"), default="both"
    )
    ap.add_argument("--atlas-reference-set", type=Path)
    ap.add_argument("--atlas-reference-run", type=Path)
    ap.add_argument("--m7-reference-run", type=Path)
    ap.add_argument("--reference-seconds", type=float)
    ap.add_argument("--reader-mae-limit", type=float, default=2 / 255)
    ap.add_argument("--fresh-plan", action="store_true")
    ap.add_argument("--require-target", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.reader_mae_limit <= 1:
        ap.error("--reader-mae-limit must be in [0, 1]")
    hw = separate_cuda_process(gpu_info)
    os.environ["CUDA_VISIBLE_DEVICES"] = hw["uuid"]
    parent = root("outputs") / "bench/unroll"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.scroll}-{args.scan}-", dir=parent))
    print(f"{hw}\n{out}", flush=True)
    report = {
        "gpu": hw,
        "scroll": args.scroll,
        "scan": args.scan,
        "checkout": os.getenv("HERCULEX_SOURCE_REVISION") or subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=REPO,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        ).stdout.strip() or None,
        "lanes": {},
    }

    def save():
        (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    cmd = ["./run.sh", "unroll", args.scroll, args.scan]
    call(["./run.sh", "build"])
    call([*cmd, "build"], dict(os.environ, UNROLL_MODE="atlas"))
    report["fixture"] = separate_cuda_process(fixtures, out)
    save()
    if args.fixture_only:
        return
    work = Path(
        os.getenv(
            "UNROLL_WORK",
            root("library") / "cache/unroll" / f"{args.scroll}-{args.scan}",
        )
    ).resolve()
    base_run = root("outputs") / "runs/unroll" / f"{args.scroll}-{args.scan}"
    plan = json.loads((work / "units_plan.json").read_text())
    names = [u["name"] for u in plan]
    failures = []
    for lane in (
        ("m7", "atlas-mini-h") if args.predictor == "both" else (args.predictor,)
    ):
        ref_set = (
            (args.atlas_reference_set or work / "sets/atlas-mini-h-reference")
            if lane == "atlas-mini-h"
            else work
        )
        ref_run = (
            (
                args.atlas_reference_run
                or Path(str(base_run) + "-atlas-mini-h-reference")
            )
            if lane == "atlas-mini-h"
            else (args.m7_reference_run or base_run)
        )
        if (
            not (ref_set / "graphs").is_dir()
            or not (ref_run / "layout/layout_stats.json").is_file()
        ):
            raise ValueError(f"reference artifacts required: {ref_set}, {ref_run}")
        w = out / lane / "work"
        w.mkdir(parents=True)
        run = out / lane / "runs"
        for f in (
            "scan.json",
            "axis.json",
            "axis-source.json",
            "m7_L4.npy",
            "papyrus_mask_L4.npy",
            "papyrus_mask_L4.npz",
            "papyrus_mask_L4.u8",
            "units_plan.json",
        ):
            if (work / f).exists() and (
                not args.fresh_plan
                or f in ("scan.json", "axis.json", "axis-source.json")
            ):
                shutil.copyfile(work / f, w / f) if args.fresh_plan else (
                    w / f
                ).symlink_to(work / f)
        isolated = out / lane / "outputs"
        isolated.mkdir()
        if args.fresh_plan:
            meta = Path("unwrapping/level") / args.scroll / args.scan
            target = isolated / meta
            (target / "sheet").mkdir(parents=True)
            for key in ("curl.json", "sheet/axis.json", "sheet/axis-source.json"):
                src = root("outputs") / meta / key
                if src.is_file():
                    shutil.copyfile(src, target / key)
        env = dict(
            os.environ,
            HERCULEX_OUTPUTS=str(isolated),
            UNROLL_MODE="atlas" if lane == "atlas-mini-h" else lane,
            UNROLL_TRACE_IO="stream",
            UNROLL_WORK=str(w),
            UNROLL_RUNS=str(run),
            UNROLL_SET="candidate",
            UNROLL_INK="reader-v3",
            UNROLL_ANCHOR="0",
            UNROLL_LAYOUT="native",
            STITCH_CUDA="1",
            STITCH_FLATTEN="gpu",
            HERCULEX_STACK_SAMPLER="texture",
            UNROLL_TRACE_ARGS="--timings --require-device",
        )
        result = report["lanes"][lane] = {
            "seconds": {},
            "gpu_memory": {},
            "plan_input": "fresh" if args.fresh_plan else "prepared",
        }
        if lane == "atlas-mini-h":
            result["tiles"] = separate_cuda_process(verify_tiles, work, plan, env, out)
        for stage in (["plan"] if args.fresh_plan else []) + [
            "trace",
            "stitch",
            "layout",
            "root",
            "read",
        ]:
            with (w / f"{stage}.log").open("w") as log:
                seconds, memory = measure_stage([*cmd, stage], env, log, hw["uuid"])
                result["seconds"][stage] = seconds
                result["gpu_memory"][stage] = memory
            save()
        current = json.loads((w / "units_plan.json").read_text())
        if current != plan:
            raise ValueError("reference and benchmark unit plans differ")
        result["quality"] = compare(
            ref_set, w / "sets/candidate", ref_run, run, names, lane == "m7"
        )
        metrics = result["quality"]
        failures.extend(metrics["failures"])
        level = Path("unwrapping/level") / args.scroll / args.scan
        result["reader_faces"] = check_face_coverage(run, level)
        current_faces = run / "root" / level / "faces/level-0"
        archives = (ref_run / "root" / level / "faces/level-0", ref_run / "faces/level-0")
        result["archived_reader"] = None
        for archive in archives:
            if faces(archive):
                result["archived_reader"] = compare_faces(current_faces, archive)
                break
        result["fixed_mesh_reader"] = verify_reader(run, env, args.scroll, args.scan)
        if result["fixed_mesh_reader"]["mask_mae"] > args.reader_mae_limit:
            failures.append(f"{lane} fixed-mesh reader mask MAE")
        result["through_root_seconds"] = sum(
            v for k, v in result["seconds"].items() if k != "read"
        )
        result["through_read_seconds"] = sum(result["seconds"].values())
        if args.reference_seconds:
            result["end_to_end_speedup"] = (
                args.reference_seconds / result["through_read_seconds"]
            )
        if args.require_target:
            if not args.fresh_plan:
                raise ValueError("--require-target needs --fresh-plan")
            if not ("5090" in hw["name"] or "4090" in hw["name"]):
                raise ValueError("time target requires an RTX 4090 or RTX 5090")
            if result["through_read_seconds"] > (900 if "5090" in hw["name"] else 1500):
                failures.append(f"{lane} end-to-end wall time")
        if (
            args.scroll == "PHerc0813"
            and args.scan == "20250821151723"
            and lane == "atlas-mini-h"
        ):
            q = metrics["candidate"]
            if (
                q["area_cm2"] < 12000
                or q["largest_group_cm2"] < 1850
                or len(q["joint_resid_mm"]) < 2
                or q["joint_resid_mm"][1] > 0.43
            ):
                failures.append("PHerc0813 atlas full-scroll geometry gates")
        save()
    report["failures"] = failures
    save()
    if failures:
        sys.exit(f"benchmark failed: {failures}")


if __name__ == "__main__":
    main()
