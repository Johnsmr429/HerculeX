import argparse
import ctypes as ct
import fcntl
import json
import os
import shlex
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_plan import CT, Schedule, relative
from trace_stream import Published, Trace, View, ct_url, digest, graph_size_ok, native_log, origin


def weights(tile, step, device):
    overlap = tile - step
    ramp = np.ones(tile, dtype=np.float32)
    if overlap:
        edge = 0.5 - 0.5 * np.cos(
            np.pi * (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        )
        ramp[:overlap] = edge
        ramp[-overlap:] = edge[::-1]
    return torch.tensor(
        (ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]).astype(
            np.float16
        ),
        device=device,
    )


Triple = ct.c_int32 * 3


class BlendTile(ct.Structure):
    _fields_ = [
        ("weighted", ct.c_void_p),
        ("plane", ct.c_int64),
        ("row", ct.c_int64),
        ("first", Triple),
        ("extent", Triple),
        ("weight_first", Triple),
    ]


class BlendBox(ct.Structure):
    _fields_ = [
        ("weights", ct.c_void_p),
        ("mask", ct.c_void_p),
        ("output", ct.c_void_p),
        ("origin", Triple),
        ("shape", Triple),
        ("mask_shape", Triple),
        ("tile", ct.c_int32),
    ]


class Blend:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.lib.hx_atlas_blend.argtypes = [
            ct.POINTER(BlendBox), ct.POINTER(BlendTile), ct.c_int32, ct.c_void_p
        ]

    def __call__(self, box, parts, weight, mask):
        shape = tuple(hi - lo for lo, hi in box)
        out = torch.empty(shape, device=weight.device, dtype=torch.uint8)
        params = BlendBox(
            weight.data_ptr(), mask.data_ptr(), out.data_ptr(), Triple(*origin(box)),
            Triple(*shape), Triple(*mask.shape), weight.shape[0],
        )
        tiles = (BlendTile * len(parts))()
        for i, (dst, part, w) in enumerate(parts):
            if part.stride(2) != 1:
                raise ValueError("Atlas prediction rows must be contiguous")
            tiles[i] = BlendTile(
                part.data_ptr(), part.stride(0), part.stride(1),
                Triple(*(s.start for s in dst)), Triple(*part.shape),
                Triple(*(s.start for s in w)),
            )
        stream = torch.cuda.current_stream().cuda_stream
        if self.lib.hx_atlas_blend(ct.byref(params), tiles, len(parts), stream):
            raise RuntimeError("device overlap-add failed")
        return out


class Predictor:
    def __init__(
        self, scan, schedule, mask, net, batch, step, dtype, device, cache_bytes, blend=None
    ):
        self.scan, self.schedule, self.net = scan, schedule, net
        self.device, self.dtype, self.batch = device, dtype, batch
        self.tile = schedule.tile
        self.mask = torch.as_tensor(mask, device=device).contiguous()
        self.blend = blend
        self.weight = weights(self.tile, step, device)
        self.cache = {}
        self.limit = cache_bytes
        self.resident = self.inferred = self.reused = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        scan.plan(schedule.uses, mask)

    def prepare(self, group):
        host = torch.empty(
            (self.batch, self.tile, self.tile, self.tile),
            dtype=torch.uint8,
            pin_memory=self.device == "cuda",
        )
        valid = self.scan.prepare(group, host.numpy())
        if valid and len(valid) < self.batch:
            host[len(valid) :].copy_(host[len(valid) - 1 : len(valid)])
        return valid, host

    def infer(self, keys):
        groups = [keys[i : i + self.batch] for i in range(0, len(keys), self.batch)]
        fut = self.pool.submit(self.prepare, groups[0]) if groups else None
        for i, group in enumerate(groups):
            valid, host = fut.result()
            if i + 1 < len(groups):
                fut = self.pool.submit(self.prepare, groups[i + 1])
            self.cache.update(dict.fromkeys(group))
            if valid:
                data = host.to(self.device, non_blocking=True)
                with torch.autocast(
                    self.device, dtype=self.dtype, enabled=self.device == "cuda"
                ):
                    pred = (self.net(data)[: len(valid)] * self.weight).to(
                        torch.float16
                    )
                for key, slab in zip(valid, pred.unbind(), strict=True):
                    self.cache[key] = (origin(key), slab, 0)
                self.inferred += len(valid)

    def read(self, box):
        expected, keys = self.schedule.requests.popleft()
        if box != expected:
            raise ValueError(f"native tile {box} differs from schedule {expected}")
        if not keys:
            return None
        new = [key for key in keys if key not in self.cache]
        self.reused += len(keys) - len(new)
        self.infer(new)
        parts = []
        for key in keys:
            uses = self.schedule.uses[key]
            active = uses.popleft()
            entry = self.cache.pop(key)
            if entry is not None:
                start, weighted, used = entry
                self.resident -= used
                dst = relative(active, origin(box))
                part = weighted[relative(active, start)].to(self.device)
                parts.append((dst, part, relative(active, origin(key))))
                if uses:
                    remain = tuple(
                        (min(r[axis][0] for r in uses), max(r[axis][1] for r in uses))
                        for axis in range(3)
                    )
                    part = weighted[relative(remain, start)]
                    size = part.numel() * part.element_size()
                    on_device = self.resident + size <= self.limit
                    storage = self.device if on_device else "cpu"
                    data = part.to(
                        device=storage, copy=True, memory_format=torch.contiguous_format
                    )
                    entry = (origin(remain), data, size if on_device else 0)
                    self.resident += entry[2]
            if uses:
                self.cache[key] = entry
            else:
                del self.schedule.uses[key]
        if self.blend is not None:
            return self.blend(box, parts, self.weight, self.mask)
        shape = tuple(hi - lo for lo, hi in box)
        acc = torch.zeros(shape, device=self.device, dtype=torch.float16)
        denom = torch.zeros_like(acc)
        for dst, part, w in parts:
            acc[dst].add_(part)
            denom[dst].add_(self.weight[w])
        axes = [
            torch.arange(lo, hi, device=self.device)
            .div(16, rounding_mode="floor")
            .clamp_max(n - 1)
            for (lo, hi), n in zip(box, self.mask.shape, strict=True)
        ]
        out = torch.empty(shape, dtype=torch.uint8, device=self.device)
        for z in range(0, shape[0], 8):
            sl = slice(z, z + 8)
            d = denom[sl].float()
            prob = (
                acc[sl]
                .float()
                .div_(torch.where(d > 0, d, 1))
                .mul_(255)
                .clamp_(0, 255)
                .round_()
            )
            mask = self.mask[
                axes[0][sl, None, None], axes[1][None, :, None], axes[2][None, None, :]
            ]
            out[sl].copy_(prob * mask)
        return out

    def borrow(self, box, sample, last):
        with torch.inference_mode():
            out = self.read(box)
            if last:
                torch.cuda.empty_cache()
            if out is None or not (out[sample] >= 24).any().item():
                return None
            torch.cuda.current_stream().synchronize()
            return out, View(out.data_ptr(), out.stride(0), out.stride(1), 0)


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
    atlas = args.predictor == "atlas-mini-h"
    url = (
        (os.getenv("UNROLL_ATLAS_CT") or ct_url(args.catalog, cfg))
        if atlas
        else cfg["m7_url"]
    )
    engine = os.getenv("UNROLL_ATLAS_ENGINE")
    weights_file = Path(engine or os.environ["UNROLL_ATLAS_WEIGHTS"]) if atlas else None
    precision = os.getenv("UNROLL_ATLAS_PRECISION", "bf16")
    compile_model = atlas and not engine and os.getenv("UNROLL_ATLAS_COMPILE") == "1"
    if atlas and torch is None:
        raise ValueError("Atlas inference requires CUDA PyTorch")
    grid = os.getenv("UNROLL_ATLAS_GRID", "unit")
    blend = os.getenv("UNROLL_ATLAS_BLEND", "native")
    if blend not in ("native", "torch"):
        raise ValueError("UNROLL_ATLAS_BLEND must be native or torch")
    if grid not in ("unit", "scan"):
        raise ValueError("UNROLL_ATLAS_GRID must be scan or unit")
    batch = int(os.getenv("UNROLL_ATLAS_BATCH", "2"))
    if batch < 1:
        raise ValueError("positive batch size required")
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
        raise ValueError(
            "streaming needs fixed trace tiles and independent planned units"
        )
    mask_path = args.work / "papyrus_mask_L4.npy"
    if not mask_path.exists():
        mask_path = args.work / "papyrus_mask_L4.npz"
    files = [
        native,
        ctlib,
        Path(__file__),
        HERE / "model_runner.py",
        HERE.parent / "atlas_plan.py",
        HERE.parent / "trace_stream.py",
        mask_path,
        args.work / "axis.json",
    ]
    if weights_file:
        files.append(weights_file)
    if atlas and not engine:
        files.append(HERE.parent / "atlas_model.py")
        if os.getenv("UNROLL_ATLAS_BASE"):
            files.append(Path(os.environ["UNROLL_ATLAS_BASE"]))
    signature = digest(
        files,
        [
            args.predictor,
            url,
            precision,
            batch,
            bool(engine),
            compile_model,
            grid,
            blend,
            trace_args,
            cfg,
            units,
            torch.__version__ if atlas else None,
        ],
    )
    pending = []
    for u in chosen:
        dest = args.set_dir / "units" / u["name"] / "record.json"
        graph = args.set_dir / "graphs" / u["name"] / "surfels.bin"
        if dest.exists() and graph_size_ok(graph):
            try:
                if json.loads(dest.read_text()).get("prediction_method") == signature:
                    continue
            except ValueError:
                pass
        pending.append(u)
    if not pending:
        return
    if mask_path.suffix == ".npz":
        with np.load(mask_path) as packed:
            mask = np.unpackbits(
                packed["mask"], axis=-1, count=int(packed["shape"][-1])
            ).view(bool)
    else:
        mask = np.load(mask_path, mmap_mode="r").astype(bool, copy=False)
    scan = CT(ctlib, url, int(os.getenv("UNROLL_ATLAS_WORKERS", "16")))
    predictor = None
    try:
        boxes = [tuple((u[a + "0"], u[a + "1"]) for a in "zyx") for u in pending]
        if any(
            lo < 0 or lo >= hi or hi > n
            for box in boxes
            for (lo, hi), n in zip(box, scan.shape, strict=True)
        ):
            raise ValueError("planned unit lies outside CT shape")
        if atlas:
            from model_runner import Engine, torch_model

            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
            schedule = Schedule(boxes, scan.shape, mask, 128, 120, grid == "unit")
            fraction = float(os.getenv("UNROLL_ATLAS_TORCH_FRACTION", "0.60"))
            if not 0 < fraction <= 1:
                raise ValueError("invalid PyTorch device memory fraction")
            torch.cuda.set_per_process_memory_fraction(fraction)
            torch.backends.cudnn.benchmark = True
            net = (
                Engine(engine, batch, 128)
                if engine
                else torch_model(str(weights_file), precision=precision, compile_model=compile_model)
            )
            predictor = Predictor(
                scan,
                schedule,
                mask,
                net,
                batch,
                120,
                dtype,
                "cuda",
                int(os.getenv("UNROLL_ATLAS_CACHE_MIB", "512")) << 20,
                Blend(native) if blend == "native" else None,
            )
        else:
            predictor = Published(scan, boxes, mask)
        trace = Trace(native, predictor)
        for u, box in zip(pending, boxes, strict=True):
            name = u["name"]
            log = args.set_dir / "logs" / f"{name}.trace.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            previous_tiles = predictor.inferred
            with tempfile.TemporaryDirectory(dir=args.set_dir) as tmp:
                stage = Path(tmp)
                cmd = [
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
                    trace.run(cmd, box)
                    print(f"trace timing: surface_source {trace.source_seconds:.2f}", flush=True)
                    if atlas:
                        tiles = predictor.inferred - previous_tiles
                        rate = tiles / trace.source_seconds if trace.source_seconds else 0
                        print(f"Atlas source: {tiles} inferred tiles at {rate:.3f} tiles/s", flush=True)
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
                f"{name} {time.monotonic() - start:.2f}s cumulative CT chunks {scan.fetched} inferred tiles {predictor.inferred} reused {predictor.reused}",
                flush=True,
            )
        if (
            scan.count
            or (atlas and (schedule.requests or schedule.uses or predictor.cache))
            or (not atlas and predictor.requests)
        ):
            raise RuntimeError("trace ended before consuming the planned CT stream")
    finally:
        if predictor is not None:
            predictor.pool.shutdown()
        scan.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictor", choices=("atlas-mini-h", "m7"), default="atlas-mini-h"
    )
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--set-dir", required=True, type=Path)
    ap.add_argument("--catalog", required=True, type=Path)
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    args.set_dir.mkdir(parents=True, exist_ok=True)
    with (args.set_dir / ".atlas.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
