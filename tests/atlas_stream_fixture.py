import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "unroll"))
from atlas_plan import CT, Schedule, chunks_for, relative
from trace_stream import Published, Trace


def check_callback(folder):
    lib = folder / "libtrace-test.so"
    subprocess.run(
        [os.getenv("CC", "cc"), "-std=c11", "-shared", "-fPIC", "tests/trace_stream_fixture.c", "-o", lib],
        cwd=root, check=True,
    )

    class Surface(Published):
        def __init__(self):
            self.last = []

        def read(self, box):
            values = np.zeros((6, 4, 9), dtype=np.uint8)
            if box[0][0] == 16:
                values[:] = np.arange(9, dtype=np.uint8) + 81
            return values

        def borrow(self, box, sample, last):
            self.last.append(last)
            return super().borrow(box, sample, last)

    provider = Surface()
    Trace(lib, provider).run(["fixture"], ((16, 24), (32, 36), (40, 49)))
    assert provider.last == [False, True]


def check(folder):
    shape, chunk, tile, step = (25, 22, 28), (8, 7, 8), 16, 12
    mask = np.ones((2, 2, 2), bool)
    mask[1, 1, 1] = False
    meta = dict(
        zarr_format=2,
        dtype="|u1",
        order="C",
        shape=shape,
        chunks=chunk,
        compressor={"id": "gzip"},
        fill_value=0,
    )
    (folder / ".zarray").write_text(json.dumps(meta))
    z, y, x = np.indices(shape)
    ct = ((3 * z + 5 * y + x + 1) % 251).astype("uint8")
    for key in chunks_for(tuple((0, n) for n in shape), chunk):
        lo = tuple(i * n for i, n in zip(key, chunk, strict=True))
        sl = tuple(slice(i, i + n) for i, n in zip(lo, chunk, strict=True))
        if key == (1, 1, 1):
            ct[sl] = 0
            continue
        block = np.zeros(chunk, dtype=np.uint8)
        part = ct[sl]
        block[tuple(slice(0, n) for n in part.shape)] = part
        (folder / ".".join(map(str, key))).write_bytes(gzip.compress(block.tobytes()))
    bounds = [((0, 19), (1, 22), (0, 23)), ((11, 25), (1, 22), (3, 28))]

    def schedule():
        return Schedule(bounds, shape, mask, tile, step, False)

    scan = CT(root / "runtime/bin/libatlas-ct.so", folder.as_uri(), 3)
    plan = schedule()
    scan.plan(plan.uses, mask)
    for k in scan.omit:
        ct[tuple(slice(i * c, (i + 1) * c) for i, c in zip(k, chunk, strict=True))] = 0
    wanted = len(scan.count)
    out = np.zeros((1, tile, tile, tile), dtype=np.uint8)
    for key in reversed(plan.uses):
        valid = scan.prepare([key], out)
        assert len(scan.ahead) <= scan.read_group
        sl = tuple(slice(lo, hi) for lo, hi in key)
        crop = ct[sl]
        assert bool(valid) == bool(crop.any())
        if valid:
            np.testing.assert_array_equal(
                out[0], np.pad(crop, [(0, tile - n) for n in crop.shape], mode="edge")
            )
    assert not scan.count and not scan.store and scan.fetched == wanted
    scan.close()
    published_scan = CT(root / "runtime/bin/libatlas-ct.so", folder.as_uri(), 2)
    empty = ((16, 25), (16, 22), (16, 28))
    published = Published(published_scan, [*bounds, empty], mask)
    for box in list(published.requests):
        if box == empty:
            before = published_scan.fetched
            assert published.read(box) is None and published_scan.fetched == before
            continue
        sl = tuple(slice(lo, hi) for lo, hi in box)
        coarse = mask[np.ix_(*(np.arange(lo, hi) // 16 for lo, hi in box))]
        np.testing.assert_array_equal(published.read(box), ct[sl] * coarse)
    assert not published.requests and not published_scan.count
    published.pool.shutdown()
    published_scan.close()
    try:
        import torch
    except ImportError:
        if "--cuda" in sys.argv:
            raise
        return
    sys.path.insert(0, str(root / "unroll/atlas_cuda"))
    from stream import Blend, Predictor, weights

    device = "cuda" if "--cuda" in sys.argv else "cpu"
    blend = Blend(root / "runtime/bin/libunroll-stream.so") if device == "cuda" else None
    for limit in (0, 1 << 20):
        plan = schedule()
        scan = CT(root / "runtime/bin/libatlas-ct.so", folder.as_uri(), 2)
        predict = Predictor(
            scan,
            plan,
            mask,
            lambda t: t.float() / 255,
            3,
            step,
            torch.float16,
            device,
            limit,
            blend,
        )
        w = weights(tile, step, "cpu").numpy()
        keys = len(plan.uses)
        for box, here in list(plan.requests):
            shape_box = tuple(hi - lo for lo, hi in box)
            a = np.zeros(shape_box, np.float16)
            d = np.zeros_like(a)
            for key in here:
                active = tuple(
                    (max(lo, l), min(hi, h))
                    for (lo, hi), (l, h) in zip(box, key, strict=True)
                )
                src = relative(active, tuple(lo for lo, _ in key))
                dst = relative(active, tuple(lo for lo, _ in box))
                sl = tuple(slice(lo, hi) for lo, hi in active)
                a[dst] += (ct[sl].astype("float32") / 255 * w[src]).astype("float16")
                d[dst] += w[src]
            local_mask = mask[np.ix_(*(np.arange(lo, hi) // 16 for lo, hi in box))]
            expected = (
                np.rint((a.astype("float32") / np.where(d > 0, d, 1)) * 255).astype(
                    "uint8"
                )
                * local_mask
            )
            np.testing.assert_array_equal(predict.read(box).cpu().numpy(), expected)
        assert (
            predict.inferred == keys
            and predict.reused > 0
            and not predict.cache
            and scan.fetched == wanted
        )
        predict.pool.shutdown()
        scan.close()
    if blend is not None:
        half = torch.ones((4, 4, 4), device=device, dtype=torch.float16)
        crop = (slice(0, 2), slice(0, 2), slice(0, 2))
        one = (crop, half[crop] * 0.25, crop)
        box = ((0, 3), (0, 3), (0, 5))
        mask = torch.ones((1, 1, 1), device=device, dtype=torch.uint8)
        for n in (0, 1, 255, 256, 257):
            expected = np.zeros((3, 3, 5), dtype=np.uint8)
            if n:
                expected[crop] = 64
            actual = blend(box, [one] * n, half, mask).cpu().numpy()
            np.testing.assert_array_equal(actual, expected)


with tempfile.TemporaryDirectory() as tmp:
    check_callback(Path(tmp))
    check(Path(tmp))
