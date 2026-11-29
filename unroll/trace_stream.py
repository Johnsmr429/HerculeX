import ctypes as ct
import hashlib
import json
import os
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
from atlas_plan import masked, relative, trace_tiles


def origin(box):
    return tuple(lo for lo, _ in box)


class Published:
    def __init__(self, scan, boxes, mask):
        self.scan, self.mask = scan, mask
        self.requests = deque(b for unit in boxes for b in trace_tiles(unit))
        scan.plan((box for box in self.requests if masked(mask, box)), mask)
        self.inferred = self.reused = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def read(self, box):
        if box != self.requests.popleft():
            raise ValueError("published surface request is out of sequence")
        out = self.pending.result() if self.pending is not None else self.load(box)
        self.pending = self.pool.submit(self.load, self.requests[0]) if self.requests else None
        return out

    def load(self, box):
        if not masked(self.mask, box):
            return None
        shape = tuple(hi - lo for lo, hi in box)
        out = np.empty((1, *shape), np.uint8)
        if not self.scan.prepare([box], out):
            return None
        axes = [
            np.minimum(np.arange(lo, hi) // 16, n - 1)
            for (lo, hi), n in zip(box, self.mask.shape, strict=True)
        ]
        z = 0
        while z < shape[0]:
            end = min(shape[0], z + 16 - (box[0][0] + z) % 16)
            plane = self.mask[axes[0][z]]
            coarse = plane[axes[1][0] : axes[1][-1] + 1, axes[2][0] : axes[2][-1] + 1]
            if not coarse.any():
                out[0, z:end].fill(0)
            elif not coarse.all():
                out[0, z:end] *= plane[np.ix_(axes[1], axes[2])]
            z = end
        return out[0]

    def borrow(self, box, sample, last):
        out = self.read(box)
        if out is None or not np.any(out[sample] >= 24):
            return None
        return out, View(out.ctypes.data, out.strides[0], out.strides[1], 1)


class View(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("plane", ct.c_size_t),
        ("row", ct.c_size_t),
        ("host", ct.c_int32),
    ]


Read = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(ct.c_int64), ct.POINTER(View))


class Source(ct.Structure):
    _fields_ = [("context", ct.c_void_p), ("read", Read)]


class Trace:
    def __init__(self, lib, predictor):
        self.lib = ct.CDLL(str(lib))
        self.lib.hx_trace_run.argtypes = [
            ct.c_int,
            ct.POINTER(ct.c_char_p),
            ct.POINTER(Source),
        ]
        self.predictor = predictor
        self.source = Source(None, Read(self.read))
        self.output = self.error = None

    def read(self, _context, bounds, view):
        try:
            coords = list(bounds[:12])
            box = tuple(zip(coords[:6:2], coords[1:6:2], strict=True))
            core = tuple(zip(coords[6::2], coords[7::2], strict=True))
            self.output = None
            sl = tuple(slice(s.start, s.stop, 4) for s in relative(core, origin(box)))
            start = time.monotonic()
            result = self.predictor.borrow(box, sl, tuple(hi for _, hi in core) == self.end)
            self.source_seconds += time.monotonic() - start
            if result is None:
                return 1
            self.output, view[0] = result
            return 0
        except Exception as exc:
            self.error = exc
            return -1

    def run(self, args, box):
        self.source_seconds = 0.0
        self.end = tuple(hi for _, hi in box)
        argv = (ct.c_char_p * (len(args) + 1))(*(os.fsencode(s) for s in args))
        result = self.lib.hx_trace_run(len(args), argv, ct.byref(self.source))
        self.output = None
        if self.error:
            raise self.error
        if result:
            raise RuntimeError(f"native trace returned {result}")


def ct_url(catalog, cfg):
    vol = json.loads(catalog.read_text())["samples"][cfg["scroll"]]["volumes"][
        cfg["scan"]
    ]
    item = next(entry for entry in vol["data"] if entry["type"] == "ome-zarr")[
        "origins"
    ][0]
    root = item["access_roots"][0]["url"].rstrip("/")
    if root.startswith("s3://"):
        root = f"https://{root[5:]}.s3.us-east-1.amazonaws.com"
    return f"{root}/{item['path'].strip('/')}/0"


def digest(paths, settings):
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in paths:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                h.update(block)
    return h.hexdigest()


def graph_size_ok(path):
    try:
        with path.open("rb") as f:
            n, k = struct.unpack("=qq", f.read(16))
            return 0 <= k <= n and path.stat().st_size == 16 + n * 64
    except (OSError, struct.error):
        return False


@contextmanager
def native_log(path):
    libc = ct.CDLL(None)
    libc.fflush(None)
    saved = [os.dup(fd) for fd in (1, 2)]
    try:
        with path.open("w") as f:
            os.dup2(f.fileno(), 1)
            os.dup2(f.fileno(), 2)
            yield
    finally:
        libc.fflush(None)
        for fd, old in enumerate(saved, 1):
            os.dup2(old, fd)
            os.close(old)
