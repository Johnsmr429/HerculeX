import concurrent.futures
import math
import mmap
from pathlib import Path

import numpy as np


class OverlapCache:
    def __init__(self, folder, keep):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=True)
        self.keep = keep

    def read(self, key, download, decode):
        path = self.folder / "_".join(map(str, key))
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            pass
        else:
            try:
                return decode(raw or None)
            except (RuntimeError, ValueError):
                path.unlink()
        raw = download(*key)
        block = decode(raw)
        if key[0] in self.keep:
            path.write_bytes(b"" if raw is None else raw)
        return block

    def prune(self):
        for path in self.folder.iterdir():
            if int(path.name.split("_", 1)[0]) not in self.keep:
                path.unlink()


def completed_chunks(executor, work, keys, workers):
    pending = {executor.submit(work, key) for key in keys[:workers]}
    remaining = iter(keys[workers:])
    while pending:
        done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
            yield future.result()
            key = next(remaining, None)
            if key is not None:
                pending.add(executor.submit(work, key))


def write_sparse_slab(file, offset, shape, blocks, mask, z_cells, y_cells, x_cells):
    start = offset - offset % mmap.ALLOCATIONGRANULARITY
    indent = offset - start
    hits = kept = total = 0
    with mmap.mmap(file.fileno(), indent + math.prod(shape), offset=start) as mapped:
        slab = np.ndarray(shape, dtype=np.uint8, buffer=mapped, offset=indent)
        for y, x, block in blocks:
            hits += 1
            total += int(np.count_nonzero(block))
            masked = block * mask[np.ix_(z_cells, y_cells[y], x_cells[x])]
            count = int(np.count_nonzero(masked))
            if count:
                slab[:, y, x] = masked
                kept += count
        del slab
    return hits, kept, total
