"""A spot read by any reader of spots.readers at the depths asked for, in both stack orders. Maps are float32 (side, depth, row, column) under spots/SPOT/reads/SURFACE/READER/PIECE.npy, with the depths,
sides, layers and weights' sha256 in reads/READER.json.

./run.sh spots.reading SPOT READER [DEPTH ...]   (default: the page's best depth)
"""

import json
import sys
import time

import numpy as np

from spots.images import PAGES
from spots.readers import planes
from spots.surfaces import work_of
from spots.sweep import SIDES

SURFACES = ("m7",)


def best_depth(spot_id, surface="m7"):
    """The page's best depth (Reader v3's ensemble peak, written by spots.images)."""
    manifest = PAGES / spot_id / "manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"{spot_id}: no page yet; run ./run.sh spots.pilot {spot_id} images first")
    return int(json.loads(manifest.read_text())["surfaces"][surface]["best_depth"])


def read_piece(reader, stack, depths, sides=SIDES, permutation=None):
    """float32 (side, depth, H, W) of one piece's render, read by READER; PERMUTATION reorders its planes (a control)."""
    maps = np.zeros((len(sides), len(depths), *stack.shape[1:]), dtype=np.float32)
    for s, side in enumerate(sides):
        for k, depth in enumerate(depths):
            maps[s, k] = reader.read(planes(reader, stack, depth, side, permutation))
    return maps


def read_spot(reader, spot, records, depths, surfaces=SURFACES, source=None, work=None):
    """READER's maps of each piece; SOURCE holds the stacks and WORK takes the reads (both default to the spot's folder)."""
    source = source or work_of(spot["spot_id"])
    work = work or source
    depths = sorted({int(d) for d in depths})
    recipe_path = work / "reads" / f"{reader.name}.json"
    if recipe_path.is_file() and json.loads(recipe_path.read_text())["depths"] != depths:
        raise SystemExit(f"{recipe_path} was read at other depths; move reads/*/{reader.name} aside to read again")
    for surface in surfaces:
        for r in records:
            stack = source / "stacks" / surface / f"{r['name']}.npy"
            out = work / "reads" / surface / reader.name / f"{r['name']}.npy"
            if not stack.exists() or out.exists():
                continue
            began = time.time()
            maps = read_piece(reader, np.load(stack, mmap_mode="r"), depths)
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_suffix(".part.npy")
            np.save(part, maps)
            part.rename(out)
            print(
                spot["spot_id"],
                surface,
                reader.name,
                r["name"],
                maps.shape,
                round(time.time() - began, 1),
                "s",
                flush=True,
            )
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(
        json.dumps(
            {
                "reader": reader.name,
                "title": reader.title,
                "weights_sha256": reader.sha256,
                "planes": reader.planes,
                "depths": depths,
                "sides": SIDES,
                "layers": {s: [reader.layers(d, s) for d in depths] for s in SIDES},
            }
        )
    )
    return depths


def main(argv):
    from spots import readers
    from spots.pilot import records_of, spot_of

    spot = spot_of(argv[0])
    reader = readers.get(argv[1])
    read_spot(reader, spot, records_of(spot), [int(d) for d in argv[2:]] or [best_depth(argv[0])])


if __name__ == "__main__":
    main(sys.argv[1:])
