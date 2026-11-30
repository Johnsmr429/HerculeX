"""Stage 0 of the pipeline, `--surfaces hx`: a HerculeX unwrap of SCROLL/SCAN from public data, as tifxyz pieces.

    ./run.sh pipeline.surfaces SCROLL --scan SCAN --run RUN_FOLDER [--no-unwrap] [--units rows-AAAA-BBBB,...]

If this machine has no pieces for the scan yet, the `sheets` and `pieces` stages run first (the CT comes from the
Vesuvius Challenge open-data bucket; nothing else is read). The ink read (`sheet`) is not run: the pipeline's screen reads
the pieces itself. Then RUN_FOLDER/surfaces/ gets one folder per HerculeX block (rows-AAAA-BBBB), linked to the stock
outputs, each holding piece-NNNN/{x,y,z}.tif + meta.json at HerculeX's own layout (scale, area_mm2, scan). Beside them:

    scroll.json   {scroll, scan, volume_url, um, source: "hx", commit, unwrap_commit, pieces, area_cm2}
    timing.json   seconds per step (unwrap stages, linking)
    DONE          written last; a folder without it is incomplete and the stage runs again

Blocks overlap by a row or two (HerculeX reads each block with a margin), so a piece may appear in two blocks; its
meta.json `overlap` says which rows are margin. The pieces are not filtered here, but --units keeps only the blocks
whose rows lie inside one of the given units or height slabs (rows-0033-0045 keeps that unit; rows-0030-0060 every unit
inside it). The unwrap itself, when it has to run, still covers the whole scan.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scans.chunks.resolve_scan import array_root
from storage.data_roots import HERE, LEVEL_ROUTE

STAGES = ("sheets", "pieces")


def pieces_root(scroll, scan):
    return LEVEL_ROUTE / scroll / scan / "pieces"


def blocks(root):
    """The HerculeX blocks that hold pieces, in order (frame/ and joints/ are layout files, not pieces)."""
    return sorted(p for p in root.glob("rows-*") if p.is_dir() and any(p.glob("piece-*/x.tif")))


def rows_of(name):
    """(first, last) brick row of a HerculeX unit or slab named rows-AAAA-BBBB."""
    parts = name.split("-")
    if len(parts) != 3 or parts[0] != "rows" or not (parts[1].isdigit() and parts[2].isdigit()):
        raise SystemExit(f"surfaces: {name} is not a unit name rows-AAAA-BBBB")
    return int(parts[1]), int(parts[2])


def within(block, units):
    """Whether BLOCK's rows lie inside one of UNITS (exact units, or wider height slabs); every block when UNITS is empty."""
    if not units:
        return True
    a, b = rows_of(block.name)
    return any(u0 <= a and b <= u1 for u0, u1 in map(rows_of, units))


def unwrap(scroll, scan, timing):
    """HerculeX's sheets and pieces stages for one scan, here and in order; each resumes where it stopped."""
    for stage in STAGES:
        start = time.time()
        command = ["./run.sh", "runner.pipeline", "run", stage, scroll, "--scan", scan]
        settings = {"HERCULEX_LIST_CT_BRICKS": "1"} if stage == "sheets" else {}
        print("surfaces:", " ".join(command), flush=True)
        subprocess.run(command, cwd=HERE, check=True, env={**os.environ, **settings})
        timing[f"unwrap_{stage}_s"] = round(time.time() - start, 1)


def commit(where=HERE):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=where, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(scroll, scan, run_folder, may_unwrap=True, unwrap_commit=None, units=()):
    out = Path(run_folder) / "surfaces"
    units = sorted(units)
    if (out / "DONE").exists():
        had = json.loads((out / "scroll.json").read_text()).get("units", [])
        if had != units:
            raise SystemExit(
                f"surfaces: {out} was made for units {had or 'all'}, not {units or 'all'}; use another --out"
            )
        print(f"surfaces: done already ({out})", flush=True)
        return out
    timing, start = {}, time.time()
    root = pieces_root(scroll, scan)
    if not blocks(root):
        if not may_unwrap:
            raise SystemExit(f"surfaces: no HerculeX pieces for {scroll} {scan} at {root}, and --no-unwrap was given")
        unwrap(scroll, scan, timing)
        (root / "UNWRAP_COMMIT").write_text(f"{commit()}\n")
    found = [b for b in blocks(root) if within(b, units)]
    if not found:
        raise SystemExit(f"surfaces: no pieces at {root}" + (f" inside units {', '.join(units)}" if units else ""))
    out.mkdir(parents=True, exist_ok=True)
    pieces, area_mm2, um = 0, 0.0, None
    for block in found:
        link = out / block.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(block.resolve(), target_is_directory=True)
        for meta in block.glob("piece-*/meta.json"):
            m = json.loads(meta.read_text())
            pieces += 1
            area_mm2 += float(m.get("area_mm2", 0.0))
            um = um or m.get("voxel_um")
    url, level = array_root(scroll, scan)
    stamp = root / "UNWRAP_COMMIT"
    if unwrap_commit:
        made_by, how = unwrap_commit, "given"
    elif stamp.exists():
        made_by, how = stamp.read_text().strip(), "stamped by pipeline.surfaces when it unwrapped"
    else:
        made_by, how = commit(root.resolve()), "HEAD of the checkout holding the pieces (assumed unchanged since)"
    scroll_json = {
        "scroll": scroll,
        "scan": scan,
        "volume_url": url,
        "level": level,
        "um": um,
        "source": "hx",
        "commit": commit(),
        "unwrap_commit": made_by,
        "unwrap_commit_source": how,
        "pieces_root": str(root.resolve()),
        "blocks": [b.name for b in found],
        "units": units,
        "pieces": pieces,
        "area_cm2": round(area_mm2 / 100, 1),
    }
    (out / "scroll.json").write_text(json.dumps(scroll_json, indent=1) + "\n")
    timing["link_s"] = round(time.time() - start - sum(timing.values()), 1)
    timing["total_s"] = round(time.time() - start, 1)
    (out / "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    (out / "DONE").write_text("")
    print(f"surfaces: {pieces} pieces, {scroll_json['area_cm2']} cm2 in {len(found)} blocks -> {out}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        prog="./run.sh pipeline.surfaces", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scroll")
    parser.add_argument("--scan", required=True)
    parser.add_argument("--run", required=True, help="the pipeline's run folder")
    parser.add_argument("--no-unwrap", action="store_true", help="fail rather than unwrap when no pieces exist")
    parser.add_argument("--unwrap-commit", help="the HerculeX commit that made existing pieces, if known")
    parser.add_argument("--units", default="", help="only these units or height slabs, rows-AAAA-BBBB,...")
    args = parser.parse_args()
    units = [u for u in args.units.split(",") if u]
    run(args.scroll, args.scan, args.run, not args.no_unwrap, args.unwrap_commit, units)
    return 0


if __name__ == "__main__":
    sys.exit(main())
