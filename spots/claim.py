"""One spot, from its circle to a controlled claim-format image: ./run.sh spots.claim SPOT [options].

    ./run.sh spots.claim SPOT [--reader reader-v3|argus-v3] [--depth D] [--side outward|inward] [--blanks SPOT,...]
                              [--turn 0|90|180|270] [--mirror] [--face TEXT]
                              [--blank-windows DIR]   (score each blank on its no-text window, DIR/BLANK.png)
                              [--built]   (start at the read, for a spot built and paged elsewhere)

The reader is an argument (spots.readers): stock Reader v3 by default, or Argus V3 (both MIT). Every
stage, control, caption and sidecar field follows the reader chosen; nothing else changes with it.

Stages, each resuming where it stopped: build, render, read and images (spots.pilot, Reader v3 picks the best depth), the
claim read (spots.reading: the reader at that depth, both orders), controls (the reader on the same planes in a fixed
shuffled depth order, and on the pieces of each blank spot at the same depth and order), then the images. Nothing is
chosen after looking at the claim read: the depth is the page's (Reader v3's ensemble peak) unless --depth is given, and
the side is --side, else the side whose p99 of the reader's probability inside the circle is higher, a rule fixed here
before any claim is made.

Every row of the controls sheet also carries a crack ratio (Yupeng Tang's crack test, vesuvius-fl-followup
checks/crack_test.py, MIT, applied to the displayed ink): the share of displayed ink (d >= 0.5) within 5 px of a dark pixel
of the surface CT layer (the darkest tenth of the valid pixels, smoothed 1.5 px) over that share more than 20 px from one,
inside the scored region. Known text gives about 0.5-1.5; marks drawn along cracks give 2 and more.

The claim image follows the display of the PHerc0306B First Letters claim (SirProdigle/pherc0306b-first-letters,
claim/claimlib_v2.py, MIT; its pre-registered rule A1.1 + A3), applied to one model, the reader:

    z         the reader's probability as a z-score over the valid pixels of the whole frame (the spot's box and margin)
    levels    H = p99 and P = p99.9 of z inside the circle, L = 0.35 H
    darkness  d = 0.85 clip((z - L) / (H - L), 0, 1) + 0.15 clip((z - H) / (P - H), 0, 1)
    pixel     page (0.75 + 0.25 CT) * (1 - d) + ink * d, CT = the surface layer 33 + depth, stretched 1..99.5 %
    off-sheet flat blue-grey; holes under 300 px are plain page, so no gap of data can look like ink

with the circle dashed, a 1 cm bar, and a header naming the scroll, scan, spot, surface, depth, side, model and rule. Nothing
is drawn on the ink. That is --display classic. The default (--display wob, 2026-11-30) draws the same reader map as white
ink on black: smoothed by a Gaussian of 1 px, stretched from its 1st to its 99.5th percentile over the whole rendered view
(not the circle), no CT underneath; on the PHerc0846B winner's letters the classic display turned letters into blobs and
this one shows them. Every number in claim.json (raw p99, the dark shares, crack ratios) is computed as before, from the
classic levels; only the pictures change. The controls sheet shows the claim and each control at the claim's own z-scoring and levels, each
captioned with the share of its circle darker than half tone (d >= 0.5): the other stack order, the depth-shuffled planes,
and every blank spot. claim.json beside the images holds every input's sha256, the levels, the control numbers and how
long each stage took. Images and sidecar go to the spot's page folder, PAGES/SPOT/claim/.

A spot folder made elsewhere (FolderMosaic) is laid out by spots.images.placement, larger pieces first, valid where the
render holds CT in the five layers round the surface; a stub manifest without an outline (a blank control circle) gets
a circle of the spot's area round its centre, framed as spots.images.frame_of frames a spot, or by a given frame.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from spots import pilot, readers, reading
from spots.catalogue import inside
from spots.images import PAGES, Mosaic, frame_of, placement, upright
from spots.surfaces import MIDDLE, work_of
from spots.sweep import SIDES

PAGE = np.array([243, 236, 222], np.float32)
INK = np.array([22, 20, 18], np.float32)
OFF_SHEET = np.array([150, 160, 175], np.float32)
RUNG = 0.35
HALF_TONE = 0.5
HOLE_PX = 300
SHUFFLE_SEED = 0
CIRCLE = (40, 90, 220)
WOB_SIGMA, WOB_LOW, WOB_HIGH = 1.0, 1.0, 99.5
WOB_RULE = "{model} probability, Gaussian sigma 1 px, white on black, stretched p1..p99.5 over the whole view; no CT"
RULE = "{model} z; L = 0.35 p99, H = p99, P = p99.9 of z in the circle; d = 0.85 clip((z-L)/(H-L)) + 0.15 clip((z-H)/(P-H))"
CRACK_DARK_PC, CRACK_NEAR, CRACK_FAR, CRACK_MIN_FAR = 10, 5, 20, 2000


def shuffled_order(count=16):
    """The fixed permutation of the reader's COUNT planes the depth-shuffle control reads with."""
    order = np.random.default_rng(SHUFFLE_SEED).permutation(count)
    return [int(k) for k in order]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def circle_mask(mosaic):
    """Every frame pixel inside the spot's outline, rasterised (Mosaic.within samples every fourth pixel)."""
    image = Image.new("L", (mosaic.shape[1], mosaic.shape[0]), 0)
    ImageDraw.Draw(image).polygon([tuple(p) for p in mosaic.outline.tolist()], fill=1)
    return np.asarray(image, dtype=bool) & mosaic.valid


def laid(mosaic, maps, s=0):
    """One frame from maps {record index: (sides, 1, H, W)}, side index S."""
    return mosaic.laid({k: np.asarray(m[s, 0], dtype=np.float32) for k, m in maps.items()})


def zscore(frame, valid):
    v = frame[valid & np.isfinite(frame)].astype(np.float64)
    return float(v.mean()), float(v.std() or 1.0)


def levels(z, circle):
    inside = z[circle & np.isfinite(z)]
    high, peak = np.percentile(inside, [99, 99.9]).tolist()
    return {"L": RUNG * high, "H": high, "P": max(peak, high + 1e-3)}


def darkness(z, lv, valid):
    d = 0.85 * np.clip((z - lv["L"]) / (lv["H"] - lv["L"]), 0, 1) + 0.15 * np.clip(
        (z - lv["H"]) / (lv["P"] - lv["H"]), 0, 1
    )
    return np.where(valid & np.isfinite(z), d, 0).astype(np.float32)


def background(ct, valid):
    x = ct[valid & (ct > 0)]
    low, high = np.percentile(x, [1, 99.5]) if x.size else (0.0, 1.0)
    level = np.clip((ct - low) / (high - low + 1e-6), 0, 1)
    return PAGE[None, None] * (0.75 + 0.25 * np.nan_to_num(level)[..., None])


def rgb(d, bg, valid):
    out = bg * (1 - d[..., None]) + INK[None, None] * d[..., None]
    labels, n = ndimage.label(~valid)
    small = np.zeros_like(valid)
    if n:
        sizes = ndimage.sum(np.ones_like(labels), labels, range(1, n + 1))
        small = np.isin(labels, np.flatnonzero(sizes < HOLE_PX) + 1)
    out[~valid] = OFF_SHEET
    out[small] = PAGE * 0.87
    return np.clip(out, 0, 255).astype(np.uint8)


def wob_levels(raw, valid):
    """(low, high): the 1st and 99.5th percentiles of the smoothed map over the whole view's valid pixels."""
    sm = smoothed(raw, valid)
    v = sm[valid & np.isfinite(sm)]
    if not v.size:
        return 0.0, 1.0
    low, high = np.percentile(v, [WOB_LOW, WOB_HIGH]).tolist()
    return low, max(high, low + 1e-6)


def smoothed(raw, valid):
    """The map smoothed by a Gaussian of WOB_SIGMA px inside the valid pixels (normalised, so no edge darkening)."""
    x = np.where(valid & np.isfinite(raw), raw, 0).astype(np.float32)
    w = (valid & np.isfinite(raw)).astype(np.float32)
    num, den = ndimage.gaussian_filter(x, WOB_SIGMA), ndimage.gaussian_filter(w, WOB_SIGMA)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)


def wob(raw, valid, low, high):
    """White ink on black: the smoothed map stretched LOW..HIGH; off-sheet flat blue-grey, as in rgb()."""
    g = np.clip((smoothed(raw, valid) - low) / (high - low), 0, 1) * 255
    out = np.repeat(g[..., None], 3, axis=2)
    out[~valid] = OFF_SHEET
    return np.clip(out, 0, 255).astype(np.uint8)


def crack_ratio(d, ct, valid, region):
    """Yupeng Tang's crack test on displayed ink D (d >= 0.5) inside REGION: ink share within CRACK_NEAR px of a dark CT pixel
    over the ink share more than CRACK_FAR px away; dark = the darkest CRACK_DARK_PC % of the valid CT, smoothed 1.5 px."""
    on = valid & (ct > 0)
    if not (on & region).any():
        return None
    smooth = ndimage.gaussian_filter(np.where(on, ct, 0).astype(np.float32), 1.5)
    dark = (smooth <= np.percentile(smooth[on], CRACK_DARK_PC)) & on
    dist = ndimage.distance_transform_edt(~dark)
    ink = d >= HALF_TONE
    near, far = region & on & (dist <= CRACK_NEAR), region & on & (dist > CRACK_FAR)
    if not near.any() or far.sum() < CRACK_MIN_FAR:
        return None
    return round(float(ink[near].mean() / max(ink[far].mean(), 1e-6)), 3)


def oriented(image, turn, mirror):
    out = np.rot90(image, k=-(turn // 90)) if turn else image
    return np.ascontiguousarray(out[:, ::-1] if mirror else out)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def dashed_outline(draw, points, colour, width=4, dash=36, gap=22):
    """The closed outline dashed along its arc length, so the pattern runs on evenly over short segments."""
    pts = np.asarray([*list(points), points[0]], dtype=float)
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    for start in np.arange(0.0, arc[-1], dash + gap):
        s = np.linspace(start, min(start + dash, arc[-1]), 12)
        xy = np.stack([np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])], axis=1)
        draw.line([tuple(p) for p in xy.tolist()], fill=colour, width=width)


def framed(body, header, footer, px_per_mm):
    """The image with a header above and a 1 cm bar and footer below, white margins."""
    head_font, foot_font = font(30), font(26)
    line = 40
    width = body.shape[1] + 80
    head = Image.new("RGB", (width, line * len(header) + 30), "white")
    for i, text in enumerate(header):
        ImageDraw.Draw(head).text((20, 15 + line * i), text, fill=(15, 15, 15), font=head_font)
    foot = Image.new("RGB", (width, line * (len(footer) + 2) + 20), "white")
    draw = ImageDraw.Draw(foot)
    bar = round(10 * px_per_mm)
    draw.rectangle([40, 20, 40 + bar, 40], fill=(15, 15, 15))
    draw.text((60 + bar, 14), "1 cm", fill=(15, 15, 15), font=foot_font)
    for i, text in enumerate(footer):
        draw.text((20, 20 + line * (i + 1.5)), text, fill=(15, 15, 15), font=foot_font)
    page = Image.new("RGB", (width, head.height + body.shape[0] + 40 + foot.height), "white")
    page.paste(head, (0, 0))
    page.paste(Image.fromarray(body), (40, head.height + 20))
    page.paste(foot, (0, head.height + body.shape[0] + 40))
    return page


class FolderMosaic:
    """The page's layout for a spot folder made elsewhere (manifest.json, pieces.json, stacks/m7/), such as a spot the Mac built."""

    def __init__(self, folder, records, surface="m7", frame=None):
        manifest = json.loads((folder / "manifest.json").read_text())
        spot, um = manifest["spot"], records[0]["layout"]["um"]
        if "outline" in manifest:
            self.shape = (manifest["height"], manifest["width"])
            self.outline = np.asarray(manifest["outline"], dtype=np.float64)
            x0 = round(spot["x_mm"] / um - self.outline[:, 0].mean())
            y0 = round(spot["y_mm"] / um - self.outline[:, 1].mean())
        else:
            radius = np.sqrt(spot["area_cm2"] * 100 / np.pi)
            turn = np.linspace(0, 2 * np.pi, 720, endpoint=False)
            ring = np.stack([spot["x_mm"] + radius * np.cos(turn), spot["y_mm"] + radius * np.sin(turn)], axis=1)
            if frame:
                x0, y0, self.shape = frame["x0_px"], frame["y0_px"], (frame["height"], frame["width"])
            else:
                x0, y0, x1, y1 = frame_of({"outline_mm": ring}, um)
                self.shape = (y1 - y0, x1 - x0)
            self.outline = ring / um - np.array([x0, y0])
            self.disc = (spot["x_mm"] / um - x0, spot["y_mm"] / um - y0, radius / um)
        self.x0, self.y0 = x0, y0
        owner = np.full(self.shape, -1, dtype=np.int32)
        self.parts = []
        for k in sorted(range(len(records)), key=lambda k: -records[k]["layout"]["area"]):
            r = records[k]
            path = folder / "stacks" / surface / f"{r['name']}.npy"
            if not path.exists():
                continue
            stack = np.load(path, mmap_mode="r")
            shape = stack.shape[1:]
            held = np.asarray(stack[MIDDLE - 2 : MIDDLE + 3]).min(axis=0) > 0
            top, left, *flips = placement(r, shape, surface)
            top, left = top - y0, left - x0
            held = upright(held, flips)
            a0, a1 = max(top, 0), min(top + shape[0], self.shape[0])
            b0, b1 = max(left, 0), min(left + shape[1], self.shape[1])
            if a1 <= a0 or b1 <= b0:
                continue
            here = (slice(a0, a1), slice(b0, b1))
            there = (slice(a0 - top, a1 - top), slice(b0 - left, b1 - left))
            free = held[there] & (owner[here] < 0)
            owner[here][free] = k
            self.parts.append((k, flips, here, there, free))
        self.valid = owner >= 0
        rows, columns = np.mgrid[0 : self.shape[0] : 4, 0 : self.shape[1] : 4]
        points = np.stack([columns.ravel(), rows.ravel()], axis=1).astype(np.float64)
        self.within = np.zeros(self.shape, dtype=bool)
        if hasattr(self, "disc"):
            cx, cy, r = self.disc
            self.within[::4, ::4] = (columns - cx) ** 2 + (rows - cy) ** 2 <= r * r
        else:
            self.within[::4, ::4] = inside(points, self.outline).reshape(rows.shape)
        self.within &= self.valid

    laid = Mosaic.laid


def folder_spot(folder):
    """The spot row and piece records of a spot folder."""
    manifest = json.loads((folder / "manifest.json").read_text())
    return manifest["spot"], json.loads((folder / "pieces.json").read_text())["pieces"]


class Spot:
    """A spot's frame: its mosaic, circle, CT background and its reader's maps at one depth (index into the read depths)."""

    def __init__(self, spot, records, depth, surface="m7", source=None, work=None, frame=None):
        """SOURCE: a spot folder made elsewhere (default: the library's spot); WORK takes reads (default: SOURCE)."""
        self.spot, self.records, self.depth, self.surface = spot, records, depth, surface
        self.source = Path(source) if source else work_of(spot["spot_id"])
        self.work = Path(work) if work else self.source
        self.mosaic = (
            FolderMosaic(self.source, records, surface, frame)
            if source
            else Mosaic(spot, records, surface, self.source)
        )
        self.circle = circle_mask(self.mosaic)
        self.region, self.region_name = self.circle, "circle"
        self.label = "blank spot"
        self.stacks = {
            k: self.source / "stacks" / surface / f"{r['name']}.npy"
            for k, r in enumerate(records)
            if (self.source / "stacks" / surface / f"{r['name']}.npy").exists()
        }
        ct = self.mosaic.laid(
            {k: np.load(p, mmap_mode="r")[MIDDLE + depth].astype(np.float32) for k, p in self.stacks.items()}
        )
        self.ct = ct
        self.bg = background(ct, self.mosaic.valid)

    def maps(self, reader_name):
        recipe = json.loads((self.work / "reads" / f"{reader_name}.json").read_text())
        j = recipe["depths"].index(self.depth)
        return {
            k: np.load(f, mmap_mode="r")[:, j : j + 1]
            for k, r in enumerate(self.records)
            if (f := self.work / "reads" / self.surface / reader_name / f"{r['name']}.npy").exists()
        }


def control_reads(target, reader, permutation, side, folder):
    """READER on each piece of TARGET at its depth and SIDE, planes in PERMUTATION order (None: as read), kept in FOLDER."""
    out = {}
    for k, path in target.stacks.items():
        f = folder / f"{target.records[k]['name']}-{side}.npy"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            m = reading.read_piece(reader, np.load(path, mmap_mode="r"), [target.depth], (side,), permutation)
            np.save(f, m)
        out[k] = np.load(f)
    return out


def raw_probability(m, where):
    """The reader's own probability inside WHERE's scored region (p99 and mean): no claim-relative levels."""
    v = np.asarray(m, dtype=np.float64)[where.region & where.mosaic.valid]
    v = v[np.isfinite(v)]
    return (
        {"p99": round(float(np.percentile(v, 99)), 4), "mean": round(float(v.mean()), 4), "px": int(v.size)}
        if v.size
        else None
    )


def share_dark(d, region):
    return float((d[region] >= HALF_TONE).mean()) if region.any() else None


def draw(
    target,
    maps,
    shuffled,
    permutation,
    blanks,
    side,
    folder,
    turn=0,
    mirror=False,
    rules=None,
    p99=None,
    timings=None,
    face=None,
    reader=None,
    display="wob",
):
    """claim.png and claim_controls.png in FOLDER from the target's READER MAPS ({k: (2 sides, 1, H, W)}), the depth-shuffled
    maps SHUFFLED and BLANKS [(spot ID, Spot, maps)] ({k: (1, 1, H, W)}, read at SIDE); returns the sidecar."""
    rule = RULE.format(model=reader.title)

    spot, records, depth = target.spot, target.records, target.depth
    other = SIDES[1 - SIDES.index(side)]
    rules = rules or {"depth": "given", "side": "given"}
    real = laid(target.mosaic, maps, SIDES.index(side))
    mean, sd = zscore(real, target.mosaic.valid)
    z = (real - mean) / sd
    lv = levels(z, target.circle)
    d = darkness(z, lv, target.mosaic.valid)
    lo_hi = wob_levels(real, target.mosaic.valid)
    image = wob(real, target.mosaic.valid, *lo_hi) if display == "wob" else rgb(d, target.bg, target.mosaic.valid)
    body = Image.fromarray(image)
    dashed_outline(ImageDraw.Draw(body), target.mosaic.outline.tolist(), CIRCLE)
    body = oriented(np.asarray(body), turn, mirror)
    um = records[0]["layout"]["um"] * 1000
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=Path(__file__).parent
    ).stdout.strip()
    header = [
        f"{spot['scroll']}  scan {spot['scan']}  spot {spot['spot_id']}  ({spot['area_cm2']:.2f} cm2 circle, dashed)",
        f"HerculeX m7 surface, depth {depth:+d} (layer {MIDDLE + depth}), {side} order; ink by {reader.title} ({reader.licence}, sha256 {reader.sha256[:12]})",
        f"display: {WOB_RULE.format(model=reader.title)}; nothing drawn on the ink"
        if display == "wob"
        else f"display: {rule}; ink dark on the surface CT layer; nothing drawn on the ink",
    ]
    footer = [
        f"{um:.2f} um per pixel; turn {turn}, mirror {mirror}{'; ' + face if face else ''}; HerculeX {commit}; spots.claim",
        "controls (claim_controls.png): the other stack order, the depth-shuffled planes and blank spots, at this image's levels; crack ratio per row",
    ]
    folder.mkdir(parents=True, exist_ok=True)
    framed(body, header, footer, 1000 / um).save(folder / "claim.png")

    rows = [("the claim", d, target)]
    pictures = {"the claim": real}
    raw = {"the claim": (real, target)}
    other_raw = laid(target.mosaic, maps, SIDES.index(other))
    wrong = (other_raw - mean) / sd
    rows.append((f"the other stack order ({other})", darkness(wrong, lv, target.mosaic.valid), target))
    pictures[rows[-1][0]] = other_raw
    raw[rows[-1][0]] = (other_raw, target)
    shuf_raw = laid(target.mosaic, shuffled)
    shuf = (shuf_raw - mean) / sd
    rows.append((f"depth-shuffled planes (order {permutation})", darkness(shuf, lv, target.mosaic.valid), target))
    pictures[rows[-1][0]] = shuf_raw
    raw[rows[-1][0]] = (shuf_raw, target)
    for blank_id, blank, b_maps in blanks:
        b_raw = laid(blank.mosaic, b_maps)
        bz = (b_raw - mean) / sd
        rows.append((f"{blank.label} {blank_id}", darkness(bz, lv, blank.mosaic.valid), blank))
        pictures[rows[-1][0]] = b_raw
        raw[rows[-1][0]] = (b_raw, blank)
    probability = {label: raw_probability(m, where) for label, (m, where) in raw.items()}
    sheet, numbers, scoring, cracks = [], {}, {}, {}
    cap_font = font(30)
    width = max(r[1].shape[1] for r in rows)
    for label, dd, where in rows:
        share = share_dark(dd, where.region)
        numbers[label] = share
        cracks[label] = crack_ratio(dd, where.ct, where.mosaic.valid, where.region)
        if where is not target:
            scoring[label] = {
                "scored_on": where.region_name,
                "share": share,
                "scored_px": int(where.region.sum()),
                "circle_share": share_dark(dd, where.circle),
                "circle_px": int(where.circle.sum()),
            }
        caption = Image.new("RGB", (width, 56), "white")
        ImageDraw.Draw(caption).text(
            (12, 12),
            f"{label}: {where.region_name} darker than half tone {100 * (share or 0):.2f} %; crack ratio "
            + (f"{cracks[label]:.2f}" if cracks[label] is not None else "n/a"),
            fill=(15, 15, 15),
            font=cap_font,
        )
        panel = Image.fromarray(
            wob(pictures[label], where.mosaic.valid, *lo_hi)  # the claim's own stretch: like for like
            if display == "wob"
            else rgb(dd, where.bg, where.mosaic.valid)
        )
        dashed_outline(ImageDraw.Draw(panel), where.mosaic.outline.tolist(), CIRCLE)
        if where.region is not where.circle:
            edge = where.region & ~ndimage.binary_erosion(where.region, iterations=3)
            panel = Image.fromarray(np.where(edge[..., None], np.array(CIRCLE, np.uint8), np.asarray(panel)))
        sheet += [
            np.asarray(caption),
            oriented(np.asarray(panel), turn, mirror),
            np.full((16, width, 3), 255, np.uint8),
        ]
    width = max(s.shape[1] for s in sheet)
    sheet = [np.pad(s, ((0, 0), (0, width - s.shape[1]), (0, 0)), constant_values=255) for s in sheet]
    Image.fromarray(np.vstack(sheet)).save(folder / "claim_controls.png")

    inputs = {f"stack {records[k]['name']}": sha256(p) for k, p in target.stacks.items()}
    inputs |= {
        f"{reader.name} {r['name']}": sha256(f)
        for r in records
        if (f := target.work / "reads" / "m7" / reader.name / f"{r['name']}.npy").exists()
    }
    return {
        "spot": {k: spot[k] for k in ("spot_id", "scroll", "scan", "area_cm2", "x_mm", "y_mm")},
        "surface": "m7",
        "depth": depth,
        "depth_rule": rules["depth"],
        "side": side,
        "side_rule": rules["side"],
        "p99_by_side": p99,
        "z": {"mean": mean, "sd": sd},
        "levels": lv,
        "rule": rule,
        "display": display,
        "display_rule": WOB_RULE.format(model=reader.title) if display == "wob" else rule,
        "display_stretch": {"p1": lo_hi[0], "p99.5": lo_hi[1]} if display == "wob" else None,
        "numbers_rule": "every number here (raw p99, dark shares, crack ratios) uses the classic z levels, whatever the display",
        "display_source": "SirProdigle/pherc0306b-first-letters claim/claimlib_v2.py (MIT), rule A1.1 + A3, one model",
        "shuffle_permutation": permutation,
        "controls_circle_darker_than_half_tone": numbers,
        "raw_probability": probability,
        "raw_probability_rule": "the reader's own probability (before any z-score or display level) inside each row's scored "
        "region on valid pixels: p99 and mean; reported beside the dark share, no pass/fail on it until a rule is set on known text",
        "crack_ratio": cracks,
        "crack_rule": "Yupeng Tang crack test (vesuvius-fl-followup checks/crack_test.py, MIT) on the displayed ink: ink (d >= 0.5) "
        f"share within {CRACK_NEAR} px of the darkest {CRACK_DARK_PC} % of the surface CT (smoothed 1.5 px) over the share more "
        f"than {CRACK_FAR} px away, in the scored region; text ~0.5-1.5, cracks >= 2",
        "blank_scoring": scoring,
        "reader": reader.name,
        "reader_title": reader.title,
        "reader_licence": reader.licence,
        "reader_weights_sha256": reader.sha256,
        "herculex": commit,
        "um_per_px": um,
        "turn": turn,
        "mirror": mirror,
        "face": face,
        "timings_s": timings,
        "inputs_sha256": inputs,
    }


def main(argv):
    args = argparse.ArgumentParser(prog="spots.claim", description=__doc__.splitlines()[0])
    args.add_argument("spot")
    args.add_argument(
        "--reader", default=readers.DEFAULT, choices=readers.names(), help="the ink reader (spots.readers)"
    )
    args.add_argument("--depth", type=int)
    args.add_argument("--side", choices=SIDES)
    args.add_argument("--blanks", default="", help="comma-separated spot IDs of blank papyrus, read as controls")
    args.add_argument("--turn", type=int, default=0, choices=(0, 90, 180, 270))
    args.add_argument(
        "--mirror", action="store_true", help="left-right mirrored; its images go to claim/<reader>-mirrored/"
    )
    args.add_argument("--suffix", help="added to the claim folder's name, e.g. -inward when both orders are claimed")
    args.add_argument(
        "--face", help="which face the image shows, printed in the footer, e.g. 'as seen from the scroll centre'"
    )
    args.add_argument(
        "--built",
        action="store_true",
        help="the spot is built, rendered, read and paged (say on the Mac): start at the claim read",
    )
    args.add_argument(
        "--blank-windows",
        help="a folder of no-text windows, SPOT.png (255 = score here) and SPOT.json in the blank's frame: blanks are scored there",
    )
    args.add_argument(
        "--blank-label",
        default="blank spot",
        help="how the blanks are captioned, e.g. 'blank by V3, not proven blank' where no ground truth says they are blank",
    )
    args.add_argument(
        "--display",
        choices=("wob", "classic"),
        default="wob",
        help="wob: white ink on black, p1..p99.5 over the view, sigma 1 (default); classic: the earlier dark-ink-on-CT look",
    )
    args.add_argument("--work", help="for a spot folder: where reads and the claim go (default: the folder itself)")
    a = args.parse_args(argv)
    timings = {}

    def timed(name, fn, *xs):
        began = time.time()
        out = fn(*xs)
        timings[name] = round(time.time() - began, 1)
        return out

    source = Path(a.spot) if Path(a.spot).is_dir() else None
    work = Path(a.work) if a.work else source
    if source:
        spot, records = folder_spot(source)
        page_depth = json.loads((source / "manifest.json").read_text())["surfaces"]["m7"]["best_depth"]
    else:
        if not a.built:
            timed("build render read images", pilot.main, [a.spot, "build", "render", "read", "images"])
        spot = pilot.spot_of(a.spot)
        records = pilot.records_of(spot)
        page_depth = reading.best_depth(a.spot)
    depth = a.depth if a.depth is not None else int(page_depth)
    reader = readers.get(a.reader)
    readers.check_window(reader, depth)
    timed(f"read ({reader.name})", reading.read_spot, reader, spot, records, [depth], reading.SURFACES, source, work)

    target = Spot(spot, records, depth, source=source, work=work)
    maps = target.maps(reader.name)
    p99 = {
        side: float(np.nanpercentile(laid(target.mosaic, maps, s)[target.circle], 99)) for s, side in enumerate(SIDES)
    }
    side = a.side or max(SIDES, key=lambda s: p99[s])
    rules = {
        "depth": "--depth" if a.depth is not None else "the page's best depth (Reader v3 ensemble, images.py)",
        "side": "--side"
        if a.side
        else f"the side with the higher p99 of {reader.title}'s probability inside the circle",
    }

    folder = ((work / "claim") if source else (PAGES / a.spot / "claim")) / (
        reader.name + (a.suffix or "") + ("-mirrored" if a.mirror else "")
    )
    permutation = shuffled_order(reader.planes)
    began = time.time()
    shuffled = control_reads(
        target,
        reader,
        permutation,
        side,
        target.work / "reads" / "claim-controls" / reader.name / f"shuffle-d{depth:+03d}",
    )
    blanks = []
    for blank_id in [b for b in a.blanks.split(",") if b]:
        blank_set = None
        if Path(blank_id).is_dir():
            b_spot, b_records = folder_spot(Path(blank_id))
            blank_set = json.loads((Path(blank_id) / "manifest.json").read_text()).get("pipeline", {}).get("blank_set")
            w = Path(a.blank_windows) / f"{b_spot['spot_id']}.json" if a.blank_windows else None
            frame = json.loads(w.read_text())["frame"] if w and w.exists() else None
            blank = Spot(
                b_spot, b_records, depth, source=blank_id, work=target.work / "blanks" / b_spot["spot_id"], frame=frame
            )
            blank_id = b_spot["spot_id"]
        else:
            b_spot = pilot.spot_of(blank_id)
            blank = Spot(b_spot, pilot.records_of(b_spot), depth)
        if a.blank_windows and (w := Path(a.blank_windows) / f"{b_spot['spot_id']}.png").exists():
            frame = json.loads(w.with_suffix(".json").read_text())["frame"]
            mine = (blank.mosaic.x0, blank.mosaic.y0, blank.mosaic.shape[1], blank.mosaic.shape[0])
            if mine != (frame["x0_px"], frame["y0_px"], frame["width"], frame["height"]):
                raise SystemExit(f"window frame {frame} is not the blank's frame {mine}")
            blank.region, blank.region_name = (np.asarray(Image.open(w)) == 255) & blank.circle, "no-text window"
        blank.label = f"{blank_set} blank" if blank_set else a.blank_label
        b_maps = control_reads(
            blank, reader, None, side, blank.work / "reads" / "claim-controls" / reader.name / f"blank-d{depth:+03d}"
        )
        blanks.append((blank_id, blank, b_maps))
    timings["controls"] = round(time.time() - began, 1)

    began = time.time()
    sidecar = draw(
        target,
        maps,
        shuffled,
        permutation,
        blanks,
        side,
        folder,
        a.turn,
        a.mirror,
        rules,
        p99,
        timings,
        reader=reader,
        face=a.face,
        display=a.display,
    )
    timings["images"] = round(time.time() - began, 1)
    (folder / "claim.json").write_text(json.dumps(sidecar, indent=1))
    print(
        "CLAIM",
        folder / "claim.png",
        json.dumps(
            {
                "side": side,
                "depth": depth,
                "reader": reader.name,
                "controls": sidecar["controls_circle_darker_than_half_tone"],
                "crack_ratio": sidecar["crack_ratio"],
                "timings_s": timings,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
