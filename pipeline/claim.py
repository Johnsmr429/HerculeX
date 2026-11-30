"""Stages 4 and 5 of the pipeline: each candidate spot claimed with its controls, then the gallery.

    ./run.sh pipeline.claim RUN [--reader reader-v3] [--keep-stacks]

Stage 4 runs spots.claim, unchanged, on every candidate folder of stage 3, with:
    --reader READER   the screen's reader unless another is given
    --depth 0         the screen's depth, fixed before any claim read
    --side SIDE       the side the screen ranked the window on, fixed before any claim read (not the claim's own p99 pick)
    --blanks          every blank folder of stage 3, captioned "lowest-scoring window by the screen, not proven blank"
so every claim carries the other stack order, the depth-shuffled planes, the blanks and the crack ratio. Images and
claim.json go to RUN/spots/<spot_id>/claim/<reader>/.

--reader all claims every candidate with every public reader (Reader v3, Argus V3, ScribblePU) and then with z-mean:
each reader's map as a z-score against its own reads of this run's blanks, averaged (the PHerc0846A winners' z-score
ensemble of three readers, per their Substack; calibration and controls are ours). One gallery row per reader and spot.

--spots ID,... adds human-circled spots (IDs of HerculeX's own spots catalogue, or spot folders made elsewhere, such as the
Mac's): one coordinate system and one claim step for a spot the screen ranked and a spot a person circled. A circled spot
has no ranked side, so both stack orders are claimed (claim/<reader>-inward/, -outward/), at its page's best depth.
Stage 3 also builds the known-text spot (pipeline.spot.known, the control's PHerc0841 w00 crop), claimed like a candidate:
its dark share against this run's blanks is the yardstick that says whether the blanks mean anything.

Each candidate is claimed in both in-plane orientations (--mirror off and on: claim/<reader>/ and claim/<reader>-mirrored/),
each labelled by the face it shows from the spot's handedness (stage 3): "as seen from the scroll centre" or "mirrored
(as seen from outside)". The controls are the same reads in both; no orientation is picked ("picked": null).

Stage 5 writes RUN/gallery.json: per candidate, its window (score, crack ratio, scan xyz), the claim's control shares and
crack ratio, and the image paths; "public": false on every row (nothing leaves the machine until a person has looked).
The 67-layer stacks are deleted after the claims unless --keep-stacks (they rebuild from stage 3).
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

BLANK_LABEL = "lowest-scoring window by the screen, not proven blank"


HERE = Path(__file__).resolve().parents[1]

# Which way is up, per scan (CC 11-28): display only. A scan is listed only where a winner's published letters were seen
# upright through this code; the value is which edge of the grid's rows (row 0) sits at the scan's high or low z when
# upright. A listed scan's pictures are turned 180 degrees when a piece's rows run the other way (spots.claim --turn, which
# turns the drawn images and nothing a reader or a score sees). Every other scan keeps the grid's own up and says so.
UPRIGHT = {
    ("PHerc0846B", "20250804142305"): (
        "high",
        "upright as the PHerc0846B winner's letters (brkzak/Pherc0846B_submission, segment d80dd1db) read upright with "
        "row 0 at the scan's high-z edge",
    ),
    # SirProdigle/pherc0306b-first-letters @ 7e40c10, docs/METHOD.md: the claim image "flipped top to bottom into reading
    # orientation", on a mesh whose row 0 is at the high-z edge, so reading upright has row 0 at the low-z edge.
    ("PHerc0306B", "20250521133212"): (
        "low",
        "up/down as Prodigle's reading orientation; face not checked against theirs",
    ),
}
UNCHECKED = "up/down follows the scan's z axis; not checked against a winner's upright"


def row0_z(z):
    """'high' when a tifxyz z grid falls down its rows (row 0 at the high-z edge), 'low' when it rises, None if unknown."""
    import numpy as np

    z = np.asarray(z, dtype=np.float64)
    ok = z > 0
    step = np.diff(z, axis=0)[ok[1:] & ok[:-1]]
    if step.size == 0 or np.median(step) == 0:
        return None
    return "high" if np.median(step) < 0 else "low"


def up_turn(scroll, scan, row0):
    """(turn in degrees, label) for a picture of a piece whose row 0 sits at ROW0 ('high'/'low'/None) of SCROLL/SCAN."""
    known = UPRIGHT.get((scroll, str(scan)))
    if known is None or row0 is None:
        return 0, UNCHECKED
    return (0 if row0 == known[0] else 180), known[1]


def piece_row0(run_folder, folder):
    """row0_z of the stage-0 piece a spot folder was cut from (its manifest's window), or None."""
    import tifffile

    try:
        piece = json.loads((folder / "manifest.json").read_text())["pipeline"]["window"]["piece"]
        block, name = piece.split("__")
        return row0_z(tifffile.imread(Path(run_folder) / "surfaces" / block / name / "z.tif"))
    except (OSError, KeyError, TypeError, ValueError):
        return None


def claim_one(argv, tries=3):
    """spots.claim in its own process (its imports and the screen's torch don't share one interpreter well: oneMKL), from
    the repository root; retried, since a network-mounted checkout can briefly fail an import."""
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")])))
    for k in range(tries):
        done = subprocess.run([sys.executable, "-m", "spots.claim", *argv], cwd=HERE, env=env, check=False)
        if done.returncode == 0:
            return
        if k < tries - 1:
            time.sleep(10)
    raise SystemExit(f"claim: spots.claim failed {tries} times on {argv[0]}")


def context_one(run_folder, folder, reader_name, side, out, mirror, turn, label, display="wob", depths=None):
    """claim_context.png beside the claim (spots.context, in its own process like the claim); a failure is printed and
    leaves the claim's own files as they are."""
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")])))
    argv = [str(run_folder), str(folder), "--reader", reader_name, "--side", side, "--out", str(out), "--face", label]
    argv += ["--mirror"] if mirror else []
    argv += ["--turn", str(turn)] if turn else []
    argv += ["--display", display]
    argv += [f"--context-depths={depths}"] if depths else []  # "=": the list starts with a minus
    done = subprocess.run([sys.executable, "-m", "spots.context", *argv], cwd=HERE, env=env, check=False)
    if done.returncode != 0:
        print("claim: no context image for", folder.name, out.name, flush=True)


def ready(name):
    """Fetch a public reader's weights (pinned URL + sha256) when this library doesn't hold them yet."""
    from spots import readers

    try:
        readers.TileModel(name)
    except SystemExit:
        readers.fetch(name)


def calibrate(run_folder, blanks):
    """Each z-mean member's mean and spread over its own reads of the blank spots (depth 0, both orders, on the mesh)."""
    import numpy as np

    from spots import readers, reading
    from spots.surfaces import MIDDLE

    if not blanks:
        raise SystemExit("claim: z-mean needs blank spots to calibrate against, and this run has none")
    calib = {}
    for name in readers.ZMEAN_MEMBERS:
        r, values = readers.get(name), []
        for b in blanks:
            for f in sorted((Path(b) / "stacks" / "m7").glob("*.npy")):
                stack = np.load(f, mmap_mode="r")
                mesh = np.asarray(stack[MIDDLE]) > 0
                m = reading.read_piece(r, stack, [0])
                values += [m[s, 0][mesh] for s in range(m.shape[0])]
        v = np.concatenate(values)
        calib[name] = [float(v.mean()), float(v.std())]
    path = run_folder / "zmean_calibration.json"
    path.write_text(json.dumps(calib, indent=1) + "\n")
    return path


SIDES = ("inward", "outward")


def rel(path, run_folder):
    """A path inside the run as relative to it, so a run folder copied off its box still resolves; any other absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path(run_folder).resolve()))
    except ValueError:
        return str(path)


def claim_like(raw):
    """The README's controls rule on one claim's raw p99: (passes, best random blank, other order)."""
    if not raw:
        return None, None, None
    claim = raw["the claim"]["p99"]
    other = next((v["p99"] for k, v in raw.items() if k.startswith("the other stack order")), None)
    random = [v["p99"] for k, v in raw.items() if k.startswith("random blank")]
    best = max(random) if random else None
    if best is None or other is None:
        return None, best, other
    return claim >= best + 0.10 and claim >= other + 0.10, best, other


def public_inputs(spot, run_folder, scroll_row):
    """The 'public inputs' block: every input of the claim with where the public can get it, and NOT PUBLIC where it can't."""
    from spots import readers

    run_folder = Path(run_folder)
    path = run_folder / "command.json"
    cmd = json.loads(path.read_text()) if path.exists() else {}
    source = scroll_row.get("source")
    private = []
    if source == "brak":
        surface = (
            f"https://huggingface.co/datasets/broekzak/herculex_sheets/tree/"
            f"{scroll_row.get('sheet_rev') or scroll_row.get('sheet_commit') or 'main'}/{spot['spot']['scroll']}/"
            f"{scroll_row.get('sheet')} (CC BY-NC 4.0)"
        )
    elif source == "hx":
        surface = f"HerculeX's unwrap of the public scan, remade by the command (unwrap commit {scroll_row.get('unwrap_commit')})"
    else:
        surface = f"a local tifxyz folder, {scroll_row.get('sheet')}"
        private.append("the surface is a local folder: publish it (or its URL) beside the claim")
    if spot["role"] == "circled" and Path(spot["spot_id"]).is_dir():
        private.append("the spot is a local folder made elsewhere: publish its manifest and pieces")
    lines = [
        "## Public inputs (First Letters claims must be reproducible from public material)",
        "",
        "The organisers' rule (Paul, Discord, 2026-11-25): a claim must be reproducible from public material, and a reader",
        "fine-tuned on annotations counts only if those annotations are released. The pipeline offers public readers only.",
        "",
        f"- CT: {scroll_row.get('volume_url')}",
        f"- Surface: {surface}",
    ]
    for c in spot["claims"]:
        for n in readers.ZMEAN_MEMBERS if c["reader"] == readers.ZMEAN else [c["reader"]]:
            if n in readers.PUBLIC:
                url, licence = readers.SOURCE.get(n, (readers.PUBLIC[n][1], "licence not recorded"))
                lines.append(
                    f"- Reader {n}: {url}, pinned {readers.PUBLIC[n][1]}, sha256 {readers.PUBLIC[n][2]}, {licence}"
                )
                trained, released = readers.TRAINED_ON.get(n, ("not recorded", False))
                lines.append(f"  - trained on: {trained}")
                if not released:
                    private.append(f"reader {n}'s training annotations aren't known to be released")
            else:
                lines.append(f"- Reader {n}: not a public reader of the registry")
                private.append(f"reader {n} isn't public")
    lines.append(f"- Command: `{cmd.get('command', 'not recorded (a run older than command.json)')}`")
    lines.append(
        f"- Code: {cmd.get('remote') or 'remote not recorded'} at {cmd.get('commit') or 'commit not recorded'}"
    )
    if cmd.get("local_changes"):
        private.append("the checkout had local changes, so the code that ran isn't the public commit")
    if not cmd:
        private.append("no command.json: the exact command and commit weren't recorded")
    elif not str(cmd.get("remote") or "").startswith("https://"):
        private.append("the code's remote isn't a public URL: push the commit somewhere public and name it")
    if private:
        lines += ["", "**NOT PUBLIC: this claim is not reproducible from public material as it stands.**"]
        lines += [f"- {p}" for p in private]
    else:
        lines += ["", "Every input above is public: anyone can rerun the command and get this claim."]
    return [*lines, ""]


def submission(spot, run_folder):
    """SUBMISSION.md for one spot, in the order the First Letters form asks: where, what surface, the images, how, controls."""
    run_folder = Path(run_folder)
    scroll_row = json.loads((run_folder / "surfaces" / "scroll.json").read_text())
    hx, s = spot.get("herculex") or {}, spot.get("spot") or {}
    lines = [
        f"# {spot['spot_id']}: claim package (private until a person has reviewed it)",
        "",
        "This is a controlled claim image made by the pipeline, not a reading. A First Letters submission needs letters a",
        "person reads (the bar: 10 readable letters in 4 cm2); this file holds what such a submission has to state.",
        "",
        *public_inputs(spot, run_folder, scroll_row),
        "## Scroll and location",
        f"- Scroll {s.get('scroll')}, scan {s.get('scan')} ({scroll_row.get('volume_url')}), {scroll_row.get('um')} um voxels.",
        f"- Centre in scan voxels (x, y, z): {hx.get('centre_xyz')}; box {hx.get('box_low_xyz')} to {hx.get('box_high_xyz')}.",
        f"- On the surface: piece {hx.get('main_piece')}, sheet mm ({hx.get('x_mm')}, {hx.get('y_mm')}),"
        f" circle {hx.get('width_mm')} mm across ({hx.get('area_cm2')} cm2).",
        f"- Found by: {spot['role']}"
        + (f", screen score {spot['screen'].get('score')}" if spot.get("screen") else "")
        + ".",
        "",
        "## Surface",
        f"- Source: {scroll_row.get('source')} ({scroll_row.get('sheet') or scroll_row.get('pieces_root')}),"
        f" commit {scroll_row.get('sheet_commit') or scroll_row.get('unwrap_commit') or 'not recorded'}.",
        f"- Licence: {surface_licence(run_folder) or 'the surface owner’s terms'}.",
        f"- Handedness {spot.get('handedness')}: both in-plane faces are drawn and labelled; neither is picked.",
        "",
        "## Images (1 cm scale bar and the dashed circle on each)",
    ]
    for c in spot["claims"]:
        for o in c["orientations"]:
            lines.append(f"- {c['reader']}, {o['label']}: " + ", ".join(f"`{p}`" for p in o["images"]))
    lines += ["", "## How it was read"]
    for c in spot["claims"]:
        lines.append(
            f"- {c['reader_title'] or c['reader']} (sha256 {c['reader_sha256']}), depth {c['depth']},"
            f" stack order {c['side']}, {c['seconds']} s."
        )
    lines.append(
        "- Versions: the stack is rendered by HerculeX's own sampler (sampling.column_sampling) and read by this lane's tile"
        " reader with its own robust normalization (ink.model.tiles). villa is pinned at 960d76ac (2026-08-14) for the"
        " network definition only, so villa's vc_render_tifxyz and vc_reader (#2536, #2521) and vesuvius.predict (#2590)"
        " are not on this path."
    )
    lines += [
        "",
        "## Controls (raw reader probability inside the circle, p99; dark share at the claim's own levels; crack ratio)",
        "",
        "| reader | row | raw p99 | dark share | crack |",
        "|---|---|---|---|---|",
    ]
    for c in spot["claims"]:
        for k, v in (c.get("raw_probability") or {}).items():
            dark = (c.get("controls") or {}).get(k)
            crack = (c.get("crack_ratio") or {}).get(k)
            lines.append(
                f"| {c['reader']} | {k} | {v['p99']} | {round(dark, 4) if dark is not None else ''} | {crack} |"
            )
    lines += [
        "",
        "Controls rule (the pipeline README's Blanks section): raw p99 at least the best random blank + 0.10 and the other order + 0.10.",
    ]
    for c in spot["claims"]:
        ok, best, other = claim_like(c.get("raw_probability"))
        verdict = "passes" if ok else ("fails" if ok is False else "not computable")
        crack = " Crack-like (ratio >= 2): marks along a crack, not ink." if c.get("crack_like") else ""
        lines.append(f"- {c['reader']}: {verdict} (best random blank {best}, other order {other}).{crack}")
    lines += [
        "",
        "## Reproduce",
        f"- `./run.sh pipeline {s.get('scroll')} --scan {s.get('scan')} --surfaces {scroll_row.get('source')} ...` (see the run's"
        " pipeline.log for the exact command), at the commit in `surfaces/scroll.json`.",
        "- Inputs by sha256:",
    ]
    for c in spot["claims"][:1]:
        for k, v in (c.get("inputs_sha256") or {}).items():
            lines.append(f"  - {k}: {v}")
    lines.append(f"- Claim time {spot.get('claim_seconds')} s, ${spot.get('claim_usd')}.")
    return "\n".join(lines) + "\n"


def spot_files(run_folder, gallery, rate_usd_h=0.0):
    """One spot.json per spot: what an agent needs about it, without opening the images (AGENTS.md)."""
    by_spot = {}
    for g in gallery:
        by_spot.setdefault(g["spot_id"], []).append(g)
    for spot_id, rows in by_spot.items():
        circled = rows[0]["role"] == "circled"
        source = Path(spot_id) if circled and Path(spot_id).is_dir() else run_folder / "spots" / spot_id
        manifest = json.loads((source / "manifest.json").read_text()) if (source / "manifest.json").exists() else {}
        claims = []
        for g in rows:
            first = json.loads((run_folder / g["orientations"][0]["sidecar"]).read_text())
            claims.append(
                {
                    "reader": g["reader"],
                    "reader_title": first.get("reader_title"),
                    "reader_sha256": first.get("reader_weights_sha256"),
                    "side": g["side"],
                    "depth": g["depth"],
                    "controls": g["controls"],
                    "raw_probability": g.get("raw_probability"),
                    "crack_ratio": g["crack_ratio"],
                    "crack_like": g["crack_like"],
                    "orientations": [
                        {"label": o["label"], "mirror": o["mirror"], "images": o["images"]} for o in g["orientations"]
                    ],
                    "picked": None,
                    "inputs_sha256": first.get("inputs_sha256"),
                    "herculex": first.get("herculex"),
                    "seconds": g["seconds"],
                }
            )
        seconds = sum(c["seconds"] for c in claims)
        out = {
            "spot_id": spot_id,
            "role": rows[0]["role"],
            "public": False,
            "spot": manifest.get("spot"),
            "herculex": manifest.get("herculex"),
            "screen": rows[0]["screen"],
            "handedness": rows[0]["handedness"],
            "claims": claims,
            "claim_seconds": round(seconds, 1),
            "claim_usd": round(seconds / 3600 * rate_usd_h, 4),
        }
        target = run_folder / "circled" / Path(spot_id).name if circled else run_folder / "spots" / spot_id
        target.mkdir(parents=True, exist_ok=True)
        (target / "spot.json").write_text(json.dumps(out, indent=1) + "\n")
        (target / "SUBMISSION.md").write_text(submission(out, run_folder))


BRAK_LICENCE = "from brak's HerculeX sheets (Hugging Face broekzak/herculex_sheets), CC BY-NC 4.0"


def surface_licence(run_folder):
    """The licence line every image made from the run's surfaces carries, when they aren't the run's own unwrap."""
    path = Path(run_folder) / "surfaces" / "scroll.json"
    source = json.loads(path.read_text()).get("source") if path.exists() else None
    return BRAK_LICENCE if source == "brak" else None


def sheet_handedness(rows):
    """The run's sheet as a whole: how many of its spots (not the known-text spot) read +1 and -1, and a warning when all are -1."""
    hands = [r.get("handedness", 0) for r in rows if r["role"] in ("candidate", "blank")]
    plus, minus = hands.count(1), hands.count(-1)
    whole = minus >= 3 and plus == 0
    return {
        "plus": plus,
        "minus": minus,
        "warning": "this sheet looks mirrored as a whole: every spot's unmirrored image shows the surface from outside "
        "(the grid's columns x rows points inward); both orientations are drawn and labelled, so the labels stay right"
        if whole
        else None,
    }


def run(
    run_folder, reader_name="reader-v3", keep_stacks=False, spot_ids=None, rate_usd_h=0.0, display="wob", depths=None
):
    """READER_NAME "all": every public reader in turn, then z-mean (calibrated on this run's blanks)."""
    import os

    from spots import readers

    run_folder = Path(run_folder)
    spots = run_folder / "spots"
    if (run_folder / "gallery.json").exists():
        print("claim: done already", flush=True)
        return run_folder / "gallery.json"
    if not (spots / "DONE").exists():
        raise SystemExit("claim: stage 3 (spots) is not done")
    rows = json.loads((spots / "spots.json").read_text())["spots"]
    licence = surface_licence(run_folder)
    blanks = [str(spots / r["spot_id"]) for r in rows if r["role"] == "blank"]
    names = [*readers.PUBLIC, readers.ZMEAN] if reader_name == "all" else [reader_name]
    for n in names:
        if n in readers.PUBLIC:
            ready(n)
    if readers.ZMEAN in names:
        for n in readers.ZMEAN_MEMBERS:
            ready(n)
        os.environ["HERCULEX_ZMEAN_CALIB"] = str(calibrate(run_folder, blanks))
    began, gallery = time.time(), []
    extra = []
    for e in spot_ids or []:
        extra += [
            {
                "spot_id": e,
                "role": "circled",
                "side": s,
                "score": None,
                "crack": None,
                "centre_xyz": None,
                "handedness": 0,
            }
            for s in SIDES
        ]
    claimed = [r for r in rows if r["role"] in ("candidate", "known-text")] + extra
    for reader_name, r in ((n, r) for n in names for r in claimed):
        circled = r["role"] == "circled"
        is_folder = not circled or Path(r["spot_id"]).is_dir()
        folder = (Path(r["spot_id"]) if circled else spots / r["spot_id"]) if is_folder else None
        suffix = f"-{r['side']}" if circled else ""
        hand = r.get("handedness", 0) or (
            json.loads((folder / "manifest.json").read_text()).get("pipeline", {}).get("handedness", 0) if folder else 0
        )
        if circled and folder:
            work = run_folder / "circled" / folder.name
            claims_root = work / "claim"
        elif circled:
            from spots.images import PAGES

            work, claims_root = None, PAGES / r["spot_id"] / "claim"
        else:
            work, claims_root = None, folder / "claim"
        t0, faces = time.time(), []
        scroll_row = json.loads((Path(run_folder) / "surfaces" / "scroll.json").read_text())
        turn, upright = up_turn(
            scroll_row.get("scroll"), scroll_row.get("scan"), piece_row0(run_folder, folder) if folder else None
        )
        for mirror in (False, True):
            out = claims_root / (reader_name + suffix + ("-mirrored" if mirror else ""))
            argv = [
                str(folder) if folder else r["spot_id"],
                "--reader",
                reader_name,
                "--side",
                r["side"],
                "--blank-label",
                BLANK_LABEL,
                "--display",
                display,
            ]
            argv += ["--depth", "0"] if not circled else []
            argv += [f"--suffix={suffix}"] if suffix else []
            argv += ["--work", str(work)] if work else []
            if blanks:
                argv += ["--blanks", ",".join(blanks)]
            if mirror:
                argv.append("--mirror")
            if turn:
                argv += ["--turn", str(turn)]
            from_centre = (hand > 0) != mirror if hand else None
            label = (
                ("as seen from the scroll centre" if from_centre else "mirrored (as seen from outside)")
                if from_centre is not None
                else ("mirrored" if mirror else "unmirrored") + " (handedness unknown)"
            )
            if not (out / "claim.json").exists():
                claim_one([*argv, "--face", label + f"; {upright}" + (f"; surface {licence}" if licence else "")])
            if folder and not circled and not (out / "claim_context.png").exists():
                context_one(
                    run_folder,
                    folder,
                    reader_name,
                    r["side"],
                    out,
                    mirror,
                    turn,
                    label + f"; {upright}",
                    display,
                    depths,
                )
            sidecar = json.loads((out / "claim.json").read_text())
            faces.append(
                {
                    "mirror": mirror,
                    "label": label,
                    "turn": turn,
                    "up": upright,
                    "images": sorted(rel(p, run_folder) for p in out.glob("*.png")),
                    "sidecar": rel(out / "claim.json", run_folder),
                }
            )
        gallery.append(
            {
                "spot_id": r["spot_id"],
                "role": r["role"],
                "public": False,
                "reader": reader_name,
                "side": r["side"],
                "depth": sidecar.get("depth", 0),
                "handedness": hand,
                "screen": {"score": r["score"], "crack": r["crack"], "centre_xyz": r["centre_xyz"]},
                "controls": sidecar.get("controls_circle_darker_than_half_tone"),
                "crack_ratio": sidecar.get("crack_ratio"),
                "raw_probability": sidecar.get("raw_probability"),
                "crack_like": (sidecar.get("crack_ratio") or {}).get("the claim", 0) >= 2,
                "orientations": faces,
                "picked": None,
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(
            "claim", r["spot_id"], reader_name, r["side"], "handedness", hand, gallery[-1]["seconds"], "s", flush=True
        )
    shutil.rmtree(run_folder / "context-scratch", ignore_errors=True)
    if not keep_stacks:
        for f in spots.glob("*/stacks"):
            shutil.rmtree(f, ignore_errors=True)
    sets = {r["spot_id"]: r.get("blank_set") for r in rows if r["role"] == "blank"}
    seed = json.loads((spots / "spots.json").read_text()).get("random_blank_seed")
    out = {
        "run": run_folder.name,
        "readers": names,
        "blanks": [Path(b).name for b in blanks],
        "public": False,
        "blank_sets": {
            "random blanks": [k for k, v in sets.items() if v == "random"],
            "low-screen blanks": [k for k, v in sets.items() if v == "low-screen"],
        },
        "random_blank_seed": seed,
        "sheet_handedness": sheet_handedness(rows),
        "surface_licence": licence,
        "note": "private until a person has reviewed every image; eligible scrolls go to the Command Center first",
        "blanks_note": None
        if blanks
        else "no blank control: no low window scored below every candidate apart from them; "
        "add surface (--max-cm2) or name blanks before showing any image",
        "claims": gallery,
        "seconds": round(time.time() - began, 1),
    }
    (run_folder / "gallery.json").write_text(json.dumps(out, indent=1) + "\n")
    if out["sheet_handedness"]["warning"]:
        print("claim: WARNING", out["sheet_handedness"]["warning"], flush=True)
    spot_files(run_folder, gallery, rate_usd_h)
    return run_folder / "gallery.json"


def main(argv):
    a = argparse.ArgumentParser(prog="pipeline.claim")
    a.add_argument("run")
    a.add_argument("--reader", default="reader-v3", help="a reader of spots.readers, or all")
    a.add_argument("--keep-stacks", action="store_true")
    a.add_argument(
        "--spots", default="", help="human-circled spots too: HerculeX catalogue IDs or spot folders, comma-separated"
    )
    x = a.parse_args(argv)
    run(x.run, x.reader, x.keep_stacks, [s for s in x.spots.split(",") if s])


if __name__ == "__main__":
    main(sys.argv[1:])
