"""spots.context on a synthetic run: the 1 cm circle sits on the spot's centre, the box is grey where the surface ends,
the 1 cm bar is 1 cm long, pieces of one sheet are laid side by side, and nothing else in the claim folder changes."""

import hashlib
import json

import numpy as np
from PIL import Image

from spots import context
from spots.claim import CIRCLE, OFF_SHEET
from spots.images import MARGIN_CELLS

UM = 50.0  # 50 um a pixel keeps the 5 cm box at 1,000 px
ST = 4


def make_run(tmp, pieces, sheet=True, reader="reader-v3"):
    """A run folder whose PIECES {name: (sheet_row0, sheet_col0, rows, cols)} all read 0.2 with a 0.9 stripe."""
    run = tmp / "run"
    (run / "surfaces").mkdir(parents=True)
    (run / "screen").mkdir()
    (run / "surfaces" / "scroll.json").write_text(json.dumps({"scroll": "TEST", "scan": "0", "um": UM}))
    for name, (r0, c0, rows, cols) in pieces.items():
        block, piece = name.split("__")
        d = run / "surfaces" / block / piece
        d.mkdir(parents=True)
        meta = {"stride": ST, "scale": [1 / ST, 1 / ST], "rows": rows, "cols": cols}
        if sheet:
            meta.update(sheet="S", sheet_row0=r0, sheet_col0=c0)
        (d / "meta.json").write_text(json.dumps(meta))
        H, W = (rows + 2 * MARGIN_CELLS) * ST, (cols + 2 * MARGIN_CELLS) * ST
        m = np.full((H, W), 0.2, np.float32)
        m[H // 2 - 5 : H // 2 + 5, :] = 0.9
        np.save(run / "screen" / f"{name}_inward.npy", m)
        np.save(run / "screen" / f"{name}_ct.npy", np.full((H, W), 120, np.uint8))
        (run / "screen" / f"{name}.json").write_text(json.dumps({"reader": reader}))
    return run


def make_spot(tmp, piece, window_px):
    spot = tmp / "spot"
    spot.mkdir()
    (spot / "manifest.json").write_text(
        json.dumps({"spot": {"spot_id": "TEST-c01"}, "pipeline": {"window": {"piece": piece, "window_px": window_px}}})
    )
    return spot


def body_of(path, header_lines=2):
    """The image area of a framed page (framed(): 40 px margins, header of 40 px a line + 30)."""
    page = np.asarray(Image.open(path).convert("RGB"))
    top = 40 * header_lines + 30 + 20
    half = round(context.BOX_MM / 2 * 1000 / UM)
    return page, page[top : top + 2 * half, 40 : 40 + 2 * half]


def test_circle_edge_and_bar(tmp_path):
    # one piece of 150 x 150 nodes (600 px, 3 cm): the 5 cm box runs off its edges
    run = make_run(tmp_path, {"band-00000__piece-000000": (0, 0, 150, 150)}, sheet=False)
    K = round(10 * 1000 / UM)  # a 1 cm window
    spot = make_spot(tmp_path, "band-00000__piece-000000", [100, 100, K])
    out = context.write(run, spot, "reader-v3", "inward", tmp_path / "out")
    assert out and out.exists()
    page, body = body_of(out)
    half = body.shape[0] // 2
    # the circle: its pixels sit 1 cm across, round the box centre (the window's centre)
    ys, xs = np.nonzero(np.all(body == np.array(CIRCLE, np.uint8), axis=-1))
    r = np.hypot(ys - half, xs - half)
    assert len(r) > 100 and abs(np.median(r) - K / 2) < 3
    # grey beyond the piece: the box's corner far from the piece is off-sheet
    assert np.all(body[-5, -5] == OFF_SHEET.astype(np.uint8))
    # the 1 cm bar: the longest dark run in the footer is 10 mm long
    foot = page[-200:]
    dark = np.all(foot == 15, axis=-1)
    runs = []
    for row in dark:
        t = np.diff(np.r_[0, row.astype(int), 0])
        runs += list(np.flatnonzero(t == -1) - np.flatnonzero(t == 1))
    assert abs(max(runs) - round(10 * 1000 / UM)) <= 1


def test_sheet_pieces_are_laid_side_by_side(tmp_path):
    # two neighbouring pieces of one sheet: the box over their seam has surface on both sides
    run = make_run(
        tmp_path, {"band-00000__piece-000000": (0, 0, 150, 100), "band-00000__piece-000100": (0, 100, 150, 100)}
    )
    K = round(10 * 1000 / UM)
    spot = make_spot(tmp_path, "band-00000__piece-000000", [300 - K // 2, (100 + MARGIN_CELLS) * ST - K // 2, K])
    _ink, valid, _ct, shown, limited, _thumb, _unread = context.gather(
        run, "band-00000__piece-000000", "inward", "reader-v3", (300, (100 + MARGIN_CELLS) * ST), 500
    )
    assert not limited and shown == ["reader-v3"]
    assert valid[500, 450] and valid[500, 550]  # both sides of the seam
    out = context.write(run, spot, "reader-v3", "inward", tmp_path / "out")
    assert out and out.exists()


def test_other_reader_is_labelled_and_claim_files_untouched(tmp_path):
    run = make_run(tmp_path, {"band-00000__piece-000000": (0, 0, 150, 150)}, sheet=False)
    K = round(10 * 1000 / UM)
    spot = make_spot(tmp_path, "band-00000__piece-000000", [100, 100, K])
    out_dir = spot / "claim" / "studio"
    out_dir.mkdir(parents=True)
    files = {"claim.png": b"\x89PNG fake", "claim_controls.png": b"\x89PNG fake 2", "claim.json": b"{}"}
    for k, v in files.items():
        (out_dir / k).write_bytes(v)
    before = {k: hashlib.sha256((out_dir / k).read_bytes()).hexdigest() for k in files}
    _ink, _valid, _ct, shown, limited, _thumb, _unread = context.gather(
        run, "band-00000__piece-000000", "inward", "studio", (100 + K // 2, 100 + K // 2), 500
    )
    assert shown == ["reader-v3"] and limited
    assert context.write(run, spot, "studio", "inward", out_dir).name == "claim_context.png"
    after = {k: hashlib.sha256((out_dir / k).read_bytes()).hexdigest() for k in files}
    assert before == after


def test_unscreened_neighbour_is_not_an_edge(tmp_path):
    # two pieces of one sheet, the second without a screen map: its surface is "not screened", not "surface ends here"
    run = make_run(
        tmp_path, {"band-00000__piece-000000": (0, 0, 150, 100), "band-00000__piece-000100": (0, 100, 150, 100)}
    )
    import tifffile

    for k in "xyz":
        tifffile.imwrite(run / "surfaces" / "band-00000" / "piece-000100" / f"{k}.tif", np.ones((150, 100), np.float32))
    (run / "screen" / "band-00000__piece-000100_inward.npy").unlink()
    _ink, valid, _ct, _shown, _limited, _thumb, unread = context.gather(
        run, "band-00000__piece-000000", "inward", "reader-v3", (300, (100 + MARGIN_CELLS) * ST), 500
    )
    assert valid[500, 450] and not valid[500, 560] and unread[500, 560]
