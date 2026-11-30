"""spots.context on a synthetic run: the 1 cm circle sits on the spot's centre, the box is grey where the surface ends,
the 1 cm bar is 1 cm long, pieces of one sheet are laid side by side, and nothing else in the claim folder changes."""

import hashlib
import json

import numpy as np
import pytest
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
    out = context.write(
        run, spot, "reader-v3", "inward", tmp_path / "out", depths=(0,), orient="claim", display="classic"
    )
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
    out = context.write(
        run, spot, "reader-v3", "inward", tmp_path / "out", depths=(0,), orient="claim", display="classic"
    )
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
    assert context.write(run, spot, "studio", "inward", out_dir, depths=(0,)).name == "claim_context.png"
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


def test_wob_stretch_is_over_the_whole_view_not_the_circle():
    from spots.claim import wob, wob_levels

    # a view at 0.1 with one bright patch far from any circle: the stretch's top comes from the patch
    raw = np.full((200, 200), 0.1, np.float32)
    raw[150:190, 150:190] = 0.9
    valid = np.ones_like(raw, bool)
    low, high = wob_levels(raw, valid)
    assert low == pytest.approx(0.1, abs=1e-3) and high > 0.85
    img = wob(raw, valid, low, high)
    assert img[170, 170, 0] == 255 and img[20, 20, 0] == 0  # white ink on black
    valid[:, :10] = False
    assert np.all(wob(raw, valid, low, high)[5, 5] == OFF_SHEET.astype(np.uint8))


@pytest.mark.parametrize(
    ("hand", "row0", "expect"),
    [
        (-1, "high", [(True, 0)]),  # brak's 0846B sheet at the winner's letters: mirrored back to his frame
        (1, "low", [(False, 180)]),  # HerculeX's 0846B piece there: his frame turned 180
        (1, "high", [(False, 0)]),  # the winner's own mesh: as drawn
    ],
)
def test_reading_orientation_per_source_on_0846b(hand, row0, expect):
    views, text = context.reading_views("PHerc0846B", "20250804142305", hand, row0)
    assert [(m, t) for m, t, _ in views] == expect and "scroll centre" in text


def test_reading_orientation_unsettled_shows_both():
    views, _ = context.reading_views("PHerc9999", "0", -1, "high")
    assert [(m, t) for m, t, _ in views] == [(True, 0), (True, 180)]
    views, _ = context.reading_views("PHerc0846B", "20250804142305", 0, "high")
    assert [m for m, _, _ in views] == [False, True]


def test_view_point_follows_the_image():
    assert context.view_point((10, 20), (100, 200), True, 0) == (10, 179)
    assert context.view_point((10, 20), (100, 200), False, 180) == (89, 179)


def test_depth_max_takes_the_three_highest():
    maps = {d: np.full((4, 4), 0.1 * (k + 1), np.float32) for k, d in enumerate((-6, -4, -2, 0, 2))}
    maps[-6][0, 0] = 5.0  # a bright pixel in a low-p99 offset doesn't get in
    p99 = {d: float(np.percentile(m, 99)) for d, m in maps.items()}
    p99[-6] = 0.0
    ink, chosen = context.depth_max(maps, p99)
    assert chosen == [-2, 0, 2] and ink[0, 0] == pytest.approx(0.5) and ink[1, 1] == pytest.approx(0.5)
