"""Which way is up (CC 11-28): a per-scan table, display only. The turn reaches spots.claim's drawn images and nothing a
reader, a score or a ranking sees."""

import hashlib
import json

import numpy as np
import tifffile

from pipeline import claim
from spots.claim import oriented


def z_grid(falling):
    rows = np.arange(12, dtype=np.float32)[:, None] * 16 + 1000
    z = np.repeat(rows, 9, axis=1)
    return z[::-1].copy() if falling else z


def test_row0_reads_the_grid_direction():
    assert claim.row0_z(z_grid(falling=True)) == "high"
    assert claim.row0_z(z_grid(falling=False)) == "low"
    assert claim.row0_z(np.full((5, 5), -1.0)) is None


def test_only_the_listed_scan_turns_and_every_other_scan_says_unchecked():
    assert claim.up_turn("PHerc0846B", "20250804142305", "high")[0] == 0
    turn, label = claim.up_turn("PHerc0846B", "20250804142305", "low")
    assert turn == 180 and label.startswith("upright as the PHerc0846B winner's letters")
    assert claim.up_turn("PHerc0306B", "20250521133212", "low") == (
        0,
        "up/down as Prodigle's reading orientation; face not checked against theirs",
    )
    assert claim.up_turn("PHerc0306B", "20250521133212", "high")[0] == 180
    for scroll, scan in (("PHerc0846A", "20250804142305"), ("PHerc0306B", "20250820"), ("PHerc0841", "x")):
        for row0 in ("high", "low", None):
            assert claim.up_turn(scroll, scan, row0) == (0, claim.UNCHECKED)
    assert claim.up_turn("PHerc0846B", "20250804142305", None) == (0, claim.UNCHECKED)


def test_the_turn_is_display_only(tmp_path):
    """A small run: the turn is worked out from the piece's z grid alone, ranked.json is byte-identical before and after,
    and a turned picture is the same pixels rotated (so nothing measured on the maps can change)."""
    run = tmp_path / "run"
    piece = run / "surfaces" / "rows-0011-0023" / "piece-0068"
    piece.mkdir(parents=True)
    tifffile.imwrite(piece / "z.tif", z_grid(falling=False))
    (run / "surfaces" / "scroll.json").write_text(json.dumps({"scroll": "PHerc0846B", "scan": "20250804142305"}))
    ranked = {
        "top": [{"piece": "rows-0011-0023__piece-0068", "side": "inward", "window_px": [0, 0, 1068], "score": 0.9}]
    }
    (run / "search").mkdir()
    (run / "search" / "ranked.json").write_text(json.dumps(ranked, indent=1))
    spot = run / "spots" / "s1"
    spot.mkdir(parents=True)
    (spot / "manifest.json").write_text(json.dumps({"pipeline": {"window": ranked["top"][0]}}))
    before = hashlib.sha256((run / "search" / "ranked.json").read_bytes()).hexdigest()

    row0 = claim.piece_row0(run, spot)
    turn, label = claim.up_turn("PHerc0846B", "20250804142305", row0)

    assert (row0, turn) == ("low", 180) and "winner's letters" in label
    assert hashlib.sha256((run / "search" / "ranked.json").read_bytes()).hexdigest() == before
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    for mirror in (False, True):
        out = oriented(image, turn, mirror)
        assert sorted(out.ravel().tolist()) == sorted(image.ravel().tolist())
        assert np.array_equal(out, (np.rot90(image, 2)[:, ::-1] if mirror else np.rot90(image, 2)))
