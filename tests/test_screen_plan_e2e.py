"""screen.plan keeps every HerculeX piece of every unit: piece numbers restart in each height unit."""

import json

from pipeline import screen


def piece(root, block, name, mm2, uuid=None):
    folder = root / block / name
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"area_mm2": mm2, "uuid": uuid or f"{block}-{name}"}))


def test_same_piece_name_in_two_units_is_two_pieces(tmp_path):
    piece(tmp_path, "rows-0000-0012", "piece-0000", 300)
    piece(tmp_path, "rows-0000-0012", "piece-0001", 100)
    piece(tmp_path, "rows-0011-0023", "piece-0000", 200)
    piece(tmp_path, "rows-0011-0023", "piece-0001", 50)
    planned, total = screen.plan(tmp_path, 0)
    assert [(b, p.name) for b, p, _ in planned] == [
        ("rows-0000-0012", "piece-0000"),
        ("rows-0011-0023", "piece-0000"),
        ("rows-0000-0012", "piece-0001"),
        ("rows-0011-0023", "piece-0001"),
    ]
    assert total == 6.5
    only = {"rows-0011-0023/piece-0000"}
    assert [(b, p.name) for b, p, _ in screen.plan(tmp_path, 0, only)[0]] == [("rows-0011-0023", "piece-0000")]


def test_tifxyz_sheets_stay_one_copy_per_uuid(tmp_path):
    (tmp_path / "scroll.json").write_text(json.dumps({"source": "tifxyz"}))
    piece(tmp_path, "a", "piece-0000", 300, uuid="sheet-1")
    piece(tmp_path, "b", "piece-0000", 200, uuid="sheet-1")
    piece(tmp_path, "b", "piece-0001", 100, uuid="sheet-2")
    planned, total = screen.plan(tmp_path, 0)
    assert [(b, p.name) for b, p, _ in planned] == [("a", "piece-0000"), ("b", "piece-0001")]
    assert total == 4.0
