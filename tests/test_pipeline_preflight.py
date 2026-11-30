"""pipeline.preflight counts a volume once however many names its folders have, and logs free space per volume."""

from pipeline import preflight


def test_a_folder_and_a_link_to_it_are_one_volume(tmp_path):
    real = tmp_path / "out"
    real.mkdir()
    link = tmp_path / "scratch"
    link.symlink_to(real)
    rows = preflight.volumes([real, link, real / "not-yet" / "made"])
    assert len(rows) == 1
    assert rows[0][1] == [str(real.resolve())]


def test_two_volumes_are_two_rows(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(preflight, "device", lambda p: 1 if str(p).endswith("a") else 2)
    monkeypatch.setattr(preflight, "free_bytes", lambda p: 5 * 2**30 if str(p).endswith("a") else 7 * 2**30)
    rows = preflight.volumes([a, b])
    assert [(dev, free) for dev, _, free in rows] == [(1, 5 * 2**30), (2, 7 * 2**30)]
    line = preflight.free_line([a, b])
    assert "5.0 GiB free on" in line and "7.0 GiB free on" in line
