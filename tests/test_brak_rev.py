"""pipeline.brak reads brak's sheets at the pinned dataset revision (hx5; brak moved them to hx6 on 2026-11-30)."""

import json
import urllib.request

import pytest

from pipeline import brak


def test_urls_carry_the_pinned_revision():
    name, base, tree = brak.sheet_urls("PHerc0846B", "20250804142305")
    assert name == "PHerc0846B-hx5-20250804142305"
    assert brak.BRAK_REV == "06fe915fb2dc1e3826df665644ea3559f3bb5dfd"
    assert f"/resolve/{brak.BRAK_REV}/PHerc0846B/{name}/tifxyz" in base
    assert f"/tree/{brak.BRAK_REV}/PHerc0846B/{name}" in tree
    assert "/main/" not in base and "/main/" not in tree
    _, base_main, tree_main = brak.sheet_urls("PHerc0846B", "20250804142305", "main")
    assert "/resolve/main/" in base_main and "/tree/main/" in tree_main


def test_live_meta_at_the_pinned_revision():
    _, base, _ = brak.sheet_urls("PHerc0846B", "20250804142305")
    try:
        with urllib.request.urlopen(f"{base}/meta.json", timeout=20) as f:
            meta = json.loads(f.read())
    except OSError as e:
        pytest.skip(f"offline: {e}")
    assert meta.get("format") == "tifxyz" or "scale" in meta
