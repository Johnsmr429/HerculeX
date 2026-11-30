"""jeff's sub8 Studio arm: its own forward window and weights, and never a rediscovery arm."""

import pytest

from spots import readers


def test_jeff_sub8_reads_the_forward_window_with_the_surface_at_plane_8():
    j = readers.get(readers.JEFF_SUB8)
    surface = readers.MIDDLE
    assert j.layers(0, "outward") == list(range(surface - 8, surface + 8))
    assert j.layers(0, "inward") == list(range(surface + 8, surface - 8, -1))
    assert j.layers(0, "outward")[8] == j.layers(0, "inward")[8] == surface
    assert j.layers(2, "outward")[8] == surface + 2
    assert j.layers(0, "outward") != readers.get(readers.STUDIO).layers(0, "outward")


def test_jeff_sub8_names_its_own_weights_and_licence():
    j = readers.get(readers.JEFF_SUB8)
    assert j.weights.name == "studio_000500.safetensors" and j.weights.parent.name == "jeff-sub8"
    assert j.sha256 == "de0740c29051015002f9797b71bf5e976dceb737ad2727869e85953396f71c05"
    assert "CC BY-NC 4.0" in j.licence and "run as he asked" in j.title


def test_jeff_sub8_is_never_a_rediscovery_arm(tmp_path):
    from pipeline import rediscover

    with pytest.raises(SystemExit, match="never a rediscovery arm"):
        rediscover.search(tmp_path, tmp_path / "truth.json", extra=("studio", "jeff-sub8"))
