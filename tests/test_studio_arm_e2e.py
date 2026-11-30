"""Studio as a named reader and as the two extra arms of addendum 10f, with the default path unchanged."""

import numpy as np
import pytest

from pipeline import screen
from spots import readers
from spots.surfaces import LAYERS, MIDDLE


def test_default_and_all_stay_studio_free():
    assert readers.DEFAULT == "reader-v3"
    assert readers.STUDIO not in readers.ZMEAN_MEMBERS
    assert readers.STUDIO not in readers.PUBLIC
    assert screen.arm_names() == [
        f"{n}{m}" for n in ("reader-v3", "argus-v3", "scribble-pu", "z-mean") for m in ("", "-mirrored")
    ]
    assert screen.arm_names(("studio",)) == [*screen.arm_names(), "studio", "studio-mirrored"]
    assert readers.STUDIO in readers.names()


def test_studio_reads_sixteen_planes_in_its_own_depth_order():
    s = readers.Studio()
    assert s.planes == 16 and "CC BY-NC 4.0" in s.licence
    out, inn = s.layers(0, "outward"), s.layers(0, "inward")
    # HerculeX PR #6: planes 8..23 of the 31-layer stack centred on the mesh, the render's order outward, reversed inward
    assert out == list(range(MIDDLE - 7, MIDDLE + 9)) and inn == list(range(MIDDLE + 7, MIDDLE - 9, -1))
    assert out[7] == MIDDLE and inn[7] == MIDDLE
    readers.check_window(s, 0)
    stack = np.arange(LAYERS, dtype=np.uint8)[:, None, None] * np.ones((1, 3, 4), np.uint8)
    assert readers.planes(s, stack, 0, "outward")[:, 0, 0].tolist() == out


def test_registry_states_studio_licence_and_training():
    row = next(r for r in readers.registry() if r["name"] == readers.STUDIO)
    assert row["licence"] == "code MIT, weights CC BY-NC 4.0"
    assert row["held_out"] is None
    assert "PHerc0841" in row["trained_on"] and "not PHerc0846" in row["trained_on"]


def test_studio_empty_tile_skip_is_exact():
    import ink.model.studio as studio

    if not studio.WEIGHTS.is_file():
        pytest.skip("Studio checkpoint not fetched (./run.sh ink.model.studio fetch)")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Studio's read is checked on CUDA")
    rng = np.random.default_rng(0)
    planes = rng.integers(1, 200, size=(16, 300, 420), dtype=np.uint8)
    planes[:, :, 200:] = 0
    planes[:, 120:180, 60:90] = 0
    r = studio.StudioReader()
    fast = r.read(planes)
    slow = r.read(planes, skip_empty=False)
    assert (fast[:, 200:] == 0).all() and (slow[:, 200:] == 0).all()
    # the same tiles run either way; only the batches they share differ, so bf16 may differ in the last bits
    assert float(np.abs(fast - slow).max()) < 2e-3


def test_pr6_loader_matches_the_fork_studio_path():
    """jeff-j-chen's loader (HerculeX PR #6, e46bae6) and the fork's earlier Studio path read the same planes alike."""
    import ink.model.studio as ours
    from ink.model import studio_reader

    if not ours.WEIGHTS.is_file():
        pytest.skip("Studio checkpoint not fetched (./run.sh ink.model.studio fetch)")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("checked on CUDA")
    rng = np.random.default_rng(1)
    planes = rng.integers(1, 200, size=(16, 260, 300), dtype=np.uint8)
    planes[:, 150:, 200:] = 0
    a = studio_reader.StudioReader(ours.WEIGHTS).read(planes)
    b = ours.StudioReader().read(planes)
    assert float(np.abs(a - b).max()) < 2e-3
