"""Studio, a second ink-reader family beside Reader v3: Priyank Aranke's deep residual 3D U-Net over sixteen CT planes.

./run.sh ink.model.studio fetch      download the Studio checkpoint at its pinned release and check its sha256
./run.sh ink.model.studio status     where the checkpoint is and whether it is in place

Studio (https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt, MIT) is not a checkpoint of the Reader v3
network, so it is not listed in weights/ink/models.json and the Reader sweep doesn't read with it; spots.studio does.
The checkpoint is the soft-loss stage of Studio's multi-scroll continued pretraining (release studio-softloss-20261023,
EMA weights), the model of its PHerc0211 First Letters submission. It was not trained on PHerc0306B or PHerc0846.
Its weights are CC BY-NC 4.0 (the code is MIT); spots.readers offers it only by name (`--reader studio`).

A read takes uint8 planes (16, H, W) in Studio's depth order and returns float32 ink probability (H, W). The tiling is
the one Studio used for its PHerc0211 submission images (128 px windows every 64 px, each window's central 96 px
weighted by a pixel-centred 2-D Hann window and the overlaps averaged), with the input clamped to 0..200 and divided by
255, and pixels whose sixteen planes are all 0 written as 0. On CUDA the network runs under bfloat16 autocast, as
Studio's inference does; elsewhere it runs in float32, which Studio's code also allows and HerculeX hasn't compared.
"""

import urllib.request
from contextlib import nullcontext
from itertools import islice

import numpy as np

from ink.model.weights import sha256
from storage.data_roots import INK_WEIGHTS

RELEASE = "https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023"
FILE = "studio-softloss-20261023-ema.safetensors"
SHA256 = "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90"
WEIGHTS = INK_WEIGHTS / "studio" / FILE
PLANES = 16
WINDOW, CORE, MARGIN = 128, 96, 16
STRIDE = 64
BATCH = 8


def fetch():
    """The Studio checkpoint downloaded and checked; nothing is done twice."""
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS.is_file() and sha256(WEIGHTS) == SHA256:
        print(f"Studio ready: {WEIGHTS}", flush=True)
        return WEIGHTS
    part = WEIGHTS.with_suffix(".part")
    print(f"fetching {RELEASE}/{FILE}", flush=True)
    urllib.request.urlretrieve(f"{RELEASE}/{FILE}", part)
    if sha256(part) != SHA256:
        part.unlink()
        raise SystemExit("the Studio download does not match its sha256; try again")
    part.replace(WEIGHTS)
    print(f"Studio ready: {WEIGHTS}", flush=True)
    return WEIGHTS


def status():
    print(f"{'Studio (studio-softloss-20261023, EMA)':40s} {'ready' if WEIGHTS.is_file() else 'missing'}  {WEIGHTS}")


def hann():
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(CORE) + 0.5) / CORE)
    return (w[:, None] * w[None, :]).astype(np.float32)


def crop(planes, y, x):
    """The WINDOW-px tile at (y, x), reflected where it runs past the edge."""
    h, w = planes.shape[-2:]
    tile = np.asarray(planes[:, max(0, y) : min(h, y + WINDOW), max(0, x) : min(w, x + WINDOW)])
    padding = ((0, 0), (max(0, -y), max(0, y + WINDOW - h)), (max(0, -x), max(0, x + WINDOW - w)))
    return np.pad(tile, padding, mode="reflect") if any(a or b for a, b in padding) else tile


class StudioReader:
    """Studio loaded once on DEVICE (cuda by default, else mps, else cpu); read() maps one sixteen-plane stack."""

    def __init__(self, weights=WEIGHTS, device=None, batch=BATCH):
        import torch
        from safetensors.torch import load_file

        from ink.model.studio.model import DeepResidualUNet

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if not weights.is_file():
            raise SystemExit(f"no Studio checkpoint at {weights}; run ./run.sh ink.model.studio fetch")
        self.torch, self.device, self.batch = torch, str(device), batch
        model = DeepResidualUNet(deeper=False)
        model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
        self.model = model.eval().to(device)
        self.amp = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()

    def read(self, planes, skip_empty=True):
        """Ink probability (H, W), float32, of uint8 planes (16, H, W) in Studio's depth order (SKIP_EMPTY: tiles whose core
        has no CT are not run; their pixels are 0 either way)."""
        torch = self.torch
        if planes.ndim != 3 or planes.shape[0] != PLANES or planes.dtype != np.uint8:
            raise ValueError(f"Studio reads uint8 ({PLANES}, H, W) planes, not {planes.dtype} {planes.shape}")
        h, w = planes.shape[-2:]
        result = np.zeros((h, w), np.float32)
        weight = np.zeros((h, w), np.float32)
        kernel = hann()
        starts_y = sorted({*range(0, h, STRIDE), max(h - CORE, 0)})
        starts_x = sorted({*range(0, w, STRIDE), max(w - CORE, 0)})
        empty = (np.asarray(planes) == 0).all(0)
        # a tile whose core has no CT only writes pixels the last step sets to 0, so skipping it changes nothing
        coords = (
            (y, x) for y in starts_y for x in starts_x if not (skip_empty and empty[y : y + CORE, x : x + CORE].all())
        )
        context = torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else nullcontext()
        with torch.inference_mode():
            while batch := list(islice(coords, self.batch)):
                raw = np.stack([crop(planes, y - MARGIN, x - MARGIN) for y, x in batch])
                x = torch.from_numpy(raw[:, None]).to(device=self.device, dtype=torch.float32)
                x.clamp_(0, 200).div_(255)
                with context:
                    logits = self.model(x)
                probability = (
                    logits[:, 0, MARGIN : MARGIN + CORE, MARGIN : MARGIN + CORE].float().sigmoid().cpu().numpy()
                )
                for (y, x), p in zip(batch, probability):
                    hh, ww = min(CORE, h - y), min(CORE, w - x)
                    result[y : y + hh, x : x + ww] += p[:hh, :ww] * kernel[:hh, :ww]
                    weight[y : y + hh, x : x + ww] += kernel[:hh, :ww]
        result = np.where(weight > 0, result / np.maximum(weight, 1e-12), 0).astype(np.float32)
        result[empty] = 0  # no CT: outside the rendered surface
        return result
