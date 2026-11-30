"""The ink readers spots.claim can draw with, behind one interface, so the claim image, its controls and its sidecar don't
depend on which model reads.

    ./run.sh spots.readers [list] [--json]   every public reader: source, revision, sha256, licence, held-out scores
    ./run.sh spots.readers fetch NAME|all     fetch a public reader's weights at its pinned revision and check them
    (also ./run.sh pipeline readers ...)

A reader has a NAME, a TITLE, the sha256 of its public checkpoint, the number of PLANES it reads, `layers(depth, side)`
(the render layers it is shown at DEPTH, in the order it is shown them) and `read(planes)` (a float32 probability map).

- reader-v3 (default): stock Reader v3 (domenicor046/reader-v3, MIT), through this lane's tile reader (ink.model.reader).
  It reads a 17-layer window centred on layer 33 + depth of the 67-layer render, as spots.sweep reads it: the render's
  order for "outward", reversed for "inward".
- argus-v3: Argus V3 (ruiconte/argus-v3, MIT), a weight average of four Reader v3 fine-tunes in the same file layout, so
  the same tile reader and the same window. On held-out known text (PHerc0841 w00 and two VSkinox fragments) it reads
  better than stock Reader v3 (see the README of spots.claim).
- scribble-pu: ScribblePU / Reader-PU (domenicor046/scribble-pu, MIT, by Reader v3's author), the deconly-soup50
  checkpoint: a Reader v3 fine-tune in the same layout, so the same tile reader and window. Held-out: PHerc0841 w00 AUC
  0.900 / AP 0.763, Frag6 0.882 / 0.680, Frag5 0.881 / 0.718 (Reader v3: 0.907 / 0.775, 0.889 / 0.695, 0.891 / 0.729).
- z-mean: the three above averaged as z-scores, each reader's map z-scored against its own reads of the run's blank
  spots (mean and spread over their mesh), then the mean of the three. The z-score ensemble of three readers follows the
  PHerc0846A winners' write-up (their Substack); the blanks calibration and every control are this pipeline's. The
  calibration comes from HERCULEX_ZMEAN_CALIB (a JSON file {reader: [mean, sd]}), written by pipeline.claim. Averaging
  is not a free win: on held-out PHerc0841 an averaged ensemble read below Reader v3 alone.
- studio (named only, never the default and never in `--reader all`): Studio (Priyank Aranke,
  github.com/priyankaranke/vesuvius-studio-multiscroll-cpt; code MIT, weights CC BY-NC 4.0), the soft-loss release
  studio-softloss-20261023 (EMA), read through jeff-j-chen's loader from HerculeX PR #6 (ink/model/studio_reader.py at
  e46bae6, vendored unchanged): the network's code fetched from Studio's repository at a pinned commit and sha256, the
  submission's tiling. Sixteen planes: planes 8 to 23 of the 31-layer stack centred on the mesh, as PR #6's sheet stage
  takes them, i.e. layers 26 + d up to 41 + d of the 67-layer render for "outward" (the render's order, as for Reader v3)
  and the reversed stack's, layers 40 + d down to 25 + d, for "inward".
  Studio trained on PHerc0841 and on fragments 1-3, 5 and 6, so none of the held-out sets below is held out for it and
  the known-text control is in-sample; it never trained on PHerc0846 or PHerc0306B (its training READMEs).
The default readers are public with permissive licences (MIT); Studio's weights are CC BY-NC 4.0 and it runs only when named. PUBLIC holds each one's title, URL at a pinned revision
and checkpoint sha256; SOURCE where it is published and its licence; HELD_OUT its (ROC AUC, AP) on known text none of
them trained on (depth 0, its better stack order; PHerc0841 w00 on the organisers' labels of a 1280 px crop, Frag6 and
Frag5 on VSkinox's style A labels), measured on 2026-11-24 with one recipe for every reader.

Why a registry: newcomers ask which ink models to use (jnotol, Discord #general 11-24, msg 1574874977428185201: which standard
9 um ink models, each read in both directions?; brak's
answer: Reader v3 "remains mvp" for speed and performance). `--reader list` answers it in one place, with each reader's
source, revision, sha256, licence and our held-out scores (PHerc0841 w00 and two VSkinox fragments).

Every reader's controls follow from the same three facts: the depth-shuffle permutes its own PLANES planes, the other
stack order reverses its own window, and blanks are read through the same window.
"""

import hashlib
import sys
import urllib.request

import numpy as np

from spots.surfaces import LAYERS, MIDDLE
from spots.sweep import window as sweep_window

PUBLIC = {
    "reader-v3": (
        "Reader v3",
        "https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
        "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    ),
    "argus-v3": (
        "Argus V3",
        "https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
        "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
    ),
    "scribble-pu": (
        "ScribblePU (Reader-PU)",
        "https://huggingface.co/domenicor046/scribble-pu/resolve/5990815f6704d80bf65ddb0f9bd0d8d02fd95246/reader-pu-deconly-soup50.pth",
        "5a966b29ec5ff8eabc23315ac2bffa56525c575537f1b4dc807801ded569130b",
    ),
}
SOURCE = {
    "reader-v3": ("https://huggingface.co/domenicor046/reader-v3", "MIT"),
    "argus-v3": ("https://huggingface.co/ruiconte/argus-v3", "MIT"),
    "scribble-pu": ("https://huggingface.co/domenicor046/scribble-pu", "MIT"),
}
TRAINED_ON = {
    "reader-v3": ("domenicor046/reader-v2-labels on Hugging Face (MIT)", True),
    "argus-v3": ("domenicor046/reader-v2-labels on Hugging Face (MIT), per its card", True),
    "scribble-pu": ("hand scribbles on PHerc0139, 0814, 1667 and Paris 4 (its card); not verified as released", False),
}
HELD_OUT = {
    "reader-v3": {"PHerc0841 w00": (0.907, 0.775), "Frag6": (0.889, 0.695), "Frag5": (0.891, 0.729)},
    "argus-v3": {"PHerc0841 w00": (0.916, 0.784), "Frag6": (0.893, 0.707), "Frag5": (0.898, 0.730)},
    "scribble-pu": {"PHerc0841 w00": (0.900, 0.763), "Frag6": (0.882, 0.680), "Frag5": (0.881, 0.718)},
}
STUDIO = "studio"
STUDIO_SOURCE = ("https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt", "code MIT, weights CC BY-NC 4.0")
JEFF_SUB8 = "jeff-sub8"
JEFF_SUB8_SOURCE = (
    "https://huggingface.co/pscamillo/jeff-0846a-submission-8 (revision 7fe23e6), studio_000500.safetensors",
    "jeff's fine-tune MIT on Studio's CC BY-NC 4.0 weights, so CC BY-NC 4.0",
)
JEFF_SUB8_SHA256 = "de0740c29051015002f9797b71bf5e976dceb737ad2727869e85953396f71c05"
JEFF_SUB8_TRAINED_ON = "Studio's data, then jeff's mix28x_new: 16 hand PHerc0846A/B sheets, 253 HerculeX PHerc0846A/B sheets and donors incl. PHerc0306B and PHerc0841 (HercUeNet a72d81f)"
STUDIO_TRAINED_ON = "PHerc0814, PHerc0841, PHerc0009B; then Scroll 1, Scroll 5, PHerc0139, PHerc1667, PHerc0500P2, PHercMAN5, PHerc0343P and fragments 1-3, 5, 6 (its READMEs); not PHerc0846, PHerc0306B or PHerc0211"
ZMEAN = "z-mean"
ZMEAN_MEMBERS = ("reader-v3", "argus-v3", "scribble-pu")
DEFAULT = "reader-v3"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def centred(count, depth, side):
    """COUNT render layers centred on layer MIDDLE + DEPTH: the render's order outward, reversed inward."""
    begin = MIDDLE + depth - count // 2
    assert begin >= 0 and begin + count <= LAYERS, depth
    chosen = list(range(begin, begin + count))
    return chosen[::-1] if side == "inward" else chosen


class TileModel:
    """A checkpoint of the Reader v3 network read by this lane's tile reader (Metal on Apple silicon, PyTorch on CUDA)."""

    planes = 17
    licence = "MIT"

    def __init__(self, name):
        from ink.model import models

        known = models.models()
        if name not in known:
            raise SystemExit(f"reader {name}: not in this library; run ./run.sh spots.readers fetch {name}")
        self.name, self.title = name, PUBLIC[name][0] if name in PUBLIC else known[name].title
        self.weights = known[name].weights
        self.sha256 = PUBLIC[name][2] if name in PUBLIC else sha256(self.weights)
        self._reader = None

    def layers(self, depth, side):
        return centred(self.planes, depth, side)

    def read(self, planes):
        if self._reader is None:
            from ink.model.reader import lane_reader

            self._reader = lane_reader(self.weights)
        return np.asarray(self._reader.read(planes), dtype=np.float32)


def release_gpu_cache():
    """Hand the CUDA allocator's cached blocks back once a z-mean member is dropped, since on WSL they count against Windows commit."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ZMean:
    """The mean of ZMEAN_MEMBERS' maps, each as a z-score against its own blank reads (HERCULEX_ZMEAN_CALIB)."""

    planes = 17
    licence = "MIT"

    def __init__(self):
        import json
        import os

        path = os.environ.get("HERCULEX_ZMEAN_CALIB")
        if not path:
            raise SystemExit(
                "z-mean: no calibration (HERCULEX_ZMEAN_CALIB); pipeline.claim --reader all writes it from the blanks"
            )
        self.calib = json.loads(open(path).read())
        self.members = [TileModel(n) for n in ZMEAN_MEMBERS]
        self.name, self.title = ZMEAN, "z-mean of Reader v3, Argus V3, ScribblePU (z vs own blanks)"
        self.sha256 = hashlib.sha256("".join(m.sha256 for m in self.members).encode()).hexdigest()
        self.weights = None

    def layers(self, depth, side):
        return centred(self.planes, depth, side)

    def read(self, planes):
        out = None
        for m in self.members:
            mean, sd = self.calib[m.name]
            z = (m.read(planes) - mean) / max(sd, 1e-6)
            out = z if out is None else out + z
            m._reader = None
            release_gpu_cache()
        return (out / len(self.members)).astype(np.float32)


class Studio:
    """Studio (code MIT, weights CC BY-NC 4.0) behind this module's interface: sixteen planes in Studio's depth order."""

    planes = 16
    licence = "weights CC BY-NC 4.0, code MIT"

    def __init__(self):
        import ink.model.studio as studio

        self.name, self.title = STUDIO, "Studio (studio-softloss-20261023, EMA)"
        self.weights, self.sha256, self._reader = studio.WEIGHTS, studio.SHA256, None

    def layers(self, depth, side):
        """PR #6's planes 8..23 of the 31-layer core (layers MIDDLE + depth - 15 ..): the render's order outward, reversed inward."""
        from ink.model import studio_reader

        core = MIDDLE + depth - studio_reader.STACK_LAYERS // 2
        chosen = list(
            range(core + studio_reader.FIRST_PLANE, core + studio_reader.FIRST_PLANE + studio_reader.PLANE_COUNT)
        )
        if side == "outward":
            return chosen
        far = MIDDLE + depth + studio_reader.STACK_LAYERS // 2
        return [far - studio_reader.FIRST_PLANE - k for k in range(studio_reader.PLANE_COUNT)]

    def read(self, planes):
        if self._reader is None:
            from ink.model import studio_reader

            self._reader = studio_reader.StudioReader(self.weights)
        return np.asarray(self._reader.read(planes), dtype=np.float32)


class JeffSub8(Studio):
    """jeff's PHerc0846 Studio fine-tune (his Submission 8, step 500), run as he asked; never a rediscovery arm (it trained on
    0846 and 0306B). It was fine-tuned on the forward depth order: his finetune_studio.py feeds the 16 planes in ascending
    layer order with the surface at index 8 (layers 5..20 of his 28). Here: layers MIDDLE + depth - 8 .. + 7 in the render's
    order outward, and the same span reversed inward, so the surface is at index 8 on both sides."""

    licence = JEFF_SUB8_SOURCE[1]

    def __init__(self):
        from storage.data_roots import INK_WEIGHTS

        self.name, self.title = (
            JEFF_SUB8,
            "jeff's sub8 Studio (0846 fine-tune, step 500; jeff's model, run as he asked)",
        )
        self.weights, self.sha256, self._reader = (
            INK_WEIGHTS / JEFF_SUB8 / "studio_000500.safetensors",
            JEFF_SUB8_SHA256,
            None,
        )

    def layers(self, depth, side):
        surface = MIDDLE + depth
        if side == "outward":
            return list(range(surface - 8, surface + 8))
        return [surface + 8 - k for k in range(16)]


def get(name=DEFAULT):
    if name == STUDIO:
        return Studio()
    if name == JEFF_SUB8:
        return JeffSub8()
    return ZMean() if name == ZMEAN else TileModel(name)


def names():
    from ink.model import models

    return list(dict.fromkeys([DEFAULT, *PUBLIC, ZMEAN, STUDIO, JEFF_SUB8, *models.models()]))


def planes(reader, stack, depth, side, permutation=None):
    """uint8 (PLANES, H, W) for READER from a (67, H, W) render; PERMUTATION reorders its planes (the depth-shuffle control)."""
    chosen = reader.layers(depth, side)
    if permutation is not None:
        chosen = [chosen[k] for k in permutation]
    return np.ascontiguousarray(np.asarray(stack[chosen]), dtype=np.uint8)


def fetch(name):
    """Download a public reader at its pinned revision, check its sha256 and add it to this library's ink models."""
    from ink.model import models
    from storage.data_roots import INK_WEIGHTS

    if name == STUDIO:
        import ink.model.studio as studio

        studio.fetch()
        return
    title, url, want = PUBLIC[name]
    target = INK_WEIGHTS / name / url.rsplit("/", 1)[-1]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or sha256(target) != want:
        part = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=600) as response, open(part, "wb") as out:
            while block := response.read(1 << 22):
                out.write(block)
        if sha256(part) != want:
            part.unlink()
            raise SystemExit(f"{name}: sha256 mismatch for {url}")
        part.rename(target)
    if name != "reader-v3":
        models.add(name, title, target)
    print(name, title, target, "sha256 ok", flush=True)


def registry():
    """Every public reader: source, pinned revision, sha256, licence, held-out scores, and whether its weights are here."""
    from ink.model import models

    known, rows = models.models(), []
    for name, (title, url, sha) in PUBLIC.items():
        source, licence = SOURCE[name]
        here = name in known and known[name].weights.is_file()
        rows.append(
            {
                "name": name,
                "title": title,
                "source": source,
                "revision": url.split("/resolve/")[1].split("/")[0],
                "url": url,
                "sha256": sha,
                "licence": licence,
                "held_out": {k: {"auc": a, "ap": p} for k, (a, p) in HELD_OUT[name].items()},
                "ready": here,
            }
        )
    rows.append(
        {
            "name": ZMEAN,
            "title": "z-mean of " + ", ".join(PUBLIC[n][0] for n in ZMEAN_MEMBERS),
            "source": "this pipeline (spots.readers.ZMean)",
            "licence": "MIT",
            "members": list(ZMEAN_MEMBERS),
            "held_out": None,
            "ready": all(r["ready"] for r in rows if r["name"] in ZMEAN_MEMBERS),
        }
    )
    import ink.model.studio as studio

    rows.append(
        {
            "name": STUDIO,
            "title": "Studio (studio-softloss-20261023, EMA)",
            "source": STUDIO_SOURCE[0],
            "revision": "studio-softloss-20261023",
            "url": f"{studio.RELEASE}/{studio.FILE}",
            "sha256": studio.SHA256,
            "licence": STUDIO_SOURCE[1],
            "trained_on": STUDIO_TRAINED_ON,
            "held_out": None,
            "ready": studio.WEIGHTS.is_file(),
        }
    )
    return rows


def show(as_json=False):
    rows = registry()
    if as_json:
        import json

        print(json.dumps(rows, indent=1))
        return
    for r in rows:
        print(
            f"{r['name']:12s} {r['title'][:28]:28s} {'MIT' if r['licence'] == 'MIT' else 'NC':4s} {'ready' if r['ready'] else 'fetch':6s} {r['source']}"
        )
        if "sha256" in r:
            print(f"{'':12s} revision {r['revision'][:12]}  sha256 {r['sha256'][:16]}")
        if r.get("held_out"):
            print(
                f"{'':12s} held-out AUC / AP: "
                + "; ".join(f"{k} {v['auc']:.3f} / {v['ap']:.3f}" for k, v in r["held_out"].items())
            )
        if r.get("trained_on"):
            print(f"{'':12s} licence: {r['licence']}; trained on {r['trained_on']}")
        if r.get("members"):
            print(
                f"{'':12s} z-scores of {', '.join(r['members'])} against their own blank reads, averaged (--reader all)"
            )


def check_window(reader, depth):
    """Raise when DEPTH puts READER's window outside the 67-layer render."""
    for side in ("inward", "outward"):
        chosen = reader.layers(depth, side)
        if min(chosen) < 0 or max(chosen) >= LAYERS:
            raise SystemExit(
                f"{reader.name}: depth {depth} needs layers {min(chosen)}..{max(chosen)} outside 0..{LAYERS - 1}"
            )


for _side in ("inward", "outward"):
    assert np.array_equal(np.arange(LAYERS)[centred(17, 3, _side)], sweep_window(np.arange(LAYERS), 3, _side))


if __name__ == "__main__":
    if sys.argv[1:2] == ["fetch"]:
        for name in sys.argv[2:] if sys.argv[2:] != ["all"] else list(PUBLIC):  # "all": the MIT readers; studio by name
            fetch(name)
    else:
        show("--json" in sys.argv)
