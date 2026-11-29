import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas_model import load_band


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    model = load_band(args.weights, export=True)
    weights = {
        k: v.detach().float().contiguous().clone()
        for k, v in model.state_dict().items()
        if ".all_modules." not in k
    }
    coords = model.backbone._get_shared_per_block_rope_coords((16, 16, 16))
    tables = {}
    with torch.inference_mode():
        for i, block in enumerate(model.backbone.blocks):
            sin, cos = block.rope_embed.get_embed_from_coords(coords)
            tables[f"block{i}.sin"] = sin.float().contiguous().clone()
            tables[f"block{i}.cos"] = cos.float().contiguous().clone()
    args.out.mkdir(exist_ok=True, parents=True)
    save_file(weights, str(args.out / "atlas-mini-h-full.safetensors"))
    save_file(tables, str(args.out / "atlas-mini-h-rope16.safetensors"))


if __name__ == "__main__":
    main()
