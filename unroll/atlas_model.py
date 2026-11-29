import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE_REPO = "scrollprize/g256_compassrope_qknorm_step_781000"
BASE_REVISION = "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae"
BASE_FILE = "g256_compass_qknorm_checkpoint_step_781000.pt"
WIDTHS = (120, 88, 56, 32)
BACKBONE = {
    "attention_type": "full",
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": (96, 96, 96),
    "embed_dim": 480,
    "patch_size": (8, 8, 8),
    "embedding_type": "deeper",
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": True,
    "depth": 10,
    "num_heads": 10,
    "qkv_bias": False,
    "qkv_fused": True,
    "qk_norm": True,
    "mlp_ratio": 7.2,
    "swiglu_mlp": True,
    "scale_mlp": False,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.3,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "block_chunks": 0,
    "rope_type": "compass",
    "rope_kwargs": {
        "shift_coords": 1.5,
        "jitter_coords": 1.5,
        "rescale_coords": 2.5,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "attention_backend": "flash",
    "checkpoint_save_attention": False,
    "deeper_embed_norm_backend": "torch",
}


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.first = nn.Conv3d(inputs, outputs, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, outputs)
        self.second = nn.Conv3d(outputs, outputs, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, outputs)
        self.skip = (
            nn.Conv3d(inputs, outputs, 1, bias=False)
            if inputs != outputs
            else nn.Identity()
        )

    def forward(self, x):
        y = F.silu(self.norm_first(self.first(x)))
        return F.silu(self.norm_second(self.second(y)) + self.skip(x))


def reduce(inputs, outputs):
    return nn.Sequential(
        nn.Conv3d(inputs, outputs, 1, bias=False), nn.GroupNorm(8, outputs), nn.SiLU()
    )


class Decoder(nn.Module):
    def __init__(self, widths=WIDTHS):
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens = reduce(480, c3)
        self.bottom = Block(c3, c3)
        self.skip2, self.up2, self.block2 = (
            reduce(128, c2),
            nn.ConvTranspose3d(c3, c2, 2, stride=2),
            Block(2 * c2, c2),
        )
        self.skip1, self.up1, self.block1 = (
            reduce(64, c1),
            nn.ConvTranspose3d(c2, c1, 2, stride=2),
            Block(2 * c1, c1),
        )
        self.skip0, self.up0, self.block0 = (
            reduce(32, c0),
            nn.ConvTranspose3d(c1, c0, 2, stride=2),
            Block(2 * c0 + 1, c0),
        )
        self.refine = Block(c0, c0)
        self.band = nn.Conv3d(c0, 1, 1)


class Band(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.decoder = Decoder()

    def forward(self, ct):
        x = ct.float().unsqueeze(1)
        x = (x - x.mean((2, 3, 4), keepdim=True)) / x.std(
            (2, 3, 4), keepdim=True
        ).clamp(min=1.0)
        x = x.contiguous(memory_format=torch.channels_last_3d)
        features = self.backbone.forward_features(x)
        b, _, z, y, w = x.shape
        tokens = (
            features["x_norm_patchtokens"]
            .transpose(1, 2)
            .reshape(b, 480, z // 8, y // 8, w // 8)
        )
        d = self.decoder
        a = d.bottom(d.tokens(tokens))
        a = d.block2(torch.cat((d.up2(a), d.skip2(features["embed_skips"][2])), 1))
        a = d.block1(torch.cat((d.up1(a), d.skip1(features["embed_skips"][1])), 1))
        a = d.block0(
            torch.cat((d.up0(a), d.skip0(features["embed_skips"][0]), x.to(a.dtype)), 1)
        )
        return d.band(d.refine(a)).sigmoid().squeeze(1)


def load_band(weights, export=False):
    from dinovol_2.model.backbone import build_backbone
    from dinovol_2.training.checkpoint import backbone_state
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = os.getenv("UNROLL_ATLAS_BASE") or hf_hub_download(
        BASE_REPO, BASE_FILE, revision=BASE_REVISION
    )
    cfg = dict(BACKBONE, grad_checkpointing=False)
    if export:
        cfg["attention_backend"] = "math"
    backbone = build_backbone(cfg)
    allowed = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"), np.core.multiarray._reconstruct, np.ndarray, np.dtype, np.core.multiarray.scalar]
    allowed.extend(type(np.dtype(code)) for group in np.typecodes.values() for code in group)
    with torch.serialization.safe_globals(allowed):
        base, _ = backbone_state(torch.load(path, map_location="cpu", weights_only=True))
    backbone.load_state_dict(base, strict=True)
    backbone.return_embed_skips = True
    backbone.embed_skip_grid_start = 0
    model = Band(backbone)
    released = {
        k: v
        for k, v in load_file(weights).items()
        if not k.startswith("decoder.normal")
    }
    _, extra = model.load_state_dict(released, strict=False)
    tuned = tuple(
        f"backbone.blocks.{i}."
        for i in range(len(backbone.blocks) - 4, len(backbone.blocks))
    )
    required = {
        name
        for name, _ in model.named_parameters()
        if name.startswith(("decoder.", "backbone.norm.", *tuned))
    }
    if extra or required.difference(released):
        raise ValueError(
            f"incomplete Atlas release: {sorted(required.difference(released))}, {extra}"
        )
    return model.eval()
