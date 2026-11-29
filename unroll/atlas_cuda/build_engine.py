import argparse
import os
import tempfile
from pathlib import Path

import numpy as np


def batches(folder, batch):
    import torch

    for p in sorted(folder.glob("*.npy")):
        block = np.load(p, mmap_mode="r")
        if (
            block.dtype != np.uint8
            or block.shape[-3:] != (128, 128, 128)
            or block.ndim not in (3, 4)
        ):
            raise ValueError(f"{p} must contain uint8 128 cubed CT tiles")
        block = block.reshape(-1, 128, 128, 128)
        for i in range(0, len(block), batch):
            values = np.array(block[i : i + batch], copy=True)
            if len(values) < batch:
                values = np.concatenate(
                    (values, np.repeat(values[-1:], batch - len(values), axis=0))
                )
            yield torch.from_numpy(values).cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--fp16-only", action="store_true")
    args = ap.parse_args()
    if args.batch <= 0 or args.calibration.resolve() == args.validation.resolve():
        ap.error(
            "supply a positive batch size and separate calibration and validation tile folders"
        )
    import tensorrt as trt
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from model_runner import Engine, torch_model

    args.engine.parent.mkdir(parents=True, exist_ok=True)
    net = torch_model(args.weights, export=True)
    reference = torch_model(args.weights, precision="bf16")
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.float16),
        sdpa_kernel(SDPBackend.MATH),
    ):
        sample = next(batches(args.calibration, args.batch), None)
        if sample is None:
            raise ValueError("no calibration tiles")
        if not args.fp16_only:
            import modelopt.torch.quantization as mtq

            rules = [{"quantizer_name": "*", "enable": False}]
            for name, layer in net.named_modules():
                if name.startswith("backbone.blocks.") and isinstance(
                    layer, torch.nn.Linear
                ):
                    for suffix in ("input_quantizer", "weight_quantizer"):
                        rules.append(
                            {
                                "quantizer_name": f"{name}.{suffix}",
                                "cfg": {"num_bits": (4, 3), "axis": None},
                                "enable": True,
                            }
                        )
            if len(rules) == 1:
                raise ValueError("no ViT block matrix multiplications selected for FP8")

            def calibrate(model):
                for x in batches(args.calibration, args.batch):
                    model(x)

            net = mtq.quantize(
                net, {"quant_cfg": rules, "algorithm": "max"}, forward_loop=calibrate
            )
        with tempfile.TemporaryDirectory(dir=args.engine.parent) as tmp:
            onnx = Path(tmp) / "atlas.onnx"
            torch.onnx.export(
                net,
                (sample,),
                str(onnx),
                input_names=["ct"],
                output_names=["probability"],
                opset_version=21,
                dynamo=False,
                do_constant_folding=True,
            )
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(onnx)):
                raise ValueError(
                    "\n".join(
                        str(parser.get_error(i)) for i in range(parser.num_errors)
                    )
                )
            if not args.fp16_only and not any(
                network.get_layer(i).type == trt.LayerType.QUANTIZE
                for i in range(network.num_layers)
            ):
                raise ValueError("FP8 Q/DQ nodes missing after export")
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 << 30)
            blob = builder.build_serialized_network(network, config)
            if not blob:
                raise RuntimeError("TensorRT engine build failed")
            path = Path(tmp) / "atlas.plan"
            path.write_bytes(bytes(blob))
            engine = Engine(path, args.batch, 128)
            seen = 0
            for x in batches(args.validation, args.batch):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = reference(x).float().flatten(1)
                z = engine(x).float().flatten(1)
                for ref, pred in zip(y, z, strict=True):
                    mae = (ref - pred).abs().mean().item()
                    cor = torch.corrcoef(torch.stack((ref, pred)))[0, 1].item()
                    if not mae < 0.008 or not cor > 0.999:
                        raise ValueError(f"tile {seen} failed MAE={mae} r={cor}")
                    seen += 1
            if not seen:
                raise ValueError("no held-out validation tiles")
            os.replace(path, args.engine)
            print(f"{seen} validation tiles passed")


if __name__ == "__main__":
    main()
