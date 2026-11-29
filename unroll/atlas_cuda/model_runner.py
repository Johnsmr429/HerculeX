import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas_model import load_band


def torch_model(weights, export=False, precision="fp16", compile_model=False):
    torch.set_float32_matmul_precision("high")
    net = load_band(weights, export).cuda()
    if precision == "fp16":
        net = torch.nn.utils.convert_conv3d_weight_memory_format(net, torch.channels_last_3d)
    return torch.compile(net) if compile_model else net


class Engine:
    def __init__(self, path, batch, tile):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if not self.engine or self.engine.num_io_tensors != 2:
            raise ValueError("expected a two-tensor Atlas engine")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(2)]
        self.input, self.output = sorted(
            names,
            key=lambda k: self.engine.get_tensor_mode(k) != trt.TensorIOMode.INPUT,
        )
        self.shape = (batch, tile, tile, tile)
        if (
            self.engine.get_tensor_dtype(self.input) != trt.uint8
            or self.engine.get_tensor_mode(self.output) != trt.TensorIOMode.OUTPUT
        ):
            raise ValueError("expected raw uint8 CT input and band probability output")
        if not self.ctx or not self.ctx.set_input_shape(self.input, self.shape):
            raise ValueError(f"Atlas engine does not support {self.shape}")
        types = {trt.float16: torch.float16, trt.float32: torch.float32}
        self.dtype = types[self.engine.get_tensor_dtype(self.output)]
        if tuple(self.ctx.get_tensor_shape(self.output)) != self.shape or any(
            self.engine.get_tensor_format(k) != trt.TensorFormat.LINEAR for k in names
        ):
            raise ValueError("Atlas engine must have linear BZYX input and output")

    def __call__(self, value):
        out = torch.empty(self.shape, dtype=self.dtype, device=value.device)
        if not self.ctx.set_tensor_address(
            self.input, value.data_ptr()
        ) or not self.ctx.set_tensor_address(self.output, out.data_ptr()):
            raise RuntimeError("binding Atlas tensors failed")
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("Atlas TensorRT execution failed")
        return out
