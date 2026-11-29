# Trace backends

| Stage | Apple silicon | NVIDIA CUDA |
| --- | --- | --- |
| m7 | Published probabilities or MPSGraph inference on 192³ CT patches | Published probabilities or native cuDNN inference |
| Atlas-mini-h | MLX FP16 on overlapping 128³ CT patches, slab-local weighted blending | PyTorch BF16, optional compiled FP16 or calibrated TensorRT |
| Trace | Metal crest extraction, host graph construction and winding draws | Device crests, tiled edges, patches, rays and resident integer winding draws |
| Stitch | Metal seam votes, radial queries, bridges and rows, host FP64 flattening | Device matching and batched flattening |

## Apple silicon

Use the Apple board for prediction and tracing. The MLX prefix contains `include/mlx` and `lib/libmlx.dylib`. A wheel installed in `runtime/mlx-sdk` is discovered automatically. Set `HERCULEX_MLX_ROOT` for another installation.

```sh
python3 -m venv runtime/mlx-sdk
runtime/mlx-sdk/bin/pip install mlx==0.32.5
library=$(./run.sh paths library)
./run.sh unroll --mode atlas SCROLL SCAN atlas-export --weights "$library/weights/atlas/atlas-mini-h.safetensors" --out "$library/weights/atlas"
./run.sh unwrap --mode atlas --queue SCROLL:SCAN
UNROLL_M7_SOURCE=ct ./run.sh unwrap --mode m7 --queue SCROLL:SCAN
```

Export uses the released band checkpoint, its pinned DINOvol backbone, PyTorch and safetensors. It writes `atlas-mini-h-full.safetensors` and `atlas-mini-h-rope16.safetensors`. `UNROLL_ATLAS_WEIGHTS` and `UNROLL_ATLAS_ROPE` override the exported files. Native m7 reads `weights/surface/m7.json` and `m7.safetensors` in the library. Its default is one unmirrored forward per 192³ patch. `--mirror` enables eight test-time flips. Cached tiles require identical input bytes, network, settings and owned bounds.

## CUDA benchmark

Use a single visible GPU, CUDA 12.8 or later with native support for the device, the normal HerculeX setup, CUDA PyTorch, NumPy, SciPy, Pillow, safetensors and huggingface_hub. Atlas uses the released `Qualzz20/atlas-mini-h` band checkpoint and the base checkpoint pinned in `atlas_model.py`. Set `VILLA` to a checkout containing the pinned DINOvol package and `UNROLL_ATLAS_WEIGHTS` to the released safetensors file. The optional `UNROLL_ATLAS_BASE` selects an existing copy of the pinned base weights. [DINOvol source revision](https://github.com/ScrollPrize/villa/tree/f05d1c52784fff342df1ce7dd9d35b397fac2e0e/dinovol)

```sh
git init "$VILLA"
git -C "$VILLA" sparse-checkout set dinovol
git -C "$VILLA" fetch --depth 1 --filter=blob:none https://github.com/ScrollPrize/villa.git f05d1c52784fff342df1ce7dd9d35b397fac2e0e
git -C "$VILLA" checkout --detach FETCH_HEAD
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$VILLA/dinovol${PYTHONPATH:+:$PYTHONPATH}"
./run.sh unroll PHerc0813 20250821151723 benchmark --fixture-only
./run.sh unroll PHerc0813 20250821151723 benchmark --predictor both --fresh-plan --require-target \
    --atlas-reference-set "$ATLAS_REFERENCE_SET" --atlas-reference-run "$ATLAS_REFERENCE_RUN" \
    --m7-reference-run "$M7_REFERENCE_RUN"
```

The full command needs the catalog, recorded curl/axis, prepared reference plan, reference unit graphs with winding logs, stitched records and layouts. The published m7 graphs are read from the ordinary work directory (`UNROLL_WORK` can select it). The Atlas set points to a directory containing `graphs/` and `logs/`. Each reference run points to a directory containing `pieces/` and `layout/`. Archived Reader v3 faces under the canonical `faces/level-0` are optional. Fresh candidates and a machine-readable `benchmark.json` are created under the configured outputs root in `bench/unroll/`. The full command times plan through read for each predictor separately and samples whole-device memory every half second. The recorded peaks are lower bounds. Tile-validation workers exit and release their CUDA contexts before the timed runs. Supply a like-for-like `--reference-seconds` to compute a measured speedup. Use separate predictor runs when the timed baselines differ.

The fixture builds the native executables, runs the streaming/overlap and texture tests, compares seeded cuts/votes with the CPU oracle, and traces the same synthetic cylinders from a file, a host tile and a PyTorch device tile. The full check compares Atlas tiles against BF16 (mean absolute error below 0.008 and Pearson correlation above 0.999), stride-8 occupied crest-cell IoU (at least 0.995), per-unit pieces, winding order/same residuals and cut energy on the common m7 lattice. It compares total pieces, area, single coverage, largest group, p90 joint residual and isometry. It requires every piece in the candidate layout to have a Reader v3 face. Where archived Reader v3 bands exist it reports decoded face MAE for matching paths and dimensions. It rereads up to three identical candidate meshes with CPU sampling on each predictor. The latter check requires normalized ink-mask MAE at most `2/255`, configurable with `--reader-mae-limit`. That repeat and the synthetic tests are outside the timed interval. For a changed surface, inspect continuity in registered CT and the flattened ink alongside the geometry metrics.

### TensorRT

The default Atlas runner uses eager PyTorch BF16 with the checkpoint’s native convolution layout. `UNROLL_ATLAS_PRECISION=fp16` enables channels-last FP16. `UNROLL_ATLAS_COMPILE=1` compiles the selected PyTorch model. To build a fixed-batch engine on the intended GPU, supply separate calibration and validation directories containing raw uint8 CT tiles of shape `128 × 128 × 128`. Add TensorRT 10, ONNX and NVIDIA Model Optimizer for mixed FP8. The exporter selects ViT block linear layers for FP8 Q/DQ, keeps the convolutional path in FP16 with channels-last weights and gives TensorRT a 3 GiB workspace. A plan is published only after held-out tile checks pass. `--fp16-only` builds the FP16 variant. An explicitly selected incompatible engine returns an error. [Model Optimizer quantization](https://nvidia.github.io/Model-Optimizer/guides/_quant_cfg.html) · [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html)

```sh
./run.sh unroll PHerc0813 20250821151723 atlas-engine --weights "$UNROLL_ATLAS_WEIGHTS" \
    --calibration "$CT_CAL" --validation "$CT_HOLDOUT" --engine "$PLAN" --batch 2
export UNROLL_ATLAS_ENGINE="$PLAN"
export UNROLL_ATLAS_BATCH=2
```

### Reference controls

| Stage | Control |
| --- | --- |
| Atlas | Leave `UNROLL_ATLAS_ENGINE` unset for PyTorch. The default lattice starts at the slab origin. Set `UNROLL_ATLAS_BLEND=torch` for the ordered PyTorch accumulation control. Experimental `UNROLL_ATLAS_GRID=scan` reuses inference tiles across units. On a PHerc0813 crop, its occupied-cell IoU against slab-local BF16 was 0.97032. Slab-local FP16 reached 0.99905 on the same input. Against the separately materialized historical predictor on this crop, the default BF16 path produced a byte-identical 101,466-surfel graph with all 54 pieces. |
| Published m7 | `UNROLL_TRACE_IO=file` enables file-backed slabs. `auto` selects streaming for supported independent CUDA units. The file reader also accepts optional external trace fields and anchored traces. |
| Trace | `UNROLL_TRACE_ARGS="--no-cuda"` selects CPU on the file reader. Separate switches include `--no-cuda-graph`, `--no-cuda-patches`, `--no-cuda-crest` and `--no-cuda-flow`. `--require-device` rejects unavailable requested device stages. A failed GPU winding solve returns an error. |
| Stitch, layout and ink | `STITCH_FLATTEN=cpu` selects reference flattening. `STITCH_GPU=0` selects CPU stitch. `UNROLL_LAYOUT=python` and `HERCULEX_STACK_SAMPLER=cpu` select the placement and depth-stack references. Texture sampling has its own model digest. |

## CUDA data movement

The C reader reuses libcurl handles, decodes masked Zarr chunks in parallel and copies rows into the requested CT tile. The host schedule groups upcoming masked chunk reads, limits speculative reads to 256 MiB of decoded data and releases each chunk after its final request. Peak host storage depends on the scan footprint and tile order. Atlas prefetches a pinned batch, infers on the device, keeps future overlap regions and lends the finished probability tile directly to Trace. The default overlap cache is 512 MiB (`UNROLL_ATLAS_CACHE_MIB`). Excess retained overlap can spill to host memory. The default PyTorch allocator fraction is 0.60 (`UNROLL_ATLAS_TORCH_FRACTION`). TensorRT and native CUDA allocations use their own budgets.

The streamed crest workspace uses seven full-resolution and eleven half-resolution float arrays. At the default maximum padded tile of 200 × 520 × 520 that is about 1.69 GiB before points, compacted surfels and scratch. The winding arena uses approximately `48 × terms + 44 × vertices` bytes, plus `12 × terms + 4 × vertices` during draws. Each additional draw stream uses about `16 × terms + 40 × vertices` bytes. Additional streams can use up to half the available device memory at draw startup. The texture cache uses up to 1 GiB of brick payload and 2,048 slots, plus grid metadata and a per-piece stack. The benchmark samples peak device memory.

Remaining host work includes compact surfel/edge transfers at tile boundaries, CSR and term preparation, mutex merges, coordination of flow counters and file emission. After the winding solve, the merge code removes incompatible mutex edges once. A 64-bit group membership filter skips impossible conflicts. Potential matches still undergo the exact root and area checks. Full probability slabs and per-cut capacity arrays bypass disk and PCIe on the Atlas path. Published m7 still uploads each active host tile. The ink stage opens its own brick stores and returns the sampled stack to the existing written-face selector and reader. It can fetch CT again after Atlas. Three writer threads can drain completed CUDA reads. Stage durations remain additive where their dependencies prevent overlap.

## Measurements

| Dataset and hardware | Result |
| --- | --- |
| PHerc1545, M1 Pro, one 128³ CT tile | Apple MLX FP16 and the independent PyTorch FP32 reference differed by 0.043 probability counts on average and at most one count on the uint8 scale. |
| m7 64³ CT golden, M1 Pro | Maximum absolute MPSGraph logit error against the stored PyTorch reference was 0.000077. |
| PHerc1545, M1 Pro, two overlapping 128³ slabs | Published m7 produced byte-identical CPU and Metal graphs. All 16 stitched XYZ and phase arrays matched element for element. |
| Three synthetic cylinders, M1 Pro | Metal and CPU wrote identical surfel graphs, with 637 occupied cells, six pieces and cut energy 2,487. |
| PHerc1545, M1 Pro, 192 meshes | Native layout took 6.97 s and Python took 12.55 s. All placements, 91 joints and both decoded PNGs matched. |

Recorded RTX 3090 checks on PHerc0813, scan `20250821151723`, measured normalized Reader v3 mask MAE 0.00003820 across 1,240,691 pixels on three fixed meshes. On 32 real CT tiles the worst FP16/BF16 MAE was 0.005984 and the lowest Pearson correlation was 0.999400. Synthetic cylinders gave occupied-cell IoU 1.0, six pieces and cut energy 2,487. The two dense m7 slabs completed in 253.17 and 249.93 s on that RTX 3090. The first 684,354,768-byte graph matched a fresh file-based control byte for byte. Standalone eager FP16 Atlas on the experimental scan grid took 1,638.74 s including inference and trace. On warmed real CT batches of four, the FP16 model processed 6.85 tiles/s eager and 14.70 tiles/s with `UNROLL_ATLAS_COMPILE=1`. These last two rates time only the model forward. The compiled FP16 crop retained 52 of the historical 54 pieces and reached occupied-cell IoU 0.999088. Use the default BF16 path when reproducing that geometry.
