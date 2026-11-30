# Trace backends

| Stage | Apple silicon | NVIDIA CUDA |
| --- | --- | --- |
| m7 | Published probabilities or MPSGraph inference on 192³ CT patches | Published probabilities or native cuDNN inference |
| Trace | Metal crest extraction, host graph construction and winding draws | Device crests, tiled edges, patches, rays and resident integer winding draws |
| Stitch | Metal seam votes, radial queries, bridges and rows, host FP64 flattening | Device matching and batched flattening |

## Native m7

Native m7 reads `weights/surface/m7.json` and `m7.safetensors` in the library. Its default is one unmirrored forward per 192³ patch. `--mirror` enables eight test-time flips. Cached tiles require identical input bytes, network, settings and owned bounds.

```sh
UNROLL_M7_SOURCE=ct ./run.sh unwrap --mode m7 --queue SCROLL:SCAN
```

## Reference controls

| Stage | Control |
| --- | --- |
| Published m7 | `UNROLL_TRACE_IO=file` enables file-backed slabs. `auto` selects streaming for supported independent CUDA units. The file reader also accepts optional external trace fields and anchored traces. |
| Trace | `UNROLL_TRACE_ARGS="--no-cuda"` selects CPU on the file reader. Separate switches include `--no-cuda-graph`, `--no-cuda-patches`, `--no-cuda-crest` and `--no-cuda-flow`. `--require-device` rejects unavailable requested device stages. A failed GPU winding solve returns an error. |
| Stitch, layout and ink | `STITCH_FLATTEN=cpu` selects reference flattening. `STITCH_GPU=0` selects CPU stitch. `UNROLL_LAYOUT=python` and `HERCULEX_STACK_SAMPLER=cpu` select the placement and depth-stack references. Texture sampling has its own model digest. |

## CUDA data movement

The C reader reuses libcurl handles, decodes masked Zarr chunks in parallel and copies rows into the requested m7 tile. The host schedule groups upcoming masked chunk reads, limits speculative reads to 256 MiB of decoded data and releases each chunk after its final request.

The streamed crest workspace uses seven full-resolution and eleven half-resolution float arrays. At the default maximum padded tile of 200 × 520 × 520 that is about 1.69 GiB before points, compacted surfels and scratch. The winding arena uses approximately `48 × terms + 44 × vertices` bytes, plus `12 × terms + 4 × vertices` during draws. Each additional draw stream uses about `16 × terms + 40 × vertices` bytes. The texture cache uses up to 1 GiB of brick payload and 2,048 slots, plus grid metadata and a per-piece stack.

## Measurements

| Dataset and hardware | Result |
| --- | --- |
| m7 64³ CT golden, M1 Pro | Maximum absolute MPSGraph logit error against the stored PyTorch reference was 0.000077. |
| PHerc1545, M1 Pro, two overlapping 128³ slabs | Published m7 produced byte-identical CPU and Metal graphs. All 16 stitched XYZ and phase arrays matched element for element. |
| Three synthetic cylinders, M1 Pro | Metal and CPU wrote identical surfel graphs, with 637 occupied cells, six pieces and cut energy 2,487. |
| PHerc1545, M1 Pro, 192 meshes | Native layout took 6.97 s and Python took 12.55 s. All placements, 91 joints and both decoded PNGs matched. |

On an RTX 3090, the two dense PHerc0813 m7 slabs completed in 253.17 and 249.93 seconds. The first 684,354,768-byte graph matched a fresh file-based control byte for byte.
