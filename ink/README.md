# ink

The `ink` package samples laid-out pieces and predicts ink maps. Reader v3 is the default; Reader-PU, Studio, Jeff Chen's Studio post-train, and local checkpoints run through the same stage without changing geometry.

## Commands

```sh
./run.sh weights fetch [reader-v3|reader-pu-bhand|studio|studio-jeff]
./run.sh weights import MODEL FILE      # install local file if SHA-256 matches
./run.sh weights status                 # check installed checkpoints and Apple engine cache
./run.sh models                         # list registered ink models
./run.sh models add NAME TITLE FILE [reader|studio]
./run.sh ink SCROLL [SCAN | --scan ID]  # read an existing layout
```

Select a model with `UNROLL_INK=NAME` for Trace or `HERCULEX_INK_MODEL=NAME` for a direct `ink` command. Model selection is independent of the surface source.

## Supported models

- **Reader v3** (`reader-v3`, default, MIT): 34.5M-param 3D-stem + 2D residual U-Net over 17 CT layers by Domenico Russo (<https://huggingface.co/domenicor046/reader-v3>). Runs natively on Metal/Core ML (`apple`) and CUDA/cuDNN (`cuda`).
- **Reader-PU** (`reader-pu-bhand`, MIT): ScribblePU retune of Reader v3 (<https://huggingface.co/domenicor046/scribble-pu>). Uses the same native reader.
- **Studio** (`studio`, CC BY-NC 4.0): 223M-param residual 3D U-Net over 16 CT layers in `128×128` windows by Priyank Aranke (<https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt>). Runs through native FP16 Winograd CUDA on NVIDIA and the folded MPS worker on Apple silicon.
- **Studio post-train** (`studio-jeff`, weight license unstated; downloaded directly, not redistributed): Jeff Chen's post-trained Studio checkpoint pinned to SHA-256 `474d0f4be9db7bd18a4a8c8a1a12a0252a72b31dea5bb2edce5189366ec8f2b2`.

## Execution flow

`ink.h` groups pieces by unit (ordered by area), overlaps the first unit's CT fetch with model startup, prefetches one unit ahead when disk allows, and releases each unit's temporary CT store after sampling.

`HERCULEX_INK_MODEL` or `UNROLL_INK` chooses the checkpoint. The hardware lane chooses its implementation; there is no engine override or fallback path. Reader v3 and Reader-PU use the native lane reader. Studio and Studio post-train use the built-in Winograd worker on CUDA and the MPS worker on Apple.

## Subfolders

| Folder | Role |
| --- | --- |
| [`model/`](model/README.md) | Weight fetching, model registry, native Apple/CUDA readers, and Studio worker. |
| [`reading/`](reading/README.md) | Ink stage outputs, settings, CT prefetch (`unit_fetch.c`), and `same_output_models.txt`. |
