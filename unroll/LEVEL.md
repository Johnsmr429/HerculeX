# Trace level mode

`./run.sh unwrap --mode level SCROLL:SCAN` runs Trace 1.6 directly from CT. It turns CT voxels into sheet nodes, sheet nodes into
single-sheet pieces, and pieces into one laid-out sheet using the exact winding-level fit.

| Folder | Contents |
| --- | --- |
| `detection/` | Finds sheet nodes, with their normals, in every 8-voxel cell on the GPU, with a C reference. |
| `winding/` | Builds pieces from exact integer winding levels and fits one frame per scan. |
| `level_layout/` | Places pieces along the roll, builds mosaics, and exports tifxyz grids. |
| `level_pipeline.c` and `schedule_{apple,cuda}/` | Run the level stages individually or end to end with the Trace selector. |

Run one stage with `./run.sh unroll --mode level SCROLL SCAN STAGE`. The level stages are `plan`, `fetch`, `trace`, `stitch`, `layout`, `read` and `page`. Use `fit UNIT` to fit one row of detected nodes.

## Outputs

The level mode stores each scan in `unwrapping/level/SCROLL/SCAN/` under the outputs root.

| Path | Contents |
| --- | --- |
| `nodes/` | A link to the scan's sheet nodes, which are stored in `unwrapping/nodes/`. |
| `pieces/UNIT/` | The pieces of one unit, as tifxyz grids. |
| `pieces/joints/` | The joins between pieces across unit seams. |
| `pieces/frame/` | The scan's frame. |
| `sheet/layout.json` | The place of every piece on the sheet. |

## Units and reruns

Each stage works in units. A stage writes each unit to a sibling folder, swaps it in whole, and writes `record.json`
last. The record names the digest of the code that made the unit, and a stage remakes any unit whose record names a
different digest.

The `same_output_methods.txt` file in `detection/` and `winding/` lists earlier digests that are proven to give the same
output, so a refactor that keeps the output doesn't force a rerun. Add a digest only after proving byte-identical output.
