# HerculeX

Read `AGENTS.md` first: it holds the rules, the map of the code, the commands for each task and what failures mean.

To find and claim ink spots on a scroll, in one command (`AGENTS.md`, "Find and claim ink spots with the pipeline"):

```sh
HERCULEX_LANE=cuda ./run.sh setup     # once (apple on a Mac)
./run.sh pipeline PHerc0846A --scan SCAN --surfaces hx --out runs/0846A --scratch /tmp/hx-scratch --max-cm2 100
```

Then read `runs/0846A/control/CONTROL`, `runs/0846A/gallery.json` and `runs/0846A/spots/*/spot.json`.
