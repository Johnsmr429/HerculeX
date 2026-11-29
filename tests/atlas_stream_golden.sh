#!/usr/bin/env sh
set -eu
./run.sh unroll fixture scan build
python3 tests/atlas_stream_fixture.py
