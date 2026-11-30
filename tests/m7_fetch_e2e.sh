#!/bin/sh
set -eu
python3 -I - <<'PY'
import collections
import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, str(Path.cwd() / "unroll"))
from fetch import fetch_box

meta = {"chunks": [32, 32, 32], "shape": [99, 96, 96], "dtype": "|u1", "fill_value": 0}
missing = "/1/1/1"
requests = collections.Counter()
values = np.arange(32**3, dtype=np.uint16).reshape(meta["chunks"])


class Fixture(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        requests[self.path] += 1
        if self.path == "/.zarray":
            payload = json.dumps(meta).encode()
        elif self.path == missing:
            self.send_error(404)
            return
        else:
            z, y, x = map(int, self.path[1:].split("/"))
            payload = ((values + 19 * z + 7 * y + 3 * x) % 253).astype(np.uint8).tobytes()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


mask = np.zeros((7, 6, 6), dtype=bool)
mask[:5, 2:5, 1:4] = True
mask[2, 3, 2] = False
boxes = [((5, 64), (3, 86), (14, 81)), ((40, 99), (25, 94), (3, 70))]
with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server, tempfile.TemporaryDirectory() as tmp:
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        root = Path(tmp)
        expected = []
        for i, box in enumerate(boxes):
            out = root / f"dense-{i}.npy"
            expected.append((fetch_box(url, box, out, workers=4, mask=mask), out.read_bytes()))
        assert requests[missing] == 2 and requests["/1/1/0"] == 2, requests
        requests.clear()
        cache = root / "overlap"
        for i, box in enumerate(boxes):
            out = root / f"sparse-{i}.npy"
            next_z = boxes[i + 1][0] if i + 1 < len(boxes) else None
            counts = fetch_box(url, box, out, workers=4, mask=mask, apple_overlap=cache, next_z=next_z)
            assert (counts, out.read_bytes()) == expected[i], f"masked slab {i} changed"
        assert requests[missing] == 1 and requests["/1/1/0"] == 1, requests
        assert not list(cache.iterdir()), "final slab left overlap files"
    finally:
        server.shutdown()
        thread.join()
print("M7 sparse slabs match dense output and share both present and missing overlap chunks")
PY
