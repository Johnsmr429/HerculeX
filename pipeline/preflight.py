"""The disk the run's folders live on: free space per volume, logged at the start of every run.

Folders are grouped by the volume they resolve to (`os.path.realpath`, then `st_dev` of the nearest existing folder), so
two names for one disk count once: macOS's /var and /private/var, a symlinked scratch folder, or a folder and a link to
it (the grouping follows campbelltron1's villa #2745, where /var and /private/var gave one cache two disk budgets). Free
space is `statvfs`'s blocks free to a normal user (`f_bavail * f_frsize`); on APFS that leaves out purgeable space.
"""

import os
import shutil
from pathlib import Path


def existing(path):
    """The nearest folder at or above PATH that exists, resolved."""
    path = Path(os.path.realpath(path))
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def free_bytes(path):
    """Bytes free to a normal user on PATH's volume, not counting purgeable space."""
    if hasattr(os, "statvfs"):
        s = os.statvfs(path)
        return s.f_bavail * s.f_frsize
    return shutil.disk_usage(path).free


def device(path):
    """The volume PATH is on."""
    return os.stat(path).st_dev


def volumes(paths):
    """[(st_dev, [the resolved folders on it], free bytes)], one row per volume, in the order first seen."""
    rows = {}
    for p in paths:
        root = existing(p)
        dev = device(root)
        if dev not in rows:
            rows[dev] = ([], free_bytes(root))
        if str(root) not in rows[dev][0]:
            rows[dev][0].append(str(root))
    return [(dev, folders, free) for dev, (folders, free) in rows.items()]


def free_line(paths):
    """One log line: free space on each volume the run writes to, and which of its folders share it."""
    parts = [f"{free / 2**30:.1f} GiB free on {' + '.join(folders)}" for _, folders, free in volumes(paths)]
    return "disk at start: " + "; ".join(parts) + " (statvfs, not counting purgeable space)"
