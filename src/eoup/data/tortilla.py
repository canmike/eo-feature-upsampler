"""Read GEO-Bench-2 "tortilla" files in place (Part 2d, D52): no extraction, no extra dependency.

A tortilla file is a container: bytes 0-1 are the magic ``#y``, bytes 2-17 two little-endian
uint64 (offset and length of the footer), and the footer is a parquet table with one row per
item (``tortilla:id``, ``tortilla:offset``, ``tortilla:length``, ``tortilla:data_split`` and
metadata columns). In GEO-Bench-2 every top-level item is itself a tortilla (one sample) whose
items are GeoTIFF or HDF5 files (bands, masks); inner offsets are relative to the sample start.
Large datasets are split into several ``*.part.tortilla`` files, each a complete tortilla.

Reads use ``os.pread`` on one descriptor per process, so forked DataLoader workers never share
a file offset.
"""

from __future__ import annotations

import io
import os
import struct
from pathlib import Path

import pandas as pd

MAGIC = b"#y"


def _footer(read, base: int = 0) -> pd.DataFrame:
    head = read(base, 18)
    if head[:2] != MAGIC:
        raise ValueError(f"not a tortilla (magic {head[:2]!r} at offset {base})")
    offset, length = struct.unpack("<QQ", head[2:18])
    return pd.read_parquet(io.BytesIO(read(base + offset, length)))


class TortillaFile:
    """Index of one or more tortilla files; samples are read by byte range."""

    def __init__(self, paths: list[Path]):
        self.paths = [Path(p) for p in paths]
        parts = []
        for k, path in enumerate(self.paths):
            df = _footer(lambda o, n, p=path: _pread(p, o, n))
            df["_file"] = k
            parts.append(df)
        self.index = pd.concat(parts, ignore_index=True)
        self._fds: dict[int, int] = {}
        self._pid = None

    def _read(self, file: int, offset: int, length: int) -> bytes:
        if self._pid != os.getpid():                     # new process: open own descriptors
            self._fds, self._pid = {}, os.getpid()
        if file not in self._fds:
            self._fds[file] = os.open(self.paths[file], os.O_RDONLY)
        data = os.pread(self._fds[file], length, offset)
        if len(data) != length:
            raise OSError(f"short read in {self.paths[file]} at {offset}")
        return data

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_fds", "_pid")} | {"_fds": {}, "_pid": None}

    def items(self, row: int) -> dict[str, bytes]:
        """All files of top-level sample ``row`` (position in ``self.index``): id -> bytes."""
        r = self.index.iloc[row]
        file, base = int(r["_file"]), int(r["tortilla:offset"])
        inner = _footer(lambda o, n: self._read(file, o, n), base)
        return {str(i["tortilla:id"]): self._read(file, base + int(i["tortilla:offset"]), int(i["tortilla:length"]))
                for _, i in inner.iterrows()}


def _pread(path: Path, offset: int, length: int) -> bytes:
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.pread(fd, length, offset)
    finally:
        os.close(fd)
