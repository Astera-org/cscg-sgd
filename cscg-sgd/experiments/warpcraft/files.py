"""Atomic JSON and array files, and a lossless dictionary encoding of frame sequences."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_arrays(path, *, compressed=False, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    with temp.open('wb') as stream:
        (np.savez_compressed if compressed else np.savez)(stream, **arrays)
    os.replace(temp, path)


def save_frames(path, frames):
    """Frames as their distinct images (unique) and, per frame, the index of its image (indices)."""
    frames = np.asarray(frames)
    buckets, unique, ids = {}, [], np.empty(len(frames), dtype=np.int32)
    for i, frame in enumerate(frames):
        digest = hashlib.blake2b(memoryview(np.ascontiguousarray(frame)), digest_size=16).digest()
        candidates = buckets.setdefault(digest, [])
        match = next((j for j in candidates if np.array_equal(unique[j], frame)), None)
        if match is None:
            match = len(unique)
            unique.append(frame.copy())
            candidates.append(match)
        ids[i] = match
    save_arrays(path, unique=np.asarray(unique, dtype=np.uint8), indices=ids)
