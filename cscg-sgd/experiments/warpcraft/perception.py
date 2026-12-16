"""Materialize soft evidence from compact top-k records."""
from __future__ import annotations

from pathlib import Path

import numpy as np



def materialize_frames(dataset, split, path):
    """A split's frames as a uint8 memory map at ``path``."""
    with np.load(Path(dataset) / f'{split}_frames.npz') as saved:
        unique, ids = saved['unique'], saved['indices']
        frames = np.memmap(path, mode='w+', dtype=np.uint8, shape=(len(ids), *unique.shape[1:]))
        for i in range(0, len(ids), 4096):
            frames[i:i + 4096] = unique[ids[i:i + 4096]]
        frames.flush()
    return frames


def materialize_evidence(perception, split, path):
    """A split's dense soft evidence (frames x centroids) as a float32 memory map at ``path``."""
    with np.load(Path(perception) / f'{split}_evidence.npz') as saved:
        indices, values, ids = saved['unique_top_ids'], saved['unique_top_weights'], saved['row_ids']
    k = len(np.load(Path(perception) / 'clones.npz')['n_clones'])
    soft = np.memmap(path, mode='w+', dtype=np.float32, shape=(len(ids), k))
    for i in range(0, len(ids), 4096):
        block = np.zeros((min(4096, len(ids) - i), k), np.float32)
        block[np.arange(len(block))[:, None], indices[ids[i:i + len(block)]]] = values[ids[i:i + len(block)]]
        soft[i:i + len(block)] = block
    soft.flush()
    return soft
