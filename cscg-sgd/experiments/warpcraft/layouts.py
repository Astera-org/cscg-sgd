"""Deterministic topology-only layout exported once, separately from styling."""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def graph_layout(matrix, active):
    ids = np.flatnonzero(active)
    inverse = np.full(len(active), -1, np.int32)
    inverse[ids] = np.arange(len(ids))
    source = np.broadcast_to(ids, (3, len(ids))).reshape(-1)
    action = np.repeat(np.arange(3), len(ids))
    target = np.argmax(matrix[:, ids], axis=-1).reshape(-1)
    probability = matrix[action, source, target]
    keep = (probability >= .05) & active[target] & (source != target)
    source, target, probability, action = source[keep], target[keep], probability[keep], action[keep]
    affinity = sparse.coo_matrix((probability, (inverse[source], inverse[target])), shape=(len(ids), len(ids))).tocsr()
    affinity = (affinity + affinity.T) * .5
    count, component = connected_components(affinity, directed=False)
    positions = np.full((len(active), 2), np.nan)
    groups = sorted((np.flatnonzero(component == c) for c in range(count)), key=lambda x: (-len(x), int(ids[x[0]])))
    columns = max(1, math.ceil(math.sqrt(count)))
    for slot, members in enumerate(groups):
        if len(members) <= 3:
            angles = 2 * np.pi * np.arange(len(members)) / max(1, len(members))
            points = np.c_[np.cos(angles), np.sin(angles)] * (len(members) > 1)
        else:
            block = affinity[members][:, members]
            degree = np.asarray(block.sum(axis=1)).ravel()
            scale = sparse.diags(1 / np.sqrt(np.maximum(degree, 1e-15)))
            values, vectors = eigsh(scale @ block @ scale, k=3, which='LA',
                                   v0=np.linspace(.1, 1., len(members)), tol=1e-7, maxiter=10000)
            order = np.argsort(values)[::-1]
            points = vectors[:, order[1:3]] / np.sqrt(np.maximum(degree[:, None], 1e-15))
            points -= points.mean(axis=0)
            for axis in range(2):
                if points[np.argmax(np.abs(points[:, axis])), axis] < 0:
                    points[:, axis] *= -1
            points /= max(float(np.max(np.abs(points))), 1e-15)
        positions[ids[members]] = points + np.array([slot % columns, slot // columns]) * 3
    return {'intrinsic_layout': positions, 'layout_active_ids': ids, 'layout_component': component,
            'display_edge_source': source, 'display_edge_target': target, 'display_edge_action': action,
            'display_edge_probability': probability}
