# SPDX-License-Identifier: GPL-3.0-or-later
"""Which of the marked edges the solver can be made to follow without holes.

The solver turns every locked edge into a straight grid line. A line that
zigzags over the triangles asks for a staircase smaller than one quad, which
folds the grid there and leaves a hole. Such edges are left unlocked.
"""

import collections
import itertools

import numpy as np


def _chains(ends, keep):
    """Kept edges grouped into lines, broken where lines meet."""
    at = collections.defaultdict(list)
    for i in np.flatnonzero(keep):
        for v in ends[i]:
            at[v].append(i)
    seen, found = set(), []
    for start in np.flatnonzero(keep):
        if start in seen:
            continue
        chain, stack = [start], [start]
        seen.add(start)
        while stack:
            for v in ends[stack.pop()]:
                if len(at[v]) != 2:
                    continue
                for j in at[v]:
                    if j not in seen:
                        seen.add(j)
                        chain.append(j)
                        stack.append(j)
        found.append(chain)
    return found


def choose(points, faces, rim, density, edge, straight=0.7, shortest=3.0):
    """True for each row of `rim` (face, side, hold) that should be locked.

    density is per face, edge the solver's edge length. straight is the
    cosine two joined edges need to count as one line, shortest the length of
    a line in quads below which it is dropped.
    """
    points, faces = np.asarray(points, float), np.asarray(faces)
    ends = [(int(faces[f, s]), int(faces[f, (s + 1) % 3])) for f, s, _ in rim]
    keep = np.ones(len(ends), bool)
    if not ends:
        return keep
    along = np.array([points[b] - points[a] for a, b in ends])
    length = np.linalg.norm(along, axis=1)
    along /= np.maximum(length, 1e-30)[:, None]
    cell = edge / np.asarray(density, float)[[row[0] for row in rim]]

    at = collections.defaultdict(list)
    for i, pair in enumerate(ends):
        for v in pair:
            at[v].append(i)
    for joined in at.values():
        for i, j in itertools.combinations(joined, 2):
            if keep[i] and abs(along[i] @ along[j]) < straight:
                keep[j] = False
    for chain in _chains(ends, keep):
        if length[chain].sum() < shortest * np.median(cell[chain]):
            keep[chain] = False
    return keep
