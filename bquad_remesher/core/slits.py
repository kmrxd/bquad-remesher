# SPDX-License-Identifier: GPL-3.0-or-later
"""The edge of a narrow opening, as one closed loop for a row of quads.

Its two ends are the far ends of the deepest part of the hollow. Each side is
the cheapest way from one end to the other over the sharpest part of the bend,
so it follows the edge even where that is too soft or too broad to be found as
a crease.
"""

import heapq

import numpy as np

from . import features

HOLLOW = 0.12     # enclosure of the deepest part of an opening
REACH = 1.2       # how far the edge may be, in radii of the loop around it
SHARP = 3         # how strongly a path keeps to the sharpest part of the bend
NEAR_END = 1.5    # quads around the two ends that both sides may use


def _largest(near, inside):
    left = set(np.flatnonzero(inside).tolist())
    best = []
    while left:
        group = [left.pop()]
        for v in group:
            for u in near[v]:
                if int(u) in left:
                    left.remove(int(u))
                    group.append(int(u))
        if len(group) > len(best):
            best = group
    return np.array(best, int)


def _path(mesh, start, end, allowed, cost_of):
    came, cost, queue = {start: None}, {start: 0.0}, [(0.0, start)]
    while queue:
        here, v = heapq.heappop(queue)
        if v == end:
            break
        if here > cost[v]:
            continue
        for u in mesh.near[v]:
            u = int(u)
            if not allowed[u]:
                continue
            there = here + np.linalg.norm(
                mesh.points[u] - mesh.points[v]) * cost_of[u]
            if there < cost.get(u, np.inf):
                cost[u], came[u] = there, v
                heapq.heappush(queue, (there, u))
    if end not in came:
        return None
    walk = [end]
    while came[walk[-1]] is not None:
        walk.append(came[walk[-1]])
    return mesh.points[walk[::-1]]


def _resample(line, step):
    at = np.concatenate([[0.0], np.cumsum(
        np.linalg.norm(np.diff(line, axis=0), axis=1))])
    to = np.linspace(0.0, at[-1], max(int(at[-1] / step), 2) + 1)
    return np.stack([np.interp(to, at, line[:, k]) for k in range(3)], axis=1)


def edges(points, faces, rings, hollow, width):
    """One closed line for each of the loops in rings that surrounds a slit.

    hollow is the enclosure of each point.
    """
    mesh = features.Mesh(points, faces)
    turn = features.curvature(mesh, 0.25 * width)[0] * width
    cost_of = 1.0 / np.clip(turn, 0.15, 4.0) ** SHARP
    found = []
    for ring in rings:
        centre = ring.mean(0)
        radius = np.linalg.norm(ring - centre, axis=1).mean()
        within = np.linalg.norm(mesh.points - centre, axis=1) < REACH * radius
        core = _largest(mesh.near, within & (hollow > HOLLOW))
        if len(core) < 10:
            continue
        deep = mesh.points[core]
        middle = deep.mean(0)
        axes = np.linalg.svd(deep - middle, full_matrices=False)[2]
        along = (deep - middle) @ axes[0]
        ends = []
        for tip in (deep[along.argmin()], deep[along.argmax()]):
            close = np.flatnonzero(
                np.linalg.norm(mesh.points - tip, axis=1) < width)
            if not len(close):
                break
            ends.append(int(close[turn[close].argmax()]))
        if len(ends) < 2:
            continue
        near_end = np.zeros(len(mesh.points), bool)
        for end in ends:
            near_end |= np.linalg.norm(
                mesh.points - mesh.points[end], axis=1) < NEAR_END * width
        across = (mesh.points - middle) @ axes[1]
        sides = [_path(mesh, ends[0], ends[1], near_end
                       | (within & (sign * across > -0.2 * width)), cost_of)
                 for sign in (1, -1)]
        if any(side is None for side in sides):
            continue
        loop = np.concatenate([sides[0], sides[1][::-1][1:]])
        loop = _resample(loop, 0.25 * width)[:-1]
        # take out the zig-zag of following triangle sides
        for _ in range(6):
            loop = (np.roll(loop, 1, 0) + 2 * loop + np.roll(loop, -1, 0)) / 4
        found.append(np.concatenate([loop, loop[:1]]))
    return found
