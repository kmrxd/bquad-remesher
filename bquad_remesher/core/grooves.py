"""Deep grooves, each as one unbroken line along its bottom."""

import heapq

import numpy as np

from . import features

NARROW = 0.25    # scale the folding is measured at, in quads
DEEP = 0.55      # folding within a quad that starts a groove
STILL = 0.25     # and that keeps one going
SHORTEST = 2.0   # shortest line, in quads
BESIDE = 0.9     # nothing else is traced this close to a line, in quads


def _cheapest(start, near, points, cost_of, allowed):
    came, cost, queue = {start: None}, {start: 0.0}, [(0.0, start)]
    length = {start: 0.0}
    while queue:
        here, v = heapq.heappop(queue)
        if here > cost[v]:
            continue
        for u in near[v]:
            if not allowed[u]:
                continue
            step = np.linalg.norm(points[u] - points[v])
            there = here + step * cost_of[u]
            if there < cost.get(u, np.inf):
                cost[u], came[u] = there, v
                length[u] = length[v] + step
                heapq.heappush(queue, (there, u))
    return came, length


def find(points, faces, quads):
    """Returns (line, turn) for each groove, longest first."""
    mesh = features.Mesh(points, faces)
    F = np.asarray(faces, int)
    P = mesh.points
    corner = P[F]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0],
                                   corner[:, 2] - corner[:, 0]), axis=1).sum() / 2
    width = np.sqrt(area / quads)
    strength, _ = features.curvature(mesh, NARROW * width)
    depth = -strength * width
    near = [set() for _ in P]
    for a, b, c in F.tolist():
        near[a] |= {b, c}
        near[b] |= {a, c}
        near[c] |= {a, b}
    open_ = depth > STILL
    # deeper is cheaper, so the path keeps to the bottom
    cost_of = 1.0 / np.clip(depth, STILL, 4.0) ** 3

    lines = []
    while True:
        seeds = np.flatnonzero(open_ & (depth > DEEP))
        if not len(seeds):
            break
        seed = int(seeds[depth[seeds].argmax()])
        # the two far ends of the groove through the seed
        _, length = _cheapest(seed, near, P, cost_of, open_)
        first = max(length, key=length.get)
        came, length = _cheapest(first, near, P, cost_of, open_)
        last = max(length, key=length.get)
        walk = [last]
        while came[walk[-1]] is not None:
            walk.append(came[walk[-1]])
        line = P[walk].copy()
        for _ in range(3):
            line[1:-1] = 0.5 * line[1:-1] + 0.25 * (line[:-2] + line[2:])
        total = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        if total >= SHORTEST * width:
            lines.append((line, float(np.median(depth[walk]))))
        # clear the ground beside it
        reach = (BESIDE * width) ** 2
        for v in walk + [seed]:
            open_[((P - P[v]) ** 2).sum(axis=1) < reach] = False
    return sorted(lines, key=lambda item: -len(item[0]))
