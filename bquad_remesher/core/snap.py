"""Lay the found lines onto mesh edges, so that quad edges can be locked to them."""

import heapq

import numpy as np

CLEAR = 0.7      # quads kept between two locked lines
SHORTEST = 1.5   # shortest piece worth locking, in quads


def _resample(line, step):
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    at = np.concatenate([[0.0], np.cumsum(lengths)])
    if at[-1] <= 0:
        return line[:1]
    wanted = np.linspace(0, at[-1], max(2, int(np.ceil(at[-1] / step)) + 1))
    return np.stack([np.interp(wanted, at, line[:, k]) for k in range(3)], axis=1)


def _clear_parts(line, taken, width):
    """The runs of the line that keep away from what is already locked."""
    if not len(taken):
        return [line]
    free = np.ones(len(line), bool)
    for start in range(0, len(line), 256):
        block = line[start:start + 256]
        gap = ((block[:, None] - taken[None]) ** 2).sum(axis=2).min(axis=1)
        free[start:start + 256] = gap > (CLEAR * width) ** 2
    parts, run = [], []
    for point, keep in zip(line, free):
        if keep:
            run.append(point)
        elif run:
            parts.append(np.array(run))
            run = []
    if run:
        parts.append(np.array(run))
    return parts


def snap(points, faces, lines, width, locked=()):
    """Choose mesh edges along each line and move their ends onto it.

    lines go most important first. locked lists edges that are already held.
    Returns the new points and the chosen edges as (a, b) pairs.
    """
    points = np.array(points, float)
    F = np.asarray(faces, int)
    near = [set() for _ in points]
    around = [[] for _ in points]
    for f, (a, b, c) in enumerate(F.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            near[u].add(v)
            near[v].add(u)
        for v in (a, b, c):
            around[v].append(f)

    def normal(face):
        a, b, c = points[F[face]]
        return np.cross(b - a, c - a)

    def shape(face):
        """1 for an even triangle, 0 for a flat one."""
        a, b, c = points[F[face]]
        sides = (b - a) @ (b - a) + (c - b) @ (c - b) + (a - c) @ (a - c)
        return 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a)) \
            / max(sides, 1e-30)

    used = {v for edge in locked for v in edge}
    edges = []
    for line in lines:
        dense = _resample(np.asarray(line, float), 0.25 * width)
        taken = points[sorted(used)] if used else np.zeros((0, 3))
        for part in _clear_parts(dense, taken, width):
            if np.linalg.norm(np.diff(part, axis=0), axis=1).sum() \
                    < SHORTEST * width:
                continue
            off = {}

            def away(v):
                if v not in off:
                    off[v] = np.sqrt(((part - points[v]) ** 2).sum(axis=1).min())
                return off[v]

            stops = []
            for p in _resample(part, width):
                v = int(((points - p) ** 2).sum(axis=1).argmin())
                if v not in stops and v not in used:
                    stops.append(v)
            path = stops[:1]
            for goal in stops[1:]:
                came, queue = {path[-1]: None}, [(0.0, path[-1])]
                cost = {path[-1]: 0.0}
                while queue:
                    here, v = heapq.heappop(queue)
                    if v == goal:
                        break
                    for u in near[v]:
                        if u in used or away(u) > 0.6 * width:
                            continue
                        step = np.linalg.norm(points[u] - points[v])
                        there = here + step * (1 + 8 * away(u) / width)
                        if there < cost.get(u, np.inf):
                            cost[u], came[u] = there, v
                            heapq.heappush(queue, (there, u))
                if goal not in came:
                    continue
                walk = [goal]
                while came[walk[-1]] is not None:
                    walk.append(came[walk[-1]])
                for v in walk[::-1][1:]:
                    if v in path:    # went back on itself
                        del path[path.index(v) + 1:]
                    else:
                        path.append(v)
            if len(path) < 3:
                continue
            for v in path:
                # onto the line, unless that would fold a triangle over
                target = part[((part - points[v]) ** 2).sum(axis=1).argmin()]
                before = [normal(f) for f in around[v]]
                sound = [min(shape(f), 0.3) for f in around[v]]
                old = points[v].copy()
                points[v] = target
                for f, was, good in zip(around[v], before, sound):
                    now = normal(f)
                    scale = np.linalg.norm(was) * np.linalg.norm(now)
                    if now @ was < 0.5 * scale \
                            or shape(f) < 0.7 * good:
                        points[v] = old
                        break
            used.update(path)
            edges += list(zip(path, path[1:]))
    return points, edges
