"""Move the finished points so the quads hug the original surface.

Only positions change, so the flow of the quads and the closedness of the mesh
stay as they were. First the points beside a groove go down to its bottom, then
all points are moved so the faces lie as close to the original as they can.
"""

import heapq

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

ROUNDS = 12
STEP = 0.6
ALONG = 0.15     # share of a move that may slide along the surface
EVEN = 0.2      # pull towards the middle of the neighbours, along the surface
SAMPLES = 120000


def _normals(points, quads):
    cross = np.cross(points[quads[:, 2]] - points[quads[:, 0]],
                     points[quads[:, 3]] - points[quads[:, 1]])
    total = np.zeros_like(points)
    for k in range(4):
        np.add.at(total, quads[:, k], cross)
    return total / np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]


def _face_normals(points, quads):
    cross = np.cross(points[quads[:, 2]] - points[quads[:, 0]],
                     points[quads[:, 3]] - points[quads[:, 1]])
    return cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-30)[:, None]


def _keep_unfolded(old, new, quads):
    """Undo the moves that would turn a face over."""
    for _ in range(4):
        turned = (_face_normals(old, quads) * _face_normals(new, quads)).sum(1) < 0.3
        if not turned.any():
            break
        back = np.unique(quads[turned])
        new[back] = old[back]
    return new


def onto_grooves(points, quads, lines):
    """Put one row of points, joined edge to edge, on each groove."""
    points = np.array(points, float)
    Q = np.asarray(quads, int)
    edge = np.median(np.linalg.norm(points[Q] - points[np.roll(Q, -1, 1)], axis=2))
    near = [set() for _ in points]
    for q in Q.tolist():
        for k in range(4):
            near[q[k]].add(q[k - 1])
            near[q[k - 1]].add(q[k])
    move = np.zeros(len(points), bool)
    goal = points.copy()
    for line in lines:
        lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
        at = np.concatenate([[0.0], np.cumsum(lengths)])
        wanted = np.linspace(0, at[-1], max(2, int(at[-1] / (0.2 * edge)) + 1))
        dense = np.stack([np.interp(wanted, at, line[:, k]) for k in range(3)], 1)
        off = {}

        def away(v):
            if v not in off:
                off[v] = np.sqrt(((dense - points[v]) ** 2).sum(1).min())
            return off[v]

        path = []
        for p in dense[::10]:
            v = int(((points - p) ** 2).sum(1).argmin())
            if away(v) > 0.7 * edge or (path and v == path[-1]):
                continue
            if not path:
                path = [v]
                continue
            came, cost, queue = {path[-1]: None}, {path[-1]: 0.0}, [(0.0, path[-1])]
            while queue:
                here, u = heapq.heappop(queue)
                if u == v:
                    break
                for w in near[u]:
                    if away(w) > 0.8 * edge:
                        continue
                    there = here + np.linalg.norm(points[w] - points[u]) \
                        * (1 + 6 * away(w) / edge)
                    if there < cost.get(w, np.inf):
                        cost[w], came[w] = there, u
                        heapq.heappush(queue, (there, w))
            if v not in came:
                continue
            walk = [v]
            while came[walk[-1]] is not None:
                walk.append(came[walk[-1]])
            for w in walk[::-1][1:]:
                if w in path:
                    del path[path.index(w) + 1:]
                else:
                    path.append(w)
        if len(path) < 3:
            continue
        row = np.array([dense[((dense - points[v]) ** 2).sum(1).argmin()]
                        for v in path])
        for _ in range(3):      # an even row, without the line's small kinks
            row[1:-1] = 0.5 * row[1:-1] + 0.25 * (row[:-2] + row[2:])
        for k, v in enumerate(path):
            if not move[v]:
                move[v] = True
                # the ends of a row go only part of the way
                part = min(1.0, (min(k, len(path) - 1 - k) + 1) / 3)
                goal[v] = points[v] + part * (row[k] - points[v])
    return _keep_unfolded(points, goal, Q), move


def fit(points, quads, surface, triangles, lines=()):
    """surface, triangles: the original mesh. lines: groove bottoms on it."""
    Q = np.asarray(quads, int)
    surface = np.asarray(surface, float)
    held = np.zeros(len(points), bool)
    points = np.array(points, float)
    if lines:
        points, held = onto_grooves(points, Q, lines)
    pick = np.random.default_rng(0).choice(
        len(surface), min(SAMPLES, len(surface)), replace=False)
    samples = surface[pick]
    triples = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    edges = np.unique(np.sort(Q[:, [0, 1, 1, 2, 2, 3, 3, 0]].reshape(-1, 2), axis=1),
                      axis=0)
    degree = np.maximum(np.bincount(edges.ravel(), minlength=len(points)), 1)
    corners = [Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))]
    for turn in range(ROUNDS):
        if turn >= ROUNDS // 2:
            held[:] = False     # let the rows settle with their neighbours
        tree = BVHTree.FromPolygons(points.tolist(), triples.tolist(),
                                    all_triangles=True)
        at = [Vector(p) for p in points]
        face = np.zeros(len(samples), int)
        share = np.zeros((len(samples), 3))
        gap = np.zeros((len(samples), 3))
        for i, p in enumerate(samples):
            hit, _, f, _ = tree.find_nearest(Vector(p))
            a, b, c = triples[f]
            share[i] = barycentric_transform(hit, at[a], at[b], at[c], *corners)
            face[i] = f
            gap[i] = p - np.array(hit)
        share = np.clip(share, 0, 1)
        total, weight = np.zeros_like(points), np.zeros(len(points))
        for k in range(3):
            v = triples[face, k]
            np.add.at(total, v, gap * share[:, k, None])
            np.add.at(weight, v, share[:, k])
        pull = total / np.maximum(weight, 1e-30)[:, None] * (weight > 0.5)[:, None]
        normal = _normals(points, Q)
        out = normal * (pull * normal).sum(1)[:, None]
        new = points + STEP * (out + ALONG * (pull - out))
        # keep the quads even, sliding only along the surface
        middle = np.zeros_like(points)
        np.add.at(middle, edges[:, 0], new[edges[:, 1]])
        np.add.at(middle, edges[:, 1], new[edges[:, 0]])
        slide = middle / degree[:, None] - new
        normal = _normals(new, Q)
        slide -= normal * (slide * normal).sum(1)[:, None]
        new += EVEN * slide
        new[held] = points[held]
        points = _keep_unfolded(points, new, Q)
    return points
