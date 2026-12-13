# SPDX-License-Identifier: GPL-3.0-or-later
"""Vary quad size across the surface without changing QuadWild.

QuadWild first traces a patch layout, then picks how many quads go on each patch
side from the side's length. Stretching the traced mesh where smaller quads are
wanted makes those sides longer, so they get more quads. The connectivity is
unchanged, so every point of the result can be carried back to the true surface.

Runs in the worker process: numpy only, no bpy.
"""
import numpy as np

ITERATIONS = 200
CANDIDATES = 24
CHUNK = 2_000_000  # distances per block, to bound memory


def _nearest(points, targets, count=1):
    """Indices of the nearest targets for each point, in blocks."""
    step = max(CHUNK // len(targets), 1)
    out = []
    squared = (targets ** 2).sum(1)
    count = min(count, len(targets))
    for start in range(0, len(points), step):
        block = points[start:start + step]
        distance = squared - 2.0 * block @ targets.T
        if count == 1:
            out.append(distance.argmin(1)[:, None])
        else:
            out.append(np.argpartition(distance, count - 1, axis=1)[:, :count])
    return np.concatenate(out)


class Warp:
    def __init__(self, traced_obj, size_file):
        with open(traced_obj, encoding="utf-8", errors="replace") as handle:
            self.lines = handle.read().split("\n")
        self.rows = [i for i, line in enumerate(self.lines) if line.startswith("v ")]
        self.rest = np.array([self.lines[i].split()[1:4] for i in self.rows], float)
        self.faces = np.array(
            [[int(t.split("/")[0]) - 1 for t in line.split()[1:4]]
             for line in self.lines if line.startswith("f ")])

        samples = np.loadtxt(size_file, ndmin=2)  # x y z stretch
        stretch = samples[_nearest(self.rest, samples[:, :3])[:, 0], 3]
        self.warped = self._solve(stretch)

        out = list(self.lines)
        for row, point in zip(self.rows, self.warped):
            out[row] = "v %.7f %.7f %.7f" % tuple(point)
        with open(traced_obj, "w", encoding="utf-8") as handle:
            handle.write("\n".join(out))

    def _solve(self, stretch):
        """Move points until each edge is about `stretch` times its length."""
        faces = self.faces
        edges = np.unique(np.sort(np.concatenate(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        first, second = edges[:, 0], edges[:, 1]
        target = (np.linalg.norm(self.rest[first] - self.rest[second], axis=1)
                  * (stretch[first] + stretch[second]) / 2)
        degree = np.maximum(np.bincount(edges.ravel(), minlength=len(self.rest)), 1)
        # Starting inflated makes stretched areas bulge rather than crumple.
        centre = self.rest.mean(0)
        points = centre + (self.rest - centre) * stretch[:, None]
        for _ in range(ITERATIONS):
            delta = points[second] - points[first]
            length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
            fix = delta * ((length - target) / length * 0.5)[:, None]
            move = np.zeros_like(points)
            np.add.at(move, first, fix)
            np.add.at(move, second, -fix)
            points += 1.5 * move / degree[:, None]
        return points

    def restore(self, quad_obj):
        """Carry the quad mesh from the stretched surface back to the true one."""
        with open(quad_obj, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
        rows = [i for i, line in enumerate(lines) if line.startswith("v ")]
        points = np.array([lines[i].split()[1:4] for i in rows], float)

        a, b, c = (self.warped[self.faces[:, k]] for k in range(3))
        near = _nearest(points, (a + b + c) / 3, CANDIDATES)
        ta, ab, ac = a[near], (b - a)[near], (c - a)[near]
        ap = points[:, None, :] - ta
        d00, d01, d11 = (ab * ab).sum(2), (ab * ac).sum(2), (ac * ac).sum(2)
        d20, d21 = (ap * ab).sum(2), (ap * ac).sum(2)
        denom = np.maximum(d00 * d11 - d01 * d01, 1e-20)
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        bary = np.clip(np.stack([1 - v - w, v, w], axis=2), 0, 1)
        bary /= np.maximum(bary.sum(2, keepdims=True), 1e-12)
        closest = ta + ab * bary[:, :, 1:2] + ac * bary[:, :, 2:3]
        best = ((closest - points[:, None, :]) ** 2).sum(2).argmin(1)
        row = np.arange(len(points))
        triangles = near[row, best]
        weights = bary[row, best]
        true = sum(self.rest[self.faces[triangles, k]] * weights[:, k:k + 1]
                   for k in range(3))
        for i, point in zip(rows, true):
            lines[i] = "v %.7f %.7f %.7f" % tuple(point)
        with open(quad_obj, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
