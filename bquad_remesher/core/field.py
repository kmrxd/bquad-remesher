"""Step 2, first half: which way the quad rows run everywhere.

One cross of four directions per triangle, as smooth as it can be while lying
along the lines found in step 1 and, more loosely, along the bends.
"""

import numpy as np

from . import features

ON_LINE = 200.0    # pull of a crease, edge or loop on the crosses beside it
ON_BEND = 0.1           # pull of the curvature, where there is one way to bend
REACH = 0.6        # quads from a line within which it holds the crosses


class Surface:
    def __init__(self, points, faces):
        self.points = np.asarray(points, float)
        self.faces = F = np.asarray(faces, int)
        corner = self.points[F]
        self.centre = corner.mean(axis=1)
        normal = np.cross(corner[:, 1] - corner[:, 0],
                          corner[:, 2] - corner[:, 0])
        length = np.maximum(np.linalg.norm(normal, axis=1), 1e-30)
        self.normal = normal / length[:, None]
        self.area = length / 2
        x = corner[:, 1] - corner[:, 0]
        self.x = x / np.maximum(np.linalg.norm(x, axis=1), 1e-30)[:, None]
        self.y = np.cross(self.normal, self.x)

        # the neighbour across each side, and the sides shared by two faces
        sides = np.stack([F, F[:, [1, 2, 0]]], axis=2).reshape(-1, 2)
        key = np.sort(sides, axis=1)
        order = np.lexsort(key.T)
        twin = np.flatnonzero((key[order][1:] == key[order][:-1]).all(axis=1))
        first, second = order[twin], order[twin + 1]
        self.neighbour = np.full(F.size, -1)
        self.neighbour[first] = second // 3
        self.neighbour[second] = first // 3
        self.neighbour = self.neighbour.reshape(-1, 3)
        self.i, self.j = first // 3, second // 3
        self.ends = sides[first]
        edge = self.points[self.ends[:, 1]] - self.points[self.ends[:, 0]]
        angle_i = self.angle(self.i, edge)
        angle_j = self.angle(self.j, edge)
        # a cross u on face i carries over to face j as turn * u
        self.turn = np.exp(4j * (angle_j - angle_i))
        self.weight = np.linalg.norm(edge, axis=1) / np.maximum(
            np.linalg.norm(self.centre[self.i] - self.centre[self.j], axis=1),
            1e-12)

    def angle(self, faces, vectors):
        return np.arctan2((vectors * self.y[faces]).sum(axis=1),
                          (vectors * self.x[faces]).sum(axis=1))


def solve(surface, lines, width):
    """The crosses, one complex number e^(4i angle) per face.

    lines is a list of point arrays on the surface.
    """
    n = len(surface.faces)
    pull = np.zeros(n)
    wanted = np.zeros(n, complex)

    mesh = features.Mesh(surface.points, surface.faces)
    strength, across = features.curvature(mesh, width)
    for corner in range(3):
        v = surface.faces[:, corner]
        way = surface.angle(np.arange(n), across[v])
        sure = np.clip(np.abs(strength[v]) * width / features.STRONG, 0, 1)
        wanted += sure * np.exp(4j * way) / 3
    share = surface.area / width ** 2
    pull = ON_BEND * share * np.abs(wanted)
    wanted = wanted / np.maximum(np.abs(wanted), 1e-30)

    cell = REACH * width
    grid = {}
    for f, key in enumerate(map(tuple, np.floor(surface.centre / cell).astype(int))):
        grid.setdefault(key, []).append(f)
    best = np.full(n, np.inf)
    for line in lines:
        for a, b in zip(line, line[1:]):
            step = b - a
            squared = max(step @ step, 1e-30)
            low = np.floor((np.minimum(a, b) - cell) / cell).astype(int)
            high = np.floor((np.maximum(a, b) + cell) / cell).astype(int)
            near = [f for offset in np.ndindex(*(high - low + 1))
                    for f in grid.get(tuple(low + offset), ())]
            if not near:
                continue
            near = np.array(near)
            t = np.clip((surface.centre[near] - a) @ step / squared, 0, 1)
            distance = np.linalg.norm(a + step * t[:, None]
                                      - surface.centre[near], axis=1)
            closer = (distance < cell) & (distance < best[near])
            near, distance = near[closer], distance[closer]
            best[near] = distance
            way = surface.angle(near, np.broadcast_to(step, (len(near), 3)))
            wanted[near] = np.exp(4j * way)
            pull[near] = ON_LINE * share[near]

    pull = pull + 1e-8
    i, j, turn, weight = surface.i, surface.j, surface.turn, surface.weight
    diagonal = pull + np.bincount(i, weight, n) + np.bincount(j, weight, n)

    def add(at, values):
        return np.bincount(at, values.real, n) + 1j * np.bincount(at, values.imag, n)

    def apply(u):
        gap = weight * (u[j] - turn * u[i])
        return pull * u + add(j, gap) - add(i, np.conj(turn) * gap)

    u = wanted.copy()
    rest = pull * wanted - apply(u)
    z = rest / diagonal
    step = z.copy()
    old = np.vdot(rest, z).real
    limit = 1e-6 * np.linalg.norm(pull * wanted)
    for _ in range(4000):
        if np.linalg.norm(rest) <= limit or old == 0:
            break
        image = apply(step)
        along = old / np.vdot(step, image).real
        u += along * step
        rest -= along * image
        z = rest / diagonal
        new = np.vdot(rest, z).real
        step = z + new / old * step
        old = new
    return u / np.maximum(np.abs(u), 1e-30)


def singularities(surface, crosses):
    """Points where other than four rows meet: (vertex indices, neighbours)."""
    n = len(surface.points)
    jump = np.angle(crosses[surface.j]
                    / (surface.turn * crosses[surface.i])) / 4
    a, b = surface.ends.T
    total = np.bincount(a, jump, n) - np.bincount(b, jump, n)
    defect = np.full(n, 2 * np.pi)
    corner = surface.points[surface.faces]
    for k in range(3):
        u = corner[:, (k + 1) % 3] - corner[:, k]
        v = corner[:, (k + 2) % 3] - corner[:, k]
        angle = np.arccos(np.clip((u * v).sum(axis=1) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30), -1, 1))
        defect -= np.bincount(surface.faces[:, k], angle, n)
    index = np.round((defect - total) / (np.pi / 2)).astype(int)
    border = np.zeros(n, bool)
    for k in range(3):
        open_side = surface.neighbour[:, k] < 0
        border[surface.faces[open_side, k]] = True
        border[surface.faces[open_side, (k + 1) % 3]] = True
    found = np.flatnonzero((index != 0) & ~border)
    return found, 4 - index[found]


def streamlines(surface, crosses, apart, seed=1):
    """Evenly spaced lines along the crosses, to show how rows would run."""
    theta = np.angle(crosses) / 4
    grid = {}

    def taken(point, way, near):
        key = np.floor(point / apart).astype(int)
        for offset in np.ndindex(3, 3, 3):
            for other, direction in grid.get(tuple(key + np.array(offset) - 1), ()):
                if abs(direction @ way) > 0.7 \
                        and np.linalg.norm(other - point) < near:
                    return True
        return False

    def pick(face, way):
        angle = theta[face] + np.arange(4) * np.pi / 2
        options = (np.cos(angle)[:, None] * surface.x[face]
                   + np.sin(angle)[:, None] * surface.y[face])
        return options[(options @ way).argmax()]

    def follow(face, point, way):
        out, travelled, came = [], 0.0, -1
        start, heading, total = point, way, 0.0
        for _ in range(2000):
            d = pick(face, way)
            corner = surface.points[surface.faces[face]]
            best = None
            for k in range(3):
                if surface.neighbour[face, k] == came and came >= 0:
                    continue
                a, b = corner[k], corner[(k + 1) % 3]
                outward = np.cross(b - a, surface.normal[face])
                speed = d @ outward
                if speed <= 1e-12:
                    continue
                t = max((a - point) @ outward / speed, 0.0)
                if best is None or t < best[0]:
                    best = t, k
            if best is None:
                break
            t, k = best
            point = point + d * t
            travelled += t
            total += t
            # come round to where it began
            if total > 2 * apart and d @ heading > 0.7 \
                    and np.linalg.norm(point - start) < 0.6 * apart:
                out.append((start, d))
                break
            if travelled > 0.4 * apart:
                if taken(point, d, 0.6 * apart):
                    break
                travelled = 0.0
            out.append((point, d))
            next_face = surface.neighbour[face, k]
            if next_face < 0:
                break
            # carry the heading over the fold
            a, b = corner[k], corner[(k + 1) % 3]
            axis = (b - a) / max(np.linalg.norm(b - a), 1e-30)
            inward = np.cross(surface.normal[next_face], axis)
            if inward @ (surface.centre[next_face] - point) < 0:
                inward = -inward
            leaving = np.cross(surface.normal[face], axis)
            if leaving @ (surface.centre[face] - point) > 0:
                leaving = -leaving
            way = axis * (d @ axis) + inward * (d @ leaving)
            came, face = face, next_face
        return out

    out = []
    for face in np.random.default_rng(seed).permutation(len(surface.faces)):
        for turn in (0, 1):
            angle = theta[face] + turn * np.pi / 2
            way = (np.cos(angle) * surface.x[face]
                   + np.sin(angle) * surface.y[face])
            start = surface.centre[face]
            if taken(start, way, apart):
                continue
            back = follow(face, start, -way)
            path = [(p, -d) for p, d in back[::-1]] + [(start, way)] \
                + follow(face, start, way)
            if len(path) < 3:
                continue
            curve = np.array([p for p, _ in path])
            if np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() < apart:
                continue
            for p, d in path:
                grid.setdefault(tuple(np.floor(p / apart).astype(int)),
                                []).append((p, d))
            out.append(curve)
    return out
