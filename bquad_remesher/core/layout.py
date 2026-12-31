"""Step 2, second half: cut the surface into patches.

A path leaves every singular point along each of its rows. All paths grow
together, and each stops where it runs into another path or one of the lines
from step 1. What they enclose are the patches.
"""

import numpy as np


class Walls:
    """Path pieces filed by the triangle they run through."""

    def __init__(self, surface):
        self.surface = surface
        self.by_face = {}

    def add(self, face, a, b, owner):
        self.by_face.setdefault(face, []).append((a, b, owner))

    def hit(self, face, a, b, owner):
        """The first place where a to b crosses a wall of this face."""
        s = self.surface
        x, y = s.x[face], s.y[face]
        best = None
        step = np.array([(b - a) @ x, (b - a) @ y])
        for c, d, other in self.by_face.get(face, ()):
            if other == owner:
                continue
            wall = np.array([(d - c) @ x, (d - c) @ y])
            gap = np.array([(c - a) @ x, (c - a) @ y])
            cross = step[0] * wall[1] - step[1] * wall[0]
            # running alongside is not running into
            if abs(cross) < 0.5 * np.linalg.norm(step) * np.linalg.norm(wall):
                continue
            t = (gap[0] * wall[1] - gap[1] * wall[0]) / cross
            u = (gap[0] * step[1] - gap[1] * step[0]) / cross
            if 1e-6 < t <= 1 + 1e-6 and -0.05 <= u <= 1.05 \
                    and (best is None or t < best[0]):
                best = t, other
        if best is None:
            return None
        return a + (b - a) * best[0], best[1]


def _advance(surface, theta, face, point, way, inside):
    """One triangle further. Returns (exit point, heading, side) or None."""
    angle = theta[face] + np.arange(4) * np.pi / 2
    options = (np.cos(angle)[:, None] * surface.x[face]
               + np.sin(angle)[:, None] * surface.y[face])
    d = options[(options @ way).argmax()]
    corner = surface.points[surface.faces[face]]
    best = None
    for k in range(3):
        if k in inside:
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
        return None
    return point + d * best[0], d, best[1]


def _across(surface, face, k, point, d):
    """The heading carried over side k into the next triangle."""
    other = surface.neighbour[face, k]
    corner = surface.points[surface.faces[face]]
    a, b = corner[k], corner[(k + 1) % 3]
    axis = (b - a) / max(np.linalg.norm(b - a), 1e-30)
    inward = np.cross(surface.normal[other], axis)
    if inward @ (surface.centre[other] - point) < 0:
        inward = -inward
    leaving = np.cross(surface.normal[face], axis)
    if leaving @ (surface.centre[face] - point) > 0:
        leaving = -leaving
    return other, axis * (d @ axis) + inward * (d @ leaving)


def _starts(surface, theta, vertex, faces):
    """The rows leaving a vertex: (face, direction) for each."""
    out = []
    for face in faces:
        corners = list(surface.faces[face])
        k = corners.index(vertex)
        p = surface.points[vertex]
        first = surface.points[corners[(k + 1) % 3]] - p
        second = surface.points[corners[(k + 2) % 3]] - p
        frame = np.stack([first, second], axis=1)
        for turn in range(4):
            angle = theta[face] + turn * np.pi / 2
            d = np.cos(angle) * surface.x[face] + np.sin(angle) * surface.y[face]
            a, b = np.linalg.lstsq(frame, d, rcond=None)[0]
            if a >= 0 and b > 0:
                out.append((face, d, k))
    return out


def paths(surface, crosses, singular, lines, width):
    """Paths from the singular points (vertex indices).

    Returns [(points, reason it stopped)].
    """
    theta = np.angle(crosses) / 4
    walls = Walls(surface)
    cell = width
    grid = {}
    for f, key in enumerate(map(tuple, np.floor(surface.centre / cell).astype(int))):
        grid.setdefault(key, []).append(f)
    reach = 1.5 * np.sqrt(surface.area.mean())
    for line in lines:
        for a, b in zip(line, line[1:]):
            pieces = max(1, int(np.ceil(np.linalg.norm(b - a) / reach)))
            for i in range(pieces):
                c, d = a + (b - a) * i / pieces, a + (b - a) * (i + 1) / pieces
                middle = (c + d) / 2
                key = np.floor(middle / cell).astype(int)
                near = [f for offset in np.ndindex(3, 3, 3)
                        for f in grid.get(tuple(key + np.array(offset) - 1), ())]
                if not near:
                    continue
                near = np.array(near)
                close = near[np.linalg.norm(surface.centre[near] - middle,
                                            axis=1) < reach]
                for f in close:
                    walls.add(f, c, d, "line")

    around = {}
    for f, face in enumerate(surface.faces):
        for v in face:
            around.setdefault(int(v), []).append(f)
    heads = []
    for v in singular:
        for face, d, corner in _starts(surface, theta, v, around[int(v)]):
            # leaving a corner: only the side opposite can be crossed
            heads.append({"face": face, "point": surface.points[v], "way": d,
                          "skip": (corner, (corner + 2) % 3),
                          "path": [surface.points[v]], "length": 0.0,
                          "end": None, "from": int(v)})
    ends = {int(v): surface.points[v] for v in singular}
    active = list(range(len(heads)))
    limit = 60 * width
    while active:
        # the shortest path moves next, so that all grow together
        i = min(active, key=lambda k: heads[k]["length"])
        h = heads[i]
        face = h["face"]
        moved = _advance(surface, theta, face, h["point"], h["way"], h["skip"])
        if moved is None:
            h["end"] = "stuck"
            active.remove(i)
            continue
        point, d, side = moved
        hit = walls.hit(face, h["point"], point, i)
        near = next((v for v, p in ends.items() if v != h["from"]
                     and np.linalg.norm(p - point) < 0.35 * width), None)
        if hit:
            point = hit[0]
            h["end"] = "line" if hit[1] == "line" else "path"
        elif near is not None:
            point = ends[near]
            h["end"] = "point"
        walls.add(face, h["point"], point, i)
        h["length"] += np.linalg.norm(point - h["point"])
        h["path"].append(point)
        h["point"] = point
        if h["end"] is None:
            if surface.neighbour[face, side] < 0:
                h["end"] = "border"
            elif h["length"] > limit:
                h["end"] = "long"
            else:
                other, way = _across(surface, face, side, point, d)
                h["skip"] = (list(surface.neighbour[other]).index(face),)
                h["face"], h["way"] = other, way
        if h["end"] is not None:
            active.remove(i)
    return [(np.array(h["path"]), h["end"]) for h in heads]
