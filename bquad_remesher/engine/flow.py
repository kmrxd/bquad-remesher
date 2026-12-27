# SPDX-License-Identifier: GPL-3.0-or-later
"""Quads that follow the curvature of a closed, smooth surface.

A smooth cross field is fitted to the principal curvature of the preprocessed
mesh, and the native flow library turns it into quads. It runs as a process of
its own, so that a crash in it only means the patch method is used instead.

Usage: python flow.py MESH FIELD OUTPUT TARGET SCALE ROUNDS SIZE
SIZE is the add-on's size map, or empty for quads of one size.
"""
import ctypes
import math
import os
import platform
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ALIGNMENT = 0.3     # pull of the curvature directions against smoothness
RADIUS = 3.0        # curvature is averaged over about this many quads
CONFIDENT = 0.1     # difference of curvature, per quad, that counts fully
BEND = 0.25         # turning within a quad before quads get smaller
DENSEST = 2.5       # smallest quad edge is 1 / DENSEST of the usual one
TOLERANCE = 0.1
# A closed loop of quads goes around every hollow. All lengths in quads.
REACH = 3.0         # how far to look for surface that encloses a point
# This enclosed counts as inside a hollow. Outlines drawn deeper fold the surface
# less often; the shallower level is tried if none of those is usable.
ENCLOSED = (0.08, 0.04)
SMOOTHING = 6       # passes over the enclosure values before the outline
LOOP = 8.0          # shortest outline that gets a loop
NEAR = 2.0          # quads are smaller this close to a loop
NEARBY_DENSITY = 1.3


def library_name():
    system = platform.system()
    if system == "Windows":
        return "lib_flow.dll"
    return "liblib_flow." + ("dylib" if system == "Darwin" else "so")


def read(path):
    points, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                points.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([int(part.split("/")[0]) - 1
                              for part in line.split()[1:]])
    return np.array(points, float), faces


def closed_surface(faces):
    """True for one closed, consistently wound triangle surface."""
    directed = set()
    for face in faces:
        if len(face) != 3:
            return False
        for i in range(3):
            edge = face[i], face[(i + 1) % 3]
            if edge in directed or edge[0] == edge[1]:
                return False
            directed.add(edge)
    if any((b, a) not in directed for a, b in directed):
        return False
    near = {}
    for a, b in directed:
        near.setdefault(a, []).append(b)
    start = next(iter(near), None)
    seen, stack = {start}, [start]
    while stack:
        for other in near.get(stack.pop(), ()):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return bool(directed) and len(seen) == len(near)


class Surface:
    def __init__(self, points, faces):
        self.faces = F = np.array(faces)
        corners = points[F]
        normal = np.cross(corners[:, 1] - corners[:, 0],
                          corners[:, 2] - corners[:, 0])
        length = np.maximum(np.linalg.norm(normal, axis=1), 1e-30)
        self.normal = normal / length[:, None]
        self.area = np.maximum(length / 2, 1e-30)
        x = corners[:, 1] - corners[:, 0]
        self.x = x / np.maximum(np.linalg.norm(x, axis=1), 1e-30)[:, None]
        self.y = np.cross(self.normal, self.x)

        sides = {}
        for f, face in enumerate(faces):
            for i in range(3):
                a, b = face[i], face[(i + 1) % 3]
                sides.setdefault((min(a, b), max(a, b)), []).append((f, a, b))
        pairs = list(sides.values())
        self.i = I = np.array([p[0][0] for p in pairs])
        self.j = J = np.array([p[1][0] for p in pairs])
        edge = np.array([points[p[0][2]] - points[p[0][1]] for p in pairs])
        self.length = np.maximum(np.linalg.norm(edge, axis=1), 1e-30)
        self.edge = edge / self.length[:, None]
        centre = corners.mean(1)
        self.weight = self.length / np.maximum(
            np.linalg.norm(centre[I] - centre[J], axis=1), 1e-12)
        self.angle = np.arctan2(
            (np.cross(self.normal[I], self.normal[J]) * self.edge).sum(1),
            (self.normal[I] * self.normal[J]).sum(1))

    def spread(self, values, times):
        """Average face values with the neighbouring faces, by area."""
        area = self.area.reshape((-1,) + (1,) * (values.ndim - 1))
        for _ in range(times):
            total = values * area
            share = area.copy()
            for a, b in ((self.i, self.j), (self.j, self.i)):
                np.add.at(total, a, values[b] * area[b])
                np.add.at(share, a, area[b])
            values = total / share
        return values


def stretch_at(surface, points, path):
    """The size map's value on each face: above 1 means smaller quads."""
    table = np.loadtxt(path, ndmin=2)
    centres = points[surface.faces].mean(1)
    squared = (table[:, :3] ** 2).sum(1)
    out = np.empty(len(centres))
    step = max(2_000_000 // len(table), 1)
    for start in range(0, len(centres), step):
        block = centres[start:start + step]
        nearest = (squared - 2.0 * block @ table[:, :3].T).argmin(1)
        out[start:start + step] = table[nearest, 3]
    return out


def library():
    loaded = ctypes.CDLL(os.path.join(HERE, library_name()))
    loaded.flow_quads.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                                  ctypes.c_double, ctypes.c_int,
                                  ctypes.c_char_p]
    loaded.flow_quads.restype = ctypes.c_int
    loaded.flow_occlusion.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
    loaded.flow_occlusion.restype = ctypes.c_int
    return loaded


def enclosure(points, faces, reach):
    """How deep in a hollow each vertex sits, smoothed."""
    V = np.ascontiguousarray(points, np.float64)
    F = np.ascontiguousarray(faces, np.int32)
    value = np.zeros(len(V))
    if library().flow_occlusion(V.ctypes.data, len(V), F.ctypes.data, len(F),
                                reach, 64, value.ctypes.data):
        return np.zeros(len(V))
    a, b = F.ravel(), F[:, [1, 2, 0]].ravel()
    degree = np.maximum(np.bincount(a, minlength=len(V)), 1)
    for _ in range(SMOOTHING):
        around = np.bincount(a, value[b], minlength=len(V)) / degree
        value = (value + around) / 2
    return value


def cut(points, faces, value):
    """Split triangles along the line where value is zero.

    Returns the new points and faces and the line, as a list of
    (edge, [(face, side), (face, side)]).
    """
    points = list(points)
    value = [float(v) for v in value]
    edges = {(min(f[i], f[i - 2]), max(f[i], f[i - 2]))
             for f in faces for i in range(3)}
    # Vertices very close to the line move onto it, to avoid slivers.
    snap = {}
    for a, b in edges:
        if value[a] * value[b] < 0:
            t = value[a] / (value[a] - value[b])
            v, other, t = (a, b, t) if t < 0.5 else (b, a, 1 - t)
            if t < 0.3 and (v not in snap or t < snap[v][0]):
                snap[v] = t, other
    moved = {v: points[v] + (points[u] - points[v]) * t
             for v, (t, u) in snap.items()}
    for v, point in moved.items():
        points[v] = point
        value[v] = 0.0

    middles = {}

    def split(a, b):
        key = min(a, b), max(a, b)
        if key not in middles:
            a, b = key
            t = value[a] / (value[a] - value[b])
            middles[key] = len(points)
            points.append(points[a] + (points[b] - points[a]) * t)
            value.append(0.0)
        return middles[key]

    out = []
    for face in faces:
        polygon = []
        for i in range(3):
            a, b = face[i], face[(i + 1) % 3]
            polygon.append(a)
            if value[a] * value[b] < 0:
                polygon.append(split(a, b))
        zero = [i for i, p in enumerate(polygon) if value[p] == 0]
        if len(polygon) == 3:
            out.append(list(polygon))
        elif len(zero) == 2:
            i, j = zero
            for part in (polygon[i:j + 1], polygon[j:] + polygon[:i + 1]):
                if len(part) == 3:
                    out.append(part)
                elif len(part) == 4:
                    out.append([part[0], part[1], part[2]])
                    out.append([part[0], part[2], part[3]])
        else:
            out.extend([polygon[0], polygon[i], polygon[i + 1]]
                       for i in range(1, len(polygon) - 1))

    inside = [max(value[i] for i in f) > 0 and min(value[i] for i in f) >= 0
              for f in out]
    sides = {}
    for k, face in enumerate(out):
        for i in range(3):
            a, b = face[i], face[(i + 1) % 3]
            sides.setdefault((min(a, b), max(a, b)), []).append((k, i))
    line = [(edge, s) for edge, s in sides.items()
            if len(s) == 2 and inside[s[0][0]] != inside[s[1][0]]
            and value[edge[0]] == 0 and value[edge[1]] == 0]
    return np.array(points), out, line


def closed_loops(points, line, shortest):
    """Only the parts of the line that are simple loops and long enough."""
    near = {}
    for (a, b), _ in line:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    seen, keep = set(), set()
    for start in near:
        if start in seen:
            continue
        seen.add(start)
        chain = [start]
        for v in chain:
            for other in near[v]:
                if other not in seen:
                    seen.add(other)
                    chain.append(other)
        length = sum(np.linalg.norm(points[a] - points[b])
                     for a in chain for b in near[a]) / 2
        if length > shortest and all(len(near[v]) == 2 for v in chain):
            keep.update(chain)
    return [(edge, s) for edge, s in line if edge[0] in keep]


def outline_hollows(points, faces, value, width):
    """The mesh cut along the outlines of its hollows, and those outlines."""
    if not (value > 0).any():
        return None
    points, faces, line = cut(points, faces, value)
    line = closed_loops(points, line, LOOP * width)
    if not line or not closed_surface(faces):
        return None
    return points, faces, line


def separate(line):
    """The parts of the line, one list per loop."""
    parent = {}

    def root(v):
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for (a, b), _ in line:
        parent[root(a)] = root(b)
    loops = {}
    for part in line:
        loops.setdefault(root(part[0][0]), []).append(part)
    return list(loops.values())


def away_from_folds(loops, path, points, faces, width):
    """The loops without the nearest one to each folded face."""
    try:
        with open(path, encoding="ascii") as handle:
            folded = [int(text) for text in handle.read().split()]
    except OSError:
        return []
    if not folded:
        return []
    vertices = [points[sorted({v for edge, _ in loop for v in edge})]
                for loop in loops]
    drop = set()
    for centre in points[np.array(faces)[folded]].mean(1):
        distance = [np.linalg.norm(v - centre, axis=1).min() for v in vertices]
        nearest = int(np.argmin(distance))
        if distance[nearest] < REACH * width:
            drop.add(nearest)
    return [loop for k, loop in enumerate(loops) if k not in drop]


def along(points, faces, line, width):
    """Directions held on and near the lines, and which faces are near."""
    a = points[[edge[0] for edge, _ in line]]
    ab = points[[edge[1] for edge, _ in line]] - a
    squared = np.maximum((ab ** 2).sum(1), 1e-30)
    fixed = {}
    for k, (_, sides) in enumerate(line):
        for f, _ in sides:
            fixed[f] = ab[k] / math.sqrt(squared[k])
    near = np.zeros(len(faces), bool)
    for f, centre in enumerate(points[np.array(faces)].mean(1)):
        t = np.clip(((centre - a) * ab).sum(1) / squared, 0, 1)
        distance = np.linalg.norm(a + ab * t[:, None] - centre, axis=1)
        k = distance.argmin()
        if distance[k] < NEAR * width:
            near[f] = True
            fixed.setdefault(f, ab[k] / math.sqrt(squared[k]))
    return fixed, near


def field(surface, width, stretch=None, fixed=None):
    """One direction per face; its length is the wanted density there."""
    n = len(surface.faces)
    I, J, x, y = surface.i, surface.j, surface.x, surface.y

    # Curvature from the angles between faces, averaged over a neighbourhood.
    edge = surface.edge
    part = (surface.angle * surface.length)[:, None, None] \
        * edge[:, :, None] * edge[:, None, :] / 2
    tensor = np.zeros((n, 3, 3))
    np.add.at(tensor, I, part)
    np.add.at(tensor, J, part)
    tensor /= surface.area[:, None, None]
    times = (RADIUS * width / surface.length.mean()) ** 2
    tensor = surface.spread(tensor, int(min(max(times, 2), 120)))
    frame = np.stack([x, y], 1)
    value, vector = np.linalg.eigh(frame @ tensor @ frame.transpose(0, 2, 1))
    largest = np.argmax(np.abs(value), axis=1)
    direction = vector[np.arange(n), :, largest]
    wanted = np.exp(4j * np.arctan2(direction[:, 1], direction[:, 0]))
    confidence = np.minimum(
        np.abs(value[:, 1] - value[:, 0]) * width / CONFIDENT, 1.0) ** 2

    # A smooth 4-fold field, softly pulled towards those directions.
    carry = np.exp(4j * (np.arctan2((edge * y[I]).sum(1), (edge * x[I]).sum(1))
                         - np.arctan2((edge * y[J]).sum(1),
                                      (edge * x[J]).sum(1))))
    weight = surface.weight
    pull = (ALIGNMENT * confidence + 1e-6) * surface.area / width ** 2
    diagonal = pull.copy()
    np.add.at(diagonal, I, weight)
    np.add.at(diagonal, J, weight)

    def apply(u):
        out = pull * u
        gap = weight * (u[I] - carry * u[J])
        np.add.at(out, I, gap)
        np.add.at(out, J, -np.conj(carry) * gap)
        return out

    # Faces on or beside a loop around a hollow run along it.
    for f, d in (fixed or {}).items():
        wanted[f] = np.exp(4j * np.arctan2(d @ y[f], d @ x[f]))
        confidence[f] = 1.0
        held = 100.0 * surface.area[f] / width ** 2
        diagonal[f] += held - pull[f]
        pull[f] = held
    goal = pull * wanted
    u = wanted * confidence
    rest = goal - apply(u)
    z = rest / diagonal
    step = z.copy()
    old = np.vdot(rest, z)
    limit = 1e-7 * np.linalg.norm(goal)
    for _ in range(3000):
        if np.linalg.norm(rest) <= limit or old == 0:
            break
        image = apply(step)
        along = old / np.vdot(step, image)
        u += along * step
        rest -= along * image
        z = rest / diagonal
        new = np.vdot(rest, z)
        step = z + new / old * step
        old = new
    theta = np.angle(u) / 4
    result = np.cos(theta)[:, None] * x + np.sin(theta)[:, None] * y

    if stretch is None:
        return result

    # Smaller quads where the surface turns within one quad, and wherever the
    # size map asks for them; larger only where the size map says so.
    bend = np.zeros(n)
    np.add.at(bend, I, np.abs(surface.angle) * surface.length / 2)
    np.add.at(bend, J, np.abs(surface.angle) * surface.length / 2)
    bend = surface.spread(bend / surface.area, 8)
    density = np.clip(bend * width / BEND, 1.0, DENSEST)
    density = np.exp(surface.spread(np.log(density), 40))
    density = np.where(stretch < 1, density * stretch,
                       np.maximum(density, stretch))
    return result * surface.spread(density ** 1.25, 1)[:, None]


def gaps(path):
    """How many edges of the quad mesh are not shared by exactly two faces."""
    directed = []
    for face in read(path)[1]:
        directed.extend((face[i - 1], face[i]) for i in range(len(face)))
    found = set(directed)
    return len(directed) - len(found) \
        + sum((b, a) not in found for a, b in found)


def quads(mesh, field_path, output, directions, rim, target, scale, rounds,
          width):
    """Run the native library until the quad count is close to the target."""
    with open(field_path, "w", encoding="ascii") as handle:
        handle.write(f"{len(directions)}\n4\n")
        for d in directions:
            handle.write("%.6f %.6f %.6f\n" % tuple(d))
    with open(field_path + ".rim", "w", encoding="ascii") as handle:
        for face, side in rim:
            handle.write(f"{face} {side}\n")

    flow_quads = library().flow_quads
    edge = 0.7 * scale * width
    best = None
    part = output + ".part"
    # Loops can leave a gap at one size and none at a slightly different one.
    for attempt in range(1, 4 if rim else 5):
        count = flow_quads(os.fsencode(mesh), os.fsencode(field_path),
                           edge, rounds, os.fsencode(part))
        print(f"flow pass {attempt}: edge {edge:.4f} gives {count}", flush=True)
        if count <= 0:
            break
        error = abs(count - target) / target
        open_edges = gaps(part) if rim else 0
        if open_edges:
            print(f"flow: {open_edges} open edges", flush=True)
        elif best is None or error < best:
            best = error
            os.replace(part, output)
        if error <= TOLERANCE and not open_edges:
            break
        edge *= math.sqrt(count / target)
        if open_edges:
            edge *= 1.03
    # Far from the target means the parametrisation broke down.
    return best is not None and best <= 0.35


def with_loops(outlined, field_path, output, target, scale, rounds, width,
               size):
    """Remesh with loops along the outlines. False if none of them works."""
    cut_points, cut_faces, line = outlined
    surface = Surface(cut_points, cut_faces)
    stretch = stretch_at(surface, cut_points, size) if size \
        else np.ones(len(cut_faces))
    cut_mesh = field_path + ".obj"
    with open(cut_mesh, "w", encoding="ascii") as handle:
        for p in cut_points:
            handle.write("v %.9g %.9g %.9g\n" % tuple(p))
        for face in cut_faces:
            handle.write("f %d %d %d\n" % tuple(i + 1 for i in face))
    loops = separate(line)
    for _ in range(3):
        line = [part for loop in loops for part in loop]
        print(f"flow: {len(loops)} loops around hollows, {len(line)} edges",
              flush=True)
        # Only the size map and the loops themselves change the quad size
        # here: smaller quads at every bend as well stretches them.
        fixed, near = along(cut_points, cut_faces, line, width)
        density = np.where(near, np.maximum(stretch, NEARBY_DENSITY),
                           stretch)
        directions = field(surface, width, None, fixed) \
            * surface.spread(density ** 1.25, 8)[:, None]
        if quads(cut_mesh, field_path, output, directions,
                 [sides[0] for _, sides in line],
                 target, scale, rounds, width):
            return True
        # Leave out the loops next to the folds and try the others.
        kept = away_from_folds(loops, field_path + ".folded", cut_points,
                               cut_faces, width)
        if not kept or len(kept) == len(loops):
            break
        loops = kept
    return False


def main(mesh, field_path, output, target, scale, rounds, size):
    points, faces = read(mesh)
    if not closed_surface(faces):
        print("flow: not one closed surface", flush=True)
        return 2
    width = math.sqrt(Surface(points, faces).area.sum() / target)

    # First with a loop around every hollow; without, if that breaks down.
    value = enclosure(points, faces, REACH * width)
    for level in ENCLOSED:
        outlined = outline_hollows(points, faces, value - level, width)
        if not outlined:
            continue
        if with_loops(outlined, field_path, output, target, scale, rounds,
                      width, size):
            return 0
        print("flow: loops not usable, going on without them", flush=True)

    surface = Surface(points, faces)
    stretch = stretch_at(surface, points, size) if size else None
    done = quads(mesh, field_path, output, field(surface, width, stretch), [],
                 target, scale, rounds, width)
    return 0 if done else 3


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(args[0], args[1], args[2], int(args[3]), float(args[4]),
                  int(args[5]), args[6]))
