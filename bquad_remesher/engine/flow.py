# SPDX-License-Identifier: GPL-3.0-or-later
"""Quads that follow the curvature of a closed, smooth surface.

A smooth cross field is fitted to the principal curvature of the preprocessed
mesh, and the native flow library turns it into quads. It runs as a process of
its own, so that a crash in it only means the patch method is used instead.

Usage: python flow.py MESH FIELD OUTPUT TARGET SCALE ROUNDS SIZE
SIZE is the add-on's size map, or empty for quads of one size.
"""
import collections
import ctypes
import heapq
import math
import os
import platform
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ALIGNMENT = 0.3     # pull of the curvature directions against smoothness
RADIUS = 3.0        # curvature is averaged over about this many quads
CONFIDENT = 0.1     # difference of curvature, per quad, that counts fully
TOLERANCE = 0.1
# A closed loop of quads goes around every hollow. All lengths in quads.
REACH = 3.0         # how far to look for surface that encloses a point
# This enclosed counts as inside a hollow. Outlines drawn deeper fold the surface
# less often; the shallower level is tried if none of those is usable.
ENCLOSED = (0.08, 0.04)
SMOOTHING = 6       # passes over the enclosure values before the outline
# The finer triangles of a dense mesh need them smoothed over a distance.
FINE_SMOOTHING = 2.0
LOOP = 8.0          # shortest outline that gets a loop
NEAR = 2.0          # quads are smaller this close to a loop
NEARBY_DENSITY = 1.3
FLAT = 0.6          # a sharp line flatter than this, in quads, gets a loop
# A mesh with this many triangles is reduced here, to four per wanted quad
# within these limits.
DENSE = 100000
FINE = (20000, 40000)
# On the finer mesh the loop of a hollow runs along the edge where it begins.
# A long, sharp groove is where digging starts too, however shallow.
GROOVE = 0.5        # turning within a quad that makes a groove
SPAN = 4.0          # shortest groove that counts, in quads
GAP = 1.2           # space kept between neighbouring loops, in quads
RIM = 3.0           # how far beyond the hollow to look for that edge, in quads
SHARPNESS = 4.0     # how strongly the loop is drawn to a bend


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


def reduce(points, faces, target, path):
    """A copy of a dense mesh with about `target` triangles, as read()."""
    V = np.ascontiguousarray(points, np.float64)
    F = np.ascontiguousarray(faces, np.int32)
    if library().flow_reduce(V.ctypes.data, len(V), F.ctypes.data, len(F),
                             target, os.fsencode(path)) <= 0:
        return points, faces
    return read(path)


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
    # without this, addresses are cut to 32 bits
    loaded.flow_reduce.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_char_p]
    loaded.flow_reduce.restype = ctypes.c_int
    return loaded


def enclosure(points, faces, reach, smoothing=None):
    """How deep in a hollow each vertex sits, smoothed."""
    V = np.ascontiguousarray(points, np.float64)
    F = np.ascontiguousarray(faces, np.int32)
    value = np.zeros(len(V))
    if library().flow_occlusion(V.ctypes.data, len(V), F.ctypes.data, len(F),
                                reach, 64, value.ctypes.data):
        return np.zeros(len(V))
    if smoothing:
        return diffuse(V, F, value, smoothing)
    a, b = F.ravel(), F[:, [1, 2, 0]].ravel()
    degree = np.maximum(np.bincount(a, minlength=len(V)), 1)
    for _ in range(SMOOTHING):
        around = np.bincount(a, value[b], minlength=len(V)) / degree
        value = (value + around) / 2
    return value


def diffuse(points, faces, value, distance):
    """The values spread over about this distance, however fine the triangles.

    One implicit step of heat flow: (mass + distance^2 L) x = mass value.
    """
    n = len(points)
    mass = np.zeros(n)
    first, second, weight = [], [], []
    area = np.linalg.norm(np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]]), axis=1) / 2
    for corner in range(3):
        a, b, c = (faces[:, (corner + k) % 3] for k in range(3))
        u, v = points[a] - points[c], points[b] - points[c]
        cotangent = (u * v).sum(1) / np.maximum(
            np.linalg.norm(np.cross(u, v), axis=1), 1e-30)
        first.append(a)
        second.append(b)
        weight.append(np.clip(cotangent, 0.01, 20.0) / 2)
        np.add.at(mass, a, area / 3)
    I, J = np.concatenate(first), np.concatenate(second)
    W = np.concatenate(weight) * distance ** 2
    mass = np.maximum(mass, 1e-30)
    diagonal = mass + np.bincount(I, W, n) + np.bincount(J, W, n)

    def apply(x):
        gap = W * (x[I] - x[J])
        return mass * x + np.bincount(I, gap, n) - np.bincount(J, gap, n)

    x = np.array(value, float)
    rest = mass * value - apply(x)
    z = rest / diagonal
    step = z.copy()
    old = rest @ z
    limit = 1e-7 * np.linalg.norm(mass * value)
    for _ in range(2000):
        if np.linalg.norm(rest) <= limit or old == 0:
            break
        image = apply(step)
        along = old / (step @ image)
        x += along * step
        rest -= along * image
        z = rest / diagonal
        new = rest @ z
        step = z + new / old * step
        old = new
    return x


def bulge(points, faces):
    """Mean curvature at each vertex, positive where the surface is convex."""
    n = len(points)
    normal = np.cross(points[faces[:, 1]] - points[faces[:, 0]],
                      points[faces[:, 2]] - points[faces[:, 0]])
    double = np.maximum(np.linalg.norm(normal, axis=1), 1e-30)
    normal /= double[:, None]
    mass, total = np.zeros(n), np.zeros(n)
    sides = {}
    for f, face in enumerate(faces.tolist()):
        for k in range(3):
            sides[face[k], face[(k + 1) % 3]] = f, face[(k + 2) % 3]
            mass[face[k]] += double[f] / 6
    for (a, b), (f, _) in sides.items():
        if a > b or (b, a) not in sides:
            continue
        g, opposite = sides[b, a]
        angle = math.acos(max(-1.0, min(1.0, float(normal[f] @ normal[g]))))
        if (points[opposite] - points[a]) @ normal[f] > 0:
            angle = -angle
        part = angle * np.linalg.norm(points[b] - points[a]) / 4
        total[a] += part
        total[b] += part
    return total / np.maximum(mass, 1e-30)


def min_cut(links, count):
    """Nodes on the side of node 0 of the cheapest cut from node 0 to node 1.

    links maps (a, b), a < b, to the cost of separating them (Dinic).
    """
    room = [{} for _ in range(count)]
    for (a, b), cost in links.items():
        room[a][b] = room[a].get(b, 0.0) + cost
        room[b][a] = room[b].get(a, 0.0) + cost
    small = 1e-12
    while True:
        level = [-1] * count
        level[0] = 0
        order = [0]
        for v in order:
            for w, left in room[v].items():
                if left > small and level[w] < 0:
                    level[w] = level[v] + 1
                    order.append(w)
        if level[1] < 0:
            return {v for v in range(count) if level[v] >= 0}
        ahead = [list(room[v]) for v in range(count)]
        while True:
            path = [0]
            while path and path[-1] != 1:
                v = path[-1]
                while ahead[v]:
                    w = ahead[v][-1]
                    if room[v][w] > small and level[w] == level[v] + 1:
                        path.append(w)
                        break
                    ahead[v].pop()
                else:
                    path.pop()
                    level[v] = -1
            if not path:
                break
            flow = min(room[a][b] for a, b in zip(path, path[1:]))
            for a, b in zip(path, path[1:]):
                room[a][b] -= flow
                room[b][a] += flow


def rims(points, faces, value, level, width):
    """Positive inside the edge where each hollow begins, negative outside.

    A hollow is found where the enclosure is above level, or along a long
    groove. Its edge is the
    cheapest closed cut around that core, within reach of it, where cutting
    along a bend that opens into the hollow costs little: one line per hollow.
    """
    points = np.asarray(points, float)
    F = np.asarray(faces)
    centre = points[F].mean(1)
    bend = bulge(points, F)
    sides = {}
    for f, face in enumerate(F.tolist()):
        for k in range(3):
            a, b = face[k], face[(k + 1) % 3]
            sides.setdefault((min(a, b), max(a, b)), []).append(f)
    near = [[] for _ in range(len(F))]
    for (a, b), pair in sides.items():
        if len(pair) != 2:
            continue
        length = float(np.linalg.norm(points[a] - points[b]))
        strength = max(float(bend[a] + bend[b]) / 2, 0.0) * width
        cost = length * math.exp(-SHARPNESS * strength)
        f, g = pair
        near[f].append((g, cost))
        near[g].append((f, cost))

    deep = value[F].mean(1) > level
    groove = bend[F].mean(1) * width < -GROOVE
    # long grooves count as hollows as well
    done = set()
    for start in np.flatnonzero(groove).tolist():
        if start in done:
            continue
        done.add(start)
        part = [start]
        for f in part:
            for g, _ in near[f]:
                if groove[g] and g not in done:
                    done.add(g)
                    part.append(g)
        if np.linalg.norm(np.ptp(centre[part], axis=0)) > SPAN * width:
            deep[part] = True
    seen, cores = set(), []
    for start in np.flatnonzero(deep).tolist():
        if start in seen:
            continue
        seen.add(start)
        core = [start]
        for f in core:
            for g, _ in near[f]:
                if deep[g] and g not in seen:
                    seen.add(g)
                    core.append(g)
        cores.append(core)

    inside = np.zeros(len(F), bool)
    # the shallow groove areas first: they are thin and need their room
    cores.sort(key=lambda c: float((value[F[c]].mean(1) > level).mean()))
    for core in cores:
        own = set(core)
        distance = {f: 0.0 for f in core}
        queue = [(0.0, f) for f in core]
        heapq.heapify(queue)
        while queue:
            here, f = heapq.heappop(queue)
            if here > distance[f]:
                continue
            for g, _ in near[f]:
                there = here + float(np.linalg.norm(centre[f] - centre[g]))
                if there <= RIM * width and there < distance.get(g, math.inf):
                    distance[g] = there
                    heapq.heappush(queue, (there, g))
        # node 0 is the core, node 1 everything out of reach or in another
        band = [f for f in distance if not deep[f]]
        node = {f: i + 2 for i, f in enumerate(band)}
        node.update((f, 0) for f in core)
        links = {}
        for f in core + band:
            for g, cost in near[f]:
                a, b = node[f], node.get(g, 1)
                if a != b and (g not in node or f < g):
                    key = min(a, b), max(a, b)
                    links[key] = links.get(key, 0.0) + cost
        reached = min_cut(links, len(band) + 2)
        region = list(own) + [f for f in band if node[f] in reached]
        # apart from the regions already there, so each keeps its own loop
        taken = centre[inside]
        if len(taken):
            region = [f for f in region if np.min(
                ((taken - centre[f]) ** 2).sum(1)) > (GAP * width) ** 2]
        inside[region] = True

    share, count = np.zeros(len(points)), np.zeros(len(points))
    for k in range(3):
        np.add.at(share, F[:, k], np.where(inside, 1.0, -1.0))
        np.add.at(count, F[:, k], 1)
    return diffuse(points, F, share / np.maximum(count, 1), 0.4 * width)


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


def away_from_folds(loops, path, points, faces, width, held=()):
    """The loops without the nearest one to each folded face.

    Loops along sharp lines, with edges in held, only go once no other can.
    """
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
    sharp = {k for k, loop in enumerate(loops)
             if any(edge in held for edge, _ in loop)}
    if len(sharp) < len(loops):
        for k in sharp:
            vertices[k] = vertices[k] + 1e9
    for centre in points[np.array(faces)[folded]].mean(1):
        distance = [np.linalg.norm(v - centre, axis=1).min() for v in vertices]
        nearest = int(np.argmin(distance))
        if distance[nearest] < REACH * width:
            drop.add(nearest)
    return [loop for k, loop in enumerate(loops) if k not in drop]


def segment_distance(points, segments):
    """Distance from each point to the nearest segment, and the point there."""
    a, ab = segments[:, 0], segments[:, 1] - segments[:, 0]
    squared = np.maximum((ab ** 2).sum(1), 1e-30)
    distance = np.zeros(len(points))
    nearest = np.zeros((len(points), 3))
    for i, p in enumerate(points):
        t = np.clip(((p - a) * ab).sum(1) / squared, 0, 1)
        d = np.linalg.norm(a + ab * t[:, None] - p, axis=1)
        k = d.argmin()
        distance[i] = d[k]
        nearest[i] = a[k] + ab[k] * t[k]
    return distance, nearest


def flat_lines(path, width):
    """The long, flat lines among the sharp edges listed in path.

    Each row of the file holds the two ends of one edge. Returns a list of
    (segments, centre, normal of the plane).
    """
    try:
        rows = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError):
        return []
    if rows.shape[1] != 6:
        return []
    parent, ends = {}, []

    def root(v):
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for row in rows:
        a, b = tuple(row[:3]), tuple(row[3:])
        parent[root(a)] = root(b)
        ends.append((a, b))
    chains = {}
    for a, b in ends:
        chains.setdefault(root(a), []).append((a, b))
    out = []

    def add(segments, centre, normal):
        # The two edges of a small step are one line: join it to a line in the
        # same plane that runs alongside.
        for k, (other, at, axis) in enumerate(out):
            if abs(normal @ axis) > 0.95 \
                    and abs((centre - at) @ axis) < FLAT * width \
                    and segment_distance(segments[:, 0], other)[0].max() \
                    < 1.2 * width:
                joined = np.concatenate([other, segments])
                out[k] = (joined, joined.reshape(-1, 3).mean(0), axis)
                return
        out.append((segments, centre, normal))

    for chain in chains.values():
        segments = np.array(chain)
        if np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum() \
                < LOOP * width:
            continue
        ring = segments.reshape(-1, 3)
        centre = ring.mean(0)
        normal = np.linalg.svd(ring - centre, full_matrices=False)[2][2]
        if np.abs((ring - centre) @ normal).max() < FLAT * width:
            add(segments, centre, normal)
    return out


def cut_creases(points, faces, creases, width):
    """Cut a closed loop into the mesh along each flat sharp line."""
    done = []
    for segments, centre, normal in creases:
        distance = segment_distance(points, segments)[0]
        value = np.where(distance < 3 * width, (points - centre) @ normal, 1.0)
        new_points, new_faces, line = cut(points, faces, value)
        ids = sorted({v for edge, _ in line for v in edge})
        if not ids:
            continue
        near = dict(zip(ids, segment_distance(new_points[ids], segments)[0]))
        line = [part for part in line
                if max(near[v] for v in part[0]) < 1.5 * width]
        line = closed_loops(new_points, line, LOOP * width)
        if line and closed_surface(new_faces):
            points, faces = new_points, new_faces
            done.append([edge for edge, _ in line])
    # sides are looked up last: a later cut renumbers the faces
    sides = {}
    for k, face in enumerate(faces):
        for i in range(3):
            a, b = face[i], face[(i + 1) % 3]
            sides.setdefault((min(a, b), max(a, b)), []).append((k, i))
    line = [(edge, sides[edge]) for loop in done for edge in loop
            if edge in sides]
    return points, faces, line


def ring_in(points, faces, segments, centre, normal, width, band=0.45):
    """The closed loop of quad edges running along a sharp line, or None.

    Returns a dict giving the two loop neighbours of each of its vertices.
    """
    height = (points - centre) @ normal
    close = np.flatnonzero(np.abs(height) < band * width)
    if not len(close):
        return None
    distance = segment_distance(points[close], segments)[0]
    on = {int(v) for v in close[distance < width]}
    near = {v: set() for v in on}
    for face in faces:
        for i in range(len(face)):
            a, b = face[i - 1], face[i]
            if a in on and b in on:
                near[a].add(b)
                near[b].add(a)
    loose = [v for v in near if len(near[v]) < 2]
    while loose:
        v = loose.pop()
        for u in near.pop(v, ()):
            near[u].discard(v)
            if len(near[u]) == 1:
                loose.append(u)
    if not near:
        return None

    # Where rows touch there are cross links: take the way round that stays
    # closest to the sharp line.
    ids = sorted(near)
    off = dict(zip(ids, segment_distance(points[ids], segments)[0]))
    start = min(ids, key=lambda v: (len(near[v]), off[v]))
    for first in sorted(near[start], key=off.get):
        came, queue = {first: None}, [(0.0, first)]
        while queue:
            cost, v = heapq.heappop(queue)
            if v == start:
                break
            for u in near[v]:
                if u not in came and (v, u) != (first, start):
                    came[u] = v
                    step = np.linalg.norm(points[u] - points[v])
                    heapq.heappush(queue, (cost + step + 4 * off[u], u))
        if start not in came:
            continue
        loop = [start]
        while came[loop[-1]] is not None:
            loop.append(came[loop[-1]])
        # it has to go all the way round, not just back and forth
        u_axis, v_axis = np.linalg.svd(np.eye(3) - np.outer(normal, normal))[0].T[:2]
        angle = [math.atan2((points[v] - centre) @ v_axis,
                            (points[v] - centre) @ u_axis) for v in loop]
        turned = sum((angle[i] - angle[i - 1] + math.pi) % (2 * math.pi)
                     - math.pi for i in range(len(angle)))
        if abs(turned) > math.pi:
            return {v: {loop[i - 1], loop[(i + 1) % len(loop)]}
                    for i, v in enumerate(loop)}
    return None


def loop_sides(faces, near, heights):
    """Which side of the loop each face touching it lies on, as 1 or -1.

    Sides are told apart by how the faces connect around the loop: judged one
    at a time by height, a face beside a wavy loop can land on the wrong side
    and leave a hole. None if the loop does not have exactly two sides.
    """
    joined = {k: k for k, face in enumerate(faces) if any(v in near for v in face)}

    def find(k):
        while joined[k] != k:
            joined[k] = joined[joined[k]]
            k = joined[k]
        return k

    across = {}
    for k in joined:
        face = faces[k]
        for i in range(len(face)):
            a, b = face[i - 1], face[i]
            if (a in near or b in near) and not (a in near and b in near[a]):
                across.setdefault(frozenset((a, b)), []).append(k)
    for pair in across.values():
        for other in pair[1:]:
            joined[find(other)] = find(pair[0])
    total = {}
    for k in joined:
        total[find(k)] = total.get(find(k), 0.0) \
            + sum(heights[v] for v in faces[k] if v not in near)
    if len(total) != 2:
        return None
    upper = max(total, key=total.get)
    return {k: 1 if find(k) == upper else -1 for k in joined}


def sharpen(path, creases, surface_points, width):
    """Put the quads along each flat sharp line back onto its edges.

    A small step has two edges, one above the other. The loop there is split in
    two, with a narrow strip of quads between them. Returns how many lines
    ended up on a loop.
    """
    points, faces = read(path)
    points = list(points)
    faces = [list(f) for f in faces]
    found = 0
    for segments, centre, normal in creases:
        current = np.array(points)
        # a narrower band leaves out neighbouring rows that came close
        near = None
        for band in (0.45, 0.35, 0.25, 0.6):
            near = ring_in(current, faces, segments, centre, normal, width, band)
            if near:
                break
        if not near:
            continue
        found += 1
        ids = sorted(near)

        def radial(p):
            height = (p - centre) @ normal
            across = p - centre - np.multiply.outer(height, normal)
            radius = np.linalg.norm(across, axis=-1)
            return height, radius, across / np.maximum(radius, 1e-30)[..., None]

        edge_points = segments.reshape(-1, 3)
        _, edge_radius, edge_way = radial(edge_points)
        height, radius, way = radial(surface_points)
        beside = [(np.abs(np.abs(height) - 1.1 * width) < 0.4 * width)
                  & (height * side > 0) for side in (1, -1)]
        inner, outer, lean = [], [], []
        for v in ids:
            _, r, e = radial(current[v])
            # the same direction from the middle of the ring, within a quad
            limit = math.cos(min(width / max(r, width), 1.0))
            local = edge_radius[edge_way @ e > limit]
            if not len(local):
                local = np.array([r])
            inner.append(local.min())
            outer.append(local.max())
            sides = [radius[b & (way @ e > limit) & (np.abs(radius - r) < 2 * width)]
                     for b in beside]
            if len(sides[0]) and len(sides[1]):
                lean.append(sides[0].mean() - sides[1].mean())
        step = np.median(np.array(outer) - np.array(inner))
        if step < 0.15 * width or not lean:
            for v, p in zip(ids, segment_distance(current[ids], segments)[1]):
                points[v] = p
            continue
        wider = 1 if np.median(lean) > 0 else -1

        heights = (current - centre) @ normal
        side = loop_sides(faces, near, heights)
        if side:
            twin = {}
            for v, low, high in zip(ids, inner, outer):
                _, r, e = radial(current[v])
                level = current[v] - (heights[v] * normal)
                first, second = ((high, low) if wider > 0 else (low, high))
                points[v] = level + e * (first - r)
                twin[v] = len(points)
                points.append(level + e * (second - r))
            strip = []
            for k, s in side.items():
                face = faces[k]
                if s > 0:
                    for i in range(len(face)):
                        a, b = face[i - 1], face[i]
                        if a in near and b in near[a]:
                            strip.append([b, a, twin[a], twin[b]])
            for k, s in side.items():
                if s < 0:
                    faces[k] = [twin.get(v, v) for v in faces[k]]
            faces.extend(strip)

    with open(path, "w", encoding="utf-8") as handle:
        for p in points:
            handle.write("v %.9g %.9g %.9g\n" % tuple(p))
        for face in faces:
            handle.write("f " + " ".join(str(v + 1) for v in face) + "\n")
    return found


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

    # The size map carries the quad size; this only steadies it a little.
    return result * surface.spread(stretch ** 1.25, 2)[:, None]


def gaps(path):
    """How many edges of the quad mesh are not shared by exactly two faces."""
    directed = []
    for face in read(path)[1]:
        directed.extend((face[i - 1], face[i]) for i in range(len(face)))
    found = set(directed)
    return len(directed) - len(found) \
        + sum((b, a) not in found for a, b in found)


def close_holes(path, largest=16):
    """Fill the small holes the solver can leave, with quads only.

    A hole with an even number of sides gets one quad, or quads meeting at a
    new point in its middle. Other faults are left for gaps() to count.
    """
    points, faces = read(path)
    directed = {(face[i - 1], face[i]) for face in faces
                for i in range(len(face))}
    # For each open edge a to b, the face that closes it has to go b to a.
    after = {}
    for a, b in directed:
        if (b, a) not in directed:
            after.setdefault(b, []).append(a)
    edges = collections.Counter(
        v for e in {frozenset(e) for e in directed} for v in e)
    seen, added, centres = set(), [], []
    for start in list(after):
        ring, vertex = [], start
        while vertex not in seen and len(after.get(vertex, ())) == 1:
            seen.add(vertex)
            ring.append(vertex)
            vertex = after[vertex][0]
        size = len(ring)
        if vertex != start or size % 2 or not 4 <= size <= largest:
            continue
        if size == 4:
            added.append(ring)
            continue
        centre = len(points) + len(centres)
        centres.append(points[ring].mean(0))
        # Spokes go to the points with the fewest edges, so that none is left
        # between two faces only.
        first = min((0, 1), key=lambda k: sum(edges[v] for v in ring[k::2]))
        added += [[ring[k], ring[(k + 1) % size], ring[(k + 2) % size], centre]
                  for k in range(first, size, 2)]
    if not added:
        return
    with open(path, "w", encoding="ascii") as handle:
        for p in list(points) + centres:
            handle.write("v %.9g %.9g %.9g\n" % tuple(p))
        for face in faces + added:
            handle.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def quads(mesh, field_path, output, directions, rim, target, scale, rounds,
          width):
    """Run the native library until the quad count is close to the target."""
    with open(field_path, "w", encoding="ascii") as handle:
        handle.write(f"{len(directions)}\n4\n")
        for d in directions:
            handle.write("%.6f %.6f %.6f\n" % tuple(d))
    with open(field_path + ".rim", "w", encoding="ascii") as handle:
        for face, side, hold in rim:
            handle.write(f"{face} {side} {int(hold)}\n")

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
        if rim and gaps(part):
            close_holes(part)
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
               size, held=()):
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
        print(f"flow: {len(loops)} loops around hollows and sharp lines, "
              f"{len(line)} edges", flush=True)
        # Quads are also a little smaller beside the loops.
        fixed, near = along(cut_points, cut_faces, line, width)
        density = np.where(near, np.maximum(stretch, NEARBY_DENSITY),
                           stretch)
        directions = field(surface, width, None, fixed) \
            * surface.spread(density ** 1.25, 2)[:, None]
        if quads(cut_mesh, field_path, output, directions,
                 [(*sides[0], edge in held) for edge, sides in line],
                 target, scale, rounds, width):
            return True
        # Leave out the loops next to the folds and try the others.
        kept = away_from_folds(loops, field_path + ".folded", cut_points,
                               cut_faces, width, held)
        if not kept or len(kept) == len(loops):
            break
        loops = kept
    return False


def main(mesh, field_path, output, target, scale, rounds, size, sharp=""):
    points, faces = read(mesh)
    fine = len(faces) >= DENSE
    if fine:
        width = math.sqrt(Surface(points, faces).area.sum() / target)
        if sharp and flat_lines(sharp, width):
            # Cutting sharp lines into the finer mesh leaves slivers that the
            # solver cannot take; the preprocessed mesh holds them well.
            print("flow: sharp lines, using the preprocessed mesh", flush=True)
            return 4
        # Reduced from the original, small shapes survive that the patch
        # method's preprocessing would wear away.
        mesh = field_path + ".fine.obj"
        points, faces = reduce(points, faces,
                               min(max(4 * target, FINE[0]), FINE[1]), mesh)
        print(f"flow: working on {len(faces)} triangles", flush=True)
    if not closed_surface(faces):
        print("flow: not one closed surface", flush=True)
        return 2
    width = math.sqrt(Surface(points, faces).area.sum() / target)

    # First with a loop along every flat sharp line and around every hollow;
    # without, if that breaks down.
    creases = flat_lines(sharp, width) if sharp else []
    base_points, base_faces, held = cut_creases(points, faces, creases, width)
    value = enclosure(base_points, base_faces, REACH * width,
                      FINE_SMOOTHING * width if fine else None)
    if held:
        # hollow outlines stay clear of the sharp lines
        segments = np.concatenate([c[0] for c in creases])
        value[segment_distance(base_points, segments)[0] < 2 * width] = 0.0
    best = -1  # most sharp lines kept by a result that lost some
    for level in ENCLOSED + ((None,) if held else ()):
        if fine and level:
            # one loop for each hollow, along the edge where it begins
            outline = rims(base_points, base_faces, value, level, width)
        else:
            outline = value - (level or np.inf)
        outlined = outline_hollows(base_points, base_faces, outline, width)
        if held:
            if outlined:
                cut_points, cut_faces, line = outlined
                sides = {}
                for k, face in enumerate(cut_faces):
                    for i in range(3):
                        a, b = face[i], face[(i + 1) % 3]
                        sides.setdefault((min(a, b), max(a, b)), []).append((k, i))
                kept = [(edge, sides[edge]) for edge, _ in held if edge in sides]
                outlined = cut_points, cut_faces, kept + line
            else:
                outlined = base_points, base_faces, held
        if not outlined:
            continue
        if with_loops(outlined, field_path, output, target, scale, rounds,
                      width, size, {edge for edge, _ in held}):
            if held:
                found = sharpen(output, creases, base_points, width)
                print(f"flow: {found} of {len(creases)} sharp lines kept",
                      flush=True)
                if found < len(creases):
                    # Fewer loops may keep them all; hold on to this one.
                    if found > best:
                        best = found
                        shutil.copyfile(output, output + ".best")
                    continue
            return 0
        print("flow: loops not usable, going on without them", flush=True)
    if best >= 0:
        os.replace(output + ".best", output)
        return 0

    surface = Surface(points, faces)
    stretch = stretch_at(surface, points, size) if size else None
    done = quads(mesh, field_path, output, field(surface, width, stretch), [],
                 target, scale, rounds, width)
    return 0 if done else 3


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(args[0], args[1], args[2], int(args[3]), float(args[4]),
                  int(args[5]), args[6], *args[7:8]))
