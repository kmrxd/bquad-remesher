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


def field(surface, width, stretch=None):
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


def main(mesh, field_path, output, target, scale, rounds, size):
    points, faces = read(mesh)
    if not closed_surface(faces):
        print("flow: not one closed surface", flush=True)
        return 2
    surface = Surface(points, faces)
    width = math.sqrt(surface.area.sum() / target)
    stretch = stretch_at(surface, points, size) if size else None
    directions = field(surface, width, stretch)
    with open(field_path, "w", encoding="ascii") as handle:
        handle.write(f"{len(directions)}\n4\n")
        for d in directions:
            handle.write("%.6f %.6f %.6f\n" % tuple(d))

    library = ctypes.CDLL(os.path.join(HERE, library_name()))
    library.flow_quads.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                                   ctypes.c_double, ctypes.c_int,
                                   ctypes.c_char_p]
    library.flow_quads.restype = ctypes.c_int
    edge = 0.7 * scale * width
    best = None
    part = output + ".part"
    for attempt in range(1, 5):
        count = library.flow_quads(os.fsencode(mesh), os.fsencode(field_path),
                                   edge, rounds, os.fsencode(part))
        print(f"flow pass {attempt}: edge {edge:.4f} gives {count}", flush=True)
        if count <= 0:
            break
        error = abs(count - target) / target
        if best is None or error < best:
            best = error
            os.replace(part, output)
        if error <= TOLERANCE:
            break
        edge *= math.sqrt(count / target)
    # Far from the target means the parametrisation broke down.
    return 0 if best is not None and best <= 0.35 else 3


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(args[0], args[1], args[2], int(args[3]), float(args[4]),
                  int(args[5]), args[6]))
