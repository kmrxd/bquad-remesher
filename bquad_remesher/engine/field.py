# SPDX-License-Identifier: GPL-3.0-or-later
"""Bend QuadWild's direction field towards loose guide strokes.

Between its two first stages QuadWild writes one direction per triangle (a
"cross": it and its quarter turns mean the same) and reads it back to trace the
patches. Near a stroke we ask for the stroke's direction instead, then smooth
the field so that the change blends in. Nothing forces an edge onto the stroke.

Runs in the worker process: numpy only, no bpy.
"""
import json

import numpy as np

import density

PULL = 2.0        # how hard a stroke pulls, against smoothness
HOLD_NEAR = 0.01  # how hard the old field holds on, at the stroke
HOLD_FAR = 30.0   # and well away from it, where nothing should change
PIN = 1e4         # borders and sharp edges keep their direction
TOLERANCE = 1e-6
MAX_STEPS = 4000


def _read_mesh(path):
    verts, faces = [], []
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(verts, dtype=float), np.array(faces, dtype=np.int64)


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(length > 0, length, 1.0)


def _adjacency(faces):
    """For each inner edge: its two faces and its two points. Also which faces
    touch the border."""
    ends = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    ends, owner = ends[order], owner[order]
    same = (ends[1:] == ends[:-1]).all(1)
    first = np.flatnonzero(same)
    shared = np.zeros(len(ends), dtype=bool)
    shared[first] = shared[first + 1] = True
    border = np.zeros(len(faces), dtype=bool)
    border[owner[~shared]] = True
    return owner[first], owner[first + 1], ends[first], border


def _strokes(lines, spacing):
    """Sample the strokes: points and the stroke's direction at each."""
    points, tangents = [], []
    for line in lines:
        line = np.array(line, dtype=float)
        for a, b in zip(line, line[1:]):
            length = np.linalg.norm(b - a)
            if length == 0:
                continue
            count = int(length / spacing) + 1
            steps = (np.arange(count) + 0.5) / count
            points.append(a + steps[:, None] * (b - a))
            tangents.append(np.tile((b - a) / length, (count, 1)))
    if not points:
        return None, None
    return np.concatenate(points), np.concatenate(tangents)


def _solve(diagonal, rhs, start, first, second, turn):
    """Conjugate gradients for the smoothing system (Hermitian, positive)."""
    count = len(diagonal)

    def scatter(index, values):
        return (np.bincount(index, values.real, count)
                + 1j * np.bincount(index, values.imag, count))

    degree = (np.bincount(first, minlength=count)
              + np.bincount(second, minlength=count))
    total = diagonal + degree

    def apply(z):
        return (total * z - scatter(second, turn * z[first])
                - scatter(first, np.conj(turn) * z[second]))

    z = start.copy()
    residual = rhs - apply(z)
    step = residual / total
    direction = step.copy()
    product = np.vdot(residual, step).real
    goal = TOLERANCE * np.linalg.norm(rhs)
    for _ in range(MAX_STEPS):
        if np.linalg.norm(residual) <= goal:
            break
        spread = apply(direction)
        length = product / np.vdot(direction, spread).real
        z += length * direction
        residual -= length * spread
        step = residual / total
        previous, product = product, np.vdot(residual, step).real
        direction = step + (product / previous) * direction
    return z


def _strength(value):
    """Weak settings fade out quickly, strong ones add steadily."""
    return value * value if value < 1.0 else value


def steer(mesh_path, field_path, sharp_path, guide_path):
    """Rewrite field_path so it follows the strokes. Returns faces reached."""
    with open(guide_path, encoding="utf-8") as handle:
        guides = json.load(handle)
    reach = guides["reach"]
    points, tangents = _strokes(guides["lines"], reach / 4)
    reaches = np.full(len(points), reach) if points is not None else np.zeros(0)
    weights = np.ones(len(reaches))
    found = guides.get("ridges")
    if found:
        # Automatic ridges: one short stretch per point, pulling more gently
        # and over a shorter distance than a drawn stroke.
        seeds = np.array(found, dtype=float).reshape(-1, 2, 3)
        centre = seeds.mean(1)
        along = _unit(seeds[:, 1] - seeds[:, 0])
        near_reach = guides.get("ridge_reach", reach / 3)
        if points is None:
            points, tangents = centre, along
        else:
            points = np.concatenate([points, centre])
            tangents = np.concatenate([tangents, along])
        reaches = np.concatenate([reaches, np.full(len(centre), near_reach)])
        weights = np.concatenate([weights, guides.get("ridge_weight", 0.5)
                                  * np.array(guides.get("ridge_power", np.ones(len(centre))))])
    if points is None:
        return 0

    verts, faces = _read_mesh(mesh_path)
    with open(field_path, encoding="ascii") as handle:
        rows = handle.read().split("\n")
    header, rows = rows[:2], [r for r in rows[2:] if r.strip()]
    directions = np.array([r.split() for r in rows], dtype=float)
    if len(directions) != len(faces):
        raise RuntimeError("the direction field does not match the mesh")

    a, b, c = (verts[faces[:, i]] for i in range(3))
    normal = _unit(np.cross(b - a, c - a))
    e1 = _unit(b - a)
    e2 = np.cross(normal, e1)

    def cross4(vectors, index=slice(None)):
        """A direction in a face's plane as exp(4i angle)."""
        angle = np.arctan2((vectors * e2[index]).sum(1),
                           (vectors * e1[index]).sum(1))
        return np.exp(4j * angle)

    old = cross4(directions)

    centres = (a + b + c) / 3
    nearest = density._nearest(centres, points)[:, 0]
    distance = np.linalg.norm(centres - points[nearest], axis=1)
    reach = reaches[nearest]
    near = distance < reach
    if not near.any():
        return 0
    wanted = tangents[nearest]
    # A stroke going straight into a face says nothing about directions on it.
    flat = wanted - (wanted * normal).sum(1, keepdims=True) * normal
    strength = np.linalg.norm(flat, axis=1)
    pull = PULL * _strength(guides.get("strength", 1.0)) * weights[nearest] * np.where(near, (1 - (distance / reach) ** 2) ** 2, 0) * strength
    target = cross4(flat)

    # The old field holds weakly inside the reach and firmly beyond twice it.
    blend = np.clip(distance / reach - 1.0, 0.0, 1.0)
    hold = HOLD_NEAR * (HOLD_FAR / HOLD_NEAR) ** blend

    first, second, ends, border = _adjacency(faces)
    along = _unit(verts[ends[:, 1]] - verts[ends[:, 0]])
    turn = cross4(along, second) * np.conj(cross4(along, first))

    with open(sharp_path, encoding="ascii") as handle:
        marked = [int(line.split(",")[1]) for line in handle.read().split("\n")[1:]
                  if "," in line]
    pinned = border.copy()
    pinned[marked] = True
    hold = np.where(pinned, PIN, hold)
    pull = np.where(pinned, 0.0, pull)

    z = _solve(hold + pull, hold * old + pull * target, old, first, second, turn)
    z = np.where(np.abs(z) > 1e-9, z, old)
    angle = np.angle(z) / 4
    result = np.cos(angle)[:, None] * e1 + np.sin(angle)[:, None] * e2
    with open(field_path, "w", encoding="ascii") as handle:
        handle.write("\n".join(header) + "\n")
        handle.writelines("{:.6f} {:.6f} {:.6f} \n".format(*row) for row in result)
    return int(near.sum())
