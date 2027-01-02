# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole of our own engine up to the quads: lines, field, locks, solve.

Fitting the points to the surface happens afterwards in Blender (fit.py).
"""

import collections
import faulthandler
import math
import os

import numpy as np

from ..engine import flow
from . import features, field, grooves, guide, openings, snap
from . import slits as slit_edges

CREASES_ON = 80000    # triangles creases are read from
GROOVES_ON = 120000   # and grooves
WORK_ON = 32000       # and the field is built and solved on
SLIT = 0.2            # a groove this long beside a loop's length makes it an opening
FINEST = 3.5          # most a bend shrinks the quads
NEAR_LOOP = 1.8       # and how much smaller they are by an opening
INSIDE = 2.2          # most the quads shrink inside a slit
SIZES = (1.0, 0.98, 1.02, 0.96, 1.04)
ROUNDS = 3            # smoothing passes in the solver
SOLVE_SECONDS = 150   # most time for one solve, plus a second per 500 quads


def _write(path, points, faces):
    with open(path, "w", encoding="ascii") as handle:
        for p in points:
            handle.write("v %.9g %.9g %.9g\n" % tuple(p))
        for face in faces:
            handle.write("f %d %d %d\n" % tuple(i + 1 for i in face))


def _length(line):
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _reduced(points, faces, most, path):
    if len(faces) <= most:
        return points, np.asarray(faces)
    low, low_faces = flow.reduce(points, faces, most, path)
    return low, np.asarray(low_faces)


def _openings(points, faces, outline, deep):
    """The points of each loop that goes round a slit, and that slit."""
    rings, slits = [], []
    for part in flow.separate(outline):
        ring = points[sorted({v for edge, _ in part for v in edge})]
        centre = ring.mean(0)
        radius = np.linalg.norm(ring - centre, axis=1).mean()
        around = sum(_length(points[list(edge)]) for edge, _ in part)
        best, longest = None, 0.0
        for line in deep:
            close = np.linalg.norm(line - centre, axis=1) < radius
            inside = float(np.linalg.norm(np.diff(line, axis=0), axis=1)
                           [close[:-1]].sum())
            if inside > longest:
                best, longest = line, inside
        if longest >= SLIT * around:
            rings.append(ring)
            slits.append(guide._smooth(best))
    return rings, slits


def _count(path):
    """Open or doubled edges, and quads, of a finished file."""
    with open(path, encoding="ascii", errors="replace") as handle:
        quads = [[int(x.split("/")[0]) for x in line.split()[1:]]
                 for line in handle if line.startswith("f ")]
    edges = collections.Counter(
        tuple(sorted((q[i - 1], q[i]))) for q in quads for i in range(len(q)))
    return sum(n != 2 for n in edges.values()), len(quads)


def _limited(seconds, call):
    """call(), ending this process if it is not back in time.

    A stuck solver cannot be interrupted from Python, and the add-on waits
    for this process before it turns to the flow method.
    """
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        return call()
    finally:
        faulthandler.cancel_dump_traceback_later()


def remesh(mesh, output, target, scale, rounds, sharp=""):
    """Write quads for the closed mesh in `mesh`. Returns 0 on success.

    sharp names a file of marked edges; the long flat lines among them get
    a loop of quads, and the run fails unless every one is kept.
    """
    points, faces = flow.read(mesh)
    if not flow.closed_surface(faces) or set(map(len, faces)) != {3}:
        return 2
    # reading the dense mesh is slow, so the smaller copies come from the first
    grooved_on = _reduced(points, faces, GROOVES_ON, output + ".groove.obj")
    creased_on = _reduced(grooved_on[0], grooved_on[1], CREASES_ON,
                          output + ".crease.obj")
    V, F = _reduced(creased_on[0], creased_on[1], WORK_ON,
                    output + ".work.obj")
    width = math.sqrt(flow.Surface(V, F.tolist()).area.sum() / target)
    hard = flow.flat_lines(sharp, width) if sharp else []
    uncut, held = V, []
    if hard:
        V, F, cut = flow.cut_creases(V, F.tolist(), hard, width)
        F, held = np.asarray(F), [edge for edge, _ in cut]
        if not held:
            return 3

    creases = [c for c, _, _ in features.creases(*creased_on, target)]
    deep = [c for c, _ in grooves.find(*grooved_on, target)]
    value = flow.enclosure(V, F, flow.REACH * width,
                           flow.FINE_SMOOTHING * width)
    around, slits = [], []
    outlined = flow.outline_hollows(
        V, F.tolist(), flow.rims(V, F, value, openings.LEVEL, width), width)
    if outlined:
        cut_points, cut_faces, line = outlined
        # only to find the slits: a row forced along these wide loops
        # breaks up the rows that pass between two openings
        around, slits = _openings(cut_points, cut_faces, line, deep)
    rings = openings.loops(V, F, target)
    slits = sorted(slits, key=_length, reverse=True)
    margins = []
    if around:
        P, T = creased_on
        hollow = flow.enclosure(P, T, flow.REACH * width,
                                flow.FINE_SMOOTHING * width)
        margins = slit_edges.edges(P, T, around, hollow, width)
    print(f"flow: {len(margins)} slit edges locked", flush=True)
    # when fitting, the row goes on the slit's edge, not on a groove beside it
    placed = list(margins)
    for line in deep:
        if not any(np.linalg.norm(line[:, None] - m[None], axis=2).min(1).mean()
                   < 1.5 * width for m in margins):
            placed.append(line)
    np.savez(output + ".lines.npz", *placed)
    V, creased = snap.snap(V, F, margins or slits, width, held)
    print(f"flow: {len(slits)} openings, {len(deep)} grooves", flush=True)

    # smaller quads on tight bends and by the openings
    shape = features.Mesh(V, np.array(F))
    strength, _ = features.curvature(shape, width)
    dense = np.clip(1 + 4 * np.clip(np.abs(strength) * width - 0.1, 0, None),
                    1, FINEST)
    if margins or rings:
        loop = np.concatenate(margins + rings)
        for a in range(0, len(V), 2000):
            gap = ((V[a:a + 2000, None] - loop[None]) ** 2).sum(2).min(1)
            dense[a:a + 2000] = np.where(
                gap < (2.0 * width) ** 2,
                np.maximum(dense[a:a + 2000], NEAR_LOOP), dense[a:a + 2000])
    inside = (flow.enclosure(V, np.array(F), flow.REACH * width,
                             flow.FINE_SMOOTHING * width) > slit_edges.HOLLOW
              if margins else np.zeros(len(V), bool))
    # inside a slit nothing shows, and tiny quads there knot the rows
    dense = np.where(inside, np.minimum(dense, INSIDE), dense)
    dense = shape.smooth(dense, width)

    surface = field.Surface(V, F)
    crosses = field.solve(surface, guide.lines(creases, width) + margins
                          + guide.around(V, F, margins, width, inside)
                          + [V[list(edge)] for edge in held], width)
    theta = np.angle(crosses) / 4
    direction = (np.cos(theta)[:, None] * surface.x
                 + np.sin(theta)[:, None] * surface.y)
    direction *= dense[np.asarray(F)].mean(1)[:, None]

    side = {}
    for f, face in enumerate(F):
        for i in range(3):
            key = tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))
            side.setdefault(key, (f, i))
    cut_path, field_path = output + ".cut.obj", output + ".field"
    _write(cut_path, V, F)
    with open(field_path, "w", encoding="ascii") as handle:
        handle.write("%d\n4\n" % len(direction))
        for d in direction:
            handle.write("%.6f %.6f %.6f\n" % tuple(d))
    with open(field_path + ".rim", "w", encoding="ascii") as handle:
        for edge in held + list(creased):
            key = tuple(sorted((int(edge[0]), int(edge[1]))))
            if key in side:  # hold it, as part of the whole line
                handle.write("%d %d 3\n" % side[key])

    solve = flow.library().flow_quads
    rounds = min(rounds, ROUNDS)  # fit.py places the points afterwards

    def run(edge):
        count = _limited(SOLVE_SECONDS + target // 500, lambda: solve(
            cut_path.encode(), field_path.encode(), edge, rounds,
            output.encode()))
        if count <= 0:
            return None, None
        flow.close_holes(output)
        return _count(output)

    # find the edge length that gives about the wanted number of quads, then
    # sizes close to it until one leaves no hole
    edge = 1.25 * scale * width
    for _ in range(3):
        holes, count = run(edge)
        if count is None:
            return 3
        print(f"flow: edge {edge:.4f} gives {count}", flush=True)
        if abs(count / target - 1) < 0.15:
            break
        edge *= math.sqrt(count / target)
    for size in SIZES[1:]:
        if holes == 0:
            break
        holes, count = run(edge * size)
    if holes:
        return 3
    if hard:
        import pickle, shutil  # temporary
        os.makedirs("/tmp/dbg", exist_ok=True)
        shutil.copyfile(output, "/tmp/dbg/pre.obj")
        with open("/tmp/dbg/args.pkl", "wb") as handle:
            pickle.dump((hard, uncut, width), handle)
        found = flow.sharpen(output, hard, uncut, width)
        print(f"flow: {found} of {len(hard)} sharp lines kept", flush=True)
        if found < len(hard):
            return 3
    return 0
