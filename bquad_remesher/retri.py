# SPDX-License-Identifier: GPL-3.0-or-later
"""Even out a triangle mesh without moving or losing its feature lines.

QuadWild's own preprocessing only keeps creases it can detect by angle. Borders
between materials or face sets, seams and guide strokes on a smooth surface are
dropped, so meshes that have such lines are retriangulated here instead.
"""
import math

import bmesh
import bmesh.utils
from mathutils.bvhtree import BVHTree

MIN_TRIANGLES = 8000
MAX_TRIANGLES = 30000
ITERATIONS = 4


def retriangulate(bm, feature, target_quads):
    """bm must be triangles; feature is an int edge layer (1 = keep)."""
    wanted = min(max(4 * target_quads, MIN_TRIANGLES), MAX_TRIANGLES)
    area = sum(f.calc_area() for f in bm.faces)
    length = math.sqrt(4.0 * area / (math.sqrt(3.0) * wanted))
    surface = BVHTree.FromBMesh(bm)
    for _ in range(ITERATIONS):
        split_long_edges(bm, length * 4 / 3)
        _collapse(bm, feature, length * 4 / 5)
        _flip(bm, feature)
        _relax(bm, feature, surface)
    bm.normal_update()


def split_long_edges(bm, limit):
    """Halve edges until none is longer than limit; the shape is unchanged."""
    for _ in range(12):
        long_edges = [e for e in bm.edges if e.calc_length() > limit]
        if not long_edges:
            return
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1)
        _triangulate_new(bm)


def _triangulate_new(bm):
    """Triangulate without ever repeating an edge the mesh already has.

    Blender's own triangulation can, and the doubled faces that result breed
    more long edges at every pass until it never finishes. So it is tried on a
    copy first, and only when that goes wrong are the faces cut one by one.
    """
    trial = bm.copy()
    _blender_triangulate(trial)
    broken = _doubled(trial)
    trial.free()
    if broken:
        _cut_carefully(bm, [f for f in bm.faces if len(f.verts) > 3])
    else:
        _blender_triangulate(bm)


def _blender_triangulate(bm):
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3],
                          quad_method="BEAUTY", ngon_method="BEAUTY")


def _doubled(bm):
    """Are there faces on top of each other, or edges with too many faces?"""
    if any(len(e.link_faces) > 2 for e in bm.edges):
        return True
    corners = [frozenset(f.verts) for f in bm.faces]
    return len(corners) != len(set(corners))


def _cut_carefully(bm, faces):
    """Cut faces one diagonal at a time, only where no edge exists yet."""
    while faces:
        face = faces.pop()
        if len(face.verts) <= 3:
            continue
        corners = list(face.verts)
        count = len(corners)
        best = None
        for i in range(count):
            for j in range(i + 2, count - (i == 0)):
                if bm.edges.get((corners[i], corners[j])) is not None:
                    continue
                first, second = corners[i:j + 1], corners[j:] + corners[:i + 1]
                flattest = min(_thickness(first), _thickness(second))
                if best is None or flattest > best[0]:
                    best = (flattest, corners[i], corners[j])
        if best is None or best[0] < 1e-6:
            bmesh.ops.poke(bm, faces=[face])  # a new point is always safe
            continue
        other, _ = bmesh.utils.face_split(face, best[1], best[2])
        faces += [face, other]


def _thickness(corners):
    """Area against longest side: 0 for points in a line."""
    points = [v.co for v in corners]
    normal = points[0] * 0
    for a, b in zip(points, points[1:] + points[:1]):
        normal += a.cross(b)
    longest = max((a - b).length_squared
                  for a, b in zip(points, points[1:] + points[:1]))
    return normal.length / longest if longest else 0.0


def _feature_edges(vert, feature):
    return [e for e in vert.link_edges if e[feature] or len(e.link_faces) != 2]


def _is_corner(vert, lines):
    """A point of a feature line that must not move."""
    if len(lines) != 2:
        return True
    a, b = (e.other_vert(vert).co - vert.co for e in lines)
    return a.length == 0 or b.length == 0 or a.angle(b) < math.radians(150)


def _collapse(bm, feature, limit):
    """Merge away short edges, in batches.

    Every bmesh operator call costs time proportional to the whole mesh, so
    edges that do not touch each other are welded together in one call.
    """
    for _ in range(12):
        merged = _collapse_batch(bm, feature, limit)
        if merged <= len(bm.verts) // 100:
            return


def _collapse_batch(bm, feature, limit):
    bm.normal_update()
    short = sorted((e for e in bm.edges if e.calc_length() < limit),
                   key=lambda e: e.calc_length())
    locked = set()  # points whose surroundings already change in this batch
    weld, keep_lines = {}, []
    for edge in short:
        if len(edge.link_faces) != 2:
            continue  # leave open borders alone
        a, b = edge.verts
        if a in locked or b in locked:
            continue
        lines_a, lines_b = _feature_edges(a, feature), _feature_edges(b, feature)
        if lines_a and lines_b and not edge[feature]:
            continue  # would pinch two feature lines together
        # Keep `b`: the one on a feature line, preferably a corner.
        if lines_a and (not lines_b or _is_corner(a, lines_a)):
            a, b, lines_a, lines_b = b, a, lines_b, lines_a
        if lines_a and _is_corner(a, lines_a):
            continue
        near_a = {e.other_vert(a) for e in a.link_edges}
        near_b = {e.other_vert(b) for e in b.link_edges}
        if not locked.isdisjoint(near_a | near_b):
            continue
        shared = near_a & near_b
        if len(shared) != 2 or any(len(v.link_edges) <= 3 for v in shared):
            continue  # collapsing would make the mesh non-manifold
        target = b.co.copy() if lines_b else (a.co + b.co) / 2
        if _folds(a, b, target) or _folds(b, a, target):
            continue
        keep_lines += [(b, v) for v in shared
                       if any(e[feature] for e in v.link_edges
                              if e.other_vert(v) in (a, b))]
        b.co = target
        weld[a] = b
        locked |= near_a | near_b
    if weld:
        bmesh.ops.weld_verts(bm, targetmap=weld)
        for survivor, other in keep_lines:
            joined = bm.edges.get((survivor, other))
            if joined is not None:
                joined[feature] = 1
    return len(weld)


def _folds(vert, other, target):
    """Would moving vert to target flip or flatten one of its faces?"""
    for face in vert.link_faces:
        if other in face.verts:
            continue
        points = [target if v == vert else v.co for v in face.verts]
        normal = (points[1] - points[0]).cross(points[2] - points[0])
        face.normal_update()
        if normal.length == 0 or normal.normalized().dot(face.normal) < 0.5:
            return True
    return False


def _flip(bm, feature):
    edges = [e for e in bm.edges if not e[feature] and len(e.link_faces) == 2]
    bm.normal_update()
    bmesh.ops.beautify_fill(bm, faces=bm.faces[:], edges=edges, method="AREA")


def _relax(bm, feature, surface):
    bm.normal_update()
    moves = []
    for vert in bm.verts:
        if _feature_edges(vert, feature):
            continue
        around = [e.other_vert(vert).co for e in vert.link_edges]
        offset = sum(around, vert.co * 0) / len(around) - vert.co
        offset -= vert.normal * offset.dot(vert.normal)
        point = surface.find_nearest(vert.co + offset * 0.7)[0]
        if point is not None:
            moves.append((vert, point))
    for vert, point in moves:
        vert.co = point
