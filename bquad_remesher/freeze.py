# SPDX-License-Identifier: GPL-3.0-or-later
"""Freeze Border: end the new mesh on exactly the old border points.

QuadWild follows an open border but puts its own number of points on it. So the
result's border is drawn back into the surface by about half a quad, and a strip of
faces is stitched from there to the original points. Where the two counts
differ the strip needs triangles.
"""
from mathutils import Vector
from mathutils.geometry import intersect_point_line

ZIGZAG = 0.05  # share a border must lose when smoothed to count as zigzagging
MIN_SMOOTH = 12  # border points a loop needs before smooth_borders touches it
INSET = 0.5  # how far the old border points move in, as a share of a quad


def loops(bm):
    """The open borders of bm as point lists, in the order its faces run.

    Borders that touch themselves at a point are left out.
    """
    following, ambiguous = {}, set()
    for edge in bm.edges:
        if len(edge.link_faces) != 1:
            continue
        loop = edge.link_loops[0]
        start, end = loop.vert, loop.link_loop_next.vert
        if start in following:
            ambiguous.add(start)
        following[start] = end
    found, seen = [], set()
    for start in following:
        if start in seen:
            continue
        chain, here = [], start
        while here in following and here not in seen:
            seen.add(here)
            chain.append(here)
            here = following[here]
        if here == start and len(chain) > 2 and not ambiguous & set(chain):
            found.append(chain)
    return found


def smooth_borders(bm, surface, passes=5, reach=0.6):
    """Even out the zigzag of every open border, staying on the surface.

    A border that zigzags from one triangle to the next (the edge of a face
    selection, say) makes QuadWild trace hundreds of tiny patches, and the quad
    count then cannot go below that. The engine gets the smoothed border; the
    stitching in apply() ends the result on the original points anyway.
    A point moves at most `reach` of the length of its own edges, which keeps
    the triangles around it from folding over.
    """
    for chain in loops(bm):
        if len(chain) < MIN_SMOOTH:
            continue  # a short loop is all corners; smoothing would only shrink it
        start = [v.co.copy() for v in chain]
        limit = [reach * sum(e.calc_length() for e in v.link_edges) / len(v.link_edges)
                 for v in chain]
        points = list(start)
        for _ in range(passes):
            # Smooth, then push back out a little, so the loop does not shrink.
            for weight in (0.5, -0.53):
                points = [p + weight * ((a + b) / 2 - p) for a, p, b in
                          zip(points[-1:] + points[:-1], points,
                              points[1:] + points[:1])]
        smoothed = []
        for home, point, room in zip(start, points, limit):
            step = point - home
            if step.length > room:
                point = home + step * (room / step.length)
            smoothed.append(point)
        # Only a border that really zigzags gets shorter. Leave the rest alone.
        if 1 - _loop_length(smoothed) / _loop_length(start) < ZIGZAG:
            continue
        for vert, point in zip(chain, smoothed):
            vert.co = surface.find_nearest(point)[0] or point


def _loop_length(points):
    return sum((b - a).length for a, b in zip(points, points[1:] + points[:1]))


def _lengths(points):
    """Distance along the closed line at each point, then the full length."""
    out = [0.0]
    for a, b in zip(points, points[1:] + points[:1]):
        out.append(out[-1] + (b - a).length)
    return out


def _locate(point, points, along):
    """(distance from the closed line, distance along it) of its nearest spot."""
    best = None
    for i, (a, b) in enumerate(zip(points, points[1:] + points[:1])):
        spot, share = intersect_point_line(point, a, b)
        share = min(max(share, 0.0), 1.0)
        gap = (point - a.lerp(b, share)).length
        if best is None or gap < best[0]:
            best = (gap, along[i] + share * (along[i + 1] - along[i]))
    return best


def _strip(outer, inner):
    """Faces between two closed lines running the same way, as index lists.

    outer and inner are positions along the border as fractions that only
    increase, each ending one full turn after it starts. Returns tuples of
    ("outer" | "inner", index).
    """
    faces, i, j = [], 0, 0
    n, m = len(outer) - 1, len(inner) - 1
    while i < n or j < m:
        a, b = ("o", i % n), ("i", j % m)
        next_a, next_b = ("o", (i + 1) % n), ("i", (j + 1) % m)
        if (i < n and j < m and abs(outer[i + 1] - inner[j + 1]) <=
                0.5 * min(outer[i + 1] - outer[i], inner[j + 1] - inner[j])):
            faces.append((a, next_a, next_b, b))
            i, j = i + 1, j + 1
        elif j >= m or (i < n and outer[i + 1] <= inner[j + 1]):
            faces.append((a, next_a, b))
            i += 1
        else:
            faces.append((a, next_b, b))
            j += 1
    return faces


def _stitch(bm, target, chain):
    """Join the border `chain` of bm to the points `target`."""
    along = _lengths(target)
    total = along[-1]
    first = min(range(len(target)),
                key=lambda i: (target[i] - chain[0].co).length_squared)
    n = len(target)
    target = target[first:] + target[:first]
    along = _lengths(target)

    outer = [d / total for d in along]
    inner = []
    for vert in chain:
        share = _locate(vert.co, target, along)[1] / total
        previous = inner[-1] if inner else 0.0
        share += round(previous - share)  # the same turn as its neighbour
        inner.append(max(share, previous) if inner else share)
    inner.append(inner[0] + 1.0)

    added = [bm.verts.new(point) for point in target]
    for face in _strip(outer, inner):
        try:
            bm.faces.new([(added if side == "o" else chain)[i]
                          for side, i in face])
        except ValueError:
            pass  # two corners landed on one point
    return n


def apply(bm, borders, surface):
    """Make bm's open borders pass through exactly the points of `borders`.

    borders: point lists from loops() on the input, in bm's coordinates.
    surface: a BVH tree of the input. Returns how many borders were frozen.
    """
    chains = loops(bm)
    pairs = []
    for target in borders:
        if not chains:
            break
        along = _lengths(target)
        chain = min(chains, key=lambda c: sum(
            _locate(v.co, target, along)[0] for v in c) / len(c))
        chains.remove(chain)
        pairs.append((target, chain))

    # Work out every new position before moving anything.
    moved = {}
    for _, chain in pairs:
        for vert in chain:
            # Halfway along the edges that lead in; a corner has none.
            inner = [e.other_vert(vert).co for e in vert.link_edges
                     if not e.is_boundary]
            if not inner:
                inner = [f.calc_center_median() for f in vert.link_faces]
            middle = sum(inner, Vector()) / len(inner)
            point = vert.co.lerp(middle, INSET)
            moved[vert] = surface.find_nearest(point)[0] or point
    for vert, point in moved.items():
        vert.co = point

    for target, chain in pairs:
        _stitch(bm, target, chain)
    bm.normal_update()
    return len(pairs)
