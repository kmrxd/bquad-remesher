"""Step 1, second half: a closed loop around every opening and hollow.

The ray test behind it comes from the engine's native library.
"""

import numpy as np

from ..engine import flow

LEVEL = 0.08   # share of the view around a point that has to be blocked


def loops(points, faces, quads, level=LEVEL):
    """Closed lines where each hollow begins, as arrays of points."""
    points = np.asarray(points, float)
    faces = np.asarray(faces, np.int32)
    corner = points[faces]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0],
                                   corner[:, 2] - corner[:, 0]), axis=1).sum()
    width = np.sqrt(area / 2 / quads)
    value = flow.enclosure(points, faces, flow.REACH * width,
                           flow.FINE_SMOOTHING * width)
    outline = flow.rims(points, faces, value, level, width)
    if not (outline > 0).any():
        return []
    cut_points, _, line = flow.cut(points, faces.tolist(), outline)
    line = flow.closed_loops(cut_points, line, flow.LOOP * width)
    near = {}
    for (a, b), _ in line:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    rings, seen = [], set()
    for start in near:
        if start in seen:
            continue
        ring, before, here = [start], None, start
        seen.add(start)
        while True:
            ahead = [v for v in near[here] if v != before and v not in seen]
            if not ahead:
                break
            before, here = here, ahead[0]
            seen.add(here)
            ring.append(here)
        curve = cut_points[ring]
        for _ in range(8):
            curve = (np.roll(curve, 1, 0) + 2 * curve
                     + np.roll(curve, -1, 0)) / 4
        rings.append(np.concatenate([curve, curve[:1]]))
    return rings
