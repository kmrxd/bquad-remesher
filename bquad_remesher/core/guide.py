# SPDX-License-Identifier: GPL-3.0-or-later
"""Which lines steer the rows.

The long creases, the edges of slits, and short guides at steps outward from
those edges so that the rows circle them. Those guides stay outside the
hollow: inside it they would shrink to a point and knot the rows. Grooves do not steer, and short
creases only add irregular points.
"""

import numpy as np

ROWS = 2        # rows laid out around a slit
SMOOTHING = 10  # passes that take the jags out of a traced line
SHORTEST = 4.0  # quads; shorter creases do not steer


def _smooth(line):
    line = np.array(line, float)
    for _ in range(SMOOTHING):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    return line


def lines(creases, width):
    """The creases long enough to steer the field, smoothed."""
    return [_smooth(line) for line in creases
            if np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
            >= SHORTEST * width]


def around(points, faces, loops, width, inside, rows=None):
    """Short guides at steps outward from the loops, so the rows circle them.

    Each is the piece, across one triangle, of a line that keeps the same
    distance from the nearest loop.
    """
    rows = ROWS if rows is None else rows
    if not loops or not rows:
        return []
    loop = np.concatenate(loops)
    points = np.asarray(points, float)
    far = np.full(len(points), np.inf)
    reach = (rows + 0.5) * width
    near = ((points >= loop.min(0) - reach) & (points <= loop.max(0) + reach))
    for start in range(0, len(loop), 500):
        part = np.flatnonzero(near.all(1))
        gap = np.linalg.norm(points[part, None] - loop[None, start:start + 500],
                             axis=2).min(1)
        far[part] = np.minimum(far[part], gap)
    found = []
    faces = np.asarray(faces)
    for row in range(1, rows + 1):
        level = far - row * width
        sides = level[faces] > 0
        for face in np.flatnonzero(sides.any(1) & ~sides.all(1)
                                   & np.isfinite(level[faces]).all(1)
                                   & ~inside[faces].any(1)):
            ends = []
            for a, b in zip(faces[face], np.roll(faces[face], -1)):
                if (level[a] > 0) != (level[b] > 0):
                    t = level[a] / (level[a] - level[b])
                    ends.append(points[a] + t * (points[b] - points[a]))
            found.append(np.array(ends))
    return found
