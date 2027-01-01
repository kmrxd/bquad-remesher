# SPDX-License-Identifier: GPL-3.0-or-later
"""Which lines steer the rows.

Inside and beside the loop around an opening, the rows follow the loop and the
smoothed grooves there; small creases would only turn them. Elsewhere the
long creases steer and grooves do not.
Short creases only add irregular points.
"""

import numpy as np

AROUND = 2.5    # quads from a loop that still belong to its opening
SMOOTHING = 10  # passes that take the jags out of a traced line
SHORTEST = 4.0  # quads; shorter creases do not steer


def _smooth(line):
    line = np.array(line, float)
    for _ in range(SMOOTHING):
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    return line


def lines(rings, creases, grooves, width):
    """The lines to give field.solve; each argument is a list of point arrays."""
    creases = [_smooth(line) for line in creases
               if np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
               >= SHORTEST * width]
    if not rings:
        return creases
    loop = np.concatenate(rings)

    def inside(line):
        line = np.asarray(line, float)
        gap = np.linalg.norm(line[:, None] - loop[None], axis=2).min(axis=1)
        return (gap < AROUND * width).mean()

    return ([line for line in creases if inside(line) < 0.5]
            + [_smooth(line) for line in grooves if inside(line) > 0.5]
            + list(rings))
