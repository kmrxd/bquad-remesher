"""Where the quads should be smaller: on tight bends and beside locked lines."""

import numpy as np

from . import features

BEND = 2.0       # extra density per unit of turning within a quad
FLAT = 0.1       # turning within a quad that needs no smaller quads
MOST = 2.5       # densest, against the plain size
BESIDE = 1.6     # density next to a locked line


def density(points, faces, width, edges=()):
    """One value per face: 1 is the plain quad size, 2 is half of it."""
    faces = np.asarray(faces)
    mesh = features.Mesh(points, faces)
    strength, _ = features.curvature(mesh, width)
    value = np.clip(1 + BEND * np.clip(np.abs(strength) * width - FLAT, 0, None),
                    1, MOST)
    locked = sorted({int(v) for edge in edges for v in edge})
    if locked:
        on = mesh.points[locked]
        for start in range(0, len(value), 2000):
            gap = mesh.points[start:start + 2000, None] - on[None]
            beside = (gap ** 2).sum(axis=2).min(axis=1) < width ** 2
            part = value[start:start + 2000]
            part[beside] = np.maximum(part[beside], BESIDE)
    return mesh.smooth(value, width)[faces].mean(axis=1)
