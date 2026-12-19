# SPDX-License-Identifier: GPL-3.0-or-later
"""Find smooth ridges, rims and folds so edge loops can follow them.

QuadWild only treats sharp edges as features, so a soft rim or fold gets a
grid that runs straight across it. Here every point gets a curvature tensor
from the dihedral angles of its edges. Where the surface bends strongly in one
direction and hardly at all in the other, the direction of no bending is the
direction of the ridge. Short stretches along it are handed to the engine,
which bends its direction field towards them.
"""
import numpy as np

STRONG = 0.15      # bend per quad width, in radians, to count as a ridge
ANISOTROPY = 3.0   # how much stronger the bend must be than across it
SPREAD = 3         # rounds of averaging over neighbours
MAX_SEEDS = 60000
COARSE = 2.5       # skip when fewer input edges than this fit across a quad


def find(bm, width):
    """Short segments [start, end] along ridges, as nested lists of 3 floats,
    and how strongly each one bends (1 is just enough to count)."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    count = len(bm.verts)
    if count < 8 or width <= 0:
        return [], [], []
    # A coarse model has facets, and every facet edge looks like a ridge.
    typical = sum(e.calc_length() for e in bm.edges) / len(bm.edges)
    if typical * COARSE > width:
        return [], []
    ends = np.empty((len(bm.edges), 2), dtype=np.int64)
    angle = np.zeros(len(bm.edges))
    for i, edge in enumerate(bm.edges):
        ends[i] = edge.verts[0].index, edge.verts[1].index
        if len(edge.link_faces) == 2:
            angle[i] = edge.calc_face_angle_signed(0.0)
    coords = np.array([v.co[:] for v in bm.verts])
    area = np.zeros(count)
    for face in bm.faces:
        share = face.calc_area() / len(face.verts)
        for vert in face.verts:
            area[vert.index] += share
    area = np.maximum(area, 1e-12)

    delta = coords[ends[:, 1]] - coords[ends[:, 0]]
    length = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(length, 1e-12)[:, None]
    block = (angle * length)[:, None, None] * unit[:, :, None] * unit[:, None, :]
    tensor = np.zeros((count, 3, 3))
    np.add.at(tensor, ends[:, 0], block / 2)
    np.add.at(tensor, ends[:, 1], block / 2)

    # Average over neighbours, so a ridge reads as one line and noise cancels.
    degree = np.zeros(count)
    np.add.at(degree, ends[:, 0], 1)
    np.add.at(degree, ends[:, 1], 1)
    mass = area.copy()
    for _ in range(SPREAD):
        total = tensor.copy()
        mix = mass.copy()
        np.add.at(total, ends[:, 0], tensor[ends[:, 1]])
        np.add.at(total, ends[:, 1], tensor[ends[:, 0]])
        np.add.at(mix, ends[:, 0], mass[ends[:, 1]])
        np.add.at(mix, ends[:, 1], mass[ends[:, 0]])
        tensor, mass = total, mix
    bend = tensor / mass[:, None, None]

    values, vectors = np.linalg.eigh(bend)
    order = np.argsort(-np.abs(values), axis=1)
    rows = np.arange(count)
    big = np.abs(values[rows, order[:, 0]])
    small = np.abs(values[rows, order[:, 1]])
    # Along a ridge and along the normal nothing bends, so two axes are near
    # zero: the one lying in the surface is the ridge.
    normal = np.zeros((count, 3))
    for vert in bm.verts:
        normal[vert.index] = vert.normal
    second = vectors[rows, :, order[:, 1]]
    third = vectors[rows, :, order[:, 2]]
    use_second = np.abs((second * normal).sum(1)) < np.abs((third * normal).sum(1))
    along = np.where(use_second[:, None], second, third)
    along = along - (along * normal).sum(1, keepdims=True) * normal
    norm = np.linalg.norm(along, axis=1)
    keep = (big * width > STRONG) & (big > ANISOTROPY * small) & (norm > 0.3)
    if not keep.any():
        return [], []
    index = np.flatnonzero(keep)
    if len(index) > MAX_SEEDS:
        index = index[:: len(index) // MAX_SEEDS + 1]
    direction = along[index] / norm[index, None]
    half = direction * (width * 0.4)
    first = coords[index] - half
    second = coords[index] + half
    power = np.clip(big[index] * width / STRONG, 1.0, 4.0)
    return np.stack([first, second], axis=1).tolist(), power.tolist()
