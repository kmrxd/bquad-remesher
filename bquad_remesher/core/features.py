"""Step 1: find the lines the quads have to follow.

Creases are where the surface bends much more in one direction than around it:
ridges stick out, valleys go in. Works on any triangle mesh.
"""

import numpy as np

SCALE = 0.28    # curvature is averaged over this many quads
STRONG = 0.35   # radians turned within one quad that start a line
WEAK = 0.14     # and that let it go on
STANDOUT = 0.25 # share of its bend a crease has to have above the surroundings
AROUND = 1.5    # quads over which the surroundings are taken
SHORTEST = 2.0  # quads
HARD = 35.0     # degrees between two faces that make a hard edge
SOFTER = 20.0   # and that let such a line go on
BRIDGE = 1.6    # gap, in quads, that two pieces of one line are joined across
APART = 0.8     # quads between two lines that run side by side


class Mesh:
    def __init__(self, points, faces):
        self.points = np.asarray(points, float)
        self.faces = np.asarray(faces, int)
        corner = self.points[self.faces]
        face_normal = np.cross(corner[:, 1] - corner[:, 0],
                               corner[:, 2] - corner[:, 0])
        self.area = np.linalg.norm(face_normal, axis=1).sum() / 2
        normals = np.zeros_like(self.points)
        for k in range(3):
            np.add.at(normals, self.faces[:, k], face_normal)
        self.normals = normals / np.maximum(
            np.linalg.norm(normals, axis=1), 1e-30)[:, None]
        edges = np.sort(np.concatenate(
            [self.faces[:, [k, (k + 1) % 3]] for k in range(3)]), axis=1)
        self.edges = np.unique(edges, axis=0)
        self.spacing = np.linalg.norm(
            self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]],
            axis=1).mean()
        both = np.concatenate([self.edges, self.edges[:, ::-1]])
        both = both[np.argsort(both[:, 0])]
        start = np.searchsorted(both[:, 0], np.arange(len(self.points) + 1))
        self.near = [both[start[v]:start[v + 1], 1] for v in range(len(points))]

    def smooth(self, values, distance):
        """Average over about that distance."""
        rounds = max(1, int(round((distance / self.spacing) ** 2)))
        a, b = self.edges.T
        count = np.ones(len(self.points))
        np.add.at(count, a, 1)
        np.add.at(count, b, 1)
        count = count.reshape((-1,) + (1,) * (values.ndim - 1))
        for _ in range(rounds):
            total = values.copy()
            np.add.at(total, a, values[b])
            np.add.at(total, b, values[a])
            values = total / count
        return values


def curvature(mesh, width):
    """Strongest signed curvature at each point and the direction it acts in.

    Positive is a ridge, negative a valley.
    """
    normals = mesh.normals
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = np.cross(normals, helper)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(normals, u)
    # least squares fit of a symmetric 2x2 tensor to the normal changes
    matrix = np.zeros((len(normals), 3, 3))
    right = np.zeros((len(normals), 3))
    a, b = mesh.edges.T
    step = mesh.points[b] - mesh.points[a]
    change = normals[b] - normals[a]
    length = np.maximum(np.linalg.norm(step, axis=1), 1e-30)
    for at, sign in ((a, 1.0), (b, -1.0)):
        x = (step * u[at]).sum(1) * sign / length
        y = (step * v[at]).sum(1) * sign / length
        along = (change * step).sum(1) / length ** 2
        row = np.stack([x * x, 2 * x * y, y * y], axis=1)
        np.add.at(matrix, at, row[:, :, None] * row[:, None, :])
        np.add.at(right, at, row * along[:, None])
    matrix += np.eye(3) * 1e-6
    fit = np.linalg.solve(matrix, right[..., None])[..., 0]
    # average as 3d tensors, which needs no common frame
    uu, uv, vv = (
        u[:, :, None] * u[:, None, :],
        u[:, :, None] * v[:, None, :] + v[:, :, None] * u[:, None, :],
        v[:, :, None] * v[:, None, :])
    tensor = (fit[:, 0, None, None] * uu + fit[:, 1, None, None] * uv
              + fit[:, 2, None, None] * vv)
    tensor = mesh.smooth(tensor.reshape(len(normals), 9), SCALE * width)
    tensor = tensor.reshape(-1, 3, 3)
    frame = np.stack([u, v], axis=1)
    small = frame @ tensor @ frame.transpose(0, 2, 1)
    values, vectors = np.linalg.eigh(small)
    pick = np.abs(values).argmax(axis=1)
    index = np.arange(len(normals))
    strength = values[index, pick]
    across = np.einsum("ni,nij->nj", vectors[index, :, pick], frame)
    return strength, across


def crests(mesh, strength, across, width):
    """Points where the bend is strongest, going across the fold.

    Returns their indices and their positions, moved onto the top of the fold.
    """
    turn = np.abs(strength) * width
    reach = 1.5 * mesh.spacing
    # a round part bends as much all over, so none of it is a crease
    usual = mesh.smooth(turn, AROUND * width)
    stands = turn - usual > STANDOUT * turn
    found, where = [], []
    for v in np.flatnonzero((turn > WEAK) & stands):
        near = mesh.near[v]
        ring = np.unique(np.concatenate([near] + [mesh.near[n] for n in near]))
        offset = (mesh.points[ring] - mesh.points[v]) @ across[v]
        side = []
        for sign in (1, -1):
            d = offset * sign
            mine = ring[(d > 0.5 * reach) & (d < 1.8 * reach)]
            same = mine[np.sign(strength[mine]) == np.sign(strength[v])]
            side.append(turn[same].mean() if len(same) else 0.0)
        ahead, behind = side
        if turn[v] >= ahead and turn[v] >= behind:
            bend = ahead - 2 * turn[v] + behind
            shift = 0.5 * (behind - ahead) / bend if bend < -1e-12 else 0.0
            found.append(v)
            where.append(mesh.points[v]
                         + across[v] * reach * np.clip(shift, -0.5, 0.5))
    return np.array(found, int), np.array(where).reshape(-1, 3)


def trace(mesh, found, where, strength, across, width):
    """Join the crest points into lines. Returns [(points, sign, turn)]."""
    turn = np.abs(strength[found]) * width
    sign = np.sign(strength[found])
    along = np.cross(mesh.normals[found], across[found])
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-30)[:, None]
    jump = max(3 * mesh.spacing, 0.4 * width)
    cell = np.floor(where / jump).astype(int)
    grid = {}
    for i, key in enumerate(map(tuple, cell)):
        grid.setdefault(key, []).append(i)

    def around(i):
        out = []
        for offset in np.ndindex(3, 3, 3):
            out += grid.get(tuple(cell[i] + np.array(offset) - 1), [])
        return np.array(out)

    used = np.zeros(len(found), bool)
    close = 0.45 * width  # no second line this near to one

    def walk(start, way):
        path, i = [], start
        while True:
            others = around(i)
            step = where[others] - where[i]
            distance = np.linalg.norm(step, axis=1)
            ahead = (step @ way) / np.maximum(distance, 1e-30)
            fine = (~used[others]) & (sign[others] == sign[start]) \
                & (distance < jump) & (distance > 0.6 * mesh.spacing) \
                & (ahead > 0.75) & (np.abs(along[others] @ way) > 0.6)
            if not fine.any():
                return path
            score = np.where(fine, ahead ** 4 * turn[others], -1.0)
            j = others[score.argmax()]
            used[others[distance <= max(distance[score.argmax()], 1e-30)]] = True
            used[j] = True
            path.append(j)
            new = where[j] - where[i]
            way = 0.6 * way + 0.4 * new / np.linalg.norm(new)
            way /= np.linalg.norm(way)
            i = j

    lines = []
    for start in np.argsort(-turn):
        if used[start] or turn[start] < STRONG:
            continue
        used[start] = True
        path = walk(start, -along[start])[::-1] + [start] \
            + walk(start, along[start])
        curve = where[path]
        length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
        for p in curve:
            used |= (np.linalg.norm(where - p, axis=1) < close) \
                & (sign == sign[start])
        if length >= 0.6 * width:
            lines.append((curve, int(sign[start]), float(turn[path].mean())))
    return tidy(join(lines, width), width)


def _length(curve):
    return np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()


def _heading(curve, width):
    """The way the line is going where it ends."""
    k = len(curve) - 2
    while k > 0 and np.linalg.norm(curve[-1] - curve[k]) < 0.8 * width:
        k -= 1
    step = curve[-1] - curve[k]
    return step / max(np.linalg.norm(step), 1e-30)


def join(lines, width):
    """Join pieces of one line that stop just short of each other."""
    lines = list(lines)
    while True:
        best = None
        for i, (a, sign, turn) in enumerate(lines):
            for j, (b, other, _) in enumerate(lines):
                if j <= i or sign != other:
                    continue
                for first in (a, a[::-1]):
                    for second in (b, b[::-1]):
                        gap = second[0] - first[-1]
                        distance = np.linalg.norm(gap)
                        if distance > BRIDGE * width:
                            continue
                        out = _heading(first, width)
                        on = -_heading(second[::-1], width)
                        way = gap / max(distance, 1e-30)
                        straight = out @ on
                        if straight < 0.6 or (distance > 0.3 * width
                                              and min(out @ way, on @ way) < 0.7):
                            continue
                        score = distance / width + 2 * (1 - straight)
                        if best is None or score < best[0]:
                            best = score, i, j, np.concatenate([first, second])
        if best is None:
            return lines
        _, i, j, curve = best
        lines[i] = curve, lines[i][1], (lines[i][2] + lines[j][2]) / 2
        del lines[j]


def tidy(lines, width):
    """Smooth the lines and drop short ones and doubles."""
    kept = []
    # longest and sharpest first
    for curve, sign, turn in sorted(lines, key=lambda l: -_length(l[0]) * l[2]):
        alone = np.ones(len(curve), bool)
        for other, same, _ in kept:
            if same == sign:
                gap = np.linalg.norm(curve[:, None] - other[None], axis=2)
                alone &= gap.min(axis=1) > APART * width
        # the longest stretch that is not beside another line
        ends = np.flatnonzero(np.diff(np.concatenate([[0], alone, [0]])))
        runs = [curve[a:b] for a, b in zip(ends[::2], ends[1::2]) if b - a > 1]
        if not runs:
            continue
        curve = max(runs, key=_length).copy()
        if _length(curve) < SHORTEST * width:
            continue
        for _ in range(8):
            curve[1:-1] = (curve[:-2] + 2 * curve[1:-1] + curve[2:]) / 4
        kept.append((curve, sign, turn))
    return kept


def hard_edges(mesh, width):
    """Lines along edges where two faces meet at a sharp angle."""
    corner = mesh.points[mesh.faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    edges = np.sort(np.concatenate(
        [mesh.faces[:, [k, (k + 1) % 3]] for k in range(3)]), axis=1)
    owner = np.tile(np.arange(len(mesh.faces)), 3)
    order = np.lexsort(edges.T)
    edges, owner = edges[order], owner[order]
    twin = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    cosine = (normal[owner[twin]] * normal[owner[twin + 1]]).sum(axis=1)
    some = cosine < np.cos(np.radians(SOFTER))
    sure = cosine < np.cos(np.radians(HARD))
    links = {}
    for a, b in edges[twin[some]]:
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    # only the chains that are hard somewhere
    keep, todo = set(), [v for v in edges[twin[sure]].ravel().tolist()]
    while todo:
        v = todo.pop()
        if v not in keep:
            keep.add(v)
            todo += links[v]
    links = {v: near for v, near in links.items() if v in keep}
    lines = []
    # from the ends and branchings first, then whatever rings are left
    for start in sorted(links, key=lambda v: len(links[v]) == 2):
        while links[start]:
            path = [start]
            while links[path[-1]]:
                here = path[-1]
                near = list(links[here])
                if len(path) == 1:
                    step = near[0]
                else:
                    # straight on, through any branching
                    way = mesh.points[here] - mesh.points[path[-2]]
                    ways = mesh.points[near] - mesh.points[here]
                    ahead = ways @ way / np.maximum(
                        np.linalg.norm(ways, axis=1) * np.linalg.norm(way),
                        1e-30)
                    if ahead.max() < 0.3:
                        break
                    step = near[ahead.argmax()]
                links[here].discard(step)
                links[step].discard(here)
                path.append(step)
            curve = mesh.points[path].copy()
            if _length(curve) >= SHORTEST * width:
                # take out the zig-zag of following triangle sides
                for _ in range(6):
                    curve[1:-1] = (curve[:-2] + 2 * curve[1:-1] + curve[2:]) / 4
                lines.append(curve)
    return lines


def creases(points, faces, quads):
    """The crease lines of a mesh that is going to get about that many quads.

    Returns [(points, sign, turn)]: sign is 1 for a ridge, -1 for a valley and
    0 for a hard edge.
    """
    mesh = Mesh(points, faces)
    width = np.sqrt(mesh.area / quads)
    strength, across = curvature(mesh, width)
    found, where = crests(mesh, strength, across, width)
    hard = [(curve, 0, 1.0) for curve in hard_edges(mesh, width)]
    soft = []
    for curve, sign, turn in trace(mesh, found, where, strength, across, width):
        # a hard edge is already a line of its own
        if not any(np.linalg.norm(curve[:, None] - other[None], axis=2)
                   .min(axis=1).mean() < APART * width for other, _, _ in hard):
            soft.append((curve, sign, turn))
    return hard + soft
