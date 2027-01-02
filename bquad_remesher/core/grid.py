"""Steps 3 and 4: place an even grid along the field and read the quads off it.

Every point of the surface agrees with its neighbours on where the corners of a
grid, lined up with the field, would fall. Points that agree on a corner become
one; corners one step apart are joined. Each cell found is then split into
quads, so the result is all quads whatever the shape of the cell.
"""

import numpy as np

SWEEPS = 6          # passes per level
FINE_SWEEPS = 40    # passes on the full mesh


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1), 1e-30)[..., None]


def _tangent(q, n):
    return _unit(q - n * _dot(q, n)[..., None])


class Level:
    def __init__(self, point, normal, way, size, area, edges, kind, line):
        self.point, self.normal, self.way = point, normal, way
        self.size, self.area = size, area
        self.kind, self.line = kind, line   # 0 free, 1 on a line, 2 corner
        n = len(point)
        both = np.concatenate([edges, edges[:, ::-1]])
        both = np.unique(both[both[:, 0] != both[:, 1]], axis=0)
        self.edges = both[both[:, 0] < both[:, 1]]
        degree = np.bincount(both[:, 0], minlength=n)
        self.near = np.full((n, max(1, degree.max(initial=1))), -1)
        start = np.concatenate([[0], np.cumsum(degree)])
        self.near[both[:, 0], np.arange(len(both)) - start[both[:, 0]]] = both[:, 1]
        colour = np.full(n, -1)
        for v in range(n):
            taken = {colour[u] for u in self.near[v] if u >= 0}
            c = 0
            while c in taken:
                c += 1
            colour[v] = c
        self.colours = [np.flatnonzero(colour == c) for c in range(colour.max() + 1)]


def _coarsen(level):
    """Merge neighbouring points in pairs."""
    a, b = level.edges.T
    score = _dot(level.normal[a], level.normal[b]) \
        * np.minimum(level.area[a], level.area[b]) \
        / np.maximum(np.maximum(level.area[a], level.area[b]), 1e-30)
    parent = np.full(len(level.point), -1)
    count = 0
    for k in np.argsort(-score, kind="stable"):
        u, v = a[k], b[k]
        if parent[u] < 0 and parent[v] < 0:
            parent[u] = parent[v] = count
            count += 1
    for v in np.flatnonzero(parent < 0):
        parent[v] = count
        count += 1
    # the point that is most held speaks for the pair
    order = np.lexsort((level.area, level.kind))
    lead = np.zeros(count, int)
    lead[parent[order]] = order
    area = np.bincount(parent, level.area, count)

    def mean(values):
        out = np.stack([np.bincount(parent, values[:, k] * level.area, count)
                        for k in range(values.shape[1])], axis=1)
        return out / np.maximum(area, 1e-30)[:, None]

    normal = _unit(mean(level.normal))
    kind = level.kind[lead]
    held = kind > 0
    point = mean(level.point)
    point[held] = level.point[lead][held]
    coarse = Level(point, normal, _tangent(level.way[lead], normal),
                   np.bincount(parent, level.size * level.area, count)
                   / np.maximum(area, 1e-30),
                   area, parent[level.edges], kind, level.line[lead])
    return coarse, parent


def _round(o, way, normal, size, point):
    """The grid corner through o that is nearest to point."""
    other = np.cross(normal, way)
    step = point - o
    return o + way * (np.round(_dot(way, step) / size) * size)[..., None] \
        + other * (np.round(_dot(other, step) / size) * size)[..., None]


def _match(level, o, i, j):
    """The closest pair among the grid corners of i and of j around their middle.

    Returns both corners and their grid coordinates.
    """
    size = (level.size[i] + level.size[j]) / 2
    middle = (level.point[i] + level.point[j]) / 2
    sets, steps = [], []
    for v in (i, j):
        way, normal = level.way[v], level.normal[v]
        other = np.cross(normal, way)
        gap = middle - o[v]
        base = np.stack([np.floor(_dot(way, gap) / size),
                         np.floor(_dot(other, gap) / size)], axis=1)
        step = base[:, None, :] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        sets.append(o[v][:, None, :] + size[:, None, None]
                    * (step[..., 0, None] * way[:, None, :]
                       + step[..., 1, None] * other[:, None, :]))
        steps.append(step)
    gaps = ((sets[0][:, :, None, :] - sets[1][:, None, :, :]) ** 2).sum(axis=-1)
    best = gaps.reshape(len(i), 16).argmin(axis=1)
    x, y = best // 4, best % 4
    rows = np.arange(len(i))
    return sets[0][rows, x], sets[1][rows, y], steps[0][rows, x], steps[1][rows, y]


def _hold(level, o, v):
    """Keep corners of line points on their line, and corner points in place."""
    on = v[level.kind[v] == 1]
    along = level.line[on]
    o[on] = level.point[on] \
        + along * _dot(o[on] - level.point[on], along)[:, None]
    fixed = v[level.kind[v] == 2]
    o[fixed] = level.point[fixed]


def _smooth(level, o, sweeps):
    for _ in range(sweeps):
        for group in level.colours:
            weight = np.zeros(len(group))
            for k in range(level.near.shape[1]):
                other = level.near[group, k]
                have = other >= 0
                if not have.any():
                    break
                i, j = group[have], other[have]
                mine, theirs, _, _ = _match(level, o, i, j)
                # a held neighbour counts for more
                pull = 1.0 + 3.0 * (level.kind[j] > 0)
                w = weight[have][:, None]
                value = (mine * w + theirs * pull[:, None]) / (w + pull[:, None])
                n = level.normal[i]
                o[i] = value - n * _dot(n, value - level.point[i])[:, None]
                weight[have] += pull
            o[group] = _round(o[group], level.way[group], level.normal[group],
                              level.size[group], level.point[group])
            _hold(level, o, group)


def positions(points, faces, ways, size, locked=()):
    """One grid corner per vertex. ways is a direction per face."""
    points = np.asarray(points, float)
    faces = np.asarray(faces, int)
    n = len(points)
    corner = points[faces]
    cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    double = np.linalg.norm(cross, axis=1)
    normal, area = np.zeros((n, 3)), np.zeros(n)
    for k in range(3):
        np.add.at(normal, faces[:, k], cross)
        np.add.at(area, faces[:, k], double / 6)
    normal = _unit(normal)
    # directions of the faces around, turned by quarters to agree, averaged
    way = np.zeros((n, 3))
    for k in range(3):
        v = faces[:, k]
        way[v] = _tangent(ways, normal[v])
    total = np.zeros((n, 3))
    for k in range(3):
        v = faces[:, k]
        d = _tangent(ways, normal[v])
        options = np.stack([d, np.cross(normal[v], d), -d,
                            -np.cross(normal[v], d)], axis=1)
        pick = np.einsum("nij,nj->ni", options, way[v]).argmax(axis=1)
        np.add.at(total, v, options[np.arange(len(v)), pick])
    way = _tangent(total, normal)

    kind, line = np.zeros(n, int), np.zeros((n, 3))
    beside = {}
    for a, b in locked:
        beside.setdefault(int(a), set()).add(int(b))
        beside.setdefault(int(b), set()).add(int(a))
    for v, others in beside.items():
        out = [_unit(points[u] - points[v]) for u in others]
        if len(out) == 2 and out[0] @ out[1] < -0.5:
            kind[v], line[v] = 1, _unit(out[0] - out[1])
        elif len(out) == 1:
            kind[v], line[v] = 1, out[0]
        else:
            kind[v], line[v] = 2, out[0]
    held = kind > 0
    way[held] = _tangent(line[held], normal[held])

    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    levels = [Level(points, normal, way, np.asarray(size, float),
                    area, edges, kind, line)]
    parents = []
    while len(levels[-1].point) > 100 and len(levels) < 14:
        coarse, parent = _coarsen(levels[-1])
        if len(coarse.point) > 0.8 * len(levels[-1].point):
            break
        levels.append(coarse)
        parents.append(parent)
    o = levels[-1].point.copy()
    for depth in range(len(levels) - 1, -1, -1):
        level = levels[depth]
        if depth < len(levels) - 1:
            o = o[parents[depth]]
            o -= level.normal * _dot(level.normal, o - level.point)[:, None]
            o = _round(o, level.way, level.normal, level.size, level.point)
            _hold(level, o, np.arange(len(o)))
        _smooth(level, o, FINE_SWEEPS if depth == 0 else SWEEPS)
    return levels[0], o


def cells(level, o):
    """Join the corners into a mesh. Returns (points, normals, faces)."""
    i, j = level.edges.T
    _, _, a, b = _match(level, o, i, j)
    size = (level.size[i] + level.size[j]) / 2
    wi, ni = level.way[i], level.normal[i]
    ti = np.cross(ni, wi)
    wj, nj = level.way[j], level.normal[j]
    tj = np.cross(nj, wj)
    apart = a[:, :1] * wi + a[:, 1:] * ti - b[:, :1] * wj - b[:, 1:] * tj
    steps = np.abs(np.round(_dot(apart, wi))) + np.abs(np.round(_dot(apart, ti)))
    gap = np.linalg.norm(o[i] - o[j], axis=1) / size
    # the corners themselves have to agree with the count of steps
    steps = np.where(gap < 0.4, 0, np.where(gap > 1.6, 2, np.maximum(steps, 1)))

    n = len(o)
    root = np.arange(n)
    total, weight = o.copy(), np.where(level.kind > 0, 100.0, 1.0)
    total = total * weight[:, None]

    def find(v):
        while root[v] != v:
            root[v] = root[root[v]]
            v = root[v]
        return v

    for k in np.argsort(gap):
        if steps[k] != 0:
            continue
        u, v = find(i[k]), find(j[k])
        if u != v and np.linalg.norm(total[u] / weight[u]
                                     - total[v] / weight[v]) < 0.9 * size[k]:
            root[v] = u
            total[u] += total[v]
            weight[u] += weight[v]
    roots = np.array([find(v) for v in range(n)])
    ids, node = np.unique(roots, return_inverse=True)
    point = total[ids] / weight[ids][:, None]
    held = {(min(u, v), max(u, v)) for u, v in zip(
        node[i[(level.kind[i] > 0) & (level.kind[j] > 0)]].tolist(),
        node[j[(level.kind[i] > 0) & (level.kind[j] > 0)]].tolist())}
    normal = np.zeros((len(ids), 3))
    np.add.at(normal, node, level.normal)
    normal = _unit(normal)
    scale = np.zeros(len(ids))
    np.maximum.at(scale, node, level.size)

    near = [set() for _ in ids]
    for u, v in zip(node[i[steps == 1]], node[j[steps == 1]]):
        if u != v and np.linalg.norm(point[u] - point[v]) \
                < 1.6 * max(scale[u], scale[v]):
            near[u].add(int(v))
            near[v].add(int(u))

    def unlink(u, v):
        near[u].discard(v)
        near[v].discard(u)

    # leftovers: a diagonal across a square cell, then loose and passing points
    for u in range(len(ids)):
        for v in sorted(near[u]):
            if v < u or v not in near[u]:
                continue
            common = near[u] & near[v]
            length = np.linalg.norm(point[u] - point[v])
            if len(common) == 2 and all(
                    length > 1.15 * max(np.linalg.norm(point[c] - point[u]),
                                        np.linalg.norm(point[c] - point[v]))
                    for c in common):
                unlink(u, v)
    def tidy():
        """Drop loose ends and points that a line only passes through."""
        loose = [u for u in range(len(ids)) if len(near[u]) < 3]
        while loose:
            u = loose.pop()
            if len(near[u]) == 1:
                v = next(iter(near[u]))
                unlink(u, v)
                loose.append(v)
            elif len(near[u]) == 2:
                v, w = near[u]
                unlink(u, v)
                unlink(u, w)
                if w not in near[v]:
                    near[v].add(w)
                    near[w].add(v)
                loose += [v, w]

    def walk():
        around = []
        for u in range(len(ids)):
            others = np.array(sorted(near[u]), int)
            if len(others):
                x = _tangent(point[others[0]] - point[u], normal[u])
                y = np.cross(normal[u], x)
                out = point[others] - point[u]
                others = others[np.argsort(np.arctan2(out @ y, out @ x))]
            around.append(others.tolist())
        place = [{v: k for k, v in enumerate(ring)} for ring in around]
        seen, faces = set(), []
        for u in range(len(ids)):
            for v in around[u]:
                face, a, b = [], u, v
                while (a, b) not in seen:
                    seen.add((a, b))
                    face.append(a)
                    a, b = b, around[b][place[b][a] - 1]
                if face:
                    faces.append(face)
        return faces

    def length(u, v):
        return np.linalg.norm(point[u] - point[v])

    tidy()
    for _ in range(20):
        faces = walk()
        drop = set()
        # an edge with the same cell on both sides leads nowhere
        for face in faces:
            sides = {(face[k - 1], face[k]) for k in range(len(face))}
            drop |= {(min(a, b), max(a, b)) for a, b in sides if (b, a) in sides}
        if not drop:
            # two triangles about their longest side are one cell cut in two
            triangles = {}
            for f, face in enumerate(faces):
                if len(face) == 3:
                    k = max(range(3), key=lambda k: length(face[k - 1], face[k]))
                    a, b = face[k - 1], face[k]
                    triangles.setdefault((min(a, b), max(a, b)), []).append(f)
            drop = {edge for edge, pair in triangles.items()
                    if len(pair) == 2 and edge not in held}
        if not drop:
            break
        for a, b in drop:
            unlink(a, b)
        tidy()
    faces = [f for f in walk() if len(f) >= 3]
    fixed = {int(v) for v in node[level.kind > 0]}
    return point, normal, faces, fixed


def close_strips(points, faces, fixed=(), longest=6):
    """Take out short strips of quads that run between two odd cells.

    Collapsing every rung of a strip from a triangle to a triangle or a
    pentagon removes the strip, the triangle and one point of the other end.
    """
    points = np.array(points, float)
    faces = [list(f) for f in faces]
    fixed = set(fixed)
    while True:
        sides = {}
        for f, face in enumerate(faces):
            for k in range(len(face)):
                a, b = face[k], face[(k + 1) % len(face)]
                sides.setdefault((min(a, b), max(a, b)), []).append(f)

        def strip(start, k):
            """Rungs from side k of a triangle to the next odd cell."""
            f, face = start, faces[start]
            rungs = [(face[k], face[(k + 1) % len(face)])]
            seen = {start}
            while len(rungs) <= longest:
                a, b = rungs[-1]
                pair = sides[min(a, b), max(a, b)]
                if len(pair) != 2:
                    return None
                f = pair[1] if pair[0] == f else pair[0]
                if f in seen:
                    return None
                seen.add(f)
                face = faces[f]
                if len(face) == 3 or len(face) == 5:
                    return rungs, seen
                if len(face) != 4:
                    return None
                i = next(i for i in range(4)
                         if {face[i], face[(i + 1) % 4]} == {a, b})
                rungs.append((face[(i + 3) % 4], face[(i + 2) % 4]))
            return None

        near = {}
        for a, b in sides:
            near.setdefault(a, set()).add(b)
            near.setdefault(b, set()).add(a)
        found = []
        for f, face in enumerate(faces):
            if len(face) == 3:
                for k in range(3):
                    out = strip(f, k)
                    if out:
                        found.append((len(out[0]), f, k, out))
        found.sort(key=lambda item: item[:3])
        busy, root, gone = set(), {}, set()
        for _, _, _, (rungs, cells_) in found:
            ends = [v for rung in rungs for v in rung]
            if len(set(ends)) != len(ends) or cells_ & busy:
                continue
            if any(a in fixed and b in fixed for a, b in rungs):
                continue
            # no point may end up with a fan of edges
            if any(len((near[a] | near[b]) - set(ends)) > 4 for a, b in rungs):
                continue
            around = {g for g, face in enumerate(faces) if set(face) & set(ends)}
            if around & busy:
                continue
            busy |= around
            for a, b in rungs:
                if b in fixed:
                    a, b = b, a
                if a not in fixed:
                    points[a] = (points[a] + points[b]) / 2
                root[b] = a
            gone.add(len(gone))
        if not gone:
            return points, faces
        out = []
        for face in faces:
            face = [root.get(v, v) for v in face]
            face = [v for k, v in enumerate(face) if v != face[k - 1]]
            if len(face) >= 3:
                out.append(face)
        faces = out


def split(points, faces, fixed=()):
    """Each cell into one quad per corner, about its middle.

    Returns the points, the quads and which points must not move.
    """
    fixed = set(fixed)
    points = [np.asarray(p, float) for p in points]
    middle = {}

    def half(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in middle:
            middle[key] = len(points)
            points.append((points[a] + points[b]) / 2)
        return middle[key]

    quads = []
    for face in faces:
        centre = len(points)
        points.append(sum(points[v] for v in face) / len(face))
        for k, v in enumerate(face):
            quads.append([v, half(v, face[(k + 1) % len(face)]), centre,
                          half(face[k - 1], v)])
    used = sorted({v for q in quads for v in q})
    index = {v: k for k, v in enumerate(used)}
    held = fixed | {m for (a, b), m in middle.items() if a in fixed and b in fixed}
    return (np.array([points[v] for v in used]),
            [[index[v] for v in q] for q in quads],
            [index[v] for v in held if v in index])


def relax(points, quads, fixed=(), rounds=15):
    """Even the quads out along the surface."""
    points = np.array(points, float)
    Q = np.asarray(quads, int)
    edges = np.unique(np.sort(Q[:, [0, 1, 1, 2, 2, 3, 3, 0]].reshape(-1, 2),
                              axis=1), axis=0)
    a, b = edges.T
    free = np.ones(len(points), bool)
    free[list(fixed)] = False
    degree = np.maximum(np.bincount(edges.ravel(), minlength=len(points)), 1)
    for _ in range(rounds):
        normal = np.zeros_like(points)
        cross = np.cross(points[Q[:, 2]] - points[Q[:, 0]],
                         points[Q[:, 3]] - points[Q[:, 1]])
        for k in range(4):
            np.add.at(normal, Q[:, k], cross)
        normal = _unit(normal)
        total = np.zeros_like(points)
        np.add.at(total, a, points[b])
        np.add.at(total, b, points[a])
        step = total / degree[:, None] - points
        step -= normal * _dot(normal, step)[:, None]
        points[free] += 0.5 * step[free]
    return points


def remesh(points, faces, ways, density, target, locked=()):
    """About target quads with rows along ways, denser where density is above 1."""
    points = np.asarray(points, float)
    faces = np.asarray(faces, int)
    corner = points[faces]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0],
                                   corner[:, 2] - corner[:, 0]), axis=1) / 2
    share, count = np.zeros(len(points)), np.zeros(len(points))
    for k in range(3):
        np.add.at(share, faces[:, k], np.asarray(density) * area)
        np.add.at(count, faces[:, k], area)
    at = share / np.maximum(count, 1e-30)
    # cells are split into four, so their side is two quads long
    side = 2 * np.sqrt((area * np.asarray(density) ** 2).sum() / target)
    for _ in range(3):
        level, o = positions(points, faces, ways, side / at, locked)
        out, _, found, fixed = cells(level, o)
        out, found = close_strips(out, found, fixed)
        out, quads, held = split(out, found, fixed)
        quads = out, quads
        got = len(quads[1])
        print("grid: side %.4f gives %d" % (side, got), flush=True)
        if abs(got - target) < 0.12 * target:
            break
        side *= np.sqrt(got / target)
    return relax(quads[0], quads[1], held), quads[1]
