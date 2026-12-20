# SPDX-License-Identifier: GPL-3.0-or-later
"""Carry UVs, colours, vertex weights and shape keys over to the new mesh.

Everything is copied out of the original before remeshing, so nothing here
depends on the original still existing or being unchanged afterwards. Values
are read from the whole original, not the symmetry half, so an asymmetric
weight paint or texture layout stays asymmetric.
"""
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import closest_point_on_tri

UV_EPSILON = 1e-4


def _weights(point, a, b, c):
    """Barycentric weights of point (projected onto the triangle's plane)."""
    ab, ac, ap = b - a, c - a, point - a
    d00, d01, d11 = ab.dot(ab), ab.dot(ac), ac.dot(ac)
    d20, d21 = ap.dot(ab), ap.dot(ac)
    denom = d00 * d11 - d01 * d01
    if denom <= 1e-20:
        return 1.0, 0.0, 0.0
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return 1.0 - v - w, v, w


class Surface:
    """A triangulated mesh that can be asked what is at a given point."""

    def __init__(self, coords, triangles):
        self.coords = coords
        self.triangles = triangles
        self.tree = BVHTree.FromPolygons(coords, triangles, all_triangles=True)

    def triangle(self, point):
        return self.tree.find_nearest(point)[2]

    def normal(self, index):
        a, b, c = (self.coords[i] for i in self.triangles[index])
        return (b - a).cross(c - a).normalized()

    def weights(self, index, point, clamp=True):
        a, b, c = (self.coords[i] for i in self.triangles[index])
        if clamp:
            point = closest_point_on_tri(point, a, b, c)
        return _weights(point, a, b, c)


def _scaled(coords, scale):
    return [Vector((c.x * scale.x, c.y * scale.y, c.z * scale.z)) for c in coords]


def mark_uv_borders(bm):
    """Tag as seams the edges where the active UV layer is split."""
    layer = bm.loops.layers.uv.active
    if layer is None:
        return
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        ends = []
        for face in edge.link_faces:
            ends.append({l.vert: l[layer].uv for l in face.loops if l.vert in edge.verts})
        if any((ends[0][v] - ends[1][v]).length > UV_EPSILON for v in edge.verts):
            edge.seam = True


class Data:
    """Data captured from the original object."""

    def __init__(self):
        self.surface = None
        self.loops = []  # per triangle, three loop indices
        self.islands = []  # per triangle, UV island number
        self.uvs = {}
        self.active_uv = None
        self.colors = {}  # name -> (data type, domain, values)
        self.active_color = None
        self.attributes = {}  # name -> (data type, domain, values)
        self.triangle_face = []  # per triangle, the polygon it came from
        self.groups = []  # (name, locked)
        self.weights = []  # per vertex, {group index: weight}
        self.key_surface = None
        self.keys = []  # one dict per shape key, the reference key first


ATTRIBUTE_TYPES = ("FLOAT", "INT", "BOOLEAN", "FLOAT_VECTOR")


def _copyable(mesh, attribute):
    """Is this a custom per-point or per-face attribute worth carrying over?"""
    if attribute.domain not in ("POINT", "FACE") or attribute.is_required:
        return False
    if attribute.data_type not in ATTRIBUTE_TYPES:
        return False
    if attribute.name == "material_index" or mesh.color_attributes.get(attribute.name):
        return False  # handled elsewhere
    return attribute.name == ".sculpt_mask" or not attribute.name.startswith(".")


def capture(obj, mesh, scale, settings):
    """mesh is the evaluated mesh the remesh is made from."""
    data = Data()
    mesh.calc_loop_triangles()
    coords = _scaled([v.co for v in mesh.vertices], scale)
    triangles = [tuple(t.vertices) for t in mesh.loop_triangles]
    data.surface = Surface(coords, triangles)
    data.loops = [tuple(t.loops) for t in mesh.loop_triangles]

    if settings.keep_uvs and mesh.uv_layers:
        for layer in mesh.uv_layers:
            data.uvs[layer.name] = [Vector(d.vector) for d in layer.uv]
        data.active_uv = mesh.uv_layers.active.name
        data.islands = _islands(mesh, data.uvs[data.active_uv])

    if settings.keep_colors:
        for attribute in mesh.color_attributes:
            data.colors[attribute.name] = (
                attribute.data_type, attribute.domain,
                [tuple(d.color) for d in attribute.data])
        if mesh.color_attributes.active_color is not None:
            data.active_color = mesh.color_attributes.active_color.name

    if settings.keep_attributes:
        data.triangle_face = [t.polygon_index for t in mesh.loop_triangles]
        for attribute in mesh.attributes:
            if not _copyable(mesh, attribute):
                continue
            if attribute.data_type == "FLOAT_VECTOR":
                values = [tuple(d.vector) for d in attribute.data]
            else:
                values = [d.value for d in attribute.data]
            data.attributes[attribute.name] = (
                attribute.data_type, attribute.domain, values)

    if settings.keep_weights and obj.vertex_groups:
        data.groups = [(g.name, g.lock_weight) for g in obj.vertex_groups]
        data.weights = [{g.group: g.weight for g in v.groups} for v in mesh.vertices]

    keys = obj.data.shape_keys
    if settings.keep_shape_keys and keys is not None:
        base = obj.data
        base.calc_loop_triangles()
        basis = keys.reference_key
        data.key_surface = Surface(
            _scaled([p.co for p in basis.data], scale),
            [tuple(t.vertices) for t in base.loop_triangles])
        ordered = [basis] + [k for k in keys.key_blocks if k != basis]
        for key in ordered:
            data.keys.append({
                "name": key.name,
                "offsets": [p.co - b.co for p, b in zip(key.data, basis.data)],
                "value": key.value,
                "min": key.slider_min,
                "max": key.slider_max,
                "mute": key.mute,
                "group": key.vertex_group,
                "relative": key.relative_key.name,
            })
    return data


def _islands(mesh, uvs):
    """Number each loop triangle with the UV island of its polygon."""
    parent = list(range(len(mesh.polygons)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}  # edge -> (polygon, {vertex: uv})
    for polygon in mesh.polygons:
        loops = list(polygon.loop_indices)
        for i, loop in enumerate(loops):
            after = loops[(i + 1) % len(loops)]
            first = mesh.loops[loop].vertex_index
            second = mesh.loops[after].vertex_index
            here = {first: uvs[loop], second: uvs[after]}
            key = (min(first, second), max(first, second))
            if key not in seen:
                seen[key] = (polygon.index, here)
                continue
            other, there = seen[key]
            if all((here[v] - there[v]).length <= UV_EPSILON for v in here):
                parent[root(polygon.index)] = root(other)
    return [root(t.polygon_index) for t in mesh.loop_triangles]


def apply(data, result, scale):
    """Write the captured data onto the new object."""
    mesh = result.data
    points = _scaled([v.co for v in mesh.vertices], scale)
    hits = []
    if data.weights or any(d[1] == "POINT" for d in data.colors.values()) \
            or any(d[1] == "POINT" for d in data.attributes.values()):
        for point in points:
            index = data.surface.triangle(point)
            hits.append((index, data.surface.weights(index, point)))
    _apply_corners(data, mesh, points)
    _apply_colors_points(data, mesh, hits)
    _apply_weights(data, result, hits)
    _apply_attributes(data, mesh, points, hits)
    _apply_keys(data, result, points)


def _mix(values, indices, weights):
    total = values[indices[0]] * weights[0]
    total += values[indices[1]] * weights[1]
    total += values[indices[2]] * weights[2]
    return total


def _facing(surface, normal, center, corners):
    """The original triangle this face lies on: near its middle and facing the
    same way, so a face beside a sharp edge does not read from the other side."""
    best = surface.triangle(center)
    best_fit = surface.normal(best).dot(normal)
    if best_fit > 0.9:
        return best
    for corner in corners:
        index = surface.triangle(corner.lerp(center, 0.5))
        fit = surface.normal(index).dot(normal)
        if fit > best_fit + 0.05:
            best, best_fit = index, fit
    return best


def _apply_corners(data, mesh, points):
    """UVs and per-corner colours."""
    colors = {n: d for n, d in data.colors.items() if d[1] == "CORNER"}
    if not data.uvs and not colors:
        return
    uv_out = {name: [None] * len(mesh.loops) for name in data.uvs}
    color_out = {name: [None] * len(mesh.loops) for name in colors}
    surface = data.surface
    for polygon in mesh.polygons:
        corners = [points[i] for i in polygon.vertices]
        center = sum(corners, Vector()) / len(corners)
        middle = _facing(surface, polygon.normal, center, corners)
        for loop, point in zip(polygon.loop_indices, corners):
            # Look slightly inside the face, so a corner on a seam reads from
            # the face's own side of it.
            index = surface.triangle(point.lerp(center, 0.15))
            if data.islands and data.islands[index] != data.islands[middle]:
                index = middle
            elif (surface.normal(index).dot(polygon.normal)
                    < surface.normal(middle).dot(polygon.normal) - 0.3):
                index = middle
            loops = data.loops[index]
            if data.uvs:
                weights = surface.weights(index, point, clamp=False)
                if not all(-0.5 <= w <= 1.5 for w in weights):
                    weights = surface.weights(index, point)
                for name, values in data.uvs.items():
                    uv_out[name][loop] = _mix(values, loops, weights)
            if colors:
                weights = surface.weights(index, point)
                for name, (_, _, values) in colors.items():
                    color_out[name][loop] = [
                        sum(values[loops[k]][c] * weights[k] for k in range(3))
                        for c in range(4)]
    for name, values in uv_out.items():
        layer = mesh.uv_layers.new(name=name, do_init=False)
        layer.uv.foreach_set("vector", [c for uv in values for c in uv])
    if data.active_uv:
        mesh.uv_layers.active = mesh.uv_layers[data.active_uv]
    for name, values in color_out.items():
        _new_color(mesh, data, name, values)


def _new_color(mesh, data, name, values):
    data_type, domain, _ = data.colors[name]
    existing = mesh.attributes.get(name)
    if existing is not None:
        mesh.attributes.remove(existing)
    attribute = mesh.color_attributes.new(name, data_type, domain)
    attribute.data.foreach_set("color", [c for color in values for c in color])
    if name == data.active_color:
        mesh.color_attributes.active_color = attribute


def _apply_colors_points(data, mesh, hits):
    for name, (_, domain, values) in data.colors.items():
        if domain != "POINT":
            continue
        out = []
        for index, weights in hits:
            corners = data.surface.triangles[index]
            out.append([sum(values[corners[k]][c] * weights[k] for k in range(3))
                        for c in range(4)])
        _new_color(mesh, data, name, out)


def _apply_attributes(data, mesh, points, hits):
    """Custom point and face attributes, from the nearest part of the original."""
    surface = data.surface
    for name, (data_type, domain, values) in data.attributes.items():
        if mesh.attributes.get(name) is not None:
            continue
        attribute = mesh.attributes.new(name, data_type, domain)
        out = []
        if domain == "POINT":
            for index, weights in hits:
                corners = surface.triangles[index]
                if data_type == "FLOAT":
                    out.append(sum(values[c] * w for c, w in zip(corners, weights)))
                elif data_type == "FLOAT_VECTOR":
                    out.append([sum(values[c][i] * w for c, w in zip(corners, weights))
                                for i in range(3)])
                else:  # a whole number or a flag does not blend
                    out.append(values[corners[max(range(3), key=weights.__getitem__)]])
        else:
            for polygon in mesh.polygons:
                center = sum((points[i] for i in polygon.vertices), Vector()) \
                    / len(polygon.vertices)
                out.append(values[data.triangle_face[surface.triangle(center)]])
        if data_type == "FLOAT_VECTOR":
            attribute.data.foreach_set("vector", [c for v in out for c in v])
        else:
            attribute.data.foreach_set("value", out)


def _apply_weights(data, result, hits):
    if not data.groups:
        return
    for name, locked in data.groups:
        result.vertex_groups.new(name=name).lock_weight = locked
    for vertex, (index, weights) in enumerate(hits):
        mixed = {}
        for corner, share in zip(data.surface.triangles[index], weights):
            for group, weight in data.weights[corner].items():
                mixed[group] = mixed.get(group, 0.0) + weight * share
        for group, weight in mixed.items():
            if weight > 1e-5 and group < len(result.vertex_groups):
                result.vertex_groups[group].add([vertex], min(weight, 1.0), "REPLACE")


def _apply_keys(data, result, points):
    if not data.keys:
        return
    surface = data.key_surface
    hits = []
    for point in points:
        index = surface.triangle(point)
        hits.append((surface.triangles[index], surface.weights(index, point)))
    rest = [v.co.copy() for v in result.data.vertices]
    made = {}
    for info in data.keys:
        key = result.shape_key_add(name=info["name"], from_mix=False)
        offsets = info["offsets"]
        coords = [co + _mix(offsets, corners, weights)
                  for co, (corners, weights) in zip(rest, hits)]
        key.data.foreach_set("co", [c for co in coords for c in co])
        key.slider_min = info["min"]
        key.slider_max = info["max"]
        key.value = info["value"]
        key.mute = info["mute"]
        key.vertex_group = info["group"]
        made[info["name"]] = key
    for info in data.keys:
        if info["relative"] in made:
            made[info["name"]].relative_key = made[info["relative"]]
