# SPDX-License-Identifier: GPL-3.0-or-later
"""Guide strokes: curves the quad edges should follow.

Each guide is turned into a chain of mesh edges which QuadWild then treats as a
feature line. The points of that chain are pulled onto the stroke so the line is
smooth rather than following the triangles' zigzag.
"""
import heapq

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

COLLECTION = "BQuad Guides"
# Points farther than this from the surface (the mesh is about 2 across after
# scaling) are not meant for this mesh.
MAX_DISTANCE = 0.12


def guide_objects(scene):
    collection = scene.bquad.guides
    if collection is None or not scene.bquad.use_guides:
        return []
    return [o for o in collection.all_objects
            if o.type == "CURVE" and not o.hide_viewport]


def read(scene, obj, depsgraph):
    """Return each guide as a list of points in obj's local coordinates."""
    to_local = obj.matrix_world.inverted_safe()
    lines = []
    for guide in guide_objects(scene):
        evaluated = guide.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        matrix = to_local @ guide.matrix_world
        coords = [matrix @ v.co for v in mesh.vertices]
        lines += [[coords[i] for i in chain]
                  for chain in _chains([tuple(e.vertices) for e in mesh.edges])]
        evaluated.to_mesh_clear()
    return lines


def _chains(edges):
    """Join curve edges back into one vertex list per spline."""
    near = {}
    for a, b in edges:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    used, chains = set(), []
    # Open splines from their ends first, then whatever is left is cyclic.
    for start in sorted(near, key=lambda v: (len(near[v]) != 1, v)):
        if start in used:
            continue
        chain, previous = [start], None
        used.add(start)
        while True:
            step = [v for v in near[chain[-1]] if v != previous and v not in used]
            if not step:
                break
            previous = chain[-1]
            chain.append(step[0])
            used.add(step[0])
        if len(chain) > 2 and chain[0] in near[chain[-1]]:
            chain.append(chain[0])
        if len(chain) > 1:
            chains.append(chain)
    return chains


def _resample(points, step):
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        count = max(int((b - a).length / step) + 1, 1)
        out += [a.lerp(b, (i + 1) / count) for i in range(count)]
    return out


def _on_surface(points, surface, step):
    """Project a stroke onto the mesh, splitting it where it leaves the mesh."""
    pieces = [[]]
    for point in _resample(points, step):
        hit = surface.find_nearest(point, MAX_DISTANCE)[0]
        if hit is None:
            pieces.append([])
        else:
            pieces[-1].append(hit)
    return [p for p in pieces if len(p) > 1]


def on_mesh(bm, lines):
    """The parts of the strokes that lie on the mesh, projected onto it."""
    bm.edges.ensure_lookup_table()
    length = sum(e.calc_length() for e in bm.edges) / len(bm.edges)
    surface = BVHTree.FromBMesh(bm)
    return [stroke for line in lines
            for stroke in _on_surface(line, surface, length / 2)]


def insert(bm, feature, lines):
    """Mark feature edges along the guides. Returns how many strokes were used."""
    if not lines:
        return 0
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    length = sum(e.calc_length() for e in bm.edges) / len(bm.edges)
    surface = BVHTree.FromBMesh(bm)
    nearest = KDTree(len(bm.verts))
    for vert in bm.verts:
        nearest.insert(vert.co, vert.index)
    nearest.balance()

    used = 0
    for line in lines:
        for stroke in _on_surface(line, surface, length / 2):
            if _insert_stroke(bm, feature, stroke, nearest, length):
                used += 1
    bm.normal_update()
    return used


def _insert_stroke(bm, feature, stroke, nearest, length):
    on_stroke = KDTree(len(stroke))
    for i, point in enumerate(stroke):
        on_stroke.insert(point, i)
    on_stroke.balance()

    path = []
    for point in stroke:
        index = nearest.find(point)[1]
        if not path:
            path.append(index)
        elif index != path[-1]:
            path += _route(bm, path[-1], index, on_stroke, length)[1:]
    path = _without_spurs(path)
    if len(path) < 3:
        return False
    for a, b in zip(path, path[1:]):
        edge = bm.edges.get((bm.verts[a], bm.verts[b]))
        if edge is not None:
            edge[feature] = 1
    _straighten(bm, feature, path, stroke)
    return True


def _route(bm, start, goal, on_stroke, length):
    """Shortest edge path that stays close to the stroke."""
    best = {start: 0.0}
    came = {}
    queue = [(0.0, start)]
    while queue:
        cost, here = heapq.heappop(queue)
        if here == goal:
            break
        if cost > best[here]:
            continue
        for edge in bm.verts[here].link_edges:
            other = edge.other_vert(bm.verts[here])
            away = on_stroke.find(other.co)[2] / length
            total = cost + edge.calc_length() * (1 + 4 * away * away)
            if total < best.get(other.index, float("inf")):
                best[other.index] = total
                came[other.index] = here
                heapq.heappush(queue, (total, other.index))
    path = [goal]
    while path[-1] != start:
        if path[-1] not in came:
            return [start]  # separate piece of the mesh
        path.append(came[path[-1]])
    return path[::-1]


def _without_spurs(path):
    """Remove little back-and-forth loops, but keep a closed stroke closed."""
    out, position = [], {}
    for i, index in enumerate(path):
        if index in position:
            closing = position[index] == 0 and len(out) > 8 and i >= len(path) - 3
            if closing:
                out.append(index)
                break
            for dropped in out[position[index] + 1:]:
                del position[dropped]
            del out[position[index] + 1:]
        else:
            position[index] = len(out)
            out.append(index)
    return out


def _straighten(bm, feature, path, stroke):
    """Slide the chain's points onto the stroke without folding triangles."""
    for index in path:
        vert = bm.verts[index]
        others = [e for e in vert.link_edges
                  if (e[feature] or len(e.link_faces) != 2)
                  and e.other_vert(vert).index not in path]
        if others or vert.is_boundary:
            continue  # it already belongs to another feature line
        target = _closest_on_line(vert.co, stroke)
        for share in (1.0, 0.6, 0.3):
            point = vert.co.lerp(target, share)
            if not _folds(vert, point):
                vert.co = point
                break


def _closest_on_line(point, line):
    best = None
    for a, b in zip(line, line[1:]):
        ab = b - a
        t = 0.0 if ab.length_squared == 0 else (point - a).dot(ab) / ab.length_squared
        candidate = a + ab * min(max(t, 0.0), 1.0)
        if best is None or (candidate - point).length_squared < best[0]:
            best = ((candidate - point).length_squared, candidate)
    return best[1]


def _folds(vert, target):
    for face in vert.link_faces:
        face.normal_update()
        points = [target if v == vert else v.co for v in face.verts]
        normal = (points[1] - points[0]).cross(points[2] - points[0])
        if normal.length < 1e-9 or normal.normalized().dot(face.normal) < 0.5:
            return True
    return False


class BQUAD_OT_draw_guide(bpy.types.Operator):
    """Draw strokes on the mesh that the quads should follow"""
    bl_idname = "bquad.draw_guide"
    bl_label = "Draw Guide"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return context.mode == "OBJECT" and obj is not None and obj.type == "MESH"

    def execute(self, context):
        settings = context.scene.bquad
        target = context.active_object
        if settings.guides is None:
            settings.guides = bpy.data.collections.new(COLLECTION)
        if settings.guides.name not in context.scene.collection.children:
            context.scene.collection.children.link(settings.guides)
        settings.use_guides = True

        curve = bpy.data.curves.new("BQuad Guide", "CURVE")
        curve.dimensions = "3D"
        guide = bpy.data.objects.new("BQuad Guide", curve)
        guide.show_in_front = True
        guide["bquad_target"] = target.name
        settings.guides.objects.link(guide)
        for other in context.selected_objects:
            other.select_set(False)
        guide.select_set(True)
        context.view_layer.objects.active = guide

        paint = context.scene.tool_settings.curve_paint_settings
        paint.depth_mode = "SURFACE"
        paint.surface_offset = 0.0
        paint.radius_max = 0.0
        bpy.ops.object.mode_set(mode="EDIT")
        if context.area is not None and context.area.type == "VIEW_3D":
            bpy.ops.wm.tool_set_by_id(name="builtin.draw")
        return {"FINISHED"}


class BQUAD_OT_finish_guide(bpy.types.Operator):
    """Stop drawing and go back to the mesh"""
    bl_idname = "bquad.finish_guide"
    bl_label = "Done Drawing"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and "bquad_target" in obj

    def execute(self, context):
        guide = context.active_object
        target = bpy.data.objects.get(guide["bquad_target"])
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        guide.select_set(False)
        if not guide.data.splines:
            bpy.data.curves.remove(guide.data)  # nothing was drawn
        if target is not None and target.name in context.view_layer.objects:
            target.select_set(True)
            context.view_layer.objects.active = target
        return {"FINISHED"}


class BQUAD_OT_clear_guides(bpy.types.Operator):
    """Delete all guide strokes"""
    bl_idname = "bquad.clear_guides"
    bl_label = "Clear Guides"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        collection = context.scene.bquad.guides
        return context.mode == "OBJECT" and collection is not None

    def execute(self, context):
        for obj in list(context.scene.bquad.guides.objects):
            if obj.type == "CURVE":
                bpy.data.curves.remove(obj.data)
        return {"FINISHED"}


classes = (BQUAD_OT_draw_guide, BQUAD_OT_finish_guide, BQUAD_OT_clear_guides)
