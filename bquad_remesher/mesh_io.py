# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a Blender object into QuadWild input files, and the output back into a mesh."""
import os

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import guides, retri, sizing, transfer

# QuadWild misbehaves on very small or very large coordinates, so every mesh is
# scaled to this size on the way in and scaled back on the way out.
WORK_SIZE = 2.0
FACE_SET = ".sculpt_face_set"


class MeshError(Exception):
    """The mesh cannot be remeshed; the message is shown to the user."""


class Source:
    """What is needed to rebuild the result once the worker has finished."""

    def __init__(self):
        self.center = Vector()
        self.factor = 1.0
        self.object_scale = Vector((1.0, 1.0, 1.0))
        self.axes = ()  # mirrored axes, as indices
        self.closed = False  # input had no open borders before the symmetry cut
        self.tree = None  # BVH of the input, for copying face attributes
        self.materials = []
        self.face_sets = None
        self.smooth = []
        self.creases = None  # points along the input's feature lines
        self.folded = 0  # quads still facing inwards in the result
        self.preprocess = True  # let QuadWild retriangulate
        self.data = None  # UVs, weights and so on, see transfer.py
        self.keep_weights = True
        self.strokes = (0, 0)  # guide strokes found, used
        self.size_file = None  # per-point quad size, when it varies


def prepare(obj, depsgraph, settings, workdir, strokes=()):
    """Write mesh.obj and mesh.sharp for obj into workdir."""
    source = Source()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        _clean(bm)
        if settings.keep_uvs:
            transfer.mark_uv_borders(bm)

        # Work in the object's own axes, with its scale applied for proportions.
        scale = Vector([abs(v) for v in obj.matrix_world.to_scale()])
        if min(scale) <= 0.0:
            raise MeshError("The object has a zero scale")
        source.object_scale = scale
        source.data = transfer.capture(obj, mesh, scale, settings)
        source.keep_weights = settings.keep_weights
        bmesh.ops.transform(bm, matrix=Matrix.Diagonal(scale).to_4x4(), verts=bm.verts)

        source.axes = tuple(i for i, on in enumerate(
            (settings.symmetry_x, settings.symmetry_y, settings.symmetry_z)) if on)
        source.closed = not any(e.is_boundary for e in bm.edges)
        _cut_for_symmetry(bm, source.axes)

        low = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
        high = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
        size = max(high - low)
        if size <= 0.0:
            raise MeshError("The mesh has no size")
        source.center = (low + high) / 2
        source.factor = WORK_SIZE / size
        for vert in bm.verts:
            vert.co = (vert.co - source.center) * source.factor

        bm.normal_update()
        _mark_features(bm, settings)
        flat_lines = bool(strokes) or _has_flat_features(bm, settings)
        _triangulate(bm)
        bm.normal_update()
        source.preprocess = settings.preprocess and not flat_lines
        _remember_faces(bm, source, settings.keep_groups)

        bad = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        if bad:
            raise MeshError(
                f"{bad} edges are shared by three or more faces. "
                "Fix them or run a Voxel Remesh first")

        feature = bm.edges.layers.int.new("bquad_feature")
        for edge in bm.edges:
            edge[feature] = edge.tag
        if settings.preprocess and flat_lines:
            quads = settings.target_faces >> len(source.axes)
            retri.retriangulate(bm, feature, quads)
        lines = _to_working(strokes, source)
        source.strokes = (len(lines), guides.insert(bm, feature, lines))
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()

        _write_obj(bm, os.path.join(workdir, "mesh.obj"))
        _write_sharp(bm, os.path.join(workdir, "mesh.sharp"))
        source.creases = _sample_creases(bm)
        painted, adaptive = sizing.wanted(obj, settings)
        if painted or adaptive:
            source.size_file = os.path.join(workdir, "mesh.size")
            weights = sizing.painted_weights(obj, mesh) if painted else None
            sizing.write(source.size_file, bm, source, settings, weights)
    finally:
        bm.free()
        evaluated.to_mesh_clear()
    return source


def _clean(bm):
    """Weld duplicate points, drop loose geometry and make normals consistent."""
    if not bm.faces:
        raise MeshError("The mesh has no faces")
    start = next(iter(bm.verts)).co.copy()
    diagonal = max((v.co - start).length for v in bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=diagonal * 1e-6)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=diagonal * 1e-7)
    wire = [e for e in bm.edges if not e.link_faces]
    bmesh.ops.delete(bm, geom=wire, context="EDGES")
    loose = [v for v in bm.verts if not v.link_edges]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if not bm.faces:
        raise MeshError("The mesh has no usable faces")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def _cut_for_symmetry(bm, axes):
    """Keep only the positive side of each mirrored axis."""
    for axis in axes:
        normal = Vector((0.0, 0.0, 0.0))
        normal[axis] = 1.0
        size = max((v.co.length for v in bm.verts), default=1.0)
        bmesh.ops.bisect_plane(
            bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=size * 1e-5,
            plane_co=(0, 0, 0), plane_no=normal, clear_inner=True, clear_outer=False)
        if not bm.faces:
            raise MeshError(
                f"Nothing lies on the positive {'XYZ'[axis]} side of the object origin")


def _remember_faces(bm, source, keep_groups):
    source.tree = BVHTree.FromBMesh(bm)
    source.smooth = [f.smooth for f in bm.faces]
    source.materials = [f.material_index for f in bm.faces]
    layer = bm.faces.layers.int.get(FACE_SET)
    if keep_groups and layer is not None:
        source.face_sets = [f[layer] for f in bm.faces]


def _mark_features(bm, settings):
    """Flag (edge.tag) the edges the quad layout has to follow."""
    for edge in bm.edges:
        faces = edge.link_faces
        if len(faces) != 2:
            edge.tag = True  # open border
            continue
        if settings.keep_groups and _group_border(bm, *faces):
            edge.tag = True
            continue
        if settings.keep_uvs and edge.seam:
            edge.tag = True
            continue
        edge.tag = settings.use_sharp and (
            not edge.smooth
            or edge.seam
            or edge.calc_face_angle(0.0) > settings.sharp_angle
        )


def _has_flat_features(bm, settings):
    """Are there lines that angle detection alone would not find?"""
    return any(
        edge.tag and len(edge.link_faces) == 2
        and (not settings.use_sharp
             or edge.calc_face_angle(0.0) <= settings.sharp_angle)
        for edge in bm.edges)


def _to_working(strokes, source):
    """Move guide points from object coordinates into the prepared mesh's."""
    lines = []
    for line in strokes:
        points = []
        for point in line:
            point = Vector(a * b for a, b in zip(point, source.object_scale))
            for axis in source.axes:  # a stroke on either side counts
                point[axis] = abs(point[axis])
            points.append((point - source.center) * source.factor)
        lines.append(points)
    return lines


def _triangulate(bm):
    """Triangulate without creating an edge that already exists.

    Blender's short-diagonal method can pick a diagonal that another face
    already uses (Suzanne has one), which makes the mesh non-manifold.
    """
    for face in [f for f in bm.faces if len(f.verts) == 4]:
        a, b, c, d = face.verts
        free = [pair for pair in ((a, c), (b, d)) if bm.edges.get(pair) is None]
        if free:
            first, second = min(free, key=lambda p: (p[0].co - p[1].co).length_squared)
            _, loop = bmesh.utils.face_split(face, first, second)
            loop.edge.tag = False
    rest = [f for f in bm.faces if len(f.verts) > 3]
    if rest:
        bmesh.ops.triangulate(bm, faces=rest, quad_method="BEAUTY",
                              ngon_method="BEAUTY")


def _group_border(bm, first, second):
    if first.material_index != second.material_index:
        return True
    layer = bm.faces.layers.int.get(FACE_SET)
    return layer is not None and first[layer] != second[layer]


def _write_obj(bm, path):
    with open(path, "w", encoding="ascii") as handle:
        for vert in bm.verts:
            handle.write("v {:.7f} {:.7f} {:.7f}\n".format(*vert.co))
        for face in bm.faces:
            handle.write("f " + " ".join(str(v.index + 1) for v in face.verts) + "\n")


def _write_sharp(bm, path):
    """QuadWild's format: convexity, face index, edge index within the face."""
    feature = bm.edges.layers.int["bquad_feature"]
    lines = []
    for edge in bm.edges:
        if not edge[feature] or not edge.link_faces:
            continue
        face = edge.link_faces[0]
        local = next(i for i, e in enumerate(face.edges) if e == edge)
        lines.append(f"{int(edge.is_convex)},{face.index},{local}\n")
    with open(path, "w", encoding="ascii") as handle:
        handle.write(f"{len(lines)}\n")
        handle.writelines(lines)


def read_obj(path):
    verts, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                verts.append(tuple(float(v) for v in line.split()[1:4]))
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return verts, faces


def build_mesh(path, source, name):
    """Create a Blender mesh from the worker's output, in object coordinates."""
    verts, faces = read_obj(path)
    bm = bmesh.new()
    try:
        made = [bm.verts.new(co) for co in verts]
        for face in faces:
            try:
                bm.faces.new([made[i] for i in face])
            except ValueError:
                pass  # repeated face or vertex
        # Still in working coordinates here, like source.tree.
        source.folded = _unfold(bm, source)
        for vert in bm.verts:
            vert.co = vert.co / source.factor + source.center
        bm.normal_update()
        _copy_face_data(bm, source)
        _mirror(bm, source.axes, source.closed)
        inverse = Matrix.Diagonal([1.0 / v for v in source.object_scale]).to_4x4()
        bmesh.ops.transform(bm, matrix=inverse, verts=bm.verts[:])
        bm.normal_update()
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh


def _sample_creases(bm, spacing=0.004):
    feature = bm.edges.layers.int["bquad_feature"]
    points = []
    for edge in bm.edges:
        if edge[feature]:
            a, b = (v.co for v in edge.verts)
            count = int((b - a).length / spacing) + 1
            points += [a.lerp(b, i / count) for i in range(count + 1)]
    tree = KDTree(len(points))
    for i, point in enumerate(points):
        tree.insert(point, i)
    tree.balance()
    return tree


def _folded_faces(bm, tree):
    """Faces pointing against the input surface underneath them."""
    bm.normal_update()
    folded = []
    for face in bm.faces:
        normal = tree.find_nearest(face.calc_center_median())[1]
        if normal is not None and face.normal.dot(normal) < -0.5:
            folded.append(face)
    return folded


def _unfold(bm, source, passes=30):
    """Untangle quads QuadWild occasionally leaves folded over.

    Their points are relaxed towards their neighbours and put back on the input
    surface. Points on open borders or feature lines stay put where possible.
    Returns how many faces are still folded.
    """
    folded = _folded_faces(bm, source.tree)
    for attempt in range(passes):
        if not folded:
            break
        verts = {v for f in folded for v in f.verts if not v.is_boundary}
        free = {v for v in verts
                if (source.creases.find(v.co)[2] or 1.0) > 0.004}
        # If holding the feature lines has not worked, let their points move.
        for vert in (free if free and attempt < passes // 2 else verts):
            around = [e.other_vert(vert).co for e in vert.link_edges]
            target = sum(around, Vector()) / len(around)
            point = source.tree.find_nearest(vert.co.lerp(target, 0.7))[0]
            if point is not None:
                vert.co = point
        folded = _folded_faces(bm, source.tree)
    return len(folded)


def _copy_face_data(bm, source):
    """Give each new face the attributes of the nearest input face."""
    layer = None
    if source.face_sets is not None:
        layer = bm.faces.layers.int.new(FACE_SET)
    for face in bm.faces:
        # The tree is in working coordinates.
        point = (face.calc_center_median() - source.center) * source.factor
        index = source.tree.find_nearest(point)[2]
        if index is None:
            continue
        face.material_index = source.materials[index]
        face.smooth = source.smooth[index]
        if layer is not None:
            face[layer] = source.face_sets[index]


def _snap_to_planes(bm, axes, closed):
    """Put the cut borders exactly on their mirror planes.

    QuadWild lets them drift. If the input was closed every border comes from a
    cut; otherwise only points within one edge length move, to leave the
    model's own holes alone.
    """
    border = [e for e in bm.edges if e.is_boundary]
    if not axes or not border:
        return
    length = sum(e.calc_length() for e in bm.edges) / len(bm.edges)
    reach = length * (4.0 if closed else 1.0)
    # Decide per edge, not per point: an edge along a plane has both ends close
    # to it. A corner point then gets two planes from its two border edges.
    planes = {}
    for edge in border:
        first, second = (v.co for v in edge.verts)
        cost = {i: abs(first[i]) + abs(second[i]) for i in axes}
        axis = min(cost, key=cost.get)
        if cost[axis] <= 2 * reach:
            for vert in edge.verts:
                planes.setdefault(vert, set()).add(axis)
    for vert, own in planes.items():
        for axis in own:
            vert.co[axis] = 0.0

    # QuadWild can leave slivers along a curved border. Snapped, they lie flat
    # in the plane and would be doubled by the mirror, so remove them.
    flat = [f for f in bm.faces
            if any(all(v.co[i] == 0.0 for v in f.verts) for i in axes)]
    bmesh.ops.delete(bm, geom=flat, context="FACES")


def _mirror(bm, axes, closed):
    """Make the other half(s), welding along each mirror plane."""
    _snap_to_planes(bm, axes, closed)
    for axis in axes:
        copy = bmesh.ops.duplicate(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:])
        new_verts = [g for g in copy["geom"] if isinstance(g, bmesh.types.BMVert)]
        new_faces = [g for g in copy["geom"] if isinstance(g, bmesh.types.BMFace)]
        for vert in new_verts:
            vert.co[axis] = -vert.co[axis]
        bmesh.ops.reverse_faces(bm, faces=new_faces)
        seam = [v for v in bm.verts if v.co[axis] == 0.0]
        bmesh.ops.remove_doubles(bm, verts=seam, dist=max((v.co.length for v in bm.verts), default=1.0) * 1e-6)
        bm.normal_update()
