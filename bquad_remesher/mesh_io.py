# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a Blender object into QuadWild input files, and the output back into a mesh."""
import os

import bmesh
import bpy
from mathutils import Matrix, Vector

# QuadWild misbehaves on very small or very large coordinates, so every mesh is
# scaled to this size on the way in and scaled back on the way out.
WORK_SIZE = 2.0


class MeshError(Exception):
    """The mesh cannot be remeshed; the message is shown to the user."""


class Source:
    """What is needed to rebuild the result once the worker has finished."""

    def __init__(self):
        self.center = Vector()
        self.factor = 1.0
        self.object_scale = Vector((1.0, 1.0, 1.0))


def prepare(obj, depsgraph, settings, workdir):
    """Write mesh.obj and mesh.sharp for obj into workdir."""
    source = Source()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        _clean(bm)

        # Work in the object's own axes, with its scale applied for proportions.
        scale = Vector([abs(v) for v in obj.matrix_world.to_scale()])
        if min(scale) <= 0.0:
            raise MeshError("The object has a zero scale")
        source.object_scale = scale
        bmesh.ops.transform(bm, matrix=Matrix.Diagonal(scale).to_4x4(), verts=bm.verts)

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
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="SHORT_EDGE",
                              ngon_method="BEAUTY")
        bm.normal_update()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()

        bad = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        if bad:
            raise MeshError(
                f"{bad} edges are shared by three or more faces. "
                "Fix them or run a Voxel Remesh first")

        _write_obj(bm, os.path.join(workdir, "mesh.obj"))
        _write_sharp(bm, os.path.join(workdir, "mesh.sharp"), settings.use_sharp)
    finally:
        bm.free()
        evaluated.to_mesh_clear()
    return source


def _clean(bm):
    """Weld duplicate points, drop loose geometry and make normals consistent."""
    if not bm.faces:
        raise MeshError("The mesh has no faces")
    diagonal = max((v.co - bm.verts[:][0].co).length for v in bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=diagonal * 1e-6)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=diagonal * 1e-7)
    wire = [e for e in bm.edges if not e.link_faces]
    bmesh.ops.delete(bm, geom=wire, context="EDGES")
    loose = [v for v in bm.verts if not v.link_edges]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if not bm.faces:
        raise MeshError("The mesh has no usable faces")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def _mark_features(bm, settings):
    """Flag (edge.tag) the edges the quad layout has to follow."""
    for edge in bm.edges:
        faces = edge.link_faces
        if len(faces) != 2:
            edge.tag = True  # open border
            continue
        edge.tag = settings.use_sharp and (
            not edge.smooth
            or edge.seam
            or edge.calc_face_angle(0.0) > settings.sharp_angle
        )


def _write_obj(bm, path):
    with open(path, "w", encoding="ascii") as handle:
        for vert in bm.verts:
            handle.write("v {:.7f} {:.7f} {:.7f}\n".format(*vert.co))
        for face in bm.faces:
            handle.write("f " + " ".join(str(v.index + 1) for v in face.verts) + "\n")


def _write_sharp(bm, path, use_sharp):
    """QuadWild's format: convexity, face index, edge index within the face."""
    lines = []
    if use_sharp:
        for edge in bm.edges:
            # Triangulation adds only new, untagged edges, so tags still hold.
            if not edge.tag or not edge.link_faces:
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
        inverse = Vector([1.0 / v for v in source.object_scale])
        for vert in bm.verts:
            co = vert.co / source.factor + source.center
            vert.co = co * inverse
        bm.normal_update()
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh
