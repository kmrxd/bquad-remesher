# SPDX-License-Identifier: GPL-3.0-or-later
"""Remesh only the selected faces and join the result to the rest of the mesh.

The selection is cut out as its own open mesh and remeshed with Freeze Border on,
so its new border runs through exactly the old border points. The untouched part is
kept as it was and the two are welded along those points.
"""
import bmesh
import bpy

WELD = 1e-5  # seam points closer than this share of the mesh size are welded


class Overrides:
    """The settings, with a few values replaced for this run."""

    def __init__(self, base, **values):
        self._base, self._values = base, values

    def __getattr__(self, name):
        if name in self._values:
            return self._values[name]
        return getattr(self._base, name)


def settings_for_part(settings):
    return Overrides(settings, freeze_border=True, symmetry_x=False,
                      symmetry_y=False, symmetry_z=False, radial_count=1)


def selected(obj):
    """Indices of the selected faces, or None when everything is selected."""
    indices = [p.index for p in obj.data.polygons if p.select]
    if len(indices) == len(obj.data.polygons):
        return None
    return indices


def _cut(context, obj, drop, name):
    """A copy of obj without the faces in drop (an object, not yet in a scene)."""
    mesh = obj.data.copy()
    mesh.name = name
    copy = obj.copy()
    copy.data = mesh
    copy.modifiers.clear()
    copy.name = name
    if mesh.shape_keys is not None:
        for block in list(mesh.shape_keys.key_blocks)[::-1]:
            copy.shape_key_remove(block)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh, use_shape_key=False)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop], context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces],
                         context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges],
                         context="VERTS")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return copy


def split(context, obj, faces):
    """(the selection, the rest) as two temporary objects."""
    everything = set(range(len(obj.data.polygons)))
    chosen = set(faces)
    part = _cut(context, obj, sorted(everything - chosen), "bquad_part")
    others = _cut(context, obj, sorted(chosen), "bquad_rest")
    return part, others


def join(context, base, extra):
    """Join extra into base, weld the seam, and return base's mesh."""
    scene_objects = context.scene.collection.objects
    for item in (base, extra):
        scene_objects.link(item)
    context.view_layer.update()
    try:
        with context.temp_override(
                active_object=base, object=base, selected_objects=[base, extra],
                selected_editable_objects=[base, extra]):
            result = bpy.ops.object.join()
        if result != {"FINISHED"}:
            raise RuntimeError("Could not join the remeshed part to the rest")
    finally:
        # A successful join removes extra itself.
        if bpy.data.objects.get("bquad_new") is extra:
            scene_objects.unlink(extra)
        scene_objects.unlink(base)
    bm = bmesh.new()
    try:
        bm.from_mesh(base.data)
        size = max(base.dimensions) or 1.0
        seam = [v for v in bm.verts if v.is_boundary]
        bmesh.ops.remove_doubles(bm, verts=seam, dist=size * WELD)
        bm.to_mesh(base.data)
    finally:
        bm.free()
    base.data.update()
    return base.data


def remove(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
