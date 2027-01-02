# SPDX-License-Identifier: GPL-3.0-or-later
"""How small the quads should be at each point: painted density and curvature."""
import math

import bpy
import numpy as np

GROUP = "BQuad Density"
SAMPLES = 20000  # plenty to describe a smooth field
LIMIT = 3.0
NEAR_HARD = 3.0     # quads from a hard edge
HARD_LIMIT = 1.3
TURNING = (0.0, 5.0, 15.0, 30.0, 50.0)  # degrees
SIZE = (1.06, 1.0, 0.85, 0.65, 0.5)     # quad size wanted there


def wanted(obj, settings):
    painted = (settings.use_density and settings.density_group in obj.vertex_groups
               and abs(settings.density - 1.0) > 1e-3)
    return painted, settings.adaptive > 1e-3


def painted_weights(obj, mesh, name):
    index = obj.vertex_groups[name].index
    return [next((g.weight for g in v.groups if g.group == index), 0.0)
            for v in mesh.vertices]


def _turning(bm, radius):
    """How far the surface turns, in degrees, within about radius of each point."""
    area = np.array([f.calc_area() for f in bm.faces])
    centre = np.array([f.calc_center_median() for f in bm.faces])
    normal = np.array([f.normal for f in bm.faces]) * area[:, None]
    points = np.array([v.co for v in bm.verts])
    cell = radius * 2 / 3
    low = centre.min(0) - 2 * cell
    size = ((points.max(0) - low) / cell).astype(np.int64) + 4
    step = np.array([size[1] * size[2], size[2], 1])
    keys, slot = np.unique(((centre - low) / cell).astype(np.int64) @ step,
                           return_inverse=True)
    own = np.zeros((len(keys), 4))
    np.add.at(own, slot, np.column_stack([normal, area]))

    def lookup(wanted, values):
        at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        found = keys[at] == wanted
        return values[at] * found.reshape((-1,) + (1,) * (values.ndim - 1)), found

    # The average normal of each cell and the cells around it: the shorter it
    # is, the further apart the normals in it point.
    total = np.zeros_like(own)
    for offset in np.ndindex(3, 3, 3):
        total += lookup(keys + (np.array(offset) - 1) @ step, own)[0]
    agree = np.linalg.norm(total[:, :3], axis=1) / np.maximum(total[:, 3], 1e-30)
    turning = np.degrees(np.arccos(np.clip(agree, -1.0, 1.0)))

    # between the cell centres, so that sizes change smoothly
    at = (points - low) / cell - 0.5
    base = np.floor(at).astype(np.int64)
    part = at - base
    value, weight = np.zeros(len(points)), np.zeros(len(points))
    for corner in np.ndindex(2, 2, 2):
        share = np.prod(np.where(corner, part, 1 - part), axis=1)
        found_value, found = lookup((base + corner) @ step, turning)
        value += share * found_value
        weight += share * found
    return value / np.maximum(weight, 1e-30)


def write(path, bm, source, settings, weights):
    """Write "x y z stretch" lines; stretch > 1 means smaller quads there."""
    painted = weights is not None
    adaptive = settings.adaptive
    bm.verts.index_update()
    bm.normal_update()
    stretch = [1.0] * len(bm.verts)
    if adaptive > 1e-3:
        area = sum(f.calc_area() for f in bm.faces)
        quad = math.sqrt(area / max(source.engine_quads(settings), 1))
        # Quad size by the turning within one quad. The default setting, one
        # half, goes from about 1 on flat parts to half that in sharp folds.
        wanted_size = np.interp(_turning(bm, quad), TURNING, SIZE)
        # Above the default the difference grows quickly.
        strength = adaptive / 0.5
        power = strength if strength <= 1 else strength ** 3
        stretch = (wanted_size ** -power).tolist()
        if source.has_creases:
            # Much finer quads right beside a hard edge lose the edge.
            for vert in bm.verts:
                if source.creases.find(vert.co)[2] < NEAR_HARD * quad:
                    stretch[vert.index] = min(stretch[vert.index], HARD_LIMIT)
    if painted:
        surface = source.data.surface
        for vert in bm.verts:
            point = vert.co / source.factor + source.center
            index = surface.triangle(point)
            mix = sum(weights[i] * share for i, share in zip(
                surface.triangles[index], surface.weights(index, point)))
            # density 2 = quads half as wide where fully painted
            stretch[vert.index] *= settings.density ** mix
    step = max(len(bm.verts) // SAMPLES, 1)
    with open(path, "w", encoding="ascii") as handle:
        for vert in list(bm.verts)[::step]:
            value = min(max(stretch[vert.index], 1 / LIMIT), LIMIT)
            handle.write("{:.6f} {:.6f} {:.6f} {:.4f}\n".format(*vert.co, value))


class BQUAD_OT_paint_density(bpy.types.Operator):
    """Paint where the quads should be smaller or larger"""
    bl_idname = "bquad.paint_density"
    bl_label = "Paint Density"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode == "OBJECT"

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bquad
        # Paint into the group chosen in the panel, or make the default one.
        group = obj.vertex_groups.get(settings.density_group) \
            or obj.vertex_groups.get(GROUP) or obj.vertex_groups.new(name=GROUP)
        settings.density_group = group.name
        obj.vertex_groups.active_index = group.index
        settings.use_density = True
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return {"FINISHED"}


class BQUAD_OT_finish_density(bpy.types.Operator):
    """Leave Weight Paint mode"""
    bl_idname = "bquad.finish_density"
    bl_label = "Done Painting"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "PAINT_WEIGHT"

    def execute(self, context):
        bpy.ops.object.mode_set(mode="OBJECT")
        return {"FINISHED"}


classes = (BQUAD_OT_paint_density, BQUAD_OT_finish_density)
