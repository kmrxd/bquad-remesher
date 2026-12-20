# SPDX-License-Identifier: GPL-3.0-or-later
"""How small the quads should be at each point: painted density and curvature."""
import bpy

GROUP = "BQuad Density"
SAMPLES = 20000  # plenty to describe a smooth field
SMOOTHING = 10
LIMIT = 3.0
FLAT = 0.05  # mean bend times model size below this counts as flat


def wanted(obj, settings):
    painted = (settings.use_density and settings.density_group in obj.vertex_groups
               and abs(settings.density - 1.0) > 1e-3)
    return painted, settings.adaptive > 1e-3


def painted_weights(obj, mesh, name):
    index = obj.vertex_groups[name].index
    return [next((g.weight for g in v.groups if g.group == index), 0.0)
            for v in mesh.vertices]


def _curvature(bm):
    """Bending per unit length around each point, smoothed."""
    values = []
    for vert in bm.verts:
        bends = [e.calc_face_angle(0.0) / max(e.calc_length(), 1e-9)
                 for e in vert.link_edges if len(e.link_faces) == 2]
        values.append(sum(bends) / len(bends) if bends else 0.0)
    around = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
    for _ in range(SMOOTHING):
        values = [(values[i] + sum(values[j] for j in n) / len(n)) / 2 if n
                  else values[i] for i, n in enumerate(around)]
    return values


def write(path, bm, source, settings, weights):
    """Write "x y z stretch" lines; stretch > 1 means smaller quads there."""
    painted = weights is not None
    adaptive = settings.adaptive
    bm.verts.index_update()
    bm.normal_update()
    stretch = [1.0] * len(bm.verts)
    if adaptive > 1e-3:
        curvature = _curvature(bm)
        typical = sum(curvature) / len(curvature)
        low = [min(v.co[i] for v in bm.verts) for i in range(3)]
        high = [max(v.co[i] for v in bm.verts) for i in range(3)]
        size = sum((h - l) ** 2 for h, l in zip(high, low)) ** 0.5
        # A flat surface only has rounding noise, which must not change the sizes.
        if typical * size > FLAT:
            for i, value in enumerate(curvature):
                ratio = max(value / typical, 1e-3) ** (0.5 * adaptive)
                stretch[i] = min(max(ratio, 1 / (1 + adaptive)), 1 + adaptive)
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
