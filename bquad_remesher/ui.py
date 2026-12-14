# SPDX-License-Identifier: GPL-3.0-or-later
import bpy


class BQUAD_PT_main(bpy.types.Panel):
    bl_label = "BQuad Remesher"
    bl_idname = "BQUAD_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BQuad Remesher"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bquad

        active = context.active_object
        if context.mode == "EDIT_CURVE" and active and "bquad_target" in active:
            layout.label(text="Draw on the mesh, then:")
            layout.operator("bquad.finish_guide", icon="CHECKMARK")
            return

        if context.mode == "PAINT_WEIGHT" and active and \
                active.vertex_groups.active and \
                active.vertex_groups.active.name == "BQuad Density":
            layout.label(text="Paint where detail is needed, then:")
            layout.operator("bquad.finish_density", icon="CHECKMARK")
            return

        row = layout.row()
        row.scale_y = 1.6
        row.operator("bquad.remesh", text="Remesh", icon="MOD_REMESH")

        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(settings, "target_faces")
        presets = layout.row(align=True)
        for label, ratio in (("Half", 0.5), ("Same", 1.0), ("Double", 2.0)):
            presets.operator("bquad.set_target", text=label).ratio = ratio
        axes = layout.row(align=True, heading="Symmetry")
        radial = settings.radial_count > 1
        for letter in "XYZ":
            cell = axes.row(align=True)
            # Radial symmetry only allows mirroring along its own axis.
            cell.active = not radial or letter == settings.radial_axis
            cell.prop(settings, "symmetry_" + letter.lower(), toggle=True)
        layout.prop(settings, "radial_count")
        if radial:
            layout.row().prop(settings, "radial_axis", expand=True)
        layout.prop(settings, "keep_groups")
        layout.prop(settings, "adaptive")
        box = layout.box()
        box.operator("bquad.paint_density", icon="BRUSH_DATA")
        box.prop(settings, "use_density")
        box.prop(settings, "density")

        box = layout.box()
        row = box.row(align=True)
        row.operator("bquad.draw_guide", icon="GREASEPENCIL")
        row.operator("bquad.clear_guides", text="", icon="TRASH")
        box.prop(settings, "use_guides")
        box.row().prop(settings, "guide_mode", expand=True)
        row = box.row()
        row.enabled = settings.guide_mode == "LOOSE"
        row.prop(settings, "guide_reach")
        box.prop(settings, "guides")
        keep = layout.column(heading="Keep")
        for name in ("keep_uvs", "keep_colors", "keep_weights", "keep_shape_keys"):
            keep.prop(settings, name)
        row = layout.row()
        row.enabled = not (settings.symmetry_x or settings.symmetry_y
                           or settings.symmetry_z or settings.radial_count > 1)
        row.prop(settings, "freeze_border")
        layout.prop(settings, "use_sharp")
        sub = layout.column()
        sub.active = settings.use_sharp
        sub.prop(settings, "sharp_angle")
        layout.prop(settings, "preprocess")
        layout.prop(settings, "smooth")
        layout.prop(settings, "hide_original")
        layout.prop(settings, "time_limit")


classes = (BQUAD_PT_main,)
