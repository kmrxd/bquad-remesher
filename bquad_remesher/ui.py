# SPDX-License-Identifier: GPL-3.0-or-later
import bpy


class BQUAD_PT_main(bpy.types.Panel):
    bl_label = "BQuad Remesher"
    bl_idname = "BQUAD_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BQuad"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bquad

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
        for name in ("symmetry_x", "symmetry_y", "symmetry_z"):
            axes.prop(settings, name, toggle=True)
        layout.prop(settings, "keep_groups")
        keep = layout.column(heading="Keep")
        for name in ("keep_uvs", "keep_colors", "keep_weights", "keep_shape_keys"):
            keep.prop(settings, name)
        layout.prop(settings, "use_sharp")
        sub = layout.column()
        sub.active = settings.use_sharp
        sub.prop(settings, "sharp_angle")
        layout.prop(settings, "preprocess")
        layout.prop(settings, "smooth")
        layout.prop(settings, "hide_original")
        layout.prop(settings, "time_limit")


classes = (BQUAD_PT_main,)
