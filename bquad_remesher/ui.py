# SPDX-License-Identifier: GPL-3.0-or-later
import os

import bpy


def _busy_message(context):
    """What to show instead of the settings while a drawing or painting mode is on."""
    active = context.active_object
    if context.mode == "EDIT_CURVE" and active and "bquad_target" in active:
        return "Draw on the mesh, then:", "bquad.finish_guide"
    if context.mode == "PAINT_WEIGHT" and active and active.vertex_groups.active \
            and active.vertex_groups.active.name == context.scene.bquad.density_group:
        return "Paint where detail is needed, then:", "bquad.finish_density"
    return None


def _version():
    """The version in blender_manifest.toml, or an empty string if unreadable."""
    try:
        import tomllib
        path = os.path.join(os.path.dirname(__file__), "blender_manifest.toml")
        with open(path, "rb") as handle:
            return tomllib.load(handle)["version"]
    except Exception:
        return ""


VERSION = _version()


class _Sub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BQuad Remesher"
    bl_parent_id = "BQUAD_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _busy_message(context) is None

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        self.draw_body(self.layout, context.scene.bquad)


class BQUAD_PT_main(bpy.types.Panel):
    bl_label = "BQuad Remesher"
    bl_idname = "BQUAD_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BQuad Remesher"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bquad

        busy = _busy_message(context)
        if busy:
            layout.label(text=busy[0])
            layout.operator(busy[1], icon="CHECKMARK")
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
        layout.prop(settings, "only_selected")
        layout.prop(settings, "adaptive")
        layout.prop(settings, "smooth")
        layout.prop(settings, "hide_original")
        keep = layout.column(heading="Keep")
        for name in ("keep_groups", "keep_uvs", "keep_colors", "keep_weights",
                     "keep_attributes"):
            keep.prop(settings, name)
        row = keep.row()
        row.active = not settings.only_selected  # not kept for a selection
        row.prop(settings, "keep_shape_keys")


class BQUAD_PT_symmetry(_Sub, bpy.types.Panel):
    bl_label = "Symmetry"
    bl_idname = "BQUAD_PT_symmetry"

    def draw_body(self, layout, settings):
        if settings.only_selected:
            layout.label(text="Not used with Selected Faces Only", icon="INFO")
            layout = layout.column()
            layout.active = False
        axes = layout.row(align=True, heading="Mirror")
        radial = settings.radial_count > 1
        for letter in "XYZ":
            cell = axes.row(align=True)
            # Radial symmetry only allows mirroring along its own axis.
            cell.active = not radial or letter == settings.radial_axis
            cell.prop(settings, "symmetry_" + letter.lower(), toggle=True)
        layout.prop(settings, "radial_count")
        if radial:
            layout.row().prop(settings, "radial_axis", expand=True)


class BQUAD_PT_density(_Sub, bpy.types.Panel):
    bl_label = "Density Paint"
    bl_idname = "BQUAD_PT_density"

    def draw_header(self, context):
        self.layout.prop(context.scene.bquad, "use_density", text="")

    def draw_body(self, layout, settings):
        layout.operator("bquad.paint_density", icon="BRUSH_DATA")
        col = layout.column()
        col.active = settings.use_density
        col.prop_search(settings, "density_group", bpy.context.active_object,
                        "vertex_groups")
        col.prop(settings, "density")


class BQUAD_PT_guides(_Sub, bpy.types.Panel):
    bl_label = "Guides"
    bl_idname = "BQUAD_PT_guides"

    def draw_header(self, context):
        self.layout.prop(context.scene.bquad, "use_guides", text="")

    def draw_body(self, layout, settings):
        row = layout.row(align=True)
        row.operator("bquad.draw_guide", icon="GREASEPENCIL")
        row.operator("bquad.clear_guides", text="", icon="TRASH")
        col = layout.column()
        col.active = settings.use_guides
        col.row().prop(settings, "guide_mode", expand=True)
        loose = col.column()
        loose.enabled = settings.guide_mode == "LOOSE"
        loose.prop(settings, "guide_strength")
        loose.prop(settings, "guide_reach")
        col.prop(settings, "guides")


class BQUAD_PT_edges(_Sub, bpy.types.Panel):
    bl_label = "Edges & Borders"
    bl_idname = "BQUAD_PT_edges"

    def draw_body(self, layout, settings):
        layout.prop(settings, "use_sharp")
        sub = layout.column()
        sub.active = settings.use_sharp
        sub.prop(settings, "sharp_angle")
        row = layout.row()
        row.enabled = not (settings.symmetry_x or settings.symmetry_y
                           or settings.symmetry_z or settings.radial_count > 1
                           or settings.only_selected)
        row.prop(settings, "freeze_border")


class BQUAD_PT_advanced(_Sub, bpy.types.Panel):
    bl_label = "Extra"
    bl_idname = "BQUAD_PT_advanced"

    def draw_body(self, layout, settings):
        layout.prop(settings, "preprocess")
        layout.prop(settings, "time_limit")


class BQUAD_PT_version(bpy.types.Panel):
    """Small grey version note at the very bottom of the tab."""
    bl_label = ""
    bl_idname = "BQUAD_PT_version"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "BQuad Remesher"
    bl_parent_id = "BQUAD_PT_main"
    bl_options = {"HIDE_HEADER"}

    @classmethod
    def poll(cls, context):
        return bool(VERSION)

    def draw(self, context):
        row = self.layout.row()
        row.alignment = "CENTER"
        row.scale_y = 0.6
        row.active = False
        row.label(text=f"BQuad Remesher {VERSION}")


classes = (BQUAD_PT_main, BQUAD_PT_symmetry, BQUAD_PT_density, BQUAD_PT_guides,
           BQUAD_PT_edges, BQUAD_PT_advanced, BQUAD_PT_version)
