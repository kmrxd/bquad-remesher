# SPDX-License-Identifier: GPL-3.0-or-later
"""BQuad Remesher: quad remeshing for Blender, powered by QuadWild."""
import bpy

from . import guides, operators, props, sizing, ui

classes = (props.BQUAD_Settings, *operators.classes,
           *guides.classes, *sizing.classes, *ui.classes)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bquad = bpy.props.PointerProperty(type=props.BQUAD_Settings)


def unregister():
    del bpy.types.Scene.bquad
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
