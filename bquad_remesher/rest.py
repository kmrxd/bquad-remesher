# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a rigged or shape-keyed object in its rest pose."""
import contextlib


def armatures(obj):
    return [m for m in obj.modifiers if m.type == "ARMATURE"]


@contextlib.contextmanager
def rest_pose(context, obj, pose, shape):
    """Temporarily switch off armatures (pose) and show the basis key (shape)."""
    hidden = [m for m in armatures(obj) if pose and m.show_viewport]
    shape = shape and obj.data.shape_keys is not None
    previous = (obj.show_only_shape_key, obj.active_shape_key_index)
    try:
        for modifier in hidden:
            modifier.show_viewport = False
        if shape:
            obj.active_shape_key_index = 0
            obj.show_only_shape_key = True
        context.view_layer.update()
        yield context.evaluated_depsgraph_get()
    finally:
        for modifier in hidden:
            modifier.show_viewport = True
        if shape:
            obj.show_only_shape_key, obj.active_shape_key_index = previous
        context.view_layer.update()


def copy_armatures(source, target):
    for modifier in armatures(source):
        new = target.modifiers.new(modifier.name, "ARMATURE")
        for name in ("object", "use_vertex_groups", "use_bone_envelopes",
                     "use_deform_preserve_volume", "use_multi_modifier",
                     "vertex_group", "invert_vertex_group",
                     "show_viewport", "show_render"):
            setattr(new, name, getattr(modifier, name))
