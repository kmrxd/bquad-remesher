# SPDX-License-Identifier: GPL-3.0-or-later
"""Drive the non-blocking (button) path with a stand-in window.

Background Blender has no event loop, so the timer events are sent by hand.
    python tests/test_modal.py
"""
import pathlib
import sys
import time
import types

import bpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bquad_remesher  # noqa: E402
from bquad_remesher.operators import BQUAD_OT_remesh  # noqa: E402

status, reports = [], []
Operator = type("Operator", (), {
    k: v for k, v in vars(BQUAD_OT_remesh).items() if not k.startswith(("bl_", "__"))})
Operator.report = lambda self, kind, text: reports.append((kind, text))


class Context:
    window = None
    workspace = types.SimpleNamespace(status_text_set=status.append)
    window_manager = types.SimpleNamespace(
        event_timer_add=lambda *a, **k: object(),
        event_timer_remove=lambda timer: None,
        modal_handler_add=lambda operator: None)

    def __getattr__(self, name):
        return getattr(bpy.context, name)


def event(kind, value="NOTHING"):
    return types.SimpleNamespace(type=kind, value=value)


def start():
    operator, context = Operator(), Context()
    real_app = bpy.app
    # invoke() falls back to the blocking path in background mode.
    sys.modules["bquad_remesher.operators"].bpy = types.SimpleNamespace(
        app=types.SimpleNamespace(background=False), data=bpy.data, types=bpy.types)
    try:
        assert operator.invoke(context, event("LEFTMOUSE")) == {"RUNNING_MODAL"}
    finally:
        sys.modules["bquad_remesher.operators"].bpy = bpy
    assert bpy.app is real_app and Operator._running
    return operator, context


bquad_remesher.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)

# Run to completion.
operator, context = start()
outcome = {"PASS_THROUGH"}
while outcome == {"PASS_THROUGH"}:
    time.sleep(0.2)
    outcome = operator.modal(context, event("TIMER"))
assert outcome == {"FINISHED"}, (outcome, reports)
assert len(bpy.data.objects) == 2 and not Operator._running and status[-1] is None

# Esc stops the worker and adds nothing.
bpy.context.view_layer.objects.active = bpy.data.objects["Icosphere"]
operator, context = start()
assert operator.modal(context, event("ESC", "PRESS")) == {"CANCELLED"}
assert not operator._job.running() and not Operator._running
assert len(bpy.data.objects) == 2
# Two selected meshes are remeshed one after the other.
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, location=(0, 0, 0))
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, location=(4, 0, 0))
bpy.ops.object.select_all(action="SELECT")
operator, context = start()
outcome, turns = {"PASS_THROUGH"}, 0
while outcome in ({"PASS_THROUGH"}, {"RUNNING_MODAL"}):
    time.sleep(0.2)
    outcome = operator.modal(context, event("TIMER"))
    turns += 1
assert outcome == {"FINISHED"}, (outcome, reports)
assert len([o for o in bpy.data.objects if o.name.endswith("_remesh")]) == 2
assert len(bpy.context.selected_objects) == 2 and not Operator._running
# Renaming or unlinking the original while it runs does not lose the result.
for change in (lambda o: setattr(o, "name", "renamed"),
               lambda o: bpy.context.scene.collection.objects.unlink(o)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3)
    original = bpy.context.active_object
    operator, context = start()
    change(original)
    outcome = {"PASS_THROUGH"}
    while outcome == {"PASS_THROUGH"}:
        time.sleep(0.2)
        outcome = operator.modal(context, event("TIMER"))
    assert outcome == {"FINISHED"}, (outcome, reports)
    assert [o for o in bpy.data.objects if o.name.endswith("_remesh")]

# A loop Blender dropped must not leave the button greyed out for good.
bpy.ops.mesh.primitive_cube_add()
Operator._running, Operator._tick = True, time.monotonic()
assert not Operator.poll(bpy.context)
Operator._tick = time.monotonic() - 60
assert Operator.poll(bpy.context)
Operator._running = False
print("MODAL OK", sorted({s for s in status if s}))
