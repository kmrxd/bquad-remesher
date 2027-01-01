# SPDX-License-Identifier: GPL-3.0-or-later
import shutil
from collections import Counter
import time

import bpy

from . import guides, mesh_io, partial, process, rest, transfer


# Modes the button works in. It leaves them for Object Mode first, which writes
# the edited mesh, a sculpt and the selection back to the object.
MODES = {"OBJECT", "EDIT_MESH", "SCULPT", "PAINT_VERTEX", "PAINT_TEXTURE"}
# The mode_set names of the modes the button takes you back to afterwards.
RETURN_MODES = {"SCULPT": "SCULPT", "PAINT_VERTEX": "VERTEX_PAINT",
                "PAINT_TEXTURE": "TEXTURE_PAINT"}
STALE = 15.0  # seconds without a modal tick before the button is released


def _broken_edges(mesh, closed):
    """Edges shared by three or more faces, and holes if there should be none."""
    uses = Counter(key for p in mesh.polygons for key in p.edge_keys)
    return sum(n > 2 or (closed and n == 1) for n in uses.values())


class BQUAD_OT_remesh(bpy.types.Operator):
    """Rebuild the selected meshes with clean quads. Press Esc to cancel"""
    bl_idname = "bquad.remesh"
    bl_label = "Remesh"
    bl_options = {"REGISTER", "UNDO"}

    _running = False
    _tick = 0.0  # when the modal loop last ran

    @classmethod
    def _busy(cls):
        # A modal loop that Blender dropped (loading another file, say) would
        # otherwise leave the button greyed out for good.
        return cls._running and time.monotonic() - cls._tick < STALE

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (not cls._busy() and context.mode in MODES
                and obj is not None and obj.type == "MESH")

    def _fill_queue(self, context):
        """The active mesh first, then the other selected meshes."""
        self._mode = context.mode
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        active = context.active_object
        others = [o for o in context.selected_objects
                  if o.type == "MESH" and o is not active]
        self._queue = [active.name] + [o.name for o in others]
        self._made = []
        self._retry_with_preprocess = set()
        self._soften = set()  # objects redone on a softened copy
        self._loose = {}  # objects redone with looser patch corners, and how loose
        self._no_ridges = set()  # objects redone without ridge guides
        self._first = {}  # first result of an object that is being retried

    def _begin_next(self, context):
        """Start the next object that can be remeshed. False when none is left."""
        while self._queue:
            name = self._queue.pop(0)
            obj = bpy.data.objects.get(name)
            if obj is not None and self._start(context, obj):
                return True
            kept = self._first.pop(name, None)
            if kept is not None:
                bpy.data.meshes.remove(kept[0])  # a retry that could not start
        return False

    def _restore_mode(self, context):
        """Go back into Sculpt or a paint mode, on the result (or the original)."""
        mode = RETURN_MODES.get(self._mode)
        obj = context.active_object
        if mode and obj is not None and obj.type == "MESH":
            try:
                bpy.ops.object.mode_set(mode=mode)
            except RuntimeError:
                pass  # stay in Object Mode

    def _select_made(self, context):
        made = [bpy.data.objects.get(n) for n in self._made]
        made = [o for o in made if o is not None and o.name in context.view_layer.objects]
        if len(made) > 1:
            for other in context.selected_objects:
                other.select_set(False)
            for obj in made:
                obj.select_set(True)
            context.view_layer.objects.active = made[0]

    def _start(self, context, obj):
        missing = process.missing_libraries()
        if missing:
            self.report({"ERROR"}, "QuadWild libraries are missing for this system: "
                        + ", ".join(missing))
            return False
        settings = context.scene.bquad
        changes = {}
        if obj.name in self._retry_with_preprocess:
            changes["preprocess"] = True
        if obj.name in self._soften:
            changes["soften"] = True
        if obj.name in self._loose:
            changes["loose"] = self._loose[obj.name]
            changes["adaptive"] = 0.0  # the size warp does not suit looser patches
            changes["ridges"] = False  # ridge guides would hold the count up
        if obj.name in self._no_ridges:
            changes["ridges"] = False
        if changes:
            settings = partial.Overrides(settings, **changes)
        self._others = None
        work = obj
        faces = partial.selected(obj) if settings.only_selected else None
        if faces is not None and not faces:
            self.report({"ERROR"}, "Select some faces in Edit Mode first, "
                        "or turn off Selected Faces Only")
            return False
        if faces:
            work, self._others = partial.split(context, obj, faces)
            settings = partial.settings_for_part(settings)
            context.scene.collection.objects.link(work)
        workdir = process.make_workdir()
        try:
            with rest.rest_pose(context, work, settings.keep_weights,
                                settings.keep_shape_keys) as depsgraph:
                strokes = guides.read(context.scene, work, depsgraph)
                self._source = mesh_io.prepare(
                    work, depsgraph, settings, workdir, strokes)
            self._job = process.Job(
                workdir, settings,
                self._source.engine_quads(settings),
                self._source.preprocess, self._source.size_file,
                self._source.guide_file, getattr(settings, "loose", 0),
                self._source.hand_marked, self._source.painted)
        except (mesh_io.MeshError, OSError) as error:
            shutil.rmtree(workdir, ignore_errors=True)
            self._drop_temporary(context, work)
            self.report({"ERROR"}, str(error))
            return False
        self._drop_temporary(context, work, keep_rest=True)
        found, used = self._source.strokes
        if found and not used:
            self.report({"WARNING"}, "No guide stroke lies on this mesh")
        self._object_name = obj.name  # for the retry queue
        self._object_uid = obj.session_uid  # survives a rename
        self._target = settings.target_faces
        return True

    def _drop_temporary(self, context, work, keep_rest=False):
        """Remove the cut-out copies; the rest is kept until the result is joined."""
        if self._others is None:
            return
        if work.name in context.scene.collection.objects:
            context.scene.collection.objects.unlink(work)
        partial.remove(work)
        if not keep_rest:
            partial.remove(self._others)
            self._others = None

    def _finish(self, context):
        try:
            result = self._job.result()
            original = next((o for o in bpy.data.objects
                             if o.session_uid == self._object_uid), None)
            if original is None:
                raise RuntimeError("The original object was removed during the remesh")
            mesh = mesh_io.build_mesh(
                result["output"], self._source, original.data.name + "_remesh",
                result["surface"] if result.get("method") == "own" else None)
        except (RuntimeError, OSError) as error:
            tail = ""
            if isinstance(error, process.EngineError):
                try:
                    with open(self._job.log_path, "rb") as handle:
                        tail = " | " + " / ".join(
                            handle.read()[-500:].decode("utf-8", "replace").split("\n")[-8:])
                except OSError:
                    pass
            self._job.cleanup()
            kept = self._first.pop(self._object_name, None)
            if kept is not None:
                # The retry failed; the first result is still good.
                self.report({"INFO"}, f"The retry failed ({error}{tail}); kept the first result")
                mesh, self._source, count = kept
                return self._add(context, mesh, count)
            if self._source.ridges and self._object_name not in self._no_ridges:
                # The ridge guides steer the engine somewhere it can fail.
                self._no_ridges.add(self._object_name)
                self._queue.insert(0, self._object_name)
                self.report({"INFO"}, "The engine failed with ridge guides, "
                            "trying again without them")
                return {"CANCELLED"}
            if (not self._source.preprocess and not context.scene.bquad.preprocess
                    and isinstance(error, process.EngineError)
                    and self._object_name not in self._retry_with_preprocess):
                # QuadWild can fall over on a raw mesh. Its own preprocessing
                # cleans the triangles up, so try again with it.
                self._retry_with_preprocess.add(self._object_name)
                self._queue.insert(0, self._object_name)
                self.report({"INFO"}, "QuadWild stopped on the raw mesh, "
                            "trying again with Preprocess on")
                return {"CANCELLED"}
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        count = len(mesh.polygons)  # of the remeshed part
        kept = self._first.pop(self._object_name, None)
        if kept is not None:
            # This was a retry. Keep it only if it is clearly better than the
            # best result so far.
            first_mesh, first_source, first_count = kept
            smaller = (count < first_count * 0.9
                       and self._source.folded <= max(first_source.folded, count // 30))
            # About as many quads, but far fewer of them folded, is better too.
            cleaner = (count <= first_count and first_source.folded >= 10
                       and self._source.folded * 3 < first_source.folded)
            if ((smaller or cleaner)
                    and _broken_edges(mesh, self._source.closed)
                    <= _broken_edges(first_mesh, first_source.closed)):
                bpy.data.meshes.remove(first_mesh)
                mesh.name = original.data.name + "_remesh"
            else:
                self.report({"INFO"}, f"The retry made {count} quads with "
                            f"{self._source.folded} folded, not better than "
                            f"{first_count} with {first_source.folded}; kept that")
                bpy.data.meshes.remove(mesh)
                mesh, self._source, count = first_mesh, first_source, first_count
        if self._too_many(context, count):
            # Detailed or faceted models set a floor on the quad count. First
            # allow patch corners with fewer edges, then also round the input off.
            self._job.cleanup()
            if self._loose.get(self._object_name, 0) < 2:
                self._loose[self._object_name] = self._loose.get(self._object_name, 0) + 1
                note = "trying again with looser patch corners"
            elif not self._source.size_file and self._source.symmetry.copies == 1:
                self._soften.add(self._object_name)
                note = "trying again with the input smoothed"
            else:
                return self._add(context, mesh, count)
            self._first[self._object_name] = (mesh, self._source, count)
            self._queue.insert(0, self._object_name)
            self.report({"INFO"}, f"Made {count} quads, more than asked for: {note}")
            return {"CANCELLED"}
        return self._add(context, mesh, count)

    def _add(self, context, mesh, count):
        original = next((o for o in bpy.data.objects
                         if o.session_uid == self._object_uid), None)
        if original is None:
            self.report({"ERROR"}, "The original object was removed during the remesh")
            return {"CANCELLED"}
        try:
            if self._others is not None:
                mesh = self._join(original, mesh)
                mesh.name = original.data.name + "_remesh"
        except RuntimeError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        made = _add_object(context, original, mesh, self._source,
                           joined=self._others is not None)
        self._made.append(made.name)
        if self._others is not None:
            partial.remove(self._others)
            self._others = None
        self._job.cleanup()

        if count > self._target * 1.25:
            settings = context.scene.bquad
            if self._source.thin_walls:
                advice = "Some walls are thinner than one quad: raise the quad count " \
                         "or thicken them"
            elif settings.radial_count > 1:
                advice = "Radial symmetry needs patches in every segment: use fewer " \
                         "segments or raise the quad count"
            elif settings.use_sharp and self._source.has_creases:
                advice = "Raise the quad count, simplify the model first, or try " \
                         "turning off Detect Edges"
            else:
                advice = "This much fine detail needs more quads: raise the count, " \
                         "or simplify the model first"
            folded = (f" {self._source.folded} may be folded." if self._source.folded else "")
            self.report({"WARNING"}, f"Made {count} quads; this shape could not go "
                        f"as low as requested.{folded} {advice}")
        elif self._source.folded:
            self.report({"WARNING"}, f"Made {count} faces; {self._source.folded} "
                        "may be folded. Check the result or change the quad count")
        else:
            self.report({"INFO"}, f"Made {count} faces")
        return {"FINISHED"}

    def _too_many(self, context, count):
        settings = context.scene.bquad
        return (count > self._target * 1.25
                and self._others is None
                and self._object_name not in self._soften
                and not any(self._source.strokes))

    def _join(self, original, mesh):
        """Weld the remeshed selection to the faces that were left alone."""
        for material in original.data.materials:
            mesh.materials.append(material)
        extra = bpy.data.objects.new("bquad_new", mesh)
        extra.matrix_world = original.matrix_world.copy()
        transfer.apply(self._source.data, extra, self._source.object_scale)
        try:
            return partial.join(bpy.context, self._others, extra)
        except RuntimeError:
            if bpy.data.objects.get("bquad_new") is extra:
                bpy.data.objects.remove(extra)
            raise

    def execute(self, context):
        """Blocking run, used by scripts and by redo."""
        self._fill_queue(context)
        while self._begin_next(context):
            while self._job.running():
                if self._job.timed_out():
                    self._job.stop()
                    self._job.cleanup()
                    self.report({"ERROR"}, "Remesh stopped: time limit reached")
                    return {"CANCELLED"}
                time.sleep(0.1)
            self._finish(context)
        self._select_made(context)
        self._restore_mode(context)
        return {"FINISHED"} if self._made else {"CANCELLED"}

    def invoke(self, context, event):
        if bpy.app.background:
            return self.execute(context)
        self._fill_queue(context)
        if not self._begin_next(context):
            return {"CANCELLED"}
        manager = context.window_manager
        self._timer = manager.event_timer_add(0.25, window=context.window)
        manager.modal_handler_add(self)
        type(self)._running = True
        type(self)._tick = time.monotonic()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            self.cancel(context)
            self.report({"INFO"}, "Remesh cancelled")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        type(self)._tick = time.monotonic()
        if self._job.running():
            if self._job.timed_out():
                self.cancel(context)
                self.report({"ERROR"}, "Remesh stopped: time limit reached")
                return {"CANCELLED"}
            context.workspace.status_text_set(
                f"BQuad Remesher: {self._job.stage()}  (Esc to cancel)")
            return {"PASS_THROUGH"}
        # Wait until the user leaves Edit or Sculpt mode before adding objects.
        if context.mode != "OBJECT":
            context.workspace.status_text_set(
                "BQuad Remesher: done, switch to Object Mode to add the result")
            return {"PASS_THROUGH"}
        self._finish(context)
        started = self._begin_next(context)
        type(self)._tick = time.monotonic()
        if started:
            return {"RUNNING_MODAL"}
        self._end_modal(context)
        self._select_made(context)
        self._restore_mode(context)
        return {"FINISHED"} if self._made else {"CANCELLED"}

    def cancel(self, context):
        self._job.stop()
        self._job.cleanup()
        if self._others is not None:
            partial.remove(self._others)
            self._others = None
        self._end_modal(context)
        self._restore_mode(context)

    def _end_modal(self, context):
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        type(self)._running = False


def _add_object(context, original, mesh, source, joined=False):
    """Add the result next to the original and make it the selection."""
    if not joined:
        for material in original.data.materials:
            mesh.materials.append(material)
    result = bpy.data.objects.new(original.name + "_remesh", mesh)
    for collection in original.users_collection or (context.scene.collection,):
        collection.objects.link(result)
    result.parent = original.parent
    result.parent_type = original.parent_type
    result.parent_bone = original.parent_bone
    result.matrix_parent_inverse = original.matrix_parent_inverse.copy()
    result.matrix_world = original.matrix_world.copy()
    if not joined:
        transfer.apply(source.data, result, source.object_scale)
    if source.keep_weights:
        rest.copy_armatures(original, result)

    for other in context.selected_objects:
        other.select_set(False)
    if result.name in context.view_layer.objects:
        result.select_set(True)
        context.view_layer.objects.active = result
    if context.scene.bquad.hide_original:
        try:
            original.hide_set(True)
        except RuntimeError:
            pass  # not in this view layer any more
    return result


class BQUAD_OT_target(bpy.types.Operator):
    """Set the quad count relative to the active mesh"""
    bl_idname = "bquad.set_target"
    bl_label = "Set Quad Count"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    ratio: bpy.props.FloatProperty(default=1.0, min=0.01, max=100.0)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context):
        # Count a triangle as half a quad.
        obj = context.active_object
        polygons = obj.data.polygons
        if obj.modifiers and context.mode == "OBJECT":
            # What gets remeshed is the result of the modifiers, a multires
            # at its viewport level for example.
            polygons = obj.evaluated_get(context.evaluated_depsgraph_get()).data.polygons
        if context.scene.bquad.only_selected:
            chosen = [p for p in polygons if p.select]
            polygons = chosen or polygons
        quads = sum(len(p.vertices) - 2 for p in polygons) / 2
        context.scene.bquad.target_faces = max(round(quads * self.ratio), 100)
        return {"FINISHED"}


classes = (BQUAD_OT_remesh, BQUAD_OT_target)
