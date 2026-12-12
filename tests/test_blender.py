# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end tests in a real Blender.

Run either way, after tools/fetch_libs.py:
    python tests/test_blender.py                      (with the bpy module)
    blender --background --python tests/test_blender.py
"""
import itertools
import pathlib
import sys
import unittest

import bpy  # must come before bmesh when using the bpy module
import bmesh

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bquad_remesher  # noqa: E402


def stats(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    result = {
        "faces": len(bm.faces),
        "sides": {len(f.verts) for f in bm.faces},
        "open": sum(e.is_boundary for e in bm.edges),
        "nonmanifold": sum(len(e.link_faces) > 2 for e in bm.edges),
        "volume": bm.calc_volume(signed=True),
    }
    bm.free()
    return result


class RemeshTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.settings = bpy.context.scene.bquad

    def remesh(self):
        self.assertEqual(bpy.ops.bquad.remesh(), {"FINISHED"})
        bpy.context.view_layer.update()
        return bpy.context.active_object

    def assert_clean(self, obj, volume):
        s = stats(obj)
        self.assertEqual(s["sides"], {4})
        self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))
        self.assertAlmostEqual(s["volume"] / volume, 1.0, delta=0.03)

    def test_sphere_hits_target_and_hides_original(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        original = bpy.context.active_object
        self.settings.target_faces = 2000
        result = self.remesh()
        self.assert_clean(result, 4.17)
        self.assertAlmostEqual(len(result.data.polygons), 2000, delta=300)
        self.assertTrue(original.hide_get())

    def test_suzanne(self):
        # Open mesh with separate eyes; one diagonal choice made it non-manifold.
        for symmetric in (False, True):
            with self.subTest(symmetric=symmetric):
                self.setUp()
                bpy.ops.mesh.primitive_monkey_add()
                self.settings.symmetry_x = symmetric
                self.settings.target_faces = 6000
                s = stats(self.remesh())
                self.assertEqual(s["sides"], {4})
                self.assertEqual(s["nonmanifold"], 0)
                self.assertGreater(s["faces"], 3000)

    def test_tiny_scaled_object(self):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0002, location=(3, 0, 0))
        original = bpy.context.active_object
        original.scale = (1, 2, 1)
        bpy.context.view_layer.update()
        self.settings.target_faces = 1000
        result = self.remesh()
        for a, b in zip(result.dimensions, original.dimensions):
            self.assertAlmostEqual(a / b, 1.0, delta=0.03)
        self.assertEqual(tuple(result.location), tuple(original.location))

    def test_every_symmetry_combination(self):
        for axes in itertools.product((False, True), repeat=3):
            if not any(axes):
                continue
            with self.subTest(axes=axes):
                self.setUp()
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
                s = self.settings
                s.symmetry_x, s.symmetry_y, s.symmetry_z = axes
                s.target_faces = 2000
                self.assert_clean(self.remesh(), 4.17)

    def test_materials_and_face_sets_are_kept(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        mesh = bpy.context.active_object.data
        for name in ("low", "high"):
            mesh.materials.append(bpy.data.materials.new(name))
        for polygon in mesh.polygons:
            polygon.material_index = int(polygon.center.z > 0)
        sets = mesh.attributes.new(".sculpt_face_set", "INT", "FACE")
        for i, polygon in enumerate(mesh.polygons):
            sets.data[i].value = 1 + int(polygon.center.x > 0)
        result = self.remesh().data
        self.assertEqual(len(result.materials), 2)
        self.assertEqual({p.material_index for p in result.polygons}, {0, 1})
        values = {d.value for d in result.attributes[".sculpt_face_set"].data}
        self.assertEqual(values, {1, 2})

    def test_presets(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
        bpy.ops.bquad.set_target(ratio=1.0)
        same = self.settings.target_faces
        bpy.ops.bquad.set_target(ratio=0.5)
        self.assertAlmostEqual(self.settings.target_faces, same / 2, delta=1)

    def test_three_faces_on_one_edge_is_refused(self):
        verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
        mesh = bpy.data.meshes.new("fan")
        mesh.from_pydata(verts, [], [(0, 1, 2), (0, 1, 3), (0, 1, 4)])
        obj = bpy.data.objects.new("fan", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        with self.assertRaisesRegex(RuntimeError, "three or more faces"):
            bpy.ops.bquad.remesh()

    def test_worker_crash_leaves_blender_running(self):
        bpy.ops.mesh.primitive_cube_add()
        original = bquad_remesher.process._command
        bquad_remesher.process._command = lambda job: [
            sys.executable, "-c", "import os; os.abort()"]
        try:
            with self.assertRaisesRegex(RuntimeError, "crashed"):
                bpy.ops.bquad.remesh()
        finally:
            bquad_remesher.process._command = original
        self.assertEqual(len(bpy.data.objects), 1)

    def test_time_limit(self):
        bpy.ops.mesh.primitive_cube_add()
        original = bquad_remesher.process._command
        bquad_remesher.process._command = lambda job: [
            sys.executable, "-c", "import time; time.sleep(60)"]
        self.settings.time_limit = 10
        try:
            with self.assertRaisesRegex(RuntimeError, "time limit"):
                bpy.ops.bquad.remesh()
        finally:
            bquad_remesher.process._command = original


if __name__ == "__main__":
    bquad_remesher.register()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RemeshTest)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if outcome.wasSuccessful() else 1)
