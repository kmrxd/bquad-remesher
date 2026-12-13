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
from mathutils.geometry import intersect_point_line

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


def distance_to_edges(obj, points):
    """Mean and largest distance from each point to the nearest mesh edge."""
    verts = obj.data.vertices
    segments = [(verts[a].co.copy(), verts[b].co.copy())
                for a, b in (e.vertices for e in obj.data.edges)]

    def nearest(point):
        best = float("inf")
        for a, b in segments:
            closest, t = intersect_point_line(point, a, b)
            closest = a if t < 0 else b if t > 1 else closest
            best = min(best, (point - closest).length)
        return best

    found = [nearest(p) for p in points]
    return sum(found) / len(found), max(found)


def material_border(obj):
    """Midpoints of the edges between different materials."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    points = [(e.verts[0].co + e.verts[1].co) / 2 for e in bm.edges
              if len(e.link_faces) == 2
              and e.link_faces[0].material_index != e.link_faces[1].material_index]
    bm.free()
    return points


def paint_halves(obj):
    """Two materials with a tilted border that no default layout follows."""
    for name in ("low", "high"):
        obj.data.materials.append(bpy.data.materials.new(name))
    for polygon in obj.data.polygons:
        c = polygon.center
        polygon.material_index = int(c.z + 0.45 * c.x > 0.2)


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

    def test_group_borders_are_followed(self):
        for detect_edges in (True, False):
            with self.subTest(detect_edges=detect_edges):
                self.setUp()
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
                original = bpy.context.active_object
                paint_halves(original)
                self.settings.use_sharp = detect_edges
                self.settings.target_faces = 1500
                result = self.remesh()
                mean, worst = distance_to_edges(result, material_border(original))
                self.assertLess(mean, 0.004)  # about 0.015 when ignored
                self.assertLess(worst, 0.03)
                self.assert_clean(result, 4.17)

    def test_borders_on_suzanne_with_symmetry(self):
        bpy.ops.mesh.primitive_monkey_add()
        paint_halves(bpy.context.active_object)
        self.settings.symmetry_x = True
        self.settings.target_faces = 4000
        s = stats(self.remesh())
        self.assertEqual((s["sides"], s["nonmanifold"]), ({4}, 0))

    def test_weights_colors_and_shape_keys(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        original = bpy.context.active_object
        original.scale = (1, 1, 2)
        verts = original.data.vertices
        group = original.vertex_groups.new(name="height")
        for v in verts:
            group.add([v.index], (v.co.z + 1) / 2, "REPLACE")
        paint = original.data.color_attributes.new("paint", "FLOAT_COLOR", "POINT")
        for v in verts:
            paint.data[v.index].color = ((v.co.x + 1) / 2, 0, 0, 1)
        original.shape_key_add(name="Basis")
        wide = original.shape_key_add(name="wide")
        for v in verts:
            wide.data[v.index].co = (v.co.x * 1.5, v.co.y, v.co.z)
        wide.value = 0.7
        original.active_shape_key_index = 1
        self.settings.target_faces = 1500

        result = self.remesh()

        self.assertEqual(original.active_shape_key_index, 1)
        self.assertFalse(original.show_only_shape_key)
        index = result.vertex_groups["height"].index
        colors = result.data.color_attributes["paint"].data
        keys = result.data.shape_keys.key_blocks
        self.assertAlmostEqual(keys["wide"].value, 0.7, places=5)
        for v in result.data.vertices:
            weight = next((g.weight for g in v.groups if g.group == index), 0.0)
            basis = keys["Basis"].data[v.index].co
            self.assertAlmostEqual(basis.length, 1.0, delta=0.03)  # not the mix
            self.assertAlmostEqual(weight, (basis.z + 1) / 2, delta=0.03)
            self.assertAlmostEqual(colors[v.index].color[0], (basis.x + 1) / 2,
                                   delta=0.03)
            self.assertAlmostEqual(keys["wide"].data[v.index].co.x,
                                   basis.x * 1.5, delta=0.03)

    def test_uvs_follow_their_islands(self):
        for symmetric in (False, True):
            with self.subTest(symmetric=symmetric):
                self.setUp()
                bpy.ops.mesh.primitive_cube_add()
                original = bpy.context.active_object
                self.settings.keep_uvs = True
                self.settings.symmetry_x = symmetric
                self.settings.target_faces = 600
                source = original.data
                islands = [[source.uv_layers.active.uv[i].vector for i in p.loop_indices]
                           for p in source.polygons]
                boxes = [(min(u.x for u in q), max(u.x for u in q),
                          min(u.y for u in q), max(u.y for u in q)) for q in islands]
                normals = [p.normal.copy() for p in source.polygons]
                result = self.remesh().data
                layer = result.uv_layers.active
                for polygon in result.polygons:
                    # The cube side this quad lies on must supply its UVs.
                    side = max(range(6), key=lambda i: polygon.normal.dot(normals[i]))
                    low_x, high_x, low_y, high_y = boxes[side]
                    for i in polygon.loop_indices:
                        u, v = layer.uv[i].vector
                        self.assertTrue(low_x - 0.02 <= u <= high_x + 0.02)
                        self.assertTrue(low_y - 0.02 <= v <= high_y + 0.02)

    def test_posed_rig_is_remeshed_at_rest(self):
        bpy.ops.object.armature_add()
        rig = bpy.context.active_object
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        original = bpy.context.active_object
        group = original.vertex_groups.new(name="Bone")
        group.add([v.index for v in original.data.vertices], 1.0, "REPLACE")
        modifier = original.modifiers.new("Armature", "ARMATURE")
        modifier.object = rig
        rig.pose.bones["Bone"].location = (5, 0, 0)
        self.settings.target_faces = 1000

        result = self.remesh()

        self.assertTrue(original.modifiers["Armature"].show_viewport)
        self.assertEqual(result.modifiers["Armature"].object, rig)
        rest = sum((v.co for v in result.data.vertices),
                   result.data.vertices[0].co * 0) / len(result.data.vertices)
        self.assertLess(rest.length, 0.1)  # mesh data is unposed
        posed = result.evaluated_get(bpy.context.evaluated_depsgraph_get())
        xs = [v.co.x for v in posed.data.vertices]
        self.assertGreater(min(xs), 2.0)  # and the rig still moves it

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
