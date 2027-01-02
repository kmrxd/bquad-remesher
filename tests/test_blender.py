# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end tests in a real Blender.

Run either way, after tools/fetch_libs.py:
    python tests/test_blender.py                      (with the bpy module)
    blender --background --python tests/test_blender.py
"""
import itertools
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

import bpy  # must come before bmesh when using the bpy module
import bmesh
from mathutils import Matrix, Vector, bvhtree
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_point_line
from mathutils.kdtree import KDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bquad_remesher  # noqa: E402
from bquad_remesher import mesh_io, process, retri  # noqa: E402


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
        # Off by default; on here so what they do stays tested.
        for name in ("smooth", "keep_groups", "keep_colors", "keep_weights",
                     "keep_attributes", "keep_shape_keys"):
            setattr(self.settings, name, True)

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
        # Open mesh with separate pieces; one diagonal choice made it non-manifold.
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

    def test_zigzag_border_does_not_set_a_floor(self):
        # The edge of a face selection zigzags from triangle to triangle. That
        # once made the engine trace patches along it and gave 1500 quads for
        # a request of 300.
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        dome = bpy.context.active_object
        bm = bmesh.new()
        bm.from_mesh(dome.data)
        bmesh.ops.delete(
            bm, geom=[f for f in bm.faces if f.calc_center_median().z <= 0.1],
            context="FACES")
        bm.to_mesh(dome.data)
        bm.free()
        self.settings.freeze_border = True
        self.settings.target_faces = 300
        result = self.remesh()
        self.assertLess(len(result.data.polygons), 450)

    def test_selected_faces_only(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        original = bpy.context.active_object
        faces = original.data.polygons
        for polygon in faces:
            polygon.select = polygon.center.z > 0.1
        kept = [p.index for p in faces if not p.select]
        kept_centers = sorted(round(faces[i].center.z, 3) for i in kept)
        self.settings.only_selected = True
        self.settings.target_faces = 2500
        result = self.remesh()
        s = stats(result)
        self.assertEqual(s["sides"] & {3, 4}, s["sides"])
        self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))
        self.assertAlmostEqual(s["volume"] / 4.17, 1.0, delta=0.03)
        # The faces that were not selected are all still there, untouched.
        bm = bmesh.new()
        bm.from_mesh(result.data)
        lower = [f for f in bm.faces if f.calc_center_median().z < 0.0]
        self.assertEqual(len(lower), len([c for c in kept_centers if c < 0.0]))
        self.assertTrue(all(len(f.verts) == 3 for f in lower))
        bm.free()
        # The cut-out copies are gone.
        self.assertEqual(sorted(o.name for o in bpy.data.objects),
                         ["Icosphere", "Icosphere_remesh"])
        self.assertFalse([m for m in bpy.data.meshes if m.name.startswith("bquad_")])

    def test_remesh_straight_from_edit_mode(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(bpy.context.active_object.data)
        for face in bm.faces:
            face.select_set(face.calc_center_median().z > 0.1)
        bmesh.update_edit_mesh(bpy.context.active_object.data)
        self.settings.only_selected = True
        self.settings.target_faces = 500
        self.assertEqual(bpy.context.mode, "EDIT_MESH")
        result = self.remesh()
        self.assertEqual(bpy.context.mode, "OBJECT")
        s = stats(result)
        self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))
        self.assertEqual(result.name, "Icosphere_remesh")

    def test_remesh_straight_from_sculpt_mode(self):
        for mode, name in (("SCULPT", "SCULPT"), ("VERTEX_PAINT", "PAINT_VERTEX")):
            with self.subTest(mode=mode):
                self.setUp()
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
                bpy.ops.object.mode_set(mode=mode)
                self.assertEqual(bpy.context.mode, name)
                self.settings.target_faces = 500
                result = self.remesh()
                # Back in the mode it started in, now on the result.
                self.assertEqual(bpy.context.mode, name)
                self.assertIs(bpy.context.active_object, result)
                bpy.ops.object.mode_set(mode="OBJECT")
                s = stats(result)
                self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))

    def test_selected_faces_needs_a_selection(self):
        bpy.ops.mesh.primitive_cube_add()
        for polygon in bpy.context.active_object.data.polygons:
            polygon.select = False
        self.settings.only_selected = True
        with self.assertRaises(RuntimeError):
            bpy.ops.bquad.remesh()
        # With everything selected it is an ordinary remesh.
        for polygon in bpy.context.active_object.data.polygons:
            polygon.select = True
        self.settings.target_faces = 600
        result = self.remesh()
        self.assertEqual(stats(result)["sides"], {4})

    def test_several_selected_meshes(self):
        bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 0, 0))
        bpy.ops.mesh.primitive_cube_add(location=(5, 0, 0))
        cube = bpy.context.active_object
        bpy.ops.mesh.primitive_monkey_add(location=(-5, 0, 0))
        bpy.ops.object.select_all(action="SELECT")
        bpy.context.view_layer.objects.active = cube
        self.settings.target_faces = 600
        self.assertEqual(bpy.ops.bquad.remesh(), {"FINISHED"})
        made = sorted(o.name for o in bpy.data.objects if o.name.endswith("_remesh"))
        self.assertEqual(made, ["Cube_remesh", "Sphere_remesh", "Suzanne_remesh"])
        for obj in bpy.data.objects:
            self.assertEqual(obj.hide_get(), not obj.name.endswith("_remesh"))
        self.assertEqual(sorted(o.name for o in bpy.context.selected_objects), made)
        for name in made:
            self.assertEqual(stats(bpy.data.objects[name])["sides"] & {5, 6}, set())

    def test_crash_without_preprocess_is_retried(self):
        # A 48-sided cone with Preprocess off used to stop QuadWild.
        bpy.ops.mesh.primitive_cone_add(vertices=48)
        self.settings.preprocess = False
        self.settings.target_faces = 300
        result = self.remesh()
        s = stats(result)
        self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))

    def test_odd_inputs(self):
        # Stray geometry, flipped or uneven scale, a scaled parent and hidden
        # faces must all give a clean closed mesh the size of the original.
        def stray(obj):
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bm.verts.new((5, 5, 5))
            bm.edges.new((bm.verts.new((6, 0, 0)), bm.verts.new((7, 0, 0))))
            bm.to_mesh(obj.data)
            bm.free()

        def flipped(obj):
            obj.scale = (-1, 1, 1)

        def parented(obj):
            parent = bpy.data.objects.new("parent", None)
            bpy.context.scene.collection.objects.link(parent)
            parent.scale = (2, 2, 2)
            obj.parent = parent

        def hidden(obj):
            for polygon in obj.data.polygons[:100]:
                polygon.hide = True

        for tweak in (stray, flipped, parented, hidden):
            with self.subTest(tweak=tweak.__name__):
                self.setUp()
                bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
                original = bpy.context.active_object
                size = original.dimensions.copy()  # the sphere alone
                tweak(original)
                bpy.context.view_layer.update()
                if tweak is not stray:
                    size = original.dimensions.copy()
                self.settings.target_faces = 1000
                result = self.remesh()
                s = stats(result)
                self.assertEqual(s["sides"], {4})
                self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))
                for a, b in zip(result.dimensions, size):
                    self.assertAlmostEqual(a / b, 1.0, delta=0.03)

    def test_empty_mesh_is_refused(self):
        bpy.data.objects.new("empty", bpy.data.meshes.new("empty"))
        obj = bpy.data.objects["empty"]
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        with self.assertRaises(RuntimeError):
            bpy.ops.bquad.remesh()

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

    def test_creased_edges_are_followed(self):
        samples = [Vector((math.cos(a), math.sin(a), 0.0))
                   for a in (i * math.tau / 90 for i in range(90))]
        means = []
        for creased in (False, True):
            self.setUp()
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
            sphere = bpy.context.active_object
            if creased:
                crease = sphere.data.attributes.new("crease_edge", "FLOAT", "EDGE")
                for edge in sphere.data.edges:
                    a, b = (sphere.data.vertices[i].co for i in edge.vertices)
                    if abs(a.z) < 1e-4 and abs(b.z) < 1e-4:
                        crease.data[edge.index].value = 1.0
            self.settings.target_faces = 1500
            result = self.remesh()
            means.append(distance_to_edges(result, samples)[0])
        print(f"\n  crease: {means[0]:.4f} plain, {means[1]:.4f} creased")
        self.assertLess(means[1], means[0] / 3)

    def test_broken_creases_are_ignored(self):
        def marked(bm, sharp=False):
            """How many steep edges there are, followed ones, and loose ends."""
            bm.normal_update()
            if sharp:
                bm.edges.ensure_lookup_table()
                bm.edges[0].smooth = False
            steep = sum(len(e.link_faces) == 2
                        and e.calc_face_angle(0) > self.settings.sharp_angle
                        for e in bm.edges)
            mesh_io._mark_features(bm, self.settings)
            inner = [e for e in bm.edges if e.tag and len(e.link_faces) == 2]
            ends = sum(sum(x.tag for x in v.link_edges) == 1
                       for e in inner for v in e.verts)
            bm.free()
            return steep, len(inner), ends

        def ridge(length):
            """A low roof whose top is only sharp over `length`."""
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=40, y_segments=40, size=1)
            for v in bm.verts:
                slope = 0.5 * max(0.0, 1.0 - (v.co.y / (length * 0.8)) ** 2) ** 0.25
                v.co.z = slope * max(0.0, 0.1 - abs(v.co.x))
            return bm

        steep, followed, ends = marked(ridge(0.22))  # a few edges long
        self.assertGreater(steep, followed)
        self.assertEqual(ends, 0)
        steep, followed, ends = marked(ridge(1.2))  # a real line
        self.assertEqual(followed, steep)
        self.assertGreater(followed, 10)

        sphere = bmesh.new()
        bmesh.ops.create_icosphere(sphere, subdivisions=4, radius=1.0)
        self.assertEqual(marked(sphere, sharp=True)[1], 1)  # the user's mark

        cube = bmesh.new()
        bmesh.ops.create_cube(cube, size=2)
        bmesh.ops.subdivide_edges(cube, edges=cube.edges[:], cuts=7,
                                  use_grid_fill=True)
        self.assertEqual(marked(cube)[1:], (12 * 8, 0))

    def test_splitting_slivers_does_not_double_faces(self):
        """This used to multiply faces until Blender seemed to hang."""
        bm = bmesh.new()
        a, b, c, d, e = [bm.verts.new(p) for p in (
            (0, 0, 0), (2, 0, 0), (1, 0, 0), (1, 1, 0), (1, -1, 0))]
        for face in ((a, b, d), (a, c, b), (c, a, e), (b, c, e)):
            bm.faces.new(face)  # (a, c, b) has its points in a line
        bm.normal_update()
        retri.split_long_edges(bm, 0.3)
        faces = [frozenset(f.verts) for f in bm.faces]
        self.assertEqual(len(faces), len(set(faces)))
        self.assertLess(len(faces), 1000)
        self.assertFalse([e for e in bm.edges if len(e.link_faces) > 2])
        self.assertFalse([e for e in bm.edges if e.calc_length() > 0.3])
        bm.free()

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

    def test_sculpt_mask_is_kept_from_sculpt_mode(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        obj = bpy.context.active_object
        mask = obj.data.attributes.new(".sculpt_mask", "FLOAT", "POINT")
        for i, v in enumerate(obj.data.vertices):
            mask.data[i].value = float(v.co.z > 0)
        bpy.ops.object.mode_set(mode="SCULPT")
        result = self.remesh()
        values = [d.value for d in result.data.attributes[".sculpt_mask"].data]
        self.assertTrue(any(v > 0.9 for v in values))
        self.assertTrue(any(v < 0.1 for v in values))
        for v, d in zip(result.data.vertices, result.data.attributes[".sculpt_mask"].data):
            if abs(v.co.z) > 0.2:
                self.assertEqual(d.value > 0.5, v.co.z > 0)

    def test_multires_is_remeshed_at_its_viewport_level(self):
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.active_object
        obj.modifiers.new("Multires", "MULTIRES")
        for _ in range(3):
            bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
        self.settings.target_faces = 600
        result = self.remesh()
        self.assertFalse(result.modifiers)
        # A smoothed cube is rounder than the base cube: its corners are pulled in.
        corner = max(v.co.length for v in result.data.vertices)
        self.assertLess(corner, 1.55)
        self.assertGreater(len(result.data.polygons), 300)

    def test_a_result_can_be_remeshed_again(self):
        bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=24)
        self.settings.target_faces = 1200
        first = self.remesh()
        self.assertEqual(stats(first)["sides"], {4})
        self.settings.target_faces = 400
        second = self.remesh()
        s = stats(second)
        self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))
        self.assertEqual(s["sides"], {4})
        self.assertLess(len(second.data.polygons), 700)

    def test_faceted_model_retry_never_makes_things_worse(self):
        # Suzanne stops at about 1600 quads for a target of 300. The retry on a
        # smoothed copy is only kept when it is clearly better, so the result
        # is either the first one or a cleaner, lower one: never worse.
        bpy.ops.mesh.primitive_monkey_add()
        source = bpy.context.active_object
        self.settings.target_faces = 300
        result = self.remesh()
        s = stats(result)
        self.assertLess(len(result.data.polygons), 1800)
        self.assertEqual(s["sides"], {4})
        self.assertEqual(s["nonmanifold"], 0)
        bm = bmesh.new()
        bm.from_mesh(source.data)
        tree = bvhtree.BVHTree.FromBMesh(bm)
        worst = max(tree.find_nearest(v.co)[3] for v in result.data.vertices)
        bm.free()
        self.assertLess(worst, 0.1)  # Suzanne is about 2.7 wide
        names = [o.name for o in bpy.data.objects if o.type == "MESH"]
        self.assertEqual(len(names), 2)  # the original and one result
        self.assertEqual(len([m for m in bpy.data.meshes if m.users == 0]), 0)

    def test_cube_with_a_hole_stays_watertight(self):
        # The engine leaves a tiny degenerate hole at some sharp corners.
        bpy.ops.mesh.primitive_cube_add(size=2)
        cube = bpy.context.active_object
        bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=3, vertices=48)
        cylinder = bpy.context.active_object
        boolean = cube.modifiers.new("hole", "BOOLEAN")
        boolean.object = cylinder
        boolean.operation = "DIFFERENCE"
        bpy.context.view_layer.objects.active = cube
        bpy.ops.object.modifier_apply(modifier="hole")
        bpy.data.objects.remove(cylinder)
        bpy.ops.object.select_all(action="DESELECT")
        cube.select_set(True)
        bpy.context.view_layer.objects.active = cube
        self.settings.target_faces = 600
        s = stats(self.remesh())
        self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))

    def test_same_counts_the_modifier_result(self):
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.active_object
        obj.modifiers.new("Multires", "MULTIRES")
        for _ in range(3):
            bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
        bpy.ops.bquad.set_target(ratio=1.0)
        self.assertEqual(self.settings.target_faces, 384)  # 6 faces * 4^3

    def test_skewed_quads_are_found(self):
        bm = bmesh.new()
        square = [bm.verts.new(p) for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
        bm.faces.new(square)
        sheared = [bm.verts.new(p) for p in ((3, 0, 0), (4, 0, 0), (6.5, 0.8, 0), (5.5, 0.8, 0))]
        bm.faces.new(sheared)
        found = bquad_remesher.mesh_io._skewed_faces(bm)
        self.assertEqual(len(found), 1)
        self.assertGreater(found[0].calc_center_median().x, 2)  # the sheared one
        bm.free()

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

    def test_custom_attributes_are_copied(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        sphere = bpy.context.active_object
        mesh = sphere.data
        height = mesh.attributes.new("height", "FLOAT", "POINT")
        height.data.foreach_set("value", [v.co.z for v in mesh.vertices])
        zone = mesh.attributes.new("zone", "INT", "FACE")
        zone.data.foreach_set("value", [int(p.center.z > 0) for p in mesh.polygons])
        flow = mesh.attributes.new("flow", "FLOAT_VECTOR", "POINT")
        flow.data.foreach_set("vector", [c for v in mesh.vertices for c in v.co])
        self.settings.target_faces = 1000
        result = self.remesh()
        out = result.data
        self.assertEqual(out.attributes["height"].data_type, "FLOAT")
        self.assertEqual(out.attributes["zone"].domain, "FACE")
        for vertex, value in zip(out.vertices, out.attributes["height"].data):
            self.assertAlmostEqual(value.value, vertex.co.z, delta=0.05)
        for vertex, value in zip(out.vertices, out.attributes["flow"].data):
            self.assertLess((Vector(value.vector) - vertex.co).length, 0.06)
        wrong = sum(1 for p, v in zip(out.polygons, out.attributes["zone"].data)
                    if abs(p.center.z) > 0.1 and v.value != int(p.center.z > 0))
        self.assertEqual(wrong, 0)
        self.settings.keep_attributes = False
        bpy.context.view_layer.objects.active = sphere
        sphere.hide_set(False)
        sphere.select_set(True)
        plain = self.remesh()
        self.assertNotIn("height", plain.data.attributes)

    def test_uvs_follow_their_islands(self):
        for symmetric in (False, True):
            with self.subTest(symmetric=symmetric):
                self.setUp()
                bpy.ops.mesh.primitive_cube_add()
                original = bpy.context.active_object
                self.settings.keep_uvs = True
                self.settings.symmetry_x = symmetric
                self.settings.target_faces = 600
                # Even quads: a quad straddling a cube edge takes UVs from both
                # sides, which this check is not about.
                self.settings.adaptive = 0.0
                source = original.data
                islands = [[source.uv_layers.active.uv[i].vector for i in p.loop_indices]
                           for p in source.polygons]
                boxes = [(min(u.x for u in q), max(u.x for u in q),
                          min(u.y for u in q), max(u.y for u in q)) for q in islands]
                normals = [p.normal.copy() for p in source.polygons]
                result = self.remesh().data
                layer = result.uv_layers.active
                wrong = []
                for polygon in result.polygons:
                    # The cube side this quad lies on must supply its UVs.
                    side = max(range(6), key=lambda i: polygon.normal.dot(normals[i]))
                    # A sliver along an edge has no side of its own, and a quad
                    # bent around an edge takes UVs from both sides.
                    if polygon.area < 0.0004 or polygon.normal.dot(normals[side]) < 0.99:
                        continue
                    low_x, high_x, low_y, high_y = boxes[side]
                    for i in polygon.loop_indices:
                        u, v = layer.uv[i].vector
                        if not (low_x - 0.02 <= u <= high_x + 0.02
                                and low_y - 0.02 <= v <= high_y + 0.02):
                            point = result.vertices[result.loops[i].vertex_index].co
                            wrong.append(
                                f"side {side} fit {polygon.normal.dot(normals[side]):.2f} "
                                f"uv ({u:.3f}, {v:.3f}) box {boxes[side]} "
                                f"at {tuple(round(c, 3) for c in point)} quad "
                                + str([tuple(round(c, 4) for c in result.vertices[k].co)
                                       for k in polygon.vertices]) + " uvs "
                                + str([tuple(round(c, 3) for c in layer.uv[j].vector)
                                       for j in polygon.loop_indices]))
                self.assertEqual(len(wrong), 0, "\n".join(wrong[:8]))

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
        for axis in range(3):  # mesh data is unposed: centred on the origin
            values = [v.co[axis] for v in result.data.vertices]
            self.assertAlmostEqual(min(values) + max(values), 0.0, delta=0.1)
        posed = result.evaluated_get(bpy.context.evaluated_depsgraph_get())
        xs = [v.co.x for v in posed.data.vertices]
        self.assertGreater(min(xs), 2.0)  # and the rig still moves it

    def add_guide(self, points, cyclic=False):
        curve = bpy.data.curves.new("guide", "CURVE")
        curve.dimensions = "3D"
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for point, co in zip(spline.points, points):
            point.co = (*co, 1.0)
        spline.use_cyclic_u = cyclic
        collection = self.settings.guides
        if collection is None:
            collection = self.settings.guides = bpy.data.collections.new("g")
            bpy.context.scene.collection.children.link(collection)
        collection.objects.link(bpy.data.objects.new("guide", curve))
        bpy.context.view_layer.update()

    def guided_sphere(self, points, cyclic=False, use=True, **settings):
        """Remesh a sphere; return the result and its distance to the stroke."""
        self.setUp()
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        original = bpy.context.active_object
        self.add_guide(points, cyclic)
        self.settings.use_guides = use
        self.settings.target_faces = 1500
        for name, value in settings.items():
            setattr(self.settings, name, value)
        result = self.remesh()
        self.assertTrue(original.hide_get())
        samples = [Vector(a).lerp(Vector(b), t / 8).normalized()
                   for a, b in zip(points, points[1:]) for t in range(9)]
        return result, distance_to_edges(result, samples)

    def test_closed_guide_is_followed(self):
        ring = [(math.cos(a) * 0.8, math.sin(a) * 0.8,
                 0.6 + 0.25 * math.cos(a))
                for a in (i * math.tau / 48 for i in range(48))]
        ring = [tuple(c / math.hypot(*p) for c in p) for p in ring]
        points = ring + ring[:1]
        _, (without, _) = self.guided_sphere(points, cyclic=False, use=False)
        result, (mean, worst) = self.guided_sphere(points)
        print(f"\n  closed guide: {without:.4f} unguided, {mean:.4f} guided, "
              f"worst {worst:.4f}")
        self.assertLess(mean, without / 3)
        self.assert_clean(result, 4.17)

    def test_guide_inside_a_selection(self):
        ring = [(math.cos(a) * 0.8, math.sin(a) * 0.8, 0.6)
                for a in (i * math.tau / 48 for i in range(49))]
        ring = [tuple(c / math.hypot(*p) for c in p) for p in ring]
        samples = [Vector(a).lerp(Vector(b), t / 8)
                   for a, b in zip(ring, ring[1:]) for t in range(9)]
        means = []
        for use in (False, True):
            self.setUp()
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
            sphere = bpy.context.active_object
            for polygon in sphere.data.polygons:
                polygon.select = polygon.center.z > -0.1
            self.add_guide(ring, False)
            self.settings.use_guides = use
            self.settings.only_selected = True
            self.settings.target_faces = 1500
            result = self.remesh()
            s = stats(result)
            self.assertEqual((s["open"], s["nonmanifold"]), (0, 0))
            means.append(distance_to_edges(result, [Vector(p).normalized()
                                                    for p in samples])[0])
        print(f"\n  guide in a selection: {means[0]:.4f} unguided, "
              f"{means[1]:.4f} guided")
        self.assertLess(means[1], means[0] / 3)

    def test_open_guide_is_followed(self):
        points = [(math.sin(a), -math.cos(a) * math.cos(0.5 * a),
                   math.cos(a) * math.sin(0.5 * a))
                  for a in (-1.0 + i * 0.1 for i in range(21))]
        _, (without, _) = self.guided_sphere(points, use=False)
        result, (mean, worst) = self.guided_sphere(points)
        print(f"\n  open guide: {without:.4f} unguided, {mean:.4f} guided, "
              f"worst {worst:.4f}")
        self.assertLess(mean, without / 3)
        self.assert_clean(result, 4.17)

    def test_guide_on_mirrored_side_and_far_away(self):
        points = [(-math.cos(a), math.sin(a), 0.3) for a in
                  (-0.6 + i * 0.1 for i in range(13))]
        points = [tuple(c / math.hypot(*p) for c in p) for p in points]
        result, (mean, _) = self.guided_sphere(points, symmetry_x=True)
        self.assertLess(mean, 0.01)  # drawn on -X, applied through the mirror
        self.assert_clean(result, 4.17)
        result, _ = self.guided_sphere([(5, 5, 5), (6, 5, 5)])
        self.assert_clean(result, 4.17)

    def test_draw_and_finish_guide_operators(self):
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        self.assertEqual(bpy.ops.bquad.draw_guide(), {"FINISHED"})
        self.assertEqual(bpy.context.mode, "EDIT_CURVE")
        self.assertEqual(bpy.ops.bquad.finish_guide(), {"FINISHED"})
        self.assertEqual(bpy.context.active_object, cube)
        self.assertEqual(len(self.settings.guides.objects), 0)  # empty: removed

    def test_dense_mesh_is_not_slow(self):
        # About 32,000 faces with UV borders: every preparation step runs.
        bpy.ops.mesh.primitive_monkey_add()
        modifier = bpy.context.active_object.modifiers.new("s", "SUBSURF")
        modifier.levels = 3
        self.settings.keep_uvs = True
        self.settings.target_faces = 6000
        start = time.monotonic()
        self.assertEqual(stats(self.remesh())["sides"], {4})
        self.assertLess(time.monotonic() - start, 90)  # took minutes before

    def edge_ratio(self, result):
        """Mean edge length in the top cap divided by that in the bottom cap."""
        verts = result.data.vertices
        top, bottom = [], []
        for edge in result.data.edges:
            a, b = (verts[i].co for i in edge.vertices)
            z = (a.z + b.z) / 2
            if abs(z) > 0.35:
                (top if z > 0 else bottom).append((a - b).length)
        return (sum(top) / len(top)) / (sum(bottom) / len(bottom))

    def painted_sphere(self, density, group_name="BQuad Density", **settings):
        self.setUp()
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        original = bpy.context.active_object
        group = original.vertex_groups.new(name=group_name)
        self.settings.density_group = group_name
        for v in original.data.vertices:
            weight = min(max((v.co.z + 0.15) / 0.3, 0.0), 1.0)
            group.add([v.index], weight, "REPLACE")
        self.settings.density = density
        self.settings.target_faces = 3000
        for name, value in settings.items():
            setattr(self.settings, name, value)
        result = self.remesh()
        self.assert_clean(result, 4.17)
        self.assertAlmostEqual(len(result.data.polygons), 3000, delta=600)
        for v in result.data.vertices:
            self.assertAlmostEqual(v.co.length, 1.0, delta=0.02)  # shape kept
        return result

    def test_any_vertex_group_can_set_the_density(self):
        even = self.edge_ratio(self.painted_sphere(1.0))
        custom = self.edge_ratio(self.painted_sphere(2.0, group_name="forehead"))
        self.assertGreater(even / custom, 1.3)

    def test_painted_density(self):
        even = self.edge_ratio(self.painted_sphere(1.0))
        dense = self.edge_ratio(self.painted_sphere(2.0))
        sparse = self.edge_ratio(self.painted_sphere(0.5))
        print(f"\n  painted/unpainted edge length: {sparse:.2f} at 0.5x, "
              f"{even:.2f} at 1x, {dense:.2f} at 2x")
        self.assertAlmostEqual(even, 1.0, delta=0.15)
        self.assertLess(dense, 0.75)
        self.assertGreater(sparse, 1.35)

    def test_density_with_symmetry(self):
        # Weaker than without symmetry: a half mesh has fewer, larger patches,
        # and quad size can only change from patch to patch.
        self.assertLess(self.edge_ratio(self.painted_sphere(2.0, symmetry_x=True)),
                        0.85)

    def test_remesh_retries_without_ridges_when_the_engine_fails(self):
        from bquad_remesher import mesh_io
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1.0)
        obj = bpy.context.active_object
        for v in obj.data.vertices:
            a = math.acos(max(-1.0, min(1.0, v.co.normalized().z)))
            if a < 0.75:
                x = a / 0.75
                v.co = v.co.normalized() * (1 - 0.32 * (1 - x * x) ** 1.5)
        self.settings.target_faces = 400
        real = mesh_io.build_mesh
        calls = []

        def failing(output, source, name, own=None):
            calls.append(source.ridges)
            if source.ridges:
                raise RuntimeError("forced failure")
            return real(output, source, name, own)

        mesh_io.build_mesh = failing
        try:
            self.remesh()
        finally:
            mesh_io.build_mesh = real
        self.assertEqual(calls[-1], 0)
        self.assertGreater(len(calls), 1)
        self.assertGreater(len(bpy.context.active_object.data.polygons), 100)

    def engine_log(self):
        """Remesh the active object and return the engine's log with the result."""
        logs = []
        cleanup = process.Job.cleanup

        def keep(job):
            with open(job.log_path, encoding="utf-8", errors="replace") as handle:
                logs.append(handle.read())
            cleanup(job)

        process.Job.cleanup = keep
        try:
            result = self.remesh()
        finally:
            process.Job.cleanup = cleanup
        return result, "".join(logs)

    @unittest.skipUnless(os.environ.get("CI"), "needs the engine built from this source")
    def test_smooth_closed_shape_follows_curvature(self):
        bpy.ops.mesh.primitive_torus_add(major_segments=96, minor_segments=32)
        self.settings.target_faces = 1500
        result, log = self.engine_log()
        self.assertIn("Following curvature", log)
        self.assertNotIn("flow: not used", log)
        found = stats(result)
        self.assertEqual(found["sides"], {4})
        self.assertEqual((found["open"], found["nonmanifold"]), (0, 0))
        self.assertGreater(found["volume"], 0)
        self.assertLess(abs(found["faces"] - 1500), 300)

    @unittest.skipUnless(os.environ.get("CI"), "needs the engine built from this source")
    def test_hollow_gets_a_loop_around_it(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64)
        axis = Vector((0.5, -0.7, 0.5)).normalized()
        for vertex in bpy.context.active_object.data.vertices:
            angle = axis.angle(vertex.co)
            if angle < 0.5:
                vertex.co *= 1 - 0.35 * (math.cos(angle / 0.5 * math.pi) + 1) / 2
        self.settings.target_faces = 1500
        result, log = self.engine_log()
        self.assertIn("loops around hollows", log)
        # the last attempt with loops must be the one that was kept
        self.assertNotIn("loops not usable",
                         log.rsplit("loops around hollows", 1)[1])
        found = stats(result)
        self.assertEqual(found["sides"], {4})
        self.assertEqual((found["open"], found["nonmanifold"]), (0, 0))

    @unittest.skipUnless(os.environ.get("CI"), "needs the engine built from this source")
    def test_small_step_on_a_dense_shape_is_kept(self):
        # a long rounded tube that drops to a slightly smaller one
        bm = bmesh.new()
        around, along = 200, 300
        rows = []
        profile = [(1.0, 3.0 * i / along) for i in range(along + 1)]
        profile += [(0.9, 3.0 + 3.0 * i / along) for i in range(along + 1)]
        for radius, height in profile:
            radius += 0.08 * math.sin(1.1 * height)  # curved, as a sculpt is
            rows.append([bm.verts.new((
                radius * math.cos(2 * math.pi * k / around),
                radius * math.sin(2 * math.pi * k / around), height))
                for k in range(around)])
        for low, high in zip(rows, rows[1:]):
            for k in range(around):
                bm.faces.new((low[k], low[k - 1], high[k - 1], high[k]))
        for row, height, turn in ((rows[0], -0.5, 1), (rows[-1], 6.45, -1)):
            tip = bm.verts.new((0, 0, height))
            for k in range(around):
                bm.faces.new((row[k - 1], row[k], tip)[::turn])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new("step")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("step", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        self.settings.target_faces = 1500
        result, log = self.engine_log()
        # the two edges of the step make one line; each end has a rim as well
        self.assertIn("3 of 3 sharp lines kept", log)
        found = stats(result)
        self.assertEqual(found["sides"], {4})
        self.assertEqual((found["open"], found["nonmanifold"]), (0, 0))
        radii = [math.hypot(v.co.x, v.co.y) for v in result.data.vertices
                 if abs(v.co.z - 3.0) < 0.03]
        self.assertGreater(sum(r > 0.96 for r in radii), 20)
        self.assertGreater(sum(r < 0.92 for r in radii), 20)

    @unittest.skipUnless(os.environ.get("CI"), "needs the engine built from this source")
    def test_dense_hard_edged_shape_keeps_its_edges(self):
        bpy.ops.mesh.primitive_cube_add()
        mesh = bpy.context.active_object.data
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=100, use_grid_fill=True)
        bm.to_mesh(mesh)
        bm.free()
        self.settings.target_faces = 1000
        result, log = self.engine_log()
        self.assertNotIn("Following curvature", log)
        corner = Vector((1, 1, 1))
        self.assertLess(min((v.co - corner).length for v in result.data.vertices), 0.01)

    def test_hard_edges_use_the_patch_method(self):
        bpy.ops.mesh.primitive_cube_add()
        self.settings.target_faces = 600
        result, log = self.engine_log()
        self.assertNotIn("Following curvature", log)
        self.assertEqual(stats(result)["open"], 0)

    @unittest.skipUnless(os.environ.get("CI"), "needs the engine built from this source")
    def test_detailed_shape_goes_below_its_floor(self):
        bpy.ops.mesh.primitive_monkey_add()
        obj = bpy.context.active_object
        modifier = obj.modifiers.new("smooth", "SUBSURF")
        modifier.levels = 3
        bpy.ops.object.modifier_apply(modifier="smooth")
        self.settings.target_faces = 300
        self.remesh()
        made = bpy.context.active_object.data
        self.assertLess(len(made.polygons), 2000)
        self.assertTrue(all(len(p.vertices) == 4 for p in made.polygons))

    @unittest.skipUnless(os.environ.get("CI"), "needs the engine built from this source")
    def test_radial_symmetry_goes_below_its_floor(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64)
        for v in bpy.context.active_object.data.vertices:
            angle = math.atan2(v.co.y, v.co.x)
            v.co *= 1 + 0.15 * math.cos(angle * 4) * math.sin(v.co.z * 6)
        self.settings.target_faces = 400
        self.settings.radial_count = 4
        self.remesh()
        made = bpy.context.active_object
        self.assertLess(len(made.data.polygons), 1000)
        s = stats(made)
        self.assertEqual((s["sides"], s["open"], s["nonmanifold"]), ({4}, 0, 0))

    def test_walls_thinner_than_a_quad_are_recognised(self):
        from bquad_remesher import mesh_io
        for thickness, expected in ((0.05, True), (0.6, False)):
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.scale(bm, verts=bm.verts, vec=(1.0, 1.0, thickness / 2))
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=12, use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.normal_update()
            self.assertEqual(mesh_io._walls_thinner_than(bm, 0.2), expected)
            bm.free()

    def test_sharp_edges_of_large_faces_are_kept(self):
        # The caps have many sides; triangulating them must not move the marks.
        bpy.ops.mesh.primitive_cylinder_add(vertices=64)
        self.settings.target_faces = 2000
        self.remesh()
        points = [v.co for v in bpy.context.active_object.data.vertices]
        for height in (-1.0, 1.0):
            for i in range(64):
                angle = 2 * math.pi * i / 64
                rim = Vector((math.cos(angle), math.sin(angle), height))
                self.assertLess(min((p - rim).length for p in points), 0.08)
            on_rim = [p for p in points
                      if abs(p.z - height) < 0.005 and abs(p.xy.length - 1) < 0.01]
            self.assertGreater(len(on_rim), 40)

    def test_ridges_are_found_on_a_rim_and_not_on_a_sphere(self):
        from bquad_remesher import ridges
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0)
        self.assertEqual(ridges.find(bm, 0.1)[0], [])
        axis = Vector((0, 0, 1))
        for v in bm.verts:
            a = math.acos(max(-1.0, min(1.0, v.co.normalized().dot(axis))))
            if a < 0.75:
                x = a / 0.75
                v.co = v.co.normalized() * (1 - 0.32 * (1 - x * x) ** 1.5)
        bm.normal_update()
        found, power = ridges.find(bm, 0.1)
        self.assertEqual(len(power), len(found))
        bm.free()
        self.assertGreater(len(found), 20)
        for start, end in found:
            middle = (Vector(start) + Vector(end)) / 2
            self.assertLess(math.degrees(math.acos(middle.normalized().z)), 46)

    def test_a_strip_of_tiny_quads_is_welded_away(self):
        from bquad_remesher import mesh_io
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5, use_grid_fill=True)
        columns = sorted({round(v.co.x, 6) for v in bm.verts})
        for v in bm.verts:
            if round(v.co.x, 6) == columns[3]:
                v.co.x = columns[2] + 0.004
        before = len(bm.faces)
        mesh_io._merge_slivers(bm)
        self.assertLess(len(bm.faces), before)
        self.assertTrue(all(len(f.verts) == 4 for f in bm.faces))
        self.assertTrue(all(len(e.link_faces) == 2 for e in bm.edges))
        bm.free()

    def test_adaptive_size(self):
        """A long ellipsoid gets smaller quads at its sharply curved ends."""
        ratios = []
        for amount in (0.0, 1.0):
            self.setUp()
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
            for v in bpy.context.active_object.data.vertices:
                v.co.x *= 3
            self.settings.adaptive = amount
            self.settings.target_faces = 3000
            result = self.remesh()
            self.assertEqual(stats(result)["sides"], {4})
            verts = result.data.vertices
            ends, middle = [], []
            for edge in result.data.edges:
                a, b = (verts[i].co for i in edge.vertices)
                x = abs(a.x + b.x) / 2
                if x > 2.4:
                    ends.append((a - b).length)
                elif x < 1.0:
                    middle.append((a - b).length)
            ratios.append((sum(ends) / len(ends)) / (sum(middle) / len(middle)))
        print(f"\n  end/middle edge length: {ratios[0]:.2f} off, {ratios[1]:.2f} on")
        self.assertLess(ratios[1], ratios[0] * 0.8)

    def test_paint_density_operators(self):
        bpy.ops.mesh.primitive_cube_add()
        self.assertEqual(bpy.ops.bquad.paint_density(), {"FINISHED"})
        self.assertEqual(bpy.context.mode, "PAINT_WEIGHT")
        self.assertEqual(bpy.ops.bquad.finish_density(), {"FINISHED"})
        self.assertIn("BQuad Density", bpy.context.active_object.vertex_groups)

    def test_folded_quads_are_untangled(self):
        # A flat 6x6 grid with one point dragged past its neighbours.
        grid = bmesh.new()
        bmesh.ops.create_grid(grid, x_segments=6, y_segments=6, size=1.0)
        source = bquad_remesher.mesh_io.Source()
        source.tree = BVHTree.FromBMesh(grid)
        source.creases = KDTree(0)
        source.creases.balance()
        grid.verts.ensure_lookup_table()
        inner = next(v for v in grid.verts
                     if not v.is_boundary and v.co.length < 0.3)
        inner.co.x += 0.8
        self.assertGreater(len(bquad_remesher.mesh_io._folded_faces(
            grid, source.tree)), 0)
        self.assertEqual(bquad_remesher.mesh_io._unfold(grid, source), 0)
        grid.normal_update()
        self.assertTrue(all(f.normal.z > 0.99 for f in grid.faces))
        grid.free()

    def test_folds_are_repaired_when_the_mesh_is_off_centre(self):
        # As with symmetry: the input's working copy is not where the object is.
        grid = bmesh.new()
        bmesh.ops.create_grid(grid, x_segments=6, y_segments=6, size=1.0)
        source = bquad_remesher.mesh_io.Source()
        source.tree = BVHTree.FromBMesh(grid)
        source.creases = KDTree(0)
        source.creases.balance()
        source.center = Vector((3.0, 0.0, 0.0))
        source.materials, source.smooth = [0] * len(grid.faces), [False] * len(grid.faces)
        grid.verts.ensure_lookup_table()
        grid.verts.index_update()
        inner = next(v for v in grid.verts
                     if not v.is_boundary and v.co.length < 0.3)
        inner.co.x += 0.8
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "quads.obj"
            path.write_text(
                "".join(f"v {v.co.x} {v.co.y} {v.co.z}\n" for v in grid.verts)
                + "".join("f " + " ".join(str(v.index + 1) for v in f.verts) + "\n"
                          for f in grid.faces))
            mesh = bquad_remesher.mesh_io.build_mesh(str(path), source, "fixed")
        grid.free()
        self.assertEqual(source.folded, 0)
        self.assertTrue(all(p.normal.z > 0.99 for p in mesh.polygons))

    def assert_rotationally_symmetric(self, obj, count, axis="Z"):
        points = [v.co.copy() for v in obj.data.vertices]
        tree = KDTree(len(points))
        for i, point in enumerate(points):
            tree.insert(point, i)
        tree.balance()
        turn = Matrix.Rotation(math.tau / count, 3, axis)
        self.assertLess(max(tree.find(turn @ p)[2] for p in points), 1e-4)

    def test_radial_symmetry(self):
        shapes = {
            "cylinder": (bpy.ops.mesh.primitive_cylinder_add, {"vertices": 120}, 6.28),
            "torus": (bpy.ops.mesh.primitive_torus_add,
                      {"major_segments": 120, "minor_segments": 24}, 1.23),
            "sphere": (bpy.ops.mesh.primitive_ico_sphere_add,
                       {"subdivisions": 5}, 4.17),
        }
        for name, (add, options, volume) in shapes.items():
            for count in (2, 3, 8):
                with self.subTest(shape=name, count=count):
                    self.setUp()
                    add(**options)
                    self.settings.radial_count = count
                    self.settings.target_faces = 3000
                    result = self.remesh()
                    self.assert_clean(result, volume)
                    self.assert_rotationally_symmetric(result, count)

    def test_radial_around_x_with_mirror(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        self.settings.radial_count = 5
        self.settings.radial_axis = "X"
        self.settings.symmetry_x = True
        self.settings.symmetry_y = True  # conflicts with radial, so ignored
        self.settings.target_faces = 4000
        result = self.remesh()
        self.assert_clean(result, 4.17)
        self.assert_rotationally_symmetric(result, 5, "X")

    def test_torus_with_three_mirrors(self):
        bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=24)
        s = self.settings
        s.symmetry_x = s.symmetry_y = s.symmetry_z = True
        s.target_faces = 3000
        self.assert_clean(self.remesh(), 1.22)

    def test_mirrored_cylinder_has_clean_seams(self):
        # Large cap faces used to crumple where the two mirror planes meet.
        bpy.ops.mesh.primitive_cylinder_add(vertices=120)
        self.settings.symmetry_x = self.settings.symmetry_y = True
        self.settings.target_faces = 3000
        self.assert_clean(self.remesh(), 6.28)

    def test_seams_stay_watertight_when_quadwild_crumples(self):
        # Without splitting the slivers QuadWild crumples where seams meet,
        # stacking points on each other. The seams must still be sound.
        mesh_io = bquad_remesher.mesh_io
        limit = mesh_io.SEAM_EDGE
        mesh_io.SEAM_EDGE = 1e9
        try:
            for settings in ({"radial_count": 2},
                             {"symmetry_x": True, "symmetry_y": True}):
                with self.subTest(**settings):
                    self.setUp()
                    bpy.ops.mesh.primitive_cylinder_add(vertices=120)
                    for name, value in settings.items():
                        setattr(self.settings, name, value)
                    self.settings.target_faces = 3000
                    self.assert_clean(self.remesh(), 6.28)
        finally:
            mesh_io.SEAM_EDGE = limit

    def loose_sphere(self, **settings):
        """Remesh a sphere with a tilted arc as guide. Returns the mean angle
        in degrees between that arc and the quad edges next to it."""
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        u = Vector((1, 0, 0))
        v = Vector((0, math.cos(0.6), math.sin(0.6)))
        arc = [u * math.cos(t / 15) + v * math.sin(t / 15) for t in range(-18, 19)]
        self.add_guide(arc)
        self.settings.target_faces = 1500
        for name, value in settings.items():
            setattr(self.settings, name, value)
        result = self.remesh()
        self.assert_clean(result, 4.19)
        mesh = result.data
        width = math.sqrt(4 * math.pi / len(mesh.polygons))
        angles = []
        for edge in mesh.edges:
            a, b = (mesh.vertices[i].co for i in edge.vertices)
            middle = (a + b) / 2
            distance, along = min(
                (((intersect_point_line(middle, p, q)[0] - middle).length, q - p)
                 for p, q in zip(arc, arc[1:])
                 if 0 <= intersect_point_line(middle, p, q)[1] <= 1),
                key=lambda hit: hit[0], default=(width, None))
            if distance < width:
                angle = math.degrees(along.angle(b - a)) % 90
                angles.append(min(angle, 90 - angle))
        return sum(angles) / len(angles)

    def test_loose_guide_turns_the_flow(self):
        unguided = self.loose_sphere(guide_mode="LOOSE", use_guides=False)
        self.setUp()
        guided = self.loose_sphere(guide_mode="LOOSE")
        print(f"\n  loose guide: {unguided:.1f} degrees off unguided, "
              f"{guided:.1f} guided")
        self.assertLess(guided, 10)
        self.assertGreater(unguided, 20)

    def test_loose_guide_strength(self):
        weak = self.loose_sphere(guide_mode="LOOSE", guide_strength=0.05)
        self.setUp()
        strong = self.loose_sphere(guide_mode="LOOSE", guide_strength=3.0)
        print(f"\n  loose guide strength: {weak:.1f} degrees off weak, "
              f"{strong:.1f} strong")
        self.assertGreater(weak, strong + 5)

    def test_loose_guide_with_symmetry(self):
        guided = self.loose_sphere(guide_mode="LOOSE", symmetry_x=True)
        self.assertLess(guided, 12)
        points = [v.co.copy()
                  for v in bpy.context.view_layer.objects.active.data.vertices]
        tree = KDTree(len(points))
        for index, point in enumerate(points):
            tree.insert(point, index)
        tree.balance()
        for x, y, z in points:
            self.assertLess(tree.find((-x, y, z))[2], 1e-4)

    def test_loose_guide_away_from_the_mesh(self):
        bpy.ops.mesh.primitive_uv_sphere_add()
        self.add_guide([Vector((3, 0, 0)), Vector((3, 1, 0))])
        self.settings.guide_mode = "LOOSE"
        self.settings.target_faces = 600
        self.assert_clean(self.remesh(), 4.1)

    def test_flat_surfaces(self):
        # These used to exhaust memory inside QuadWild.
        shapes = {
            "plane": (bpy.ops.mesh.primitive_plane_add, {}, 4.0),
            "grid": (bpy.ops.mesh.primitive_grid_add,
                     {"x_subdivisions": 40, "y_subdivisions": 40}, 4.0),
            "disc": (bpy.ops.mesh.primitive_circle_add,
                     {"vertices": 64, "fill_type": "TRIFAN"}, math.pi),
        }
        for name, (add, options, area) in shapes.items():
            with self.subTest(name):
                self.setUp()
                add(**options)
                self.settings.target_faces = 500
                result = self.remesh()
                faces = result.data.polygons
                self.assertTrue(all(len(f.vertices) == 4 for f in faces))
                self.assertTrue(250 < len(faces) < 1000, len(faces))
                self.assertAlmostEqual(sum(f.area for f in faces), area,
                                       delta=0.05 * area)

    def test_thin_plate_is_quick(self):
        bpy.ops.mesh.primitive_cube_add()
        bpy.context.active_object.scale = (1, 1, 0.02)
        bpy.ops.object.transform_apply()
        self.settings.target_faces = 500
        start = time.time()
        self.assert_clean(self.remesh(), 0.16)
        self.assertLess(time.time() - start, 30)

    def assert_border_frozen(self, add, options, edit=None):
        add(**options)
        source = bpy.context.active_object
        if edit:
            edit(source)
        wanted = bmesh.new()
        wanted.from_mesh(source.data)
        points = [v.co.copy() for v in wanted.verts if v.is_boundary]
        count = sum(e.is_boundary for e in wanted.edges)
        wanted.free()
        self.settings.freeze_border = True
        self.settings.target_faces = 800
        bm = bmesh.new()
        bm.from_mesh(self.remesh().data)
        border = [v.co.copy() for v in bm.verts if v.is_boundary]
        self.assertEqual(len(border), len(points))
        self.assertEqual(sum(e.is_boundary for e in bm.edges), count)
        tree = KDTree(len(border))
        for index, point in enumerate(border):
            tree.insert(point, index)
        tree.balance()
        self.assertLess(max(tree.find(p)[2] for p in points), 1e-5)
        self.assertFalse([e for e in bm.edges if len(e.link_faces) > 2])
        self.assertFalse([e for e in bm.edges
                          if len(e.link_faces) == 2 and not e.is_contiguous])
        quads = sum(len(f.verts) == 4 for f in bm.faces)
        self.assertGreater(quads / len(bm.faces), 0.75)
        # The ring of border faces counts towards the target.
        self.assertLess(abs(len(bm.faces) - 800), 800 * 0.3)
        bm.free()

    def test_freeze_border(self):
        def cap(obj):
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -0.3],
                             context="VERTS")
            bm.to_mesh(obj.data)
            bm.free()

        shapes = {
            "grid": (bpy.ops.mesh.primitive_grid_add,
                     {"x_subdivisions": 20, "y_subdivisions": 20}, None),
            "tube": (bpy.ops.mesh.primitive_cylinder_add,
                     {"vertices": 24, "end_fill_type": "NOTHING"}, None),
            "cap": (bpy.ops.mesh.primitive_uv_sphere_add,
                    {"segments": 48, "ring_count": 24}, cap),
        }
        for name, (add, options, edit) in shapes.items():
            with self.subTest(name):
                self.setUp()
                self.assert_border_frozen(add, options, edit)

    def test_freeze_border_on_a_closed_mesh(self):
        bpy.ops.mesh.primitive_uv_sphere_add()
        self.settings.freeze_border = True
        self.settings.target_faces = 600
        self.assert_clean(self.remesh(), 4.1)

    def test_smooth_and_keep_are_off_by_default(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        settings = bpy.context.scene.bquad
        for name in ("smooth", "keep_groups", "keep_uvs", "keep_colors",
                     "keep_weights", "keep_attributes", "keep_shape_keys"):
            self.assertFalse(getattr(settings, name), name)

    def test_a_stuck_solve_ends_the_process(self):
        code = (
            "import sys, time, types\n"
            "package = types.ModuleType('bquad')\n"
            "package.__path__ = [sys.argv[1]]\n"
            "sys.modules['bquad'] = package\n"
            "from bquad.core import remesh\n"
            "assert remesh._limited(30, lambda: 7) == 7\n"
            "remesh._limited(1, lambda: time.sleep(60))\n")
        done = subprocess.run(
            [sys.executable, "-c", code, os.path.dirname(bquad_remesher.__file__)],
            capture_output=True, timeout=40, check=False)
        self.assertEqual(done.returncode, 1)
        self.assertIn(b"Timeout", done.stderr)

    def test_sides_of_a_wavy_loop(self):
        from bquad_remesher.engine import flow
        # three rings of four points; the middle one is the loop
        faces = [[a * 4 + i, a * 4 + (i + 1) % 4,
                  (a + 1) * 4 + (i + 1) % 4, (a + 1) * 4 + i]
                 for a in range(2) for i in range(4)]
        near = {4 + i: {4 + (i + 1) % 4, 4 + (i - 1) % 4} for i in range(4)}
        # one point of the upper ring dips below the middle
        heights = [-1.0] * 4 + [0.0] * 4 + [1.0, 1.0, -0.4, -0.4]
        sides = flow.loop_sides(faces, near, heights)
        self.assertEqual([sides[k] for k in range(8)], [-1] * 4 + [1] * 4)

    def test_panel_draws(self):
        """Every property and operator the panel names must exist."""
        settings = self.settings
        operators = []

        class Layout:
            use_property_split = use_property_decorate = False
            scale_y = active = enabled = False

            def row(self, **kwargs):
                return self

            column = box = row

            def prop(self, data, name, **kwargs):
                assert name in data.bl_rna.properties, name

            def prop_search(self, data, name, other, collection, **kwargs):
                assert name in data.bl_rna.properties, name
                assert collection in other.bl_rna.properties, collection

            def label(self, **kwargs):
                pass

            def separator(self, **kwargs):
                pass

            def operator(self, name, **kwargs):
                area, operator = name.split(".")
                getattr(getattr(bpy.ops, area), operator).get_rna_type()
                operators.append(name)
                return type("Properties", (), {})()

        bpy.ops.mesh.primitive_cube_add()
        main = bquad_remesher.ui.BQUAD_PT_main
        self.assertEqual(main.bl_category, "BQuad Remesher")
        panels = [c for c in bquad_remesher.ui.classes
                  if c is main or c.bl_parent_id == main.bl_idname]
        self.assertEqual(len(panels), 6)
        for count, only in ((1, False), (6, False), (1, True)):
            settings.radial_count = count
            settings.only_selected = only
            for panel in panels:
                self.assertTrue(panel.poll(bpy.context)
                                if hasattr(panel, "poll") else True)
                this = type("Panel", (), {
                    "layout": Layout(),
                    "draw_body": staticmethod(
                        lambda *a, panel=panel: panel.draw_body(None, *a)),
                })()
                panel.draw(this, bpy.context)
                if hasattr(panel, "draw_header"):
                    panel.draw_header(this, bpy.context)
        self.assertIn("bquad.remesh", operators)
        self.assertIn("bquad.paint_density", operators)
        self.assertIn("bquad.draw_guide", operators)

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
