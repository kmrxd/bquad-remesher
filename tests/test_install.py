"""Install a packaged zip into Blender and remesh with it.

Usage: python tests/test_install.py dist/bquad_remesher-<version>-<platform>.zip
Set BLENDER_USER_RESOURCES to an empty folder to keep your settings untouched.
"""
import sys
import zipfile

import bpy

path = sys.argv[1]
names = zipfile.ZipFile(path).namelist()
assert any(n.startswith("licenses/") for n in names) or "--prebuilt" in sys.argv
result = bpy.ops.extensions.package_install_files(
    filepath=path, repo="user_default", enable_on_install=True)
assert result == {"FINISHED"}, result
bpy.ops.mesh.primitive_monkey_add()
bpy.context.scene.bquad.target_faces = 2000
assert bpy.ops.bquad.remesh() == {"FINISHED"}
faces = bpy.context.view_layer.objects.active.data.polygons
assert 1000 < len(faces) < 3000 and all(len(f.vertices) == 4 for f in faces)
print("INSTALL OK", len(faces), "quads")
