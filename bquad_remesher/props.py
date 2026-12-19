# SPDX-License-Identifier: GPL-3.0-or-later
import math

from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       StringProperty,
                       PointerProperty)
from bpy.types import Collection, PropertyGroup


class BQUAD_Settings(PropertyGroup):
    symmetry_x: BoolProperty(name="X", default=False, description="Mirror across local X")
    symmetry_y: BoolProperty(name="Y", default=False, description="Mirror across local Y")
    symmetry_z: BoolProperty(name="Z", default=False, description="Mirror across local Z")
    radial_count: IntProperty(
        name="Radial", default=1, min=1, max=64,
        description="Number of identical segments around the radial axis; 1 is off. "
                    "Each segment must be mirror-symmetric")
    radial_axis: EnumProperty(
        name="Axis", default="Z",
        items=[(a, a, f"Repeat around local {a}") for a in "XYZ"])
    keep_groups: BoolProperty(
        name="Materials & Face Sets", default=True,
        description="Quad edges run along the borders between materials and between "
                    "face sets, and both are copied to the result")
    only_selected: BoolProperty(
        name="Selected Faces Only", default=False,
        description="Remesh only the faces selected in Edit Mode and leave the rest "
                    "as it is. The quad count is then for the selection. Borders "
                    "that touch themselves at a point are not joined. Shape keys "
                    "are not kept",
    )
    target_faces: IntProperty(
        name="Quad Count", default=5000, min=100, soft_max=100000, max=1000000,
        description="Approximate number of quads in the result")
    keep_uvs: BoolProperty(
        name="UVs", default=False,
        description="Copy UVs to the result and make the quads follow UV island "
                    "borders. Borders raise the lowest possible quad count")
    keep_attributes: BoolProperty(
        name="Attributes", default=True,
        description="Copy custom per-point and per-face attributes, including the "
                    "sculpt mask. Whole numbers and flags are taken from the "
                    "nearest point, the rest is blended")
    keep_colors: BoolProperty(
        name="Colors", default=True, description="Copy color attributes")
    keep_weights: BoolProperty(
        name="Weights", default=True,
        description="Copy vertex groups and armature modifiers. "
                    "A posed mesh is remeshed in its rest pose")
    keep_shape_keys: BoolProperty(
        name="Shape Keys", default=True,
        description="Copy shape keys. The basis shape is what gets remeshed")
    adaptive: FloatProperty(
        name="Adapt to Curvature", subtype="FACTOR", default=0.5, min=0.0, max=1.0,
        description="0 gives quads of even size. Higher gives smaller quads where "
                    "the surface curves and larger ones where it is flat")
    density_group: StringProperty(
        name="Group", default="BQuad Density",
        description="Vertex group that says where quads should be smaller or larger. "
                    "Paint Density makes and fills one called BQuad Density, but any "
                    "weight group of the mesh can be used")
    use_density: BoolProperty(
        name="Use Painted Density", default=True,
        description='Use the "BQuad Density" vertex group to vary quad size')
    density: FloatProperty(
        name="Painted Density", default=2.0, min=0.33, max=3.0,
        description="At full paint quads are this many times narrower. "
                    "Below 1 makes them wider")
    use_guides: BoolProperty(
        name="Use Guides", default=True,
        description="Make quad edges follow the curves in the guide collection")
    guide_mode: EnumProperty(
        name="Follow", default="EXACT",
        items=(("EXACT", "Exact", "A line of quad edges runs along each stroke"),
               ("LOOSE", "Loose", "Edge flow turns towards the strokes, without "
                                  "an edge having to lie on them")))
    guide_strength: FloatProperty(
        name="Strength", default=1.0, min=0.05, max=5.0,
        description="Loose guides only: how hard a stroke pulls the edge flow "
                    "against the surface's own flow. Lower for a hint, higher "
                    "for a firm turn")
    guide_reach: FloatProperty(
        name="Reach", default=6.0, min=1.0, max=20.0,
        description="How far from a loose stroke the flow is turned, in quads")
    follow_ridges: BoolProperty(
        name="Follow Ridges", default=True,
        description="Turn edge loops to run along soft ridges, rims and folds "
                    "of the surface, not only along sharp edges")
    guides: PointerProperty(
        name="Guides", type=Collection,
        description="Curves in this collection are used as guide strokes")
    freeze_border: BoolProperty(
        name="Freeze Border", default=False,
        description="Keep the points of open borders exactly where they are, "
                    "so the result still joins its neighbours. Adds a ring of "
                    "faces along each border, with some triangles")
    use_sharp: BoolProperty(
        name="Detect Edges", default=True,
        description="Follow sharp edges, creased edges, seams and hard angles. "
                    "Turn off to reach lower quad counts on organic shapes")
    sharp_angle: FloatProperty(
        name="Angle", subtype="ANGLE", default=math.radians(35),
        min=math.radians(1), max=math.radians(179),
        description="Edges sharper than this are kept")
    preprocess: BoolProperty(
        name="Preprocess", default=True,
        description="Let QuadWild retriangulate the surface first")
    smooth: BoolProperty(
        name="Smooth Result", default=True,
        description="Relax the quads after building them")
    hide_original: BoolProperty(
        name="Hide Original", default=True,
        description="Hide the source object once the remesh is made; it is never changed or deleted")
    time_limit: IntProperty(
        name="Time Limit", default=600, min=10,
        description="Stop the remesh after this many seconds")
