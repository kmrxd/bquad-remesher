# SPDX-License-Identifier: GPL-3.0-or-later
import math

from bpy.props import BoolProperty, FloatProperty, IntProperty
from bpy.types import PropertyGroup


class BQUAD_Settings(PropertyGroup):
    symmetry_x: BoolProperty(name="X", default=False, description="Mirror across local X")
    symmetry_y: BoolProperty(name="Y", default=False, description="Mirror across local Y")
    symmetry_z: BoolProperty(name="Z", default=False, description="Mirror across local Z")
    keep_groups: BoolProperty(
        name="Keep Groups", default=True,
        description="Keep material and face set borders, and copy both to the result")
    target_faces: IntProperty(
        name="Quad Count", default=5000, min=100, soft_max=100000, max=1000000,
        description="Approximate number of quads in the result")
    use_sharp: BoolProperty(
        name="Detect Edges", default=True,
        description="Follow sharp edges, seams and hard angles. "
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
    hide_original: BoolProperty(name="Hide Original", default=True)
    time_limit: IntProperty(
        name="Time Limit", default=600, min=10,
        description="Stop the remesh after this many seconds")
