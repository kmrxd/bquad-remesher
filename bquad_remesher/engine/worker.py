# SPDX-License-Identifier: GPL-3.0-or-later
"""QuadWild runner, executed in its own process.

The native libraries can crash or hang on bad input. Keeping them out of the
Blender process means that costs a failed remesh, not the user's session.

This file must not import bpy: it runs under a plain Python interpreter.
The ctypes bindings are adapted from QRemeshify (GPL-3.0-or-later),
https://github.com/ksami/QRemeshify

Usage: python worker.py JOB.json
"""
import ctypes
import json
import math
import os
import platform
import shutil
import sys
from ctypes import POINTER, c_bool, c_char_p, c_double, c_float, c_int

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_PASSES = 7
TOLERANCE = 0.08


class Parameters(ctypes.Structure):
    _fields_ = [
        ("remesh", c_bool),
        ("sharpAngle", c_float),
        ("alpha", c_float),
        ("scaleFact", c_float),
        ("hasFeature", c_bool),
        ("hasField", c_bool),
    ]


class QRParameters(ctypes.Structure):
    _fields_ = [
        ("useFlowSolver", c_bool),
        ("flow_config_filename", c_char_p),
        ("satsuma_config_filename", c_char_p),
        ("initialRemeshing", c_bool),
        ("initialRemeshingEdgeFactor", c_double),
        ("reproject", c_bool),
        ("splitConcaves", c_bool),
        ("finalSmoothing", c_bool),
        ("ilpMethod", c_int),
        ("alpha", c_double),
        ("isometry", c_bool),
        ("regularityQuadrilaterals", c_bool),
        ("regularityNonQuadrilaterals", c_bool),
        ("regularityNonQuadrilateralsWeight", c_double),
        ("alignSingularities", c_bool),
        ("alignSingularitiesWeight", c_double),
        ("repeatLosingConstraintsIterations", c_bool),
        ("repeatLosingConstraintsQuads", c_bool),
        ("repeatLosingConstraintsNonQuads", c_bool),
        ("repeatLosingConstraintsAlign", c_bool),
        ("feasibilityFix", c_bool),
        ("hardParityConstraint", c_bool),
        ("timeLimit", c_double),
        ("gapLimit", c_double),
        ("minimumGap", c_double),
        ("callbackTimeLimit", POINTER(c_float)),
        ("callbackGapLimit", POINTER(c_float)),
        ("chartSmoothingIterations", c_int),
        ("quadrangulationFixedSmoothingIterations", c_int),
        ("quadrangulationNonFixedSmoothingIterations", c_int),
        ("doubletRemoval", c_bool),
        ("resultSmoothingIterations", c_int),
        ("resultSmoothingNRing", c_double),
        ("resultSmoothingLaplacianIterations", c_int),
        ("resultSmoothingLaplacianNRing", c_double),
    ]


def library_names():
    system = platform.system()
    if system == "Windows":
        return "lib_quadwild.dll", "lib_quadpatches.dll"
    ext = "dylib" if system == "Darwin" else "so"
    return f"liblib_quadwild.{ext}", f"liblib_quadpatches.{ext}"


def quad_parameters():
    time_limits = (c_float * 8)(3, 5, 10, 20, 30, 60, 90, 120)
    gap_limits = (c_float * 8)(0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.3)
    p = QRParameters(
        useFlowSolver=True,
        flow_config_filename=b"flow.json",
        satsuma_config_filename=b"satsuma.json",
        initialRemeshing=True,
        initialRemeshingEdgeFactor=1,
        reproject=True,
        splitConcaves=False,
        finalSmoothing=True,
        ilpMethod=1,
        alpha=0.005,
        isometry=True,
        regularityQuadrilaterals=True,
        regularityNonQuadrilaterals=True,
        regularityNonQuadrilateralsWeight=0.9,
        alignSingularities=True,
        alignSingularitiesWeight=0.1,
        repeatLosingConstraintsIterations=True,
        repeatLosingConstraintsAlign=True,
        hardParityConstraint=True,
        timeLimit=200,
        gapLimit=0.0,
        minimumGap=0.4,
        callbackTimeLimit=time_limits,
        callbackGapLimit=gap_limits,
        doubletRemoval=True,
        resultSmoothingIterations=5,
        resultSmoothingNRing=3,
        resultSmoothingLaplacianIterations=2,
        resultSmoothingLaplacianNRing=3,
    )
    return p


def count_faces(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return sum(1 for line in handle if line.startswith("f "))


def stage(text):
    print(f"STAGE {text}", flush=True)


def run(job):
    """Run QuadWild on job["mesh"] and return the path and size of the result."""
    mesh = job["mesh"]
    base = os.path.splitext(mesh)[0]
    quadwild_name, patches_name = library_names()
    quadwild = ctypes.CDLL(os.path.join(HERE, quadwild_name))
    patches = ctypes.CDLL(os.path.join(HERE, patches_name))

    quadwild.remeshAndField2.argtypes = [POINTER(Parameters), c_char_p, c_char_p, c_char_p]
    quadwild.remeshAndField2.restype = None
    quadwild.trace2.argtypes = [c_char_p]
    quadwild.trace2.restype = c_bool
    patches.quadPatches.argtypes = [c_char_p, POINTER(QRParameters), c_float, c_int, c_bool]
    patches.quadPatches.restype = c_int

    workdir = os.path.dirname(mesh)
    config = os.path.join(HERE, "config")
    shutil.copy(os.path.join(config, "main_config", "flow_virtual_simple.json"),
                os.path.join(workdir, "flow.json"))
    shutil.copy(os.path.join(config, "satsuma", "default.json"),
                os.path.join(workdir, "satsuma.json"))
    # From here on, pass bare file names (the working directory is workdir).
    mesh = os.path.basename(mesh)
    base = os.path.splitext(mesh)[0]
    sharp = os.path.basename(job["sharp"])

    # Feature lines come from Blender: sharp edges, borders and group borders.
    with open(os.path.join(workdir, sharp), encoding="ascii") as handle:
        has_features = int(handle.readline()) > 0

    stage("Analysing surface")
    params = Parameters(
        remesh=job["preprocess"],
        # Blender has already looked for hard edges. Where it found none,
        # the engine must not go looking on its own.
        sharpAngle=job["sharp_angle"] if job["use_sharp"] and has_features else -1,
        alpha=float(os.environ.get("QA", 0.01)),
        scaleFact=1,
        hasFeature=has_features,
        hasField=False,
    )
    quadwild.remeshAndField2(
        ctypes.byref(params),
        os.fsencode(mesh),
        os.fsencode(sharp),
        os.fsencode(base + "_rem.rosy"),
    )

    if job.get("guides"):
        stage("Following guides")
        sys.path.insert(0, HERE)
        import field
        field.steer(base + "_rem.obj", base + "_rem.rosy", base + "_rem.sharp",
                    os.path.basename(job["guides"]))

    stage("Tracing patches")
    quadwild.trace2(os.fsencode(base + "_rem"))
    traced = base + "_rem_p0.obj"
    if not os.path.isfile(traced):
        raise RuntimeError("QuadWild could not trace this surface")

    warp = None
    if job.get("size"):
        stage("Applying density")
        sys.path.insert(0, HERE)
        import density
        warp = density.Warp(traced, os.path.basename(job["size"]))

    output = base + "_rem_p0_0_quadrangulation.obj"
    smoothed = base + "_rem_p0_0_quadrangulation_smooth.obj"
    final = smoothed if job["smooth"] else output

    # QuadWild takes a quad size, not a face count. Only this last step depends
    # on the size, so repeat it until the count is close to the target.
    target = job["target_faces"]
    scale = job["scale"]
    best = None
    low = high = None  # sizes known to give too many / too few quads
    for attempt in range(1, MAX_PASSES + 1):
        stage(f"Building quads (pass {attempt})")
        for stale in (output, smoothed):
            if os.path.exists(stale):
                os.remove(stale)
        qr = quad_parameters()
        patches.quadPatches(os.fsencode(traced), ctypes.byref(qr), scale, 0, job["smooth"])
        if not os.path.isfile(final):
            raise RuntimeError("QuadWild produced no quads for this surface")
        faces = count_faces(final)
        if faces == 0:
            raise RuntimeError("QuadWild produced an empty mesh")
        error = abs(faces - target) / target if target else 0.0
        print(f"pass {attempt}: size {scale:.3f} gives {faces} faces "
              f"(wanted {target})", flush=True)
        if best is None or error < best[0]:
            keep = base + "_best.obj"
            os.replace(final, keep)
            best = (error, faces, keep, scale)
        if error <= TOLERANCE:
            break
        # Face count goes roughly with 1 / size squared. Once the target has
        # been passed in both directions, bisect between the two sizes.
        if faces > target:
            low = scale
        else:
            high = scale
        if low and high:
            new_scale = math.sqrt(low * high)
        else:
            new_scale = scale * math.sqrt(faces / target)
        new_scale = min(max(new_scale, 0.02), 50.0)
        if abs(new_scale - scale) / scale < 0.01:
            break
        scale = new_scale

    if warp:
        warp.restore(best[2])

    return {"output": os.path.join(workdir, best[2]), "faces": best[1], "scale": best[3]}


def main():
    with open(sys.argv[-1], encoding="utf-8") as handle:
        job = json.load(handle)
    os.chdir(os.path.dirname(job["mesh"]))
    result_path = job["result"]
    try:
        result = run(job)
    except Exception as error:  # reported to Blender through the result file
        result = {"error": str(error)}
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle)


if __name__ == "__main__":
    main()
