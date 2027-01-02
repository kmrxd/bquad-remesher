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
import subprocess
import sys
from ctypes import POINTER, c_bool, c_char_p, c_double, c_float, c_int

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flow  # noqa: E402
import numpy as np  # noqa: E402
SCULPT_TRIANGLES = 100_000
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


def size_for(path, target):
    """The size that should give about target quads on this traced mesh.

    QuadWild's size is a multiple of the average triangle edge, so the right
    value follows from the surface area. Returns 1 if the file cannot be read.
    """
    points, area, length, edges = [], 0.0, 0.0, 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                points.append(tuple(map(float, line.split()[1:4])))
            elif line.startswith("f "):
                a, b, c = (points[int(part.split("/")[0]) - 1]
                           for part in line.split()[1:4])
                u = [q - p for p, q in zip(a, b)]
                v = [q - p for p, q in zip(a, c)]
                area += 0.5 * math.hypot(u[1] * v[2] - u[2] * v[1],
                                         u[2] * v[0] - u[0] * v[2],
                                         u[0] * v[1] - u[1] * v[0])
                length += math.dist(a, b) + math.dist(b, c) + math.dist(c, a)
                edges += 3
    if not (target and area and length):
        return 1.0
    return math.sqrt(area / target) / (length / edges)


def stage(text):
    print(f"STAGE {text}", flush=True)


def drawn_guides(path):
    """True if the user drew guide strokes (curvature ridges do not count)."""
    if not path:
        return False
    with open(path, encoding="utf-8") as handle:
        return bool(json.load(handle).get("lines"))


def sculpted(mesh, sharp):
    """True for a dense, rounded surface where the sharp edges are only small
    creases. Preprocessing around those can tear holes, and the flow method
    does not need them."""
    points, faces = flow.read(mesh)
    if len(faces) < SCULPT_TRIANGLES or set(map(len, faces)) != {3}:
        return False
    F = np.array(faces)
    normal = np.cross(points[F[:, 1]] - points[F[:, 0]],
                      points[F[:, 2]] - points[F[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    sides = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    key = sides[:, 0] * len(points) + sides[:, 1]
    order = np.argsort(key, kind="stable")
    key = key[order]
    if len(key) % 2 or (key[::2] != key[1::2]).any() \
            or (key[2::2] == key[:-2:2]).any():
        return False  # open or non-manifold
    owner = order // 3
    turn = (normal[owner[::2]] * normal[owner[1::2]]).sum(1)
    with open(sharp, encoding="ascii") as handle:
        marked = int(handle.readline())
    return marked < 0.01 * len(turn) and np.mean(turn > 1 - 1e-7) < 0.5


def write_edges(mesh, sharp, path):
    """Write the two ends of every sharp edge, for the flow method."""
    points, faces = flow.read(mesh)
    with open(sharp, encoding="ascii") as handle:
        rows = handle.read().split()[1:]
    with open(path, "w", encoding="ascii") as handle:
        for row in rows:
            _, face, side = map(int, row.split(","))
            a, b = faces[face][side], faces[face][(side + 1) % 3]
            handle.write("%.9g %.9g %.9g %.9g %.9g %.9g\n"
                         % (*points[a], *points[b]))


FINE_SECONDS = 300  # most time for the finer mesh before going without it


OWN_SECONDS = 600  # most time for our own engine


def follow_own(job, base, mesh, edges):
    """Quads from our own engine, or None to leave it to the flow method."""
    if job.get("painted"):  # painted sizes are not handled yet
        return None
    hard = []
    if edges:
        points, faces = flow.read(mesh)
        width = math.sqrt(flow.Surface(points, faces).area.sum()
                          / job["target_faces"])
        hard = flow.flat_lines(edges, width)
    output = base + "_own.obj"
    command = [
        sys.executable, os.path.join(os.path.dirname(HERE), "core", "run.py"),
        mesh, output, str(job["target_faces"]), str(job["scale"]),
        "30" if job["smooth"] else "0", edges]
    try:
        done = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=OWN_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        print("flow: own engine took too long", flush=True)
        return None
    log = done.stdout.decode(errors="replace").splitlines()
    said = [line for line in log if line.startswith("flow")]
    if done.returncode not in (0, 2, 3) or not said:  # show where it broke
        said += log[-25:]
    print("\n".join(said), flush=True)
    if done.returncode or not os.path.isfile(output):
        print(f"flow: own engine not used (code {done.returncode})",
              flush=True)
        return None
    if hard:  # fitting would pull the rows off the edges of a small step
        return {"output": os.path.abspath(output),
                "faces": count_faces(output), "scale": job["scale"],
                "method": "flow"}
    return {"output": os.path.abspath(output), "faces": count_faces(output),
            "scale": job["scale"], "method": "own",
            "surface": os.path.abspath(mesh)}


def follow_flow(job, base, has_features, edges="", source=""):
    """Curvature-following quads where the surface allows them, else None."""
    if has_features or drawn_guides(job.get("guides")) \
            or not (job["preprocess"] and job["target_faces"]):
        return None
    if not os.path.isfile(os.path.join(HERE, flow.library_name())):
        return None
    stage("Following curvature")
    output = base + "_flow.obj"
    command = [
        sys.executable, os.path.join(HERE, "flow.py"),
        source or base + "_rem.obj", base + "_flow.rosy", output,
        str(job["target_faces"]), str(job["scale"]),
        "30" if job["smooth"] else "0", job.get("size") or "", edges]
    try:
        # From the original there is another way if this takes too long.
        done = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=FINE_SECONDS if source else None, check=False)
    except subprocess.TimeoutExpired:
        print("flow: took too long on the finer mesh", flush=True)
        return None
    log = done.stdout.decode(errors="replace").splitlines()
    said = [line for line in log if line.startswith("flow")]
    if done.returncode not in (0, 2, 3) or not said:  # show where it broke
        said += log[-25:]
    print("\n".join(said), flush=True)
    if done.returncode or not os.path.isfile(output):
        print(f"flow: not used (code {done.returncode})", flush=True)
        return None
    return {"output": os.path.abspath(output), "faces": count_faces(output),
            "scale": job["scale"], "method": "flow"}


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

    def preprocess(features, sharp_file):
        params = Parameters(
            remesh=job["preprocess"],
            # Blender has already looked for hard edges. Where it found none,
            # the engine must not go looking on its own.
            sharpAngle=job["sharp_angle"] if job["use_sharp"] and features else -1,
            alpha=0.01,
            scaleFact=1,
            hasFeature=features,
            hasField=False,
        )
        quadwild.remeshAndField2(
            ctypes.byref(params),
            os.fsencode(mesh),
            os.fsencode(sharp_file),
            os.fsencode(base + "_rem.rosy"),
        )

    # On a sculpt, creases found by angle are left to the curvature-following
    # method; only if that one cannot be used are they treated as hard edges.
    if not job.get("hand_marked") and job["preprocess"] \
            and sculpted(mesh, sharp):
        with open("no.sharp", "w", encoding="ascii") as handle:
            handle.write("0\n")
        edges = "sharp.edges" if has_features else ""
        if edges:
            write_edges(mesh, sharp, edges)
        # our own engine first; it finds the creases itself
        if job["target_faces"] and not drawn_guides(job.get("guides")):
            stage("Following curvature")
            result = follow_own(job, base, mesh, edges)
            if result:
                return result
        # straight from the original, which still has the small shapes
        result = follow_flow(job, base, False, edges, mesh)
        if result:
            return result
        preprocess(False, "no.sharp")
        result = follow_flow(job, base, False, edges)
        if result:
            return result
    preprocess(has_features, sharp)
    result = follow_flow(job, base, has_features)
    if result:
        return result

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
    scale = min(max(job["scale"] * size_for(traced, target), 0.02), 50.0)
    stuck = None  # (size, count) of an earlier pass that gave too many quads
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
            # Much larger quads and hardly fewer of them: this is as low as
            # the patch layout goes.
            if high is None and stuck and scale > stuck[0] * 1.5:
                if faces > stuck[1] * 0.95:
                    break
            if stuck is None or faces <= stuck[1] * 0.95:
                stuck = (scale, faces)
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
