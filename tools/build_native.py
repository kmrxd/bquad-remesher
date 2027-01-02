#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the two QuadWild libraries from the source in native/quadwild.

Needs git, CMake 3 (one dependency does not configure with CMake 4) and a C++20
compiler (Visual Studio with the Clang toolset on
Windows, Ninja elsewhere). The dependencies listed in native/dependencies.txt
are downloaded first, each at its pinned commit.

The libraries are written to native/built/<platform>/ and copied into the
add-on's engine folder. The dependencies' licence files go in
native/built/<platform>/licenses/, for tools/build.py to ship with them.
"""
import os
import pathlib
import platform
import re
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
SOURCE = NATIVE / "quadwild"
BUILD = NATIVE / "build"

SYSTEMS = {
    "Linux": ("linux-x64", "liblib_{}.so",
              ["-G", "Ninja", "-DBLA_STATIC=1"]),
    "Windows": ("windows-x64", "lib_{}.dll", ["-T", "ClangCl"]),
    "Darwin": ("macos-arm64", "liblib_{}.dylib",
               ["-G", "Ninja", "-DCMAKE_OSX_ARCHITECTURES=arm64",
                "-DCMAKE_OSX_DEPLOYMENT_TARGET=12.0"]),
}

def run(*command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True)


def fetch_dependencies():
    for line in (NATIVE / "dependencies.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        folder, url, commit = line.split()
        target = SOURCE / folder
        stamp = target / ".fetched"
        if stamp.exists() and stamp.read_text() == commit:
            continue
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        git = ["git", "-C", str(target), "-c", "core.longpaths=true"]
        # These are ordinary (SHA-1) repositories, whatever this one uses.
        run(*git, "init", "-q", "--object-format=sha1")
        # The remote matters for submodules with relative addresses.
        run(*git, "remote", "add", "origin", url)
        run(*git, "fetch", "-q", "--depth", "1", "origin", commit)
        run(*git, "checkout", "-q", "FETCH_HEAD")
        if (target / ".gitmodules").exists():
            run(*git, "submodule", "update", "-q", "--init", "--recursive")
        stamp.write_text(commit)


def patch_dependencies():
    """Remove a vcglib method that newer Clang refuses to compile.

    ImporterPLY::LoadCamera uses members the class does not have. Nothing calls
    it, so older compilers never looked inside.
    """
    path = SOURCE / "libs" / "vcglib" / "wrap" / "io_trimesh" / "import_ply.h"
    text = path.read_text(encoding="utf-8", errors="surrogateescape")
    start = text.find("int LoadCamera(const char * filename)")
    if start < 0:
        return
    depth = 0
    for end in range(text.index("{", start), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            break
    path.write_text(text[:start] + text[end + 1:], encoding="utf-8",
                    errors="surrogateescape")


def patch_tracer():
    """Repair patch corners to the range the quad solver can actually take.

    FixCorners runs on patches outside the solver's 3 to 6 corners, but then
    compares them with the tracing limits. With a tracing minimum of 2, a patch
    with two corners counted as having too many and lost all of them, and the
    engine crashed.
    """
    path = SOURCE / "libs" / "xfield_tracer" / "tracing" / "patch_tracer.h"
    text = path.read_text(encoding="utf-8", errors="surrogateescape")
    start = text.find("void FixCorners(size_t IndexPatch)")
    end = text.find("void RemoveConvexCorners(", start)
    if start < 0 or end < 0:
        raise SystemExit("patch_tracer.h: FixCorners not found")
    body = text[start:end]
    if "const size_t fewest" in body:
        return
    body = body.replace("{", """{
        const size_t fewest=std::max(MinVal,(size_t)MIN_ADMITTIBLE);
        const size_t most=std::min(MaxVal,(size_t)MAX_ADMITTIBLE);""", 1)
    body = re.sub(r"(Corners\.size\(\)\s*(?:<|==|>)\s*)MinVal", r"\1fewest", body)
    body = re.sub(r"(Corners\.size\(\)\s*(?:<|==|>)\s*)MaxVal", r"\1most", body)
    path.write_text(text[:start] + body + text[end:], encoding="utf-8",
                    errors="surrogateescape")


def patch_miq():
    """Match libigl's MIQ to the newer CoMISo solver interface."""
    path = SOURCE / "libs" / "libigl" / "include" / "igl" / "copyleft" \
        / "comiso" / "miq.cpp"
    text = path.read_text(encoding="utf-8")
    # Inserting the zeros of a constraint row one by one into the sparse matrix
    # takes minutes once edges are marked as grid lines.
    dense = "      Constraints.coeffRef(constr_row, j) = userdefined_constraints[i][j];"
    if dense in text:
        text = text.replace(
            dense, "      if (userdefined_constraints[i][j] != 0)\n  " + dense)
        path.write_text(text, encoding="utf-8")
    # Rounding one integer at a time means a full solve after nearly every one.
    # Several at once is many times faster.
    several = "solver.misolver().set_multiple_rounding();"
    faster = several[:-1] + ", solver.misolver()" \
        ".set_multiple_rounding_threshold(2.0);"
    old_rounding = "solver.misolver().set_direct_rounding(directRound);"
    old_solve = "solver.solve( C, A, X, B, ids_to_round, 0.0, false, false);"
    if old_rounding not in text and old_solve not in text:
        if "set_multiple_rounding" in text:
            if faster not in text:
                path.write_text(text.replace(several, faster),
                                encoding="utf-8")
            return
        raise SystemExit("miq.cpp: solver calls not found")
    text = text.replace(
        old_rounding,
        "if (directRound) solver.misolver().set_direct_rounding(); "
        "else " + faster)
    text = text.replace(
        old_solve, "solver.solve( C, A, X, B, ids_to_round, 0.0, false);")
    path.write_text(text, encoding="utf-8")


def patch_miq_lines():
    """Let a locked edge take the coordinate of the whole line it is part of.

    libigl picks it per edge, so a line that zigzags over the triangles fixes
    both coordinates in turn, folds the grid and leaves holes.
    """
    path = SOURCE / "libs" / "libigl" / "include" / "igl" / "copyleft" \
        / "comiso" / "miq.cpp"
    text = path.read_text(encoding="utf-8")
    if "const Eigen::Vector3d &along" in text:
        return
    changes = (
        ("    addSharpEdgeConstraint(element[0], element[1]);\n",
         "    Eigen::Vector3d along(0, 0, 0);\n"
         "    if (element.size() >= 5)\n"
         "      along = Eigen::Vector3d(element[2], element[3], element[4]);\n"
         "    addSharpEdgeConstraint(element[0], element[1], along);\n"),
        ("addSharpEdgeConstraint(int fid, int vid);",
         "addSharpEdgeConstraint(int fid, int vid, "
         "const Eigen::Vector3d &along);"),
        ("DerivedF>::addSharpEdgeConstraint(int fid, int vid)",
         "DerivedF>::addSharpEdgeConstraint(int fid, int vid, "
         "const Eigen::Vector3d &along)"),
        ("  double d1 = fabs(e.dot(PD1.row(fid).normalized()));",
         "  if (along.squaredNorm() > 0)\n"
         "    e = along.normalized();\n\n"
         "  double d1 = fabs(e.dot(PD1.row(fid).normalized()));"),
    )
    for old, new in changes:
        if old not in text:
            raise SystemExit("miq.cpp: locked edge code not found")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


def collect_licences(folder):
    """Compiled copies of these libraries must carry their notices."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for library in [NATIVE / "gmm", *sorted((SOURCE / "libs").iterdir())]:
        for path in sorted(library.iterdir()):
            if path.is_file() and path.name.upper().startswith(
                    ("LICENSE", "LICENCE", "COPYING")):
                shutil.copy2(path, folder / f"{library.name}-{path.name}")


def main():
    name, pattern, options = SYSTEMS[platform.system()]
    fetch_dependencies()
    patch_dependencies()
    patch_tracer()
    patch_miq()
    patch_miq_lines()
    if name != "linux-x64":
        # Newer Clang rejects an old template spelling in vcglib by default.
        # CMake adds CXXFLAGS to its own defaults on the first configure.
        os.environ["CXXFLAGS"] = (
            os.environ.get("CXXFLAGS", "")
            + " -Wno-missing-template-arg-list-after-template-kw").strip()
    run("cmake", "-S", SOURCE, "-B", BUILD, *options,
        # The copy in the repository, rather than a download.
        f"-DGMM_INCLUDE_DIR={(NATIVE / 'gmm' / 'include').as_posix()}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON",
        # Some dependencies still ask for very old CMake behaviour.
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DSATSUMA_ENABLE_BLOSSOM5=0")
    run("cmake", "--build", BUILD, "--config", "Release", "--parallel",
        "--target", "lib_quadwild", "lib_quadpatches", "lib_flow")

    out = NATIVE / "built" / name
    out.mkdir(parents=True, exist_ok=True)
    for part in ("quadwild", "quadpatches", "flow"):
        library = pattern.format(part)
        found = next(BUILD.rglob(library))
        shutil.copy2(found, out / library)
        shutil.copy2(found, ROOT / "bquad_remesher" / "engine" / library)
        print(f"built {out.relative_to(ROOT) / library}")
    collect_licences(out / "licenses")


if __name__ == "__main__":
    main()
