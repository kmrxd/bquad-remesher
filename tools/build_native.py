#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the two QuadWild libraries from the source in native/quadwild.

Needs git, CMake 3 (one dependency does not configure with CMake 4) and a C++20
compiler (Visual Studio with the Clang toolset on
Windows, Ninja elsewhere). The dependencies listed in native/dependencies.txt
are downloaded first, each at its pinned commit.

The libraries are written to native/built/<platform>/ and copied into the
add-on's engine folder.
"""
import os
import pathlib
import platform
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


def main():
    name, pattern, options = SYSTEMS[platform.system()]
    fetch_dependencies()
    if name != "linux-x64":
        # Newer Clang rejects an old template spelling in vcglib by default.
        # CMake adds CXXFLAGS to its own defaults on the first configure.
        os.environ["CXXFLAGS"] = (
            os.environ.get("CXXFLAGS", "")
            + " -Wno-missing-template-arg-list-after-template-kw").strip()
    run("cmake", "-S", SOURCE, "-B", BUILD, *options,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON",
        # Some dependencies still ask for very old CMake behaviour.
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DSATSUMA_ENABLE_BLOSSOM5=0")
    run("cmake", "--build", BUILD, "--config", "Release", "--parallel",
        "--target", "lib_quadwild", "lib_quadpatches")

    out = NATIVE / "built" / name
    out.mkdir(parents=True, exist_ok=True)
    for part in ("quadwild", "quadpatches"):
        library = pattern.format(part)
        found = next(BUILD.rglob(library))
        shutil.copy2(found, out / library)
        shutil.copy2(found, ROOT / "bquad_remesher" / "engine" / library)
        print(f"built {out.relative_to(ROOT) / library}")


if __name__ == "__main__":
    main()
