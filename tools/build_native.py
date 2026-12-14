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
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import tarfile
import time
import urllib.request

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

# GMM is a release archive, not a repository; its server is sometimes busy.
GMM_SERVERS = ("https://download-mirror.savannah.gnu.org",
               "https://download.savannah.gnu.org")
GMM_ARCHIVE = "releases/getfem/stable/gmm-5.4.2.tar.gz"
GMM_SHA224 = "8f4951901a55a1d1987d8199ed0e0b36ff2da26c870a4c3d55694a14"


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


def fetch_gmm():
    target = SOURCE / "libs" / "gmm"
    if (target / "include" / "gmm").is_dir():
        return target / "include"
    for attempt in range(4):
        for server in GMM_SERVERS:
            try:
                with urllib.request.urlopen(f"{server}/{GMM_ARCHIVE}",
                                            timeout=60) as reply:
                    data = reply.read()
            except OSError as error:
                print(f"{server}: {error}", flush=True)
                continue
            if hashlib.sha224(data).hexdigest() != GMM_SHA224:
                print(f"{server}: checksum mismatch", flush=True)
                continue
            BUILD.mkdir(parents=True, exist_ok=True)
            (BUILD / "gmm.tar.gz").write_bytes(data)
            with tarfile.open(BUILD / "gmm.tar.gz") as archive:
                archive.extractall(BUILD / "gmm", filter="data")
            shutil.copytree(next((BUILD / "gmm").iterdir()), target,
                            dirs_exist_ok=True)
            return target / "include"
        time.sleep(20 * (attempt + 1))
    raise SystemExit("could not download GMM")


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


def collect_licences(folder):
    """Compiled copies of these libraries must carry their notices."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for library in sorted((SOURCE / "libs").iterdir()):
        for path in sorted(library.iterdir()):
            if path.is_file() and path.name.upper().startswith(
                    ("LICENSE", "LICENCE", "COPYING")):
                shutil.copy2(path, folder / f"{library.name}-{path.name}")


def main():
    name, pattern, options = SYSTEMS[platform.system()]
    fetch_dependencies()
    patch_dependencies()
    gmm = fetch_gmm()
    if name != "linux-x64":
        # Newer Clang rejects an old template spelling in vcglib by default.
        # CMake adds CXXFLAGS to its own defaults on the first configure.
        os.environ["CXXFLAGS"] = (
            os.environ.get("CXXFLAGS", "")
            + " -Wno-missing-template-arg-list-after-template-kw").strip()
    run("cmake", "-S", SOURCE, "-B", BUILD, *options,
        f"-DGMM_INCLUDE_DIR={gmm.as_posix()}",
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
    collect_licences(out / "licenses")


if __name__ == "__main__":
    main()
