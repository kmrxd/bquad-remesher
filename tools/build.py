#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build one installable zip per platform into dist/.

The libraries come from native/built/<platform>/ (see tools/build_native.py, or
download the "libs-<platform>" artifacts of a GitHub Actions run into those
folders). With --prebuilt, QRemeshify's release binaries are packaged instead.
"""
import pathlib
import re
import sys
import zipfile

from fetch_libs import PLATFORMS, ROOT, fetch

SOURCE = ROOT / "bquad_remesher"
BUILT = ROOT / "native" / "built"


def built_files(platform):
    """{name inside the zip: bytes} for the libraries built from source."""
    folder = BUILT / platform
    files = {f"engine/{name}": folder / name for name in PLATFORMS[platform][2]}
    flow = {"windows-x64": "lib_flow.dll", "macos-arm64": "liblib_flow.dylib"}
    name = flow.get(platform, "liblib_flow.so")
    files[f"engine/{name}"] = folder / name
    missing = [path for path in files.values() if not path.is_file()]
    if missing:
        sys.exit(f"missing {missing[0].relative_to(ROOT)}: build it first "
                 "(see the top of this script) or use --prebuilt")
    for path in sorted((folder / "licenses").glob("*")):
        files[f"licenses/{path.name}"] = path
    return {name: path.read_bytes() for name, path in files.items()}



def main(prebuilt):
    manifest = (SOURCE / "blender_manifest.toml").read_text()
    version = re.search(r'^version = "(.+)"', manifest, re.M).group(1)
    files = [p for p in sorted(SOURCE.rglob("*"))
             if p.suffix in (".py", ".json", ".toml") and "__pycache__" not in p.parts]
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    # Platforms whose libraries were not built (see the release workflow's
    # "skip Mac" option) are left out instead of failing.
    for platform in PLATFORMS:
        if not prebuilt and not (BUILT / platform).is_dir():
            print(f"skipping {platform}: nothing built")
            continue
        if prebuilt:
            libraries = {f"engine/{name}": data
                         for name, data in fetch(platform).items()}
        else:
            libraries = built_files(platform)
        out = dist / f"bquad_remesher-{version}-{platform}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in files:
                name = path.relative_to(SOURCE).as_posix()
                if name == "blender_manifest.toml":
                    zf.writestr(name, manifest.replace(
                        "[permissions]",
                        f'platforms = ["{platform}"]\n\n[permissions]'))
                else:
                    zf.write(path, name)
            for name, data in libraries.items():
                zf.writestr(name, data)
            zf.write(ROOT / "LICENSE", "LICENSE")
            zf.write(ROOT / "THIRD_PARTY.md", "THIRD_PARTY.md")
        print(out.relative_to(ROOT))


if __name__ == "__main__":
    main("--prebuilt" in sys.argv[1:])
