#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build one installable zip per platform into dist/."""
import pathlib
import re
import zipfile

from fetch_libs import PLATFORMS, ROOT, fetch

SOURCE = ROOT / "bquad_remesher"


def main():
    manifest = (SOURCE / "blender_manifest.toml").read_text()
    version = re.search(r'^version = "(.+)"', manifest, re.M).group(1)
    files = [p for p in sorted(SOURCE.rglob("*"))
             if p.suffix in (".py", ".json", ".toml") and "__pycache__" not in p.parts]
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    for platform in PLATFORMS:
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
            for name, data in fetch(platform).items():
                zf.writestr(f"engine/{name}", data)
            zf.write(ROOT / "LICENSE", "LICENSE")
            zf.write(ROOT / "THIRD_PARTY.md", "THIRD_PARTY.md")
        print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
