#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Download the QuadWild Bi-MDF libraries from the QRemeshify 1.1.0 release.

The binaries are not stored in git. Each archive is checked against a pinned
SHA-256 before anything is extracted from it.
"""
import hashlib
import pathlib
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
BASE = "https://github.com/ksami/QRemeshify/releases/download/1.1.0/"

PLATFORMS = {
    "linux-x64": (
        "QRemeshify-1.1.0-linux.zip",
        "0dc21180a8f48c75a072d0bd1248a8648bb0419a434cbb73bd9d1c31fbe3c2de",
        ("liblib_quadwild.so", "liblib_quadpatches.so"),
    ),
    "windows-x64": (
        "QRemeshify-1.1.0-windows.zip",
        "e7e1460371e5dc989ad34690b8c4cf7ddc2c0cc754e25c9aafba751f5dbcbfd9",
        ("lib_quadwild.dll", "lib_quadpatches.dll"),
    ),
    "macos-arm64": (
        "QRemeshify-1.1.0-macos.zip",
        "980caeb223df77031fdfd911a368ed8e694e1ec26131df2dc92cf781a4e3d987",
        ("liblib_quadwild.dylib", "liblib_quadpatches.dylib"),
    ),
}


def fetch(platform: str) -> dict:
    """Return {library file name: bytes} for one platform."""
    archive, digest, names = PLATFORMS[platform]
    CACHE.mkdir(exist_ok=True)
    path = CACHE / archive
    if not path.exists():
        print(f"downloading {archive}")
        urllib.request.urlretrieve(BASE + archive, path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        path.unlink()
        sys.exit(f"checksum mismatch for {archive}: {actual}")
    with zipfile.ZipFile(path) as zf:
        return {name: zf.read(f"QRemeshify/lib/{name}") for name in names}


if __name__ == "__main__":
    for platform in sys.argv[1:] or PLATFORMS:
        target = ROOT / "bquad_remesher" / "engine"
        for name, data in fetch(platform).items():
            (target / name).write_bytes(data)
            print(f"{platform}: {name}")
