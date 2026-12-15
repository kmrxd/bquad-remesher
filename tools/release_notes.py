#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Print the changelog entries newer than the last release.

    python tools/release_notes.py <version> [<last released version>]
"""
import pathlib
import re
import sys


def key(version):
    return tuple(int(n) for n in version.split("."))


def main(version, last=""):
    text = (pathlib.Path(__file__).resolve().parent.parent / "CHANGELOG.md").read_text()
    entries = re.findall(r"^## ([\d.]+)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    last = last.lstrip("v")
    wanted = [body.strip() for number, body in entries
              if key(number) <= key(version)
              and (key(number) > key(last) if last else number == version)]
    if not wanted:
        sys.exit(f"CHANGELOG.md has no entry for {version}")
    print("\n".join(wanted))


if __name__ == "__main__":
    main(*sys.argv[1:])
