# SPDX-License-Identifier: GPL-3.0-or-later
"""Run our own engine outside Blender: run.py MESH OUTPUT TARGET SCALE ROUNDS [SHARP]."""

import faulthandler
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    faulthandler.enable()  # a crash in a library still says where
    # The add-on's own __init__ needs Blender, so stand in for it.
    package = types.ModuleType("bquad")
    package.__path__ = [ROOT]
    sys.modules["bquad"] = package
    from bquad.core import remesh

    mesh, output, target, scale, rounds = sys.argv[1:6]
    sys.exit(remesh.remesh(mesh, output, int(target), float(scale),
                           int(rounds), *sys.argv[6:7]))
