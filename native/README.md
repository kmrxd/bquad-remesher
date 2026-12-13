# Engine source

`quadwild/` is the C++ source of the two libraries the add-on calls. It comes
from the `feature/lib` branch of
[ksami/quadwild-bimdf](https://github.com/ksami/quadwild-bimdf), commit
`b2f985b`, which is [QuadWild Bi-MDF](https://github.com/cgg-bern/quadwild-bimdf)
made into shared libraries for QRemeshify. Licence: GPL-3.0 (`quadwild/LICENSE`).

Changes from that commit:

- only the folders the two libraries are built from are copied (no viewers,
  test models or compiled files)
- `quadwild/CMakeLists.txt` no longer adds the `viz_mesh_results` viewer

One dependency is changed after download: `tools/build_native.py` removes the
unused `ImporterPLY::LoadCamera` method from vcglib, which does not compile with
newer Clang.

The third-party libraries it depends on are not copied. `dependencies.txt` pins
each to a commit, and `tools/build_native.py` downloads and builds them.

    python3 tools/build_native.py
