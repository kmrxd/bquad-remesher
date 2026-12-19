# Engine source

`quadwild/` is the C++ source of the two libraries the add-on calls. It comes
from the `feature/lib` branch of
[ksami/quadwild-bimdf](https://github.com/ksami/quadwild-bimdf), commit
`b2f985b`, which is [QuadWild Bi-MDF](https://github.com/cgg-bern/quadwild-bimdf)
made into shared libraries for QRemeshify. Licence: GPL-3.0 (`quadwild/LICENSE`).

Changes from that commit:

- only the folders the two libraries are built from are copied (no viewers,
  test models or compiled files)
- the direction field keeps to curvature on weaker bends (`curv_thr` 0.4 instead of 0.8 in `quadwild/functions.cpp`)
- `quadwild/CMakeLists.txt` no longer adds the `viz_mesh_results` viewer

One dependency is changed after download: `tools/build_native.py` removes the
unused `ImporterPLY::LoadCamera` method from vcglib, which does not compile with
newer Clang.

`gmm/` holds the GMM++ 5.4.2 headers (LGPL-3.0 with runtime exception), taken
from the Ubuntu `libgmm-dev` package so that a build does not depend on GMM's
download server. Its generated `gmm_arch_config.h` is replaced by a portable one.

The other third-party libraries are not copied. `dependencies.txt` pins
each to a commit, and `tools/build_native.py` downloads and builds them.

    python3 tools/build_native.py
