# Third-party code

| Part | Source | Licence |
|---|---|---|
| QuadWild | https://github.com/nicopietroni/quadwild | GPL-3.0 |
| QuadWild with Bi-MDF solver | https://github.com/cgg-bern/quadwild-bimdf | GPL-3.0 |
| Shared-library version of it, in `native/quadwild` | https://github.com/ksami/quadwild-bimdf (`feature/lib`) | GPL-3.0 |
| ctypes bindings (adapted), solver config files | https://github.com/ksami/QRemeshify | GPL-3.0-or-later |

Compiled into the libraries (exact commits in `native/dependencies.txt`):

| Dependency | Licence |
|---|---|
| vcglib, CoMISo, xfield_tracer, libQEx | GPL-3.0 |
| libigl, Eigen | MPL-2.0 |
| OpenMesh | BSD-3-Clause |
| LEMON | Boost Software License 1.0 |
| libsatsuma, libTimekeeper, nlohmann/json | MIT |
| GMM++ (headers in `native/gmm`) | LGPL-3.0 with runtime exception |
| lp_solve (in `native/quadwild/libs/lpsolve`) | LGPL-2.1 |

The release zips contain libraries built from `native/quadwild` by
`tools/build_native.py`, which also gathers the dependencies' licence files into
the zips. `tools/fetch_libs.py` can download QRemeshify's prebuilt libraries for
quick development instead.
