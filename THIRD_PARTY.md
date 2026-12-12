# Third-party code

| Part | Source | Licence |
|---|---|---|
| QuadWild | https://github.com/nicopietroni/quadwild | GPL-3.0 |
| QuadWild with Bi-MDF solver | https://github.com/cgg-bern/quadwild-bimdf | GPL-3.0 |
| Compiled libraries, ctypes bindings (adapted), solver config files | https://github.com/ksami/QRemeshify (release 1.1.0) | GPL-3.0-or-later |

The libraries are used unmodified. They are downloaded by `tools/fetch_libs.py`,
which checks a pinned SHA-256 for each archive.

Before distributing zips built from this repository, make the libraries'
corresponding source available as the GPL requires.
