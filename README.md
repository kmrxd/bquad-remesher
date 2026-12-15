# BQuad Remesher

One-click quad remeshing for **Blender 5.0 and newer**, powered by QuadWild with
the Bi-MDF solver.

**Built on [QRemeshify](https://github.com/ksami/QRemeshify) by ksami.**

## Support
BQuad Remesher is free and always will be. If it saved you time, you can
[buy me a coffee on Ko-fi](https://ko-fi.com/kmrxd).

## Credits
| Project | What BQuad Remesher takes from it |
|---|---|
| [QRemeshify](https://github.com/ksami/QRemeshify) | The solver config files, the Python bindings (adapted in `engine/worker.py`) and the shared-library version of the engine's source |
| [QuadWild](https://github.com/nicopietroni/quadwild) | The remeshing method: field, patch tracing and quadrangulation |
| [QuadWild Bi-MDF](https://github.com/cgg-bern/quadwild-bimdf) | The fast solver QuadWild uses here |

New in this project: running QuadWild in its own process, target quad count,
symmetry, group keeping, data transfer, guide strokes, density control and mesh
preparation.
All four projects are GPL; see `THIRD_PARTY.md`.

## Install
1. Get the zip for your system: `windows-x64`, `linux-x64` or `macos-arm64`
   (Apple Silicon).
2. In Blender, drag the zip into the window, or use
   *Preferences > Get Extensions > (menu) > Install from Disk*.
3. In the 3D Viewport press `N` and open the **BQuad Remesher** tab.

## Use
Select a mesh in Object Mode and press **Remesh**. The result is a new object;
the original is hidden, not deleted. `Esc` cancels.

| Setting | What it does |
|---|---|
| Quad Count | Approximate target. Half / Same / Double set it from the active mesh |
| Symmetry | Remeshes one side of the local axis and mirrors it |
| Radial, Axis | Remeshes half a segment, then mirrors and rotates it around the axis |
| Keep Groups | Follows material and face set borders |
| Freeze Border | Keeps the points of open borders exactly, so the result still joins its neighbours. Off by default |
| Draw Guide | Draw strokes on the mesh, press Done Drawing, then Remesh |
| Use Guides, Guides | Switch strokes off, or pick another collection of curves |
| Follow: Exact / Loose | Exact puts a line of edges on each stroke. Loose only turns the edge flow towards it |
| Reach | Loose only: how far from a stroke the flow turns, in quads |
| Adaptive Size | Smaller quads where the surface curves, larger where flat |
| Paint Density, Painted Density | Paint where quads should be narrower (above 1) or wider (below 1) |
| Keep UVs | Copies UVs and follows UV island borders (off by default) |
| Keep Colors, Weights, Shape Keys | Copies them; a rigged mesh is remeshed at rest |
| Detect Edges, Angle | Follows sharp edges, seams and hard angles. Short broken creases, common on sculpts, are ignored |
| Preprocess | Lets QuadWild retriangulate first |
| Smooth Result | Relaxes the quads |
| Time Limit | Gives up after this many seconds |

## Limits
- The quad count is approximate. Sharp edges set a floor: a detailed model may
  not go as low as requested with Detect Edges on.
- Symmetry keeps the **positive** side of each axis.
- Freeze Border adds a ring of faces along each border. Some are triangles,
  more of them the more the old and new point counts differ. It is not available
  together with symmetry.
- Transferred data is sampled from the nearest point on the original, so fine
  detail in it is only as sharp as the new quads. Shape key drivers and custom
  attributes are not copied.
- Loose guides are a hint: how closely the edges follow varies with the shape and
  quad count, and ring-like shapes may respond weakly. Try another Reach
- Exact guides are followed as edge lines. Keep strokes
  simple and apart; crossing or very close strokes may give uneven quads.
- With guides, group borders or seams on smooth surfaces, the mesh is prepared
  inside Blender, which is slower and can pause the interface on dense meshes.
- Preparation and data transfer run inside Blender and pause the interface; on
  very dense meshes (hundreds of thousands of faces) expect tens of seconds.
- Painted density is approximate: quad size changes from patch to patch, so
  small painted spots have little effect, and the effect is weaker with
  symmetry on.
- Radial symmetry expects each segment to be mirror-symmetric (gears, flowers,
  wheels; not spirals). It allows mirroring only along its own axis. Segments
  meet on the axis, leaving a point with many edges there.
- Every symmetry piece needs its own patches, so many segments raise the lowest
  possible quad count.

## Develop
    python3 tools/build_native.py   # build the libraries from native/ (CMake 3)
    python3 tools/fetch_libs.py     # or download prebuilt ones (checksum verified)
    python3 tests/test_blender.py   # needs the bpy module, or run inside Blender
    python3 tests/test_modal.py     # the button path
    python3 tools/build.py          # zips in dist/, from native/built/

The engine's C++ source is in [`native/`](native/README.md).

Each successful run of the Tests workflow on GitHub also leaves the three
release zips in an artifact named `BQuad-Remesher-release-zips`.

## Release
1. Raise `version` in `blender_manifest.toml` and add its entry to
   `CHANGELOG.md`.
2. On GitHub, open **Actions → Release → Run workflow**.

It builds and tests on all three systems, then publishes the release with its
zips and notes, draws the next website picture and updates the website. If any
step before publishing fails, nothing is released. The website is in `site/`
and needs **Settings → Pages → Source: GitHub Actions** once.

## Licence
GPL-3.0-or-later. See `THIRD_PARTY.md`.
