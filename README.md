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
Select a mesh and press **Remesh**. The result is a new object;
the original is hidden, not deleted. `Esc` cancels. With several meshes selected,
each is remeshed in turn with the same settings, the active one first.
Remesh works from Object, Edit, Sculpt and Paint modes; from Sculpt or a paint
mode it puts you back in that mode on the result.

The panel keeps the everyday controls on top and the rest in folding sections.

| Setting | What it does |
|---|---|
| Quad Count | Approximate target. Half / Same / Double set it from the active mesh |
| Selected Faces Only | Remeshes only the faces selected in Edit Mode (press Remesh right there, or leave Edit Mode first). It joins the result to the rest, which is left as it was. Quad Count is then for the selection |
| Adapt to Curvature | Default 0.5. 0 gives quads of even size. Higher gives smaller quads where the surface curves and larger ones where it is flat |
| Smooth Result | Relaxes the quads |
| Hide Original | Hides the source object after remeshing |
| Keep: Materials & Face Sets | Quad edges follow the borders between materials and between face sets, and both are copied to the result |
| Keep: UVs | Copies UVs and follows UV island borders (off by default) |
| Keep: Attributes | Copies custom per-point and per-face attributes, including the sculpt mask |
| Keep: Colors, Weights, Shape Keys | Copies them; a rigged mesh is remeshed at rest |

**Symmetry**

| Setting | What it does |
|---|---|
| Mirror X Y Z | Remeshes one side of the local axis and mirrors it |
| Radial, Axis | Remeshes half a segment, then mirrors and rotates it around the axis |

**Density Paint** (tick the box in its header to use it)

| Setting | What it does |
|---|---|
| Paint Density | Paint where quads should be narrower (above 1) or wider (below 1) |
| Group | The vertex group that holds the weights. Paint Density makes one called BQuad Density, but any weight group works |
| Painted Density | How much narrower or wider at full paint |

**Guides** (tick the box in its header to use them)

| Setting | What it does |
|---|---|
| Draw Guide | Draw strokes on the mesh, press Done Drawing, then Remesh |
| Follow: Exact / Loose | Exact puts a line of edges on each stroke. Loose only turns the edge flow towards it |
| Strength | Loose only: how hard a stroke pulls the edge flow. Lower for a hint, higher for a firm turn |
| Reach | Loose only: how far from a stroke the flow turns, in quads |
| Guides | Pick another collection of curves to use as strokes |

**Edges & Borders**

| Setting | What it does |
|---|---|
| Detect Edges, Angle | Follows marked sharp edges, creased edges (crease 0.5 or more), seams and hard angles. Short broken creases, common on sculpts, are ignored |
| Follow Ridges | Finds soft rims, ridges and folds from the surface curvature and turns edge loops to run along them. Needs a dense input (a coarse, faceted model is skipped) |
| Freeze Border | Keeps the points of open borders exactly, so the result still joins its neighbours. Off by default |

**Extra**

| Setting | What it does |
|---|---|
| Preprocess | Lets QuadWild retriangulate first |
| Time Limit | Gives up after this many seconds |

## Limits
- Selected Faces Only: shape keys are not kept, symmetry is ignored, and a
  selection whose border touches itself at a point is not joined cleanly.
- The quad count is approximate. Detailed models with many folds and open
  borders (a detailed low-poly model may not go below roughly a thousand quads) have a
  floor set by how many patches the engine finds, and sharp edges raise it
  further. When the result is far above the count asked for, the addon tries
  once more on a smoothed copy of the input (which helps a lot on faceted
  low-poly models); for a lower count still, simplify the model first.
- Thin-walled objects with sharp corners (a flat-bottomed cup or box with
  Solidify applied) can remesh badly, because the two walls lie too close
  together for the engine to tell apart. A smooth bowl-shaped shell is fine.
  If it goes wrong, remesh the single surface first and thicken it afterwards.
- Symmetry keeps the **positive** side of each axis.
- Freeze Border adds a ring of faces along each border. Some are triangles,
  more of them the more the old and new point counts differ. It is not available
  together with symmetry.
- Transferred data is sampled from the nearest point on the original, so fine
  detail in it is only as sharp as the new quads. Shape key drivers and custom
  attributes on edges or corners are not copied.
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

## Licence
GPL-3.0-or-later. See `THIRD_PARTY.md`.
