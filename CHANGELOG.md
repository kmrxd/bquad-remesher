# Changelog

## 0.3.0
- Fixed: when the second method gets stuck it now gives up within minutes
- Changed: Smooth Result and every Keep option are now off by default
- Changed: the Edges & Borders settings are always shown, just above Symmetry
- New: closed, smooth shapes are now remeshed by a second method whose loops follow the
  curvature, with more even quads and far fewer irregular points; other shapes use the
  previous method as before
- New: the second method puts a closed loop of quads around hollows and openings where it
  can do so without leaving gaps
- Changed: Adapt to Curvature now sizes quads by how much the surface turns within one
  quad, the same way for every method; flat parts and sharp folds differ about two to one
  at the default setting
- Fixed: result points now lie on the original surface
- Fixed: small gaps the second method could leave are filled, so fewer loops are given up
- Faster: the quad size is worked out from the surface area instead of searched for, so
  most remeshes build the quads once, not two to four times
- Fixed: on meshes with faces of more than four sides (capped cylinders, boolean results),
  sharp edges were lost and flat diagonals kept instead; hard edges now follow the surface
  many times more closely
- A retry with about as many quads but far fewer folded ones is now kept
- When the count cannot be reached because walls are thinner than one quad, the message
  says so
- Mirror and radial symmetry also retry with looser patch corners, so detailed shapes go
  far lower with symmetry too (a radial test shape asked for 400 quads went from 2,896 to
  432); a retry that would open a hole or make non-manifold edges is never kept
- Engine: fixed a crash in the tracing step when looser patch corners were allowed (a patch
  with two corners had all of them removed)
- Engine: when a detailed shape cannot go as low as asked, the remesh is tried again
  in two steps: first without matching patch corners to the flow, then also allowing
  corners with two edges. Such shapes can go far lower (a subdivided smooth shape asked for
  300 quads went from 3,137 to 420 here); the smoothed-input retry follows only if that is
  still not enough. If a step crashes the engine, the earlier result is kept

## 0.2.4
- Ridge following works with symmetry too; if the engine ever fails while ridge guides
  are in use, the remesh is tried again without them

## 0.2.3
- The current version is shown in small grey text at the bottom of the panel

## 0.2.2
- Strips of tiny quads the engine sometimes leaves (for example beside cube corners) are
  welded away, only when the surface stays all quads and closed
- A broken engine result (not-a-number points) now gives a plain message instead of a
  technical one
- Tests no longer judge zero-width slivers or quads bent around a cube edge by their UVs

## 0.2.1
- Adapt to Curvature now defaults to 0.5, so quads are smaller around curved detail
  and larger on flat areas (set it to 0 for even quads); flat surfaces are left alone
- The message when a model cannot go as low as asked now always shows, even when a few
  quads are folded, and its advice fits the model (the Detect Edges tip only appears
  when sharp edges were found)

## 0.2.0
- Soft rims, ridges and folds are found automatically (stronger bends pull harder) from the surface curvature
  and edge loops are turned to run along them, instead of a straight grid cutting
  across (skipped on coarse models, where facets would look like ridges, and with symmetry)
- Badly skewed quads are relaxed along the surface after the remesh (never at
  borders, hard edges or mirror seams), which evens out stretched quads and
  removes degenerate ones
- The website picture is drawn from the first shape whose remesh is clean

## 0.1.1
- Half / Same / Double count the quads of the object as it is remeshed (a Multires
  or other modifiers included), not the base mesh

## 0.1.0
- Remesh from Sculpt Mode or a paint mode takes you back into that mode, on the
  result
- The tiny holes the engine sometimes leaves at sharp corners (for example on a
  cube with a hole through it) are now closed, so a closed model stays closed

## 0.0.25
- A faceted model that cannot go as low as the quad count asked for (one test model
  stopped at about 1,600 for 300) is now tried again on a smoothed copy of the
  input, and the result is put back on the original surface. The first result
  is kept unless the retry is clearly better
- Remesh now works from Sculpt Mode and Vertex/Texture Paint (it switches to
  Object Mode first, keeping the sculpt)
- Freeze Border no longer triggers a false "may be folded" warning for the
  thin triangles along the border
- Renaming or unlinking the original while a remesh runs no longer loses the
  result
- The Remesh button no longer stays greyed out if Blender drops a running
  remesh (loading another file, for example)
- With Preprocess off, a mesh that stops QuadWild (a many-sided cone, for
  example) is tried again once with Preprocess on instead of failing
- Keep: Attributes copies custom per-point and per-face attributes (including
  the sculpt mask) to the result
- Detect Edges also follows edges with a crease of 0.5 or more
- Remesh can be pressed in Edit Mode: with Selected Faces Only it uses the
  faces selected there, and it leaves you in Object Mode with the result
- Several selected meshes are remeshed one after the other with the same
  settings, the active one first
- Loose guides: a new Strength setting says how hard a stroke pulls the edge flow
- Density Paint can use any vertex group of the mesh: pick it in the new Group
  field. Paint Density still makes and fills one called BQuad Density

## 0.0.24
- Selected Faces Only: remesh just the faces selected in Edit Mode and keep the
  rest of the mesh as it is. The new part ends on exactly the old border points,
  so it joins the rest without gaps
- A zigzag border (the edge of a face selection, for example) no longer stops
  the quad count from going low. A dome with such an edge gave about 1,500
  quads for a request of 300 and now gives about 300
- The panel's last section is now called Extra instead of Advanced

## 0.0.23
- A tidier panel: Remesh, Quad Count, Half / Same / Double, Adapt to Curvature,
  Smooth Result, Hide Original and a Keep list (Materials & Face Sets, UVs, Colors, Weights,
  Shape Keys) stay on top. Symmetry, Density Paint, Guides, Edges & Borders
  and Extra are folding sections (closed by default). Density Paint and
  Guides switch on and off with a tick in their header
- Clearer names: "Adaptive Size" is now Adapt to Curvature and "Keep Groups"
  is now Materials & Face Sets, both with plainer descriptions

## 0.0.22
- Freeze Border: the ring of faces along the border now counts towards the
  quad count, so the result lands near the number you asked for

## 0.0.21
- Fix: with Keep Groups on, some meshes (for example two joined parts with face
  sets) never finished and left Blender unresponsive
- Freeze Border: a new option keeps the points of open borders exactly where
  they are, so a remeshed part still joins its neighbours

## 0.0.20
- Fix: with Detect Edges on, tight folds and pinches in a sculpt could
  turn into fans of squashed, overlapping quads. Short creases with loose ends
  are now ignored; marked sharp edges, seams and real hard edges are still kept

## 0.0.19
- Loose guides: a new "Follow: Loose" option turns the edge flow towards your
  strokes without forcing an edge onto them, with a Reach setting
- Fix: flat surfaces such as a plane, grid or disc made the engine run out of
  memory and fail
- Fix: thin plates took minutes to remesh

## 0.0.18
- The add-on maintainer is now listed as Deepak Kumar

## 0.0.17
- The engine's C++ source is now in `native/`, and the libraries in the release
  zips are built from it on Windows, macOS and Linux

## 0.0.16
- Fix: the seam problem listed under 0.0.15 still happened on Windows and
  macOS. Seams are now joined point by point, never by distance

## 0.0.15
- Radial symmetry: repeat one segment around X, Y or Z
- Fix: seams could be broken where two mirror planes meet (seen on a cylinder
  and a torus)

## 0.0.14
- The sidebar tab is now named "BQuad Remesher"

## 0.0.13
- Fix: the fold repair added in 0.0.12 looked in the wrong place when symmetry
  was on, so it did nothing there

## 0.0.12
- Fix: QuadWild could leave a few folded, inward-facing quads (seen on Windows
  and macOS); they are now untangled

## 0.0.11
- Density painting: paint where quads should be smaller or larger
- Adaptive Size: smaller quads where the surface curves
- README credits QRemeshify and the QuadWild projects
- Automatic tests on Linux, Windows and macOS

## 0.0.10
- Fix: the cleanup step took time proportional to the square of the point
  count, so dense meshes sat for minutes before remeshing started (since 0.0.2)

## 0.0.9
- Fix: preparing dense meshes with guides, group borders or seams was far too
  slow (minutes); edges are now merged in batches

## 0.0.8
- Guide strokes: draw curves on the mesh and the quad edges follow them

## 0.0.7
- Keep UVs, color attributes, vertex weights with armatures, and shape keys
- Posed, rigged meshes are remeshed in their rest pose

## 0.0.6
- Fix: material borders, face set borders and seams on smooth surfaces were
  not followed. QuadWild's preprocessing dropped them, and with Detect Edges off
  they were never passed on.

## 0.0.5
- Fix: Suzanne and similar meshes were refused as non-manifold
- Tests for the button's non-blocking path

## 0.0.4
- Half, Same and Double quad count presets
- Tests and per-platform build script

## 0.0.3
- X, Y and Z symmetry
- Keep Groups: follows material and face set borders and copies both over

## 0.0.2
- Remesh button and sidebar panel

## 0.0.1
- QuadWild engine in its own process, with target quad count

## 0.0.0
- Project skeleton
