# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a Blender object into QuadWild input files, and the output back into a mesh."""
import json
import math
import os

import bmesh
import numpy as np
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import freeze, guides, retri, ridges, sizing, transfer
from .core import fit
from .symmetry import Symmetry

# QuadWild misbehaves on very small or very large coordinates, so every mesh is
# scaled to this size on the way in and scaled back on the way out.
WORK_SIZE = 2.0
FACE_SET = ".sculpt_face_set"
SEAM_EDGE = WORK_SIZE / 48  # longest edge kept when cutting for symmetry
# Shapes less round than this (1 = sphere) are not safe to hand to QuadWild.
THIN = 0.25
# A crease with a loose end has to cross this much of the model to be followed.
FRAGMENT = 0.2


class MeshError(Exception):
    """The mesh cannot be remeshed; the message is shown to the user."""


class Source:
    """What is needed to rebuild the result once the worker has finished."""

    def __init__(self):
        self.center = Vector()
        self.factor = 1.0
        self.object_scale = Vector((1.0, 1.0, 1.0))
        self.symmetry = Symmetry()
        self.closed = False  # input had no open borders before the symmetry cut
        self.tree = None  # BVH of the input, for copying face attributes
        self.materials = []
        self.face_sets = None
        self.smooth = []
        self.has_creases = False
        self.hand_marked = True  # borders, or lines the user chose to keep
        self.thin_walls = False  # walls thinner than one quad
        self.creases = None  # points along the input's feature lines
        self.folded = 0  # quads still facing inwards in the result
        self.preprocess = True  # let QuadWild retriangulate
        self.data = None  # UVs, weights and so on, see transfer.py
        self.keep_weights = True
        self.strokes = (0, 0)  # guide strokes found, used
        self.size_file = None  # per-point quad size, when it varies
        self.painted = False  # the user painted where quads get smaller
        self.ridges = 0  # soft ridge points handed to the engine
        self.guide_file = None  # loose guide strokes, for the direction field
        self.borders = []  # open borders to keep point for point
        self.exact = None  # BVH of the input before it was softened, if it was

    @property
    def reserved(self):
        """Faces the frozen borders will add: about one per border point."""
        return sum(len(chain) for chain in self.borders)

    def engine_quads(self, settings):
        """The quad count to ask the engine for, so the total lands on target."""
        wanted = max(settings.target_faces // self.symmetry.copies, 1)
        return max(wanted - self.reserved, wanted // 2, 1)


def prepare(obj, depsgraph, settings, workdir, strokes=()):
    """Write mesh.obj and mesh.sharp for obj into workdir."""
    source = Source()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        _clean(bm)
        if settings.keep_uvs:
            transfer.mark_uv_borders(bm)

        # Work in the object's own axes, with its scale applied for proportions.
        scale = Vector([abs(v) for v in obj.matrix_world.to_scale()])
        if min(scale) <= 0.0:
            raise MeshError("The object has a zero scale")
        source.object_scale = scale
        source.data = transfer.capture(obj, mesh, scale, settings)
        source.keep_weights = settings.keep_weights
        bmesh.ops.transform(bm, matrix=Matrix.Diagonal(scale).to_4x4(), verts=bm.verts)

        source.symmetry = Symmetry(
            [i for i, on in enumerate((settings.symmetry_x, settings.symmetry_y,
                                       settings.symmetry_z)) if on],
            settings.radial_count, "XYZ".index(settings.radial_axis))
        source.closed = not any(e.is_boundary for e in bm.edges)
        if not source.symmetry.cut(bm):
            raise MeshError(f"Nothing lies on {source.symmetry.describe()}")

        low = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
        high = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
        size = max(high - low)
        if size <= 0.0:
            raise MeshError("The mesh has no size")
        source.center = (low + high) / 2
        source.factor = WORK_SIZE / size
        for vert in bm.verts:
            vert.co = (vert.co - source.center) * source.factor

        bm.normal_update()
        if getattr(settings, "soften", False) and not source.symmetry.normals:
            source.exact = BVHTree.FromBMesh(bm)
            _soften(bm)
            bm.normal_update()
        source.hand_marked = _mark_features(bm, settings)
        # Kept in a layer from here on: Blender's mesh operators, triangulating
        # large faces among them, use edge.tag for their own purposes.
        feature = bm.edges.layers.int.new("bquad_feature")
        for edge in bm.edges:
            edge[feature] = edge.tag
        # A mirrored result takes its borders from the kept side; freezing is
        # only offered without symmetry.
        if not source.symmetry.normals:
            chains = freeze.loops(bm)
            if settings.freeze_border:
                source.borders = [[v.co.copy() for v in chain] for chain in chains]
            if chains:
                # Without Freeze Border the result's border moves by at most a
                # fraction of one input triangle, far less than a quad.
                freeze.smooth_borders(bm, BVHTree.FromBMesh(bm))
                bm.normal_update()
        flat_lines = (bool(strokes) and settings.guide_mode == "EXACT"
                      or _has_flat_features(bm, settings))
        _triangulate(bm)
        bm.normal_update()
        thin = _encloses_little(bm)
        source.thin_walls = _walls_thinner_than(bm, _width(bm, source, settings))
        source.preprocess = settings.preprocess and not (flat_lines or thin)
        _remember_faces(bm, source, settings.keep_groups)

        bad = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        if bad:
            raise MeshError(
                f"{bad} edges are shared by three or more faces. "
                "Fix them or run a Voxel Remesh first")

        feature = bm.edges.layers.int["bquad_feature"]
        if thin or (settings.preprocess and flat_lines):
            retri.retriangulate(bm, feature, source.engine_quads(settings))
        elif source.symmetry.normals:
            # Cutting a large face leaves long slivers that QuadWild crumples
            # where the seams meet. Splitting them does not change the shape.
            retri.split_long_edges(bm, SEAM_EDGE)
        lines = _to_working(strokes, source)
        if settings.guide_mode == "EXACT":
            source.strokes = (len(lines), guides.insert(bm, feature, lines))
        elif lines:
            _write_guides(bm, lines, source, settings, workdir)
        if getattr(settings, "ridges", True):
            _write_ridges(bm, source, settings, workdir)
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()

        _write_obj(bm, os.path.join(workdir, "mesh.obj"))
        _write_sharp(bm, os.path.join(workdir, "mesh.sharp"))
        source.creases = _sample_creases(bm)
        source.has_creases = any(e[bm.edges.layers.int["bquad_feature"]] for e in bm.edges)
        painted, adaptive = sizing.wanted(obj, settings)
        source.painted = painted
        if painted or adaptive:
            source.size_file = os.path.join(workdir, "mesh.size")
            weights = sizing.painted_weights(obj, mesh, settings.density_group) if painted else None
            sizing.write(source.size_file, bm, source, settings, weights)
    finally:
        bm.free()
        evaluated.to_mesh_clear()
    return source


def _split_triangles(bm):
    """Cut every face into quads around its centre, keeping materials and seams."""
    middles = {}

    def middle(a, b):
        key = frozenset((a, b))
        if key not in middles:
            middles[key] = bm.verts.new((a.co + b.co) / 2)
        return middles[key]

    flags = {frozenset(e.verts): (e.seam, e.smooth) for e in bm.edges}
    old = bm.faces[:]
    for face in old:
        verts = list(face.verts)
        edges = [middle(verts[i - 1], verts[i]) for i in range(len(verts))]
        centre = bm.verts.new(face.calc_center_median())
        for i, vert in enumerate(verts):
            try:
                bm.faces.new((vert, edges[(i + 1) % len(verts)], centre,
                              edges[i])).copy_from(face)
            except ValueError:
                pass  # repeated face
    bmesh.ops.delete(bm, geom=old, context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces],
                     context="EDGES")
    for key, (seam, smooth) in flags.items():
        a, b = key
        mid = middles.get(key)
        if mid is None:
            continue
        for end in (a, b):
            edge = bm.edges.get((end, mid))
            if edge is not None:
                edge.seam, edge.smooth = seam, smooth


def _soften(bm, rounds=6, levels=1):
    """Round off the facets of a low-poly input.

    The engine reads curvature from the faces, so a faceted model gives it
    dozens of small patches however few quads were asked for. One simple
    subdivision and a little smoothing take them away; the result is later
    put back on the real surface. Borders and hard edges stay where they are.
    """
    for _ in range(levels):
        _split_triangles(bm)
    fixed = {v for v in bm.verts if v.is_boundary or not v.is_manifold}
    for edge in bm.edges:
        if edge.seam or not edge.smooth:
            fixed.update(edge.verts)
    free = [v for v in bm.verts if v not in fixed]
    for _ in range(rounds):
        moved = []
        for vert in free:
            around = [e.other_vert(vert).co for e in vert.link_edges]
            if around:
                moved.append((vert, vert.co.lerp(sum(around, Vector()) / len(around), 0.5)))
        for vert, point in moved:
            vert.co = point


def _width(bm, source, settings):
    """About how wide one quad of the result will be."""
    quads = max(settings.target_faces // source.symmetry.copies, 1)
    return (sum(f.calc_area() for f in bm.faces) / quads) ** 0.5


def _walls_thinner_than(bm, width, samples=2000):
    """Whether much of the surface has its other side less than a quad behind it."""
    faces = bm.faces[:]
    if not faces:
        return False
    tree = BVHTree.FromBMesh(bm)
    thin = total = 0.0
    for face in faces[::max(len(faces) // samples, 1)]:
        area = face.calc_area()
        total += area
        start = face.calc_center_median() - face.normal * (width * 1e-3)
        _, normal, _, _ = tree.ray_cast(start, -face.normal, width)
        # Only a surface facing the other way is the far side of a wall.
        if normal is not None and normal.dot(face.normal) < -0.8:
            thin += area
    return thin > 0.25 * total


def _write_ridges(bm, source, settings, workdir):
    """Add soft ridges found on the surface to the engine's guide file."""
    width = _width(bm, source, settings)
    found, power = ridges.find(bm, width)
    if not found:
        return
    path = source.guide_file or os.path.join(workdir, "mesh.guides")
    data = {"reach": settings.guide_reach * width, "strength": settings.guide_strength,
            "lines": []}
    if source.guide_file:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    data["ridges"] = found
    data["ridge_power"] = power
    data["ridge_reach"] = 8.0 * width
    data["ridge_weight"] = 6.0
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    source.guide_file = path
    source.ridges = len(found)


def _write_guides(bm, lines, source, settings, workdir):
    """Save loose strokes for the engine, which bends its field towards them."""
    used = guides.on_mesh(bm, lines)
    source.strokes = (len(lines), len(used))
    if not used:
        return
    # The reach is counted in quads, so estimate how wide one will be.
    quads = max(settings.target_faces // source.symmetry.copies, 1)
    width = (sum(f.calc_area() for f in bm.faces) / quads) ** 0.5
    source.guide_file = os.path.join(workdir, "mesh.guides")
    with open(source.guide_file, "w", encoding="utf-8") as handle:
        json.dump({"reach": settings.guide_reach * width,
                   "strength": settings.guide_strength,
                   "lines": [[list(p) for p in line] for line in used]}, handle)


def _clean(bm):
    """Weld duplicate points, drop loose geometry and make normals consistent."""
    if not bm.faces:
        raise MeshError("The mesh has no faces")
    start = next(iter(bm.verts)).co.copy()
    diagonal = max((v.co - start).length for v in bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=diagonal * 1e-6)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=diagonal * 1e-7)
    wire = [e for e in bm.edges if not e.link_faces]
    bmesh.ops.delete(bm, geom=wire, context="EDGES")
    loose = [v for v in bm.verts if not v.link_edges]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if not bm.faces:
        raise MeshError("The mesh has no usable faces")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def _remember_faces(bm, source, keep_groups):
    source.tree = BVHTree.FromBMesh(bm)
    source.smooth = [f.smooth for f in bm.faces]
    source.materials = [f.material_index for f in bm.faces]
    layer = bm.faces.layers.int.get(FACE_SET)
    if keep_groups and layer is not None:
        source.face_sets = [f[layer] for f in bm.faces]


def _mark_features(bm, settings):
    """Flag (edge.tag) the edges the quad layout has to follow."""
    marked = set()  # borders and lines the user chose; the rest is by angle
    crease = bm.edges.layers.float.get("crease_edge")
    for edge in bm.edges:
        faces = edge.link_faces
        if (len(faces) != 2  # open border
                or settings.use_sharp and crease is not None and edge[crease] >= 0.5
                or settings.keep_groups and _group_border(bm, *faces)
                or settings.keep_uvs and edge.seam
                or settings.use_sharp and (not edge.smooth or edge.seam)):
            edge.tag = True
            marked.add(edge)
            continue
        edge.tag = (settings.use_sharp
                    and edge.calc_face_angle(0.0) > settings.sharp_angle)
    if settings.use_sharp:
        _drop_fragments(bm, marked)
    return bool(marked)


def _drop_fragments(bm, marked):
    """Ignore short, broken creases found by angle.

    A sculpt has many places, such as tight folds and small pinches, where a
    few edges happen to be sharp. Every loose end of such a line makes the engine
    end it in a fan of squashed quads. Lines of a real hard edge close on
    themselves, or run a long way.
    """
    size = max(max(v.co[i] for v in bm.verts) - min(v.co[i] for v in bm.verts)
               for i in range(3))
    seen = set()
    for start in bm.edges:
        if not start.tag or start in seen:
            continue
        seen.add(start)
        line, stack = [], [start]
        while stack:  # everything connected to it
            edge = stack.pop()
            line.append(edge)
            for vert in edge.verts:
                for other in vert.link_edges:
                    if other.tag and other not in seen:
                        seen.add(other)
                        stack.append(other)
        if not marked.isdisjoint(line):
            continue
        verts = {v for e in line for v in e.verts}
        if all(sum(e.tag for e in v.link_edges) > 1 for v in verts):
            continue  # no loose end
        extent = max(max(v.co[i] for v in verts) - min(v.co[i] for v in verts)
                     for i in range(3))
        if extent < FRAGMENT * size:
            for edge in line:
                edge.tag = False


def _has_flat_features(bm, settings):
    """Are there lines that angle detection alone would not find?"""
    return any(
        edge.tag and len(edge.link_faces) == 2
        and (not settings.use_sharp
             or edge.calc_face_angle(0.0) <= settings.sharp_angle)
        for edge in bm.edges)


def _to_working(strokes, source):
    """Move guide points from object coordinates into the prepared mesh's."""
    lines = []
    for line in strokes:
        points = []
        for point in line:
            point = Vector(a * b for a, b in zip(point, source.object_scale))
            point = source.symmetry.fold_point(point)  # any segment counts
            points.append((point - source.center) * source.factor)
        lines.append(points)
    return lines


def _triangulate(bm):
    """Triangulate without creating an edge that already exists.

    Blender's short-diagonal method can pick a diagonal that another face
    already uses (Suzanne has one), which makes the mesh non-manifold.
    """
    for face in [f for f in bm.faces if len(f.verts) == 4]:
        a, b, c, d = face.verts
        free = [pair for pair in ((a, c), (b, d)) if bm.edges.get(pair) is None]
        if free:
            first, second = min(free, key=lambda p: (p[0].co - p[1].co).length_squared)
            _, loop = bmesh.utils.face_split(face, first, second)
            loop.edge.tag = False
    rest = [f for f in bm.faces if len(f.verts) > 3]
    if rest:
        bmesh.ops.triangulate(bm, faces=rest, quad_method="BEAUTY",
                              ngon_method="BEAUTY")


def _encloses_little(bm):
    """Is this a flat sheet, a thin plate or the like? (bm: triangles)

    QuadWild's preprocessing sizes its triangles by the enclosed volume. With
    next to none it asks for triangles of no size: a flat mesh makes it run out
    of memory and a thin one takes minutes, so these are prepared here.
    """
    volume, area = 0.0, 0.0
    for face in bm.faces:
        a, b, c = (v.co for v in face.verts)
        volume += a.dot(b.cross(c)) / 6.0
        area += face.calc_area()
    # 1 for a sphere, 0 for a plane.
    sphericity = math.pi ** (1 / 3) * (6.0 * abs(volume)) ** (2 / 3) / area
    return sphericity < THIN


def _group_border(bm, first, second):
    if first.material_index != second.material_index:
        return True
    layer = bm.faces.layers.int.get(FACE_SET)
    return layer is not None and first[layer] != second[layer]


def _write_obj(bm, path):
    with open(path, "w", encoding="ascii") as handle:
        for vert in bm.verts:
            handle.write("v {:.7f} {:.7f} {:.7f}\n".format(*vert.co))
        for face in bm.faces:
            handle.write("f " + " ".join(str(v.index + 1) for v in face.verts) + "\n")


def _write_sharp(bm, path):
    """QuadWild's format: convexity, face index, edge index within the face."""
    feature = bm.edges.layers.int["bquad_feature"]
    lines = []
    for edge in bm.edges:
        if not edge[feature] or not edge.link_faces:
            continue
        face = edge.link_faces[0]
        local = next(i for i, e in enumerate(face.edges) if e == edge)
        lines.append(f"{int(edge.is_convex)},{face.index},{local}\n")
    with open(path, "w", encoding="ascii") as handle:
        handle.write(f"{len(lines)}\n")
        handle.writelines(lines)


def read_obj(path):
    verts, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                try:
                    verts.append(tuple(float(v) for v in line.split()[1:4]))
                except ValueError:
                    raise RuntimeError("The engine produced a broken result. Try a different "
                                       "quad count, or simplify the model a little") from None
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return verts, faces


def _merge_slivers(bm, short=0.12):
    """Weld away strips of tiny quads, which the engine sometimes leaves.

    Edges far shorter than a normal one are collapsed. The change is kept only
    if every face is still a quad, the surface is still closed where it was
    and no edge is shared by three faces; otherwise nothing changes.
    """
    if len(bm.edges) < 12:
        return
    typical = sorted(e.calc_length() for e in bm.edges)[len(bm.edges) // 2]
    small = [e for e in bm.edges
             if e.calc_length() < typical * short and not e.is_boundary
             and not (e.verts[0].is_boundary and e.verts[1].is_boundary)]
    if not small:
        return

    def state(mesh):
        return (sum(1 for f in mesh.faces if len(f.verts) != 4),
                sum(1 for e in mesh.edges if e.is_boundary),
                sum(1 for e in mesh.edges if len(e.link_faces) > 2))

    before = state(bm)
    trial = bm.copy()
    trial.edges.ensure_lookup_table()
    wanted = {(min(v.index for v in e.verts), max(v.index for v in e.verts)) for e in small}
    chosen = [e for e in trial.edges
              if (min(v.index for v in e.verts), max(v.index for v in e.verts)) in wanted]
    try:
        bmesh.ops.collapse(trial, edges=chosen)
        bmesh.ops.dissolve_degenerate(trial, dist=1e-9, edges=trial.edges[:])
        loose = [v for v in trial.verts if not v.link_faces]
        bmesh.ops.delete(trial, geom=loose, context="VERTS")
        after = state(trial)
        if len(trial.faces) and after[0] <= before[0] and after[1] <= before[1] \
                and after[2] <= before[2]:
            temporary = bpy.data.meshes.new("bquad_slivers")
            trial.to_mesh(temporary)
            bm.clear()
            bm.from_mesh(temporary)
            bpy.data.meshes.remove(temporary)
    except (ValueError, RuntimeError):
        pass
    finally:
        trial.free()


def _close_slits(bm):
    """Fill the tiny holes the engine leaves at some sharp corners.

    They are loops of three to six edges, each far shorter than a normal one,
    where a degenerate face was dropped. Real borders are longer than this.
    """
    edges = [e for e in bm.edges if e.is_boundary]
    if not edges or len(edges) == len(bm.edges):
        return
    typical = sum(e.calc_length() for e in bm.edges) / len(bm.edges)
    seen = set()
    for start in edges:
        if start in seen:
            continue
        loop, stack = [], [start]
        while stack and len(loop) <= 6:
            edge = stack.pop()
            if edge in seen:
                continue
            seen.add(edge)
            loop.append(edge)
            for vert in edge.verts:
                stack += [e for e in vert.link_edges if e.is_boundary and e not in seen]
        if stack or len(loop) > 6:
            continue
        if sum(e.calc_length() for e in loop) < 2.0 * typical:
            bmesh.ops.holes_fill(bm, edges=loop, sides=len(loop))


def build_mesh(path, source, name, own=None):
    """Create a Blender mesh from the worker's output, in object coordinates."""
    verts, faces = read_obj(path)
    bm = bmesh.new()
    try:
        made = [bm.verts.new(co) for co in verts]
        for face in faces:
            try:
                bm.faces.new([made[i] for i in face])
            except ValueError:
                pass  # repeated face or vertex
        if not source.symmetry.normals:  # a mirror plane leaves real borders
            _close_slits(bm)
        _merge_slivers(bm)
        # Still in working coordinates here, like source.tree.
        if own:
            _fit_own(bm, path, own)
        else:
            _fit(bm, source)
        source.folded = _unfold(bm, source)
        if source.borders:
            freeze.apply(bm, source.borders, source.tree)
            source.folded = _unfold(bm, source)
        if not source.symmetry.normals:  # the mirror seams must stay as they are
            _relax_skewed(bm, source)
        for vert in bm.verts:
            vert.co = vert.co / source.factor + source.center
        bm.normal_update()
        _copy_face_data(bm, source)
        source.symmetry.unfold(bm, source.closed)
        inverse = Matrix.Diagonal([1.0 / v for v in source.object_scale]).to_4x4()
        bmesh.ops.transform(bm, matrix=inverse, verts=bm.verts[:])
        bm.normal_update()
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh


def _fit_own(bm, path, surface):
    """Fit the quads of our own engine to the mesh it worked from."""
    points, faces = read_obj(surface)
    triangles = [(f[0], f[i], f[i + 1]) for f in faces
                 for i in range(1, len(f) - 1)]
    with np.load(path + ".lines.npz") as saved:
        lines = [saved[name] for name in saved.files]
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    quads = [[v.index for v in f.verts] for f in bm.faces]
    if not quads or any(len(q) != 4 for q in quads):
        return
    moved = fit.fit([v.co[:] for v in bm.verts], quads, points, triangles,
                    lines)
    for vert, co in zip(bm.verts, moved):
        vert.co = co


def _fit(bm, source):
    """Put every point exactly on the input surface.

    The side of the surface facing the same way is chosen, so that a point on a
    thin part does not jump through to the other side. Borders are left alone.
    """
    tree = source.exact or source.tree
    bm.normal_update()
    lengths = sorted(e.calc_length() for e in bm.edges)
    if not lengths:
        return
    reach = lengths[len(lengths) // 2]
    moves = []
    for vert in bm.verts:
        if vert.is_boundary:
            continue
        point, normal, _, distance = tree.find_nearest(vert.co)
        if point is None:
            continue
        if normal.dot(vert.normal) < 0.3 or distance > reach:
            facing = [hit for hit in tree.find_nearest_range(vert.co, reach)
                      if hit[1].dot(vert.normal) >= 0.3]
            if not facing:
                continue
            point = min(facing, key=lambda hit: hit[3])[0]
        moves.append((vert, point))
    for vert, point in moves:
        vert.co = point


def _sample_creases(bm, spacing=0.004):
    feature = bm.edges.layers.int["bquad_feature"]
    points = []
    for edge in bm.edges:
        if edge[feature]:
            a, b = (v.co for v in edge.verts)
            count = int((b - a).length / spacing) + 1
            points += [a.lerp(b, i / count) for i in range(count + 1)]
    tree = KDTree(len(points))
    for i, point in enumerate(points):
        tree.insert(point, i)
    tree.balance()
    return tree


def _folded_faces(bm, tree):
    """Faces pointing against the input surface underneath them."""
    bm.normal_update()
    folded = []
    for face in bm.faces:
        # The slivers Freeze Border stitches along a border have no reliable
        # normal, and nothing to fix by moving points that are held in place.
        if len(face.verts) == 3 and any(v.is_boundary for v in face.verts):
            continue
        normal = tree.find_nearest(face.calc_center_median())[1]
        if normal is not None and face.normal.dot(normal) < -0.5:
            folded.append(face)
    return folded


def _unfold(bm, source, passes=30):
    """Untangle quads QuadWild occasionally leaves folded over.

    Their points are relaxed towards their neighbours and put back on the input
    surface. Points on open borders or feature lines stay put where possible.
    Returns how many faces are still folded.
    """
    tree = source.exact or source.tree  # the real surface, if the input was softened
    folded = _folded_faces(bm, tree)
    for attempt in range(passes):
        if not folded:
            break
        verts = {v for f in folded for v in f.verts if not v.is_boundary}
        free = {v for v in verts
                if (source.creases.find(v.co)[2] or 1.0) > 0.004}
        # If holding the feature lines has not worked, let their points move.
        for vert in (free if free and attempt < passes // 2 else verts):
            around = [e.other_vert(vert).co for e in vert.link_edges]
            target = sum(around, Vector()) / len(around)
            point = tree.find_nearest(vert.co.lerp(target, 0.7))[0]
            if point is not None:
                vert.co = point
        folded = _folded_faces(bm, tree)
    return len(folded)


def _skewed_faces(bm, low=35.0, high=145.0):
    """Quads with a corner much sharper or flatter than a right angle."""
    cos_low, cos_high = math.cos(math.radians(low)), math.cos(math.radians(high))
    skewed = []
    for face in bm.faces:
        if len(face.verts) != 4:
            continue
        for corner in face.loops:
            a = corner.link_loop_prev.vert.co - corner.vert.co
            b = corner.link_loop_next.vert.co - corner.vert.co
            if a.length < 1e-12 or b.length < 1e-12:
                continue
            cosine = a.dot(b) / (a.length * b.length)
            if cosine > cos_low or cosine < cos_high:
                skewed.append(face)
                break
    return skewed


def _relax_skewed(bm, source, passes=8):
    """Even out the worst quads by relaxing their points along the surface.

    Only the points of badly skewed quads move, never border or feature
    points. A point whose move folds a quad over is put back.
    """
    tree = source.exact or source.tree
    for _ in range(passes):
        skewed = _skewed_faces(bm)
        if not skewed:
            return
        verts = {v for f in skewed for v in f.verts if not v.is_boundary
                 and (source.creases.find(v.co)[2] or 1.0) > 0.004}
        if not verts:
            return
        folded_before = set(_folded_faces(bm, tree))
        before = {v: v.co.copy() for v in verts}
        for vert in verts:
            around = [e.other_vert(vert).co for e in vert.link_edges]
            point = tree.find_nearest(
                vert.co.lerp(sum(around, Vector()) / len(around), 0.5))[0]
            if point is not None:
                vert.co = point
        for face in set(_folded_faces(bm, tree)) - folded_before:
            for vert in face.verts:
                if vert in before:
                    vert.co = before[vert]
        if len(_skewed_faces(bm)) >= len(skewed):
            for vert, position in before.items():
                vert.co = position
            return


def _copy_face_data(bm, source):
    """Give each new face the attributes of the nearest input face."""
    layer = None
    if source.face_sets is not None:
        layer = bm.faces.layers.int.new(FACE_SET)
    for face in bm.faces:
        # The tree is in working coordinates.
        point = (face.calc_center_median() - source.center) * source.factor
        index = source.tree.find_nearest(point)[2]
        if index is None:
            continue
        face.material_index = source.materials[index]
        face.smooth = source.smooth[index]
        if layer is not None:
            face[layer] = source.face_sets[index]
