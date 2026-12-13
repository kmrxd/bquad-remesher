# SPDX-License-Identifier: GPL-3.0-or-later
"""Mirror and radial symmetry: remesh one piece, then build the rest from it.

Every cut is a plane through the object's origin; the piece kept is on the side
its normal points to. Copies are made by reflecting and rotating, so the two
sides of each seam always have matching points.
"""
import math

import bmesh
from mathutils import Matrix, Vector

AXES = "XYZ"
# Per point bit mask of the cut planes it lies on, kept while unfolding.
SEAM = "bquad_seam"


def _unit(index):
    normal = Vector((0.0, 0.0, 0.0))
    normal[index] = 1.0
    return normal


class Symmetry:
    """mirrors: axis indices to mirror across. radial: number of segments.

    Radial symmetry keeps half a segment, mirrors it to a whole one and rotates
    that around `axis`, so it expects each segment to be mirror-symmetric.
    Mirrors across the other two axes would contradict it and are ignored.
    """

    def __init__(self, mirrors=(), radial=1, axis=2):
        self.radial = max(int(radial), 1)
        self.axis = axis
        self.mirrors = tuple(mirrors)
        if self.radial > 1:
            self.mirrors = tuple(i for i in self.mirrors if i == axis)
        self.normals = [_unit(i) for i in self.mirrors]
        self.half_angle = math.pi / self.radial
        if self.radial > 1:
            self.u, self.v = (axis + 1) % 3, (axis + 2) % 3
            start = _unit(self.v)
            end = (_unit(self.u) * math.sin(self.half_angle)
                   - _unit(self.v) * math.cos(self.half_angle))
            self.fold = end  # the half segment is mirrored across this plane
            self.normals += [start, end]

    @property
    def copies(self):
        """How many times the remeshed piece appears in the result."""
        return (2 ** len(self.mirrors)) * (2 * self.radial if self.radial > 1 else 1)

    def fold_point(self, point):
        """The point of the kept piece that corresponds to `point`."""
        point = point.copy()
        for axis in self.mirrors:
            point[axis] = abs(point[axis])
        if self.radial > 1:
            u, v = point[self.u], point[self.v]
            radius = math.hypot(u, v)
            segment = 2 * self.half_angle
            angle = math.atan2(v, u) % segment
            angle = min(angle, segment - angle)
            point[self.u] = radius * math.cos(angle)
            point[self.v] = radius * math.sin(angle)
        return point

    def cut(self, bm):
        """Remove everything outside the piece. False if nothing is left."""
        for normal in self.normals:
            size = max((v.co.length for v in bm.verts), default=1.0)
            bmesh.ops.bisect_plane(
                bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=size * 1e-5,
                plane_co=(0, 0, 0), plane_no=normal,
                clear_inner=True, clear_outer=False)
            if not bm.faces:
                return False
        return True

    def describe(self):
        if self.radial > 1:
            return f"one radial segment around {AXES[self.axis]}"
        sides = " and ".join(AXES[i] for i in self.mirrors)
        return f"the positive {sides} side of the object origin"

    def unfold(self, bm, closed):
        """Build the whole mesh from the remeshed piece."""
        if not self.normals:
            return
        bm.verts.layers.int.new(SEAM)
        self._snap(bm, closed)
        if self.radial > 1:
            # self.normals ends with the segment's start and fold planes.
            start, fold = len(self.normals) - 2, len(self.normals) - 1
            sides = _seam(bm, start)
            images = dict(_reflect(bm, self.fold, fold))
            self._rotate_copies(bm, [(v, images[v]) for v in sides])
        for index, axis in enumerate(self.mirrors):
            _reflect(bm, _unit(axis), index)
        bm.verts.layers.int.remove(bm.verts.layers.int[SEAM])

    def _snap(self, bm, closed):
        """Put the cut borders exactly on their planes.

        QuadWild lets them drift. If the input was closed every border comes
        from a cut; otherwise only points within one edge length move, to leave
        the model's own holes alone.
        """
        border = [e for e in bm.edges if e.is_boundary]
        if not border:
            return
        length = sum(e.calc_length() for e in bm.edges) / len(bm.edges)
        reach = length * (4.0 if closed else 1.0)
        # Decide per edge, not per point: an edge belonging to a plane is close
        # to it *and* runs along it. Direction matters where planes meet, as an
        # edge there is close to both. A corner point gets two planes from its
        # two border edges.
        planes = {}
        for edge in border:
            first, second = (v.co for v in edge.verts)
            middle, along = (first + second) / 2, (second - first).normalized()
            cost = [abs(middle.dot(n)) / length + abs(along.dot(n))
                    for n in self.normals]
            best = cost.index(min(cost))
            if abs(middle.dot(self.normals[best])) <= reach:
                for vert in edge.verts:
                    planes.setdefault(vert, set()).add(best)
        # One point per corner. An edge between two points that would both
        # land on the same corner gets no length, and every copy of the piece
        # would share it: keep the nearer point there, leave the other on the
        # plane of its other edge.
        for edge in border:
            first, second = edge.verts
            shared = planes.get(first, set())
            if len(shared) < 2 or planes.get(second) != shared:
                continue
            # Only a point with two border edges can be moved off: a point
            # where several parts of the border touch has to stay the corner.
            plain = [v for v in (first, second)
                     if sum(e.is_boundary for e in v.link_edges) == 2]
            if not plain:
                continue
            far = max(plain, key=lambda v: sum(
                abs(v.co.dot(self.normals[i])) for i in shared))
            rest = next(e for e in far.link_edges
                        if e.is_boundary and e is not edge)
            keep = planes.get(rest.other_vert(far), set()) & shared
            if keep:
                planes[far] = {min(keep)}

        layer = bm.verts.layers.int[SEAM]
        for vert, own in planes.items():
            vert[layer] = sum(1 << index for index in own)
            # Remove the parts along an orthonormal basis of the normals, which
            # lands on the planes' intersection when there are several.
            basis = []
            for index in sorted(own):
                direction = self.normals[index].copy()
                for other in basis:
                    direction -= other * direction.dot(other)
                if direction.length > 1e-6:
                    basis.append(direction.normalized())
            for direction in basis:
                vert.co -= direction * vert.co.dot(direction)

        # QuadWild can leave slivers along a curved border. Snapped, they lie
        # flat in the plane and would be doubled, so remove them.
        flat = [f for f in bm.faces
                if any(all(v[layer] & (1 << i) for v in f.verts)
                       for i in range(len(self.normals)))]
        bmesh.ops.delete(bm, geom=flat, context="FACES")

    def _rotate_copies(self, bm, pairs):
        """pairs: (point on the first side of the segment, its mirror image)."""
        verts = bm.verts[:]
        segment = verts + bm.edges[:] + bm.faces[:]
        copies = [{v: v for v in verts}]
        for step in range(1, self.radial):
            made = bmesh.ops.duplicate(bm, geom=segment)
            turn = Matrix.Rotation(2 * self.half_angle * step, 3, AXES[self.axis])
            mapping = {v: made["vert_map"][v] for v in verts}
            for vert in mapping.values():
                vert.co = turn @ vert.co
            copies.append(mapping)
        # Each segment's first side meets the previous segment's mirrored side.
        _weld(bm, [(copies[k][first], copies[k - 1][second])
                   for k in range(self.radial) for first, second in pairs])


def _weld(bm, pairs):
    """Join exactly the given pairs of points.

    Welding by distance would also fuse different points that QuadWild happens
    to leave on the same spot, which makes the mesh non-manifold.
    """
    parent = {}

    def root(v):
        while v in parent:
            v = parent[v]
        return v

    for first, second in pairs:
        a, b = root(first), root(second)
        if a != b:
            parent[a] = b
    if parent:
        bmesh.ops.weld_verts(bm, targetmap={v: root(v) for v in parent})
    bm.normal_update()


def _seam(bm, index):
    """Border points lying on cut plane `index`."""
    layer = bm.verts.layers.int[SEAM]
    return [v for v in bm.verts if v.is_boundary and v[layer] & (1 << index)]


def _reflect(bm, normal, index):
    """Add the mirror image and weld it along the plane.

    Returns (original, image) for every point, keeping only those still alive.
    """
    verts = bm.verts[:]
    seam = _seam(bm, index)
    copy = bmesh.ops.duplicate(bm, geom=verts + bm.edges[:] + bm.faces[:])
    images = {v: copy["vert_map"][v] for v in verts}
    for image in images.values():
        image.co -= normal * (2 * image.co.dot(normal))
    bmesh.ops.reverse_faces(
        bm, faces=[g for g in copy["geom"] if isinstance(g, bmesh.types.BMFace)])
    _weld(bm, [(images[v], v) for v in seam])
    on_seam = set(seam)
    return [(v, v if v in on_seam else images[v]) for v in verts]
