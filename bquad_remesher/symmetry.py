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
        self._snap(bm, closed)
        if self.radial > 1:
            _reflect(bm, self.fold)
            self._rotate_copies(bm)
        for axis in self.mirrors:
            _reflect(bm, _unit(axis))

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
        for vert, own in planes.items():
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
                if any(all(abs(v.co.dot(n)) < 1e-6 for v in f.verts)
                       for n in self.normals)]
        bmesh.ops.delete(bm, geom=flat, context="FACES")

    def _rotate_copies(self, bm):
        segment = bm.verts[:] + bm.edges[:] + bm.faces[:]
        for step in range(1, self.radial):
            copy = bmesh.ops.duplicate(bm, geom=segment)
            turn = Matrix.Rotation(2 * self.half_angle * step, 3, AXES[self.axis])
            for item in copy["geom"]:
                if isinstance(item, bmesh.types.BMVert):
                    item.co = turn @ item.co
        _weld(bm, [v for v in bm.verts if v.is_boundary])


def _weld(bm, verts):
    size = max((v.co.length for v in bm.verts), default=1.0)
    bmesh.ops.remove_doubles(bm, verts=verts, dist=size * 1e-5)
    bm.normal_update()


def _reflect(bm, normal):
    """Add the mirror image of the mesh and weld it along the plane."""
    seam = [v for v in bm.verts if abs(v.co.dot(normal)) < 1e-6]
    copy = bmesh.ops.duplicate(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:])
    new_verts = [g for g in copy["geom"] if isinstance(g, bmesh.types.BMVert)]
    new_faces = [g for g in copy["geom"] if isinstance(g, bmesh.types.BMFace)]
    for vert in new_verts:
        vert.co -= normal * (2 * vert.co.dot(normal))
    bmesh.ops.reverse_faces(bm, faces=new_faces)
    seam += [v for v in new_verts if abs(v.co.dot(normal)) < 1e-6]
    _weld(bm, seam)
