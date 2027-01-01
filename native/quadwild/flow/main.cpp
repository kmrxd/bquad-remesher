// SPDX-License-Identifier: GPL-3.0-or-later
// All-quad mesh from a closed triangle mesh and a cross field: mixed-integer
// parametrisation (MIQ), quad extraction (libQEx), then a relaxation that
// keeps the vertices on the input surface.
#include <igl/AABB.h>
#include <igl/copyleft/comiso/miq.h>
#include <igl/per_face_normals.h>
#include <igl/per_vertex_normals.h>
#include <igl/qslim.h>
#include <igl/readOBJ.h>
#include <qex.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Sets out[i] to how enclosed vertex i is, from 0 (open) towards 1: the share
// of rays over its hemisphere that hit the surface again within `reach`,
// nearer hits counting more.
EXPORT int flow_occlusion(const double *points, int point_count,
                          const int *faces, int face_count, double reach,
                          int rays, double *out)
{
    if (!(reach > 0) || rays < 1)
        return -1;
    using Rows = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    using Indices = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;
    const Eigen::MatrixXd V = Eigen::Map<const Rows>(points, point_count, 3);
    const Eigen::MatrixXi F = Eigen::Map<const Indices>(faces, face_count, 3);
    Eigen::MatrixXd N;
    igl::per_vertex_normals(V, F, N);
    igl::AABB<Eigen::MatrixXd, 3> tree;
    tree.init(V, F);
    for (int v = 0; v < point_count; ++v) {
        const Eigen::Vector3d n = N.row(v).transpose();
        const Eigen::Vector3d t = n.unitOrthogonal(), b = n.cross(t);
        const Eigen::RowVector3d origin = V.row(v) + 0.01 * reach * n.transpose();
        double hit = 0;
        for (int i = 0; i < rays; ++i) {
            // cosine-weighted directions on a spiral
            const double s = (i + 0.5) / rays;
            const double r = std::sqrt(s), a = (i + 0.5) * 2.399963;
            const Eigen::RowVector3d direction =
                (t * (r * std::cos(a)) + b * (r * std::sin(a))
                 + n * std::sqrt(1 - s)).transpose();
            igl::Hit found;
            if (tree.intersect_ray(V, F, origin, direction, found)
                && found.t < reach)
                hit += 1 - (found.t / reach) * (found.t / reach);
        }
        out[v] = hit / rays;
    }
    return 0;
}

// Evens out the triangles of a closed mesh: edges are flipped towards Delaunay
// where the surface is nearly flat, and vertices slide along the surface.
static void even_out(Eigen::MatrixXd &V, Eigen::MatrixXi &F,
                     const Eigen::MatrixXd &surface_points,
                     const Eigen::MatrixXi &surface_faces)
{
    igl::AABB<Eigen::MatrixXd, 3> tree;
    tree.init(surface_points, surface_faces);
    auto point = [&](int i) { return Eigen::Vector3d(V.row(i).transpose()); };
    auto normal = [&](int a, int b, int c) {
        return Eigen::Vector3d((point(b) - point(a)).cross(point(c) - point(a)));
    };
    auto angle = [&](int at, int a, int b) {
        const Eigen::Vector3d u = point(a) - point(at), v = point(b) - point(at);
        return std::atan2(u.cross(v).norm(), u.dot(v));
    };
    for (int round = 0; round < 5; ++round) {
        // half-edges, so that each edge knows its two faces
        std::map<std::pair<int, int>, std::pair<int, int>> half;
        for (int f = 0; f < F.rows(); ++f)
            for (int k = 0; k < 3; ++k)
                half[{F(f, k), F(f, (k + 1) % 3)}] = {f, k};
        std::vector<char> done(F.rows(), 0);
        for (int f = 0; f < F.rows(); ++f)
            for (int k = 0; k < 3 && !done[f]; ++k) {
                const int a = F(f, k), b = F(f, (k + 1) % 3);
                const int c = F(f, (k + 2) % 3);
                const auto other = half.find({b, a});
                if (other == half.end() || done[other->second.first])
                    continue;
                const int g = other->second.first;
                const int d = F(g, (other->second.second + 2) % 3);
                if (c == d || half.count({c, d}) || half.count({d, c})
                    || angle(c, a, b) + angle(d, a, b) <= EIGEN_PI + 1e-3)
                    continue;
                const Eigen::Vector3d old = (normal(a, b, c).normalized()
                                             + normal(b, a, d).normalized());
                const Eigen::Vector3d p = normal(a, d, c), q = normal(d, b, c);
                // only where the faces are, and stay, nearly in one plane
                if (old.norm() < 1.9 || p.normalized().dot(old.normalized()) < 0.9
                    || q.normalized().dot(old.normalized()) < 0.9)
                    continue;
                F.row(f) = Eigen::RowVector3i(a, d, c);
                F.row(g) = Eigen::RowVector3i(d, b, c);
                half[{c, d}] = {g, 0};
                half[{d, c}] = {f, 0};
                done[f] = done[g] = 1;
            }
        Eigen::MatrixXd N, sum = Eigen::MatrixXd::Zero(V.rows(), 3);
        Eigen::VectorXd weight = Eigen::VectorXd::Zero(V.rows());
        igl::per_vertex_normals(V, F, N);
        for (int f = 0; f < F.rows(); ++f)
            for (int k = 0; k < 3; ++k) {
                sum.row(F(f, k)) += V.row(F(f, (k + 1) % 3));
                weight(F(f, k)) += 1;
            }
        Eigen::MatrixXd moved = V;
        for (int i = 0; i < V.rows(); ++i)
            if (weight(i) > 0) {
                Eigen::RowVector3d step = sum.row(i) / weight(i) - V.row(i);
                const Eigen::RowVector3d n = N.row(i);
                step -= step.dot(n) * n;
                moved.row(i) += 0.6 * step;
            }
        Eigen::VectorXd distance;
        Eigen::VectorXi nearest;
        Eigen::MatrixXd closest;
        tree.squared_distance(surface_points, surface_faces, moved, distance,
                              nearest, closest);
        V = closest;
    }
}

// Writes a copy of the closed triangle mesh reduced to about `target` faces,
// keeping its shape. Returns the number of faces, or a negative number.
EXPORT int flow_reduce(const double *points, int point_count, const int *faces,
                       int face_count, int target, const char *out_path)
{
    using Rows = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    using Indices = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;
    const Eigen::MatrixXd V = Eigen::Map<const Rows>(points, point_count, 3);
    const Eigen::MatrixXi F = Eigen::Map<const Indices>(faces, face_count, 3);
    Eigen::MatrixXd U;
    Eigen::MatrixXi G;
    Eigen::VectorXi J, I;
    igl::qslim(V, F, target, U, G, J, I);
    even_out(U, G, V, F);
    std::ofstream out(out_path);
    out.precision(10);
    for (int i = 0; i < U.rows(); ++i)
        out << "v " << U(i, 0) << " " << U(i, 1) << " " << U(i, 2) << "\n";
    for (int f = 0; f < G.rows(); ++f)
        out << "f " << G(f, 0) + 1 << " " << G(f, 1) + 1 << " " << G(f, 2) + 1
            << "\n";
    out.close();
    return out ? (int)G.rows() : -1;
}

// The field file holds one direction per face; its length is the wanted
// density there (1 = the given quad edge, 2 = half of it). A file of the same
// name plus ".rim" may list mesh edges, as "face edge hold" rows, that must
// become grid lines; with hold set, the points stay on the edge to the end.
// Returns the number of quads, or a negative number on failure.
// A marked line laid on mesh edges can zigzag. Each of its edges gets the
// direction of the line around it, so that all of them fix the same coordinate.
static void follow_lines(const Eigen::MatrixXd &V,
                         const std::vector<std::array<int, 2>> &rim,
                         const std::vector<int> &jagged,
                         std::vector<std::vector<int>> &hard)
{
    const int reach = 4;
    std::map<int, std::vector<int>> at;
    for (int i : jagged)
        for (int v : rim[i])
            at[v].push_back(i);
    for (int i : jagged) {
        const Eigen::RowVector3d own = V.row(rim[i][1]) - V.row(rim[i][0]);
        Eigen::RowVector3d along = own;
        for (int side = 0; side < 2; ++side) {
            int edge = i, vertex = rim[i][side];
            const double way = side ? 1.0 : -1.0;
            for (int step = 0; step < reach; ++step) {
                const std::vector<int> &joined = at[vertex];
                if (joined.size() != 2)
                    break;
                const int next = joined[0] == edge ? joined[1] : joined[0];
                const int far = rim[next][0] == vertex ? rim[next][1] : rim[next][0];
                const Eigen::RowVector3d d = way * (V.row(far) - V.row(vertex));
                // a real corner ends the line; a zigzag turns less than this
                if (d.normalized().dot(along.normalized()) < 0.35)
                    break;
                along += d;
                edge = next;
                vertex = far;
            }
        }
        const Eigen::RowVector3d unit = along.normalized() * 1e6;
        for (int k = 0; k < 3; ++k)
            hard[i].push_back((int)unit[k]);
    }
}

EXPORT int flow_quads(const char *mesh_path, const char *field_path, double edge,
                      int relax_rounds, const char *out_path)
{
    Eigen::MatrixXd V, N, UV;
    Eigen::MatrixXi F, FUV;
    if (!(edge > 0) || !igl::readOBJ(mesh_path, V, F))
        return -1;
    std::ifstream in(field_path);
    int n = 0, symmetry = 0;
    in >> n >> symmetry;
    if (n != F.rows())
        return -2;
    igl::per_face_normals(V, F, N);
    Eigen::MatrixXd P1(n, 3), P2(n, 3);
    for (int i = 0; i < n; ++i) {
        Eigen::Vector3d d, normal = N.row(i).transpose();
        in >> d[0] >> d[1] >> d[2];
        const double density = d.norm();
        d = (d - normal * normal.dot(d)).normalized() * density;
        P1.row(i) = d.transpose();
        P2.row(i) = normal.cross(d).transpose();
    }
    if (!in)
        return -2;
    std::vector<std::vector<int>> hard;
    std::vector<std::array<int, 2>> rim, held;
    std::vector<int> jagged;
    {
        std::ifstream marks(std::string(field_path) + ".rim");
        int f, e, hold;
        while (marks >> f >> e >> hold) {
            if (f < 0 || f >= n || e < 0 || e > 2)
                return -2;
            hard.push_back({f, e});
            rim.push_back({F(f, e), F(f, (e + 1) % 3)});
            if (hold & 2)
                jagged.push_back((int)hard.size() - 1);
            if (hold & 1)
                held.push_back(rim.back());
        }
    }
    follow_lines(V, rim, jagged, hard);
    const double diagonal = (V.colwise().maxCoeff() - V.colwise().minCoeff()).norm();
    igl::copyleft::comiso::miq(V, F, P1, P2, UV, FUV, diagonal / edge,
                               5.0, false, hard.empty() ? 2 : 5, 5, true, true,
                               std::vector<int>(), hard);

    // Faces folded over in the parametrisation leave holes in the quads; the
    // caller reads which ones they are.
    std::ofstream folded(std::string(field_path) + ".folded");
    for (int f = 0; f < n; ++f) {
        const Eigen::RowVector2d a = UV.row(FUV(f, 1)) - UV.row(FUV(f, 0));
        const Eigen::RowVector2d b = UV.row(FUV(f, 2)) - UV.row(FUV(f, 0));
        if (a.x() * b.y() - a.y() * b.x() <= 0)
            folded << f << "\n";
    }
    folded.close();

    std::vector<qex_Point3> points(V.rows());
    std::vector<qex_Tri> triangles(n);
    std::vector<qex_UVTri> uvs(n);
    for (int i = 0; i < V.rows(); ++i)
        for (int k = 0; k < 3; ++k)
            points[i].x[k] = V(i, k);
    for (int f = 0; f < n; ++f)
        for (int k = 0; k < 3; ++k) {
            triangles[f].indices[k] = F(f, k);
            uvs[f].uvs[k].x[0] = UV(FUV(f, k), 0);
            uvs[f].uvs[k].x[1] = UV(FUV(f, k), 1);
        }
    qex_TriMesh input = {(unsigned)V.rows(), (unsigned)n, points.data(),
                         triangles.data(), uvs.data()};
    qex_QuadMesh result;
    qex_extractQuadMesh(&input, nullptr, &result);

    const int vertices = (int)result.vertex_count;
    std::vector<std::array<int, 4>> quads;
    for (unsigned i = 0; i < result.quad_count; ++i) {
        std::array<int, 4> q;
        for (int k = 0; k < 4; ++k) {
            q[k] = (int)result.quads[i].indices[k];
            if (q[k] < 0 || q[k] >= vertices)
                return -3;
        }
        quads.push_back(q);
    }
    if (quads.empty())
        return -3;
    Eigen::MatrixXd Q(vertices, 3);
    for (int i = 0; i < vertices; ++i)
        for (int k = 0; k < 3; ++k)
            Q(i, k) = result.vertices[i].x[k];

    // Neighbours plus a little of the diagonals favours square cells.
    std::set<std::pair<int, int>> edges;
    for (const auto &q : quads)
        for (int k = 0; k < 4; ++k)
            edges.insert(std::minmax(q[k], q[(k + 1) % 4]));
    igl::AABB<Eigen::MatrixXd, 3> tree;
    tree.init(V, F);
    // Result vertices lying on a marked edge stay on the marked line.
    auto to_rim = [&](const Eigen::RowVector3d &p, double &best) {
        Eigen::RowVector3d found = p;
        best = 1e300;
        for (const auto &r : rim) {
            const Eigen::RowVector3d a = V.row(r[0]), d = V.row(r[1]) - a;
            const double t = std::max(0.0, std::min(1.0,
                (p - a).dot(d) / std::max(d.squaredNorm(), 1e-30)));
            const double distance = (a + t * d - p).norm();
            if (distance < best) {
                best = distance;
                found = a + t * d;
            }
        }
        return found;
    };
    std::vector<char> on_rim(vertices, 0);
    for (int i = 0; i < vertices; ++i) {
        double distance;
        to_rim(Q.row(i), distance);
        on_rim[i] = distance < 0.02 * edge;
    }
    // With marked lines, half as many rounds again let the points leave them,
    // which evens out the quads that were squeezed against a line.
    const int rounds = relax_rounds + (rim.empty() ? 0 : relax_rounds / 2);
    for (int round = 0; round < rounds; ++round) {
        if (round == relax_rounds) {
            // only the marked lines that have to stay sharp keep their points
            rim = held;
            for (int i = 0; i < vertices; ++i)
                if (on_rim[i]) {
                    double distance;
                    to_rim(Q.row(i), distance);
                    on_rim[i] = distance < 0.02 * edge;
                }
        }
        Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(vertices, 3);
        Eigen::VectorXd weight = Eigen::VectorXd::Zero(vertices);
        auto add = [&](int a, int b, double w) {
            sum.row(a) += w * Q.row(b);
            sum.row(b) += w * Q.row(a);
            weight(a) += w;
            weight(b) += w;
        };
        for (const auto &e : edges) {
            // a vertex on a marked line is averaged along the line only
            const bool a = on_rim[e.first], b = on_rim[e.second];
            if (a == b) {
                add(e.first, e.second, 1.0);
                continue;
            }
            const int moving = a ? e.second : e.first;
            sum.row(moving) += Q.row(a ? e.first : e.second);
            weight(moving) += 1.0;
        }
        for (const auto &q : quads)
            for (int k = 0; k < 2; ++k)
                if (!on_rim[q[k]] && !on_rim[q[k + 2]])
                    add(q[k], q[k + 2], 0.25);
        // The last point of an open line stays where it is: it has a neighbour
        // on one side only, and the line would shrink towards it.
        std::vector<int> along(vertices, 0);
        for (const auto &e : edges)
            if (on_rim[e.first] && on_rim[e.second]) {
                ++along[e.first];
                ++along[e.second];
            }
        for (int i = 0; i < vertices; ++i)
            if (on_rim[i] && along[i] < 2)
                weight(i) = 0;
        Eigen::MatrixXd moved = Q;
        for (int i = 0; i < vertices; ++i)
            if (weight(i) > 0)
                moved.row(i) += 0.6 * (sum.row(i) / weight(i) - Q.row(i));
        Eigen::VectorXd distance;
        Eigen::VectorXi nearest;
        Eigen::MatrixXd closest;
        tree.squared_distance(V, F, moved, distance, nearest, closest);
        for (int i = 0; i < vertices; ++i)
            if (on_rim[i]) {
                double d;
                closest.row(i) = to_rim(closest.row(i), d);
            }
        Q = closest;
    }

    std::ofstream out(out_path);
    out.precision(10);
    for (int i = 0; i < vertices; ++i)
        out << "v " << Q(i, 0) << " " << Q(i, 1) << " " << Q(i, 2) << "\n";
    for (const auto &q : quads)
        out << "f " << q[0] + 1 << " " << q[1] + 1 << " " << q[2] + 1 << " "
            << q[3] + 1 << "\n";
    out.close();
    return out ? (int)quads.size() : -4;
}
