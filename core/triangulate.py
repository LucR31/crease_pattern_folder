# SPDX-License-Identifier: GPL-3.0-or-later
"""
Polygon triangulation for the solver (pure numpy).

The solver treats every face as a rigid set of triangles, so n-gons are split
into triangles internally. The *Blender mesh is never modified*; the extra
diagonals only exist inside the solver, where they act as "flat" hinges.
"""

import numpy as np

from .edge_utils import polygon_normal


def _basis(normal):
    """Two unit vectors spanning the plane orthogonal to `normal`."""
    n = normal / np.linalg.norm(normal)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def _tri_quality(a, b, c):
    """1.0 for an equilateral triangle, -> 0 for slivers (scale invariant)."""
    area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    s = (
        (b[0] - a[0]) ** 2
        + (b[1] - a[1]) ** 2
        + (c[0] - b[0]) ** 2
        + (c[1] - b[1]) ** 2
        + (a[0] - c[0]) ** 2
        + (a[1] - c[1]) ** 2
    )
    return 0.0 if s == 0 else 2.0 * np.sqrt(3.0) * abs(area2) / s


def _inside_closed(p, a, b, c, tol=1e-12):
    """True if p lies inside or on the boundary of CCW triangle abc."""

    def side(p0, p1, q):
        return (p1[0] - p0[0]) * (q[1] - p0[1]) - (p1[1] - p0[1]) * (q[0] - p0[0])

    return side(a, b, p) >= -tol and side(b, c, p) >= -tol and side(c, a, p) >= -tol


def triangulate_polygon(coords, normal=None):
    """
    Triangulate a simple planar polygon by ear clipping.

    Parameters
    ----------
    coords : (k, 3) polygon vertices in order
    normal : optional reference normal. Triangles are returned counter-clockwise
             with respect to it (the polygon order is flipped if necessary).

    Returns
    -------
    list of (a, b, c) *local* indices into `coords`, counter-clockwise w.r.t.
    `normal`. Zero-area triangles are never returned.
    """
    coords = np.asarray(coords, dtype=float)
    k = len(coords)
    if k < 3:
        return []

    poly_n = polygon_normal(coords)
    if np.linalg.norm(poly_n) < 1e-14:
        return []  # collapsed polygon
    if normal is None:
        normal = poly_n
    flip = np.dot(poly_n, normal) < 0

    u, v = _basis(normal)
    pts = np.stack([coords @ u, coords @ v], axis=1)

    order = list(range(k))
    if flip:
        order.reverse()
    # In the (u, v) frame `normal` points towards +w, so CCW there == CCW about normal.

    if len(order) == 3:
        a, b, c = order
        return [(a, b, c)]

    tris = []
    guard = 0
    while len(order) > 3 and guard < 10 * k:
        guard += 1
        m = len(order)
        best = None
        best_q = -1.0
        for p in range(m):
            ia, ib, ic = order[p - 1], order[p], order[(p + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross <= 1e-14:  # reflex or collinear -> not an ear
                continue
            blocked = False
            for q in order:
                if q in (ia, ib, ic):
                    continue
                if _inside_closed(pts[q], a, b, c):
                    blocked = True
                    break
            if blocked:
                continue
            quality = _tri_quality(a, b, c)
            if quality > best_q:
                best_q, best = quality, p
        if best is None:
            # Numerically awkward polygon: fall back to clipping the most convex corner.
            crosses = []
            for p in range(m):
                ia, ib, ic = order[p - 1], order[p], order[(p + 1) % m]
                a, b, c = pts[ia], pts[ib], pts[ic]
                crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
            best = int(np.argmax(crosses))
        ia, ib, ic = order[best - 1], order[best], order[(best + 1) % m]
        tris.append((ia, ib, ic))
        order.pop(best)

    if len(order) == 3:
        tris.append(tuple(order))

    # Drop numerically degenerate triangles.
    good = []
    for a, b, c in tris:
        pa, pb, pc = pts[a], pts[b], pts[c]
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area2) > 1e-14:
            good.append((a, b, c))
    return good
