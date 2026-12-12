"""
Self-collision handling (pure numpy).

The original implementation asked a BVH tree for the *nearest* face to each
vertex. A mesh vertex is always touching its own faces (distance 0), so the
nearest face was always an incident one, which was then skipped - no
collision could ever be detected.

Here every vertex is tested against every triangle it is NOT part of
(bounding-box culling first, exact point/triangle distance second). Contacts
push the vertex away and push the triangle back with the opposite force.
"""

import numpy as np


def closest_point_on_triangles(p, a, b, c):
    """
    Closest point on triangle (a, b, c) to p, vectorised (all inputs (k, 3)).
    Returns (q, bary) with q (k, 3) and barycentric weights bary (k, 3).
    """
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    k = len(p)
    bary = np.zeros((k, 3))

    # interior (default)
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-30, 1.0, denom)
    v_i = vb / denom
    w_i = vc / denom
    bary[:, 0] = 1.0 - v_i - w_i
    bary[:, 1] = v_i
    bary[:, 2] = w_i

    done = np.zeros(k, dtype=bool)

    def setb(mask, u, v, w):
        m = mask & ~done
        bary[m, 0] = u[m] if isinstance(u, np.ndarray) else u
        bary[m, 1] = v[m] if isinstance(v, np.ndarray) else v
        bary[m, 2] = w[m] if isinstance(w, np.ndarray) else w
        done[m] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        setb((d1 <= 0) & (d2 <= 0), 1.0, 0.0, 0.0)
        setb((d3 >= 0) & (d4 <= d3), 0.0, 1.0, 0.0)
        t = d1 / (d1 - d3)
        setb((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1.0 - t, t, 0.0)
        setb((d6 >= 0) & (d5 <= d6), 0.0, 0.0, 1.0)
        t = d2 / (d2 - d6)
        setb((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1.0 - t, 0.0, t)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        setb((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), 0.0, 1.0 - t, t)

    q = a * bary[:, 0:1] + b * bary[:, 1:2] + c * bary[:, 2:3]
    return q, bary


class SelfCollision:
    """Repulsion between vertices and the triangles they are not part of."""

    def __init__(self, triangles, n_vertices, threshold, strength, stiffness=100.0, block=256):
        self.tris = np.asarray(triangles, dtype=int).reshape(-1, 3)
        self.n = n_vertices
        self.threshold = float(threshold)
        self.k = float(strength) * stiffness
        self.block = block

        incident = np.zeros((n_vertices, len(self.tris)), dtype=bool)
        for col in range(3):
            incident[self.tris[:, col], np.arange(len(self.tris))] = True
        self.incident = incident

    @property
    def stiffness(self) -> float:
        return self.k

    def add_forces(self, P, F) -> int:
        """Accumulate contact forces into F. Returns the number of contacts."""
        if len(self.tris) == 0 or self.threshold <= 0 or self.k <= 0:
            return 0

        th = self.threshold
        A, B, C = P[self.tris[:, 0]], P[self.tris[:, 1]], P[self.tris[:, 2]]
        tmin = np.minimum(np.minimum(A, B), C) - th
        tmax = np.maximum(np.maximum(A, B), C) + th
        normals = np.cross(B - A, C - A)
        nl = np.linalg.norm(normals, axis=1)
        normals = normals / np.where(nl > 1e-14, nl, 1.0)[:, None]
        centers = (A + B + C) / 3.0

        contacts = 0
        for s in range(0, self.n, self.block):
            sl = slice(s, min(s + self.block, self.n))
            Pb = P[sl]
            near = np.all((Pb[:, None, :] >= tmin[None]) & (Pb[:, None, :] <= tmax[None]), axis=2)
            near &= ~self.incident[sl]
            vi, ti = np.nonzero(near)
            if len(vi) == 0:
                continue
            vi_g = vi + s

            p = P[vi_g]
            q, bary = closest_point_on_triangles(p, A[ti], B[ti], C[ti])
            diff = p - q
            d = np.linalg.norm(diff, axis=1)
            hit = d < th
            if not hit.any():
                continue

            vi_g, ti, diff, d, bary = vi_g[hit], ti[hit], diff[hit], d[hit], bary[hit]
            p = P[vi_g]

            # direction: away from the surface; if exactly on it use the face normal
            safe = d > 1e-12
            direction = np.where(
                safe[:, None],
                diff / np.where(safe, d, 1.0)[:, None],
                normals[ti] * np.where(
                    np.einsum("ij,ij->i", p - centers[ti], normals[ti]) >= 0, 1.0, -1.0
                )[:, None],
            )
            mag = self.k * (th - d)
            f = direction * mag[:, None]

            np.add.at(F, vi_g, f)
            tv = self.tris[ti]
            for col in range(3):
                np.add.at(F, tv[:, col], -f * bary[:, col : col + 1])
            contacts += len(vi_g)

        return contacts
