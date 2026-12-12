"""
FoldModel - everything the solvers need, built from plain arrays.

    model = FoldModel(rest_positions, faces, creases)

rest_positions : (n, 3) flat sheet coordinates
faces          : list of vertex-index lists (any polygon size)
creases        : {(a, b): signed_angle_radians}   valley > 0, mountain < 0

The model works in a *normalised* space (sheet centred, longest side = 1) so
solver tuning is independent of the object's size. Use `to_solver` /
`to_world` to convert.
"""

import numpy as np

from .constraints import CreaseConstraint, EdgeLengthConstraint
from .edge_utils import hinge_angles_and_gradients, polygon_normal
from .triangulate import triangulate_polygon

# Stiffness values (normalised units). Edges are made much stiffer than creases so a
# pattern with inconsistent angles bends the paper instead of stretching it.
AXIAL_STIFFNESS = 200.0
CREASE_STIFFNESS = 0.7
FACET_STIFFNESS = 0.2


def _key(a, b):
    return (a, b) if a < b else (b, a)


class FoldModel:
    def __init__(
        self,
        rest,
        faces,
        creases,
        axial_stiffness: float = AXIAL_STIFFNESS,
        crease_stiffness: float = CREASE_STIFFNESS,
        facet_stiffness: float = FACET_STIFFNESS,
    ):
        rest = np.asarray(rest, dtype=float).reshape(-1, 3)
        self.n = len(rest)

        # ---- normalise ----------------------------------------------------
        lo, hi = rest.min(axis=0), rest.max(axis=0)
        self.center = (lo + hi) / 2.0
        extent = float(np.max(hi - lo))
        self.scale = extent if extent > 0 else 1.0
        self.rest = (rest - self.center) / self.scale

        # ---- sheet normal (the "front" side of the paper) --------------------
        total = np.zeros(3)
        for f in faces:
            if len(f) >= 3:
                total += polygon_normal(self.rest[list(f)])
        if np.linalg.norm(total) < 1e-12:
            total = np.array([0.0, 0.0, 1.0])
        self.normal = total / np.linalg.norm(total)

        # ---- triangulate ------------------------------------------------------
        tris = []
        for f in faces:
            f = list(f)
            if len(f) < 3:
                continue
            for a, b, c in triangulate_polygon(self.rest[f], self.normal):
                tris.append((f[a], f[b], f[c]))
        self.triangles = np.asarray(tris, dtype=int).reshape(-1, 3)

        # ---- anchor: the triangle nearest the centre stays put (no free spinning) ----
        if len(self.triangles):
            centroids = self.rest[self.triangles].mean(axis=1)
            self.anchor = int(
                np.argmin(np.linalg.norm(centroids - self.rest.mean(axis=0), axis=1))
            )
        else:
            self.anchor = 0

        # ---- edges ----------------------------------------------------------------
        edge_set = {}
        for a, b, c in self.triangles:
            for u, v in ((a, b), (b, c), (c, a)):
                edge_set.setdefault(_key(int(u), int(v)), len(edge_set))
        self.edges = np.array(sorted(edge_set, key=edge_set.get), dtype=int).reshape(
            -1, 2
        )
        edge_len = np.linalg.norm(
            self.rest[self.edges[:, 1]] - self.rest[self.edges[:, 0]], axis=1
        )
        keep = edge_len > 1e-12
        self.edges = self.edges[keep]
        self.rest_lengths = edge_len[keep]

        # ---- hinges -------------------------------------------------------------------
        directed = {}
        for a, b, c in self.triangles:
            a, b, c = int(a), int(b), int(c)
            directed.setdefault((a, b), []).append(c)
            directed.setdefault((b, c), []).append(a)
            directed.setdefault((c, a), []).append(b)

        hinges, targets, is_crease = [], [], []
        creases = {_key(int(a), int(b)): float(t) for (a, b), t in creases.items()}
        self.ignored_creases = []
        used_creases = set()

        for (i, j), left in directed.items():
            if i > j:
                continue
            right = directed.get((j, i))
            if not right or len(left) != 1 or len(right) != 1:
                continue  # boundary or non-manifold edge: no hinge
            hinges.append((i, j, left[0], right[0]))
            key = (i, j)
            if key in creases:
                targets.append(creases[key])
                is_crease.append(True)
                used_creases.add(key)
            else:
                targets.append(0.0)
                is_crease.append(False)

        self.ignored_creases = [k for k in creases if k not in used_creases]

        hinges = np.asarray(hinges, dtype=int).reshape(-1, 4)
        targets = np.asarray(targets, dtype=float)
        is_crease = np.asarray(is_crease, dtype=bool)

        hinge_len = (
            np.linalg.norm(self.rest[hinges[:, 1]] - self.rest[hinges[:, 0]], axis=1)
            if len(hinges)
            else np.zeros(0)
        )
        hinge_k = np.where(is_crease, crease_stiffness, facet_stiffness) * hinge_len

        # ---- constraints ------------------------------------------------------------------
        self.edge_constraint = EdgeLengthConstraint(
            self.edges, self.rest_lengths, stiffness=axial_stiffness
        )
        self.crease_constraint = CreaseConstraint(hinges, targets, is_crease, hinge_k)
        self.constraints = [self.crease_constraint, self.edge_constraint]

        self.axial_stiffness = axial_stiffness
        self.hinges = hinges
        self.fraction = 1.0

    # ------------------------------------------------------------------ conversion

    def to_solver(self, coords) -> np.ndarray:
        return (
            np.asarray(coords, dtype=float).reshape(-1, 3) - self.center
        ) / self.scale

    def to_world(self, P) -> np.ndarray:
        return P * self.scale + self.center

    def align_to_anchor(self, P) -> None:
        """
        Rigidly move the whole shape (in place) so the anchor triangle is back at
        its rest position. The sheet has no supports, so without this the folded
        result can end up in any orientation and animations would tumble.
        """
        if not len(self.triangles):
            return
        idx = self.triangles[self.anchor]
        A, B = P[idx], self.rest[idx]
        ca, cb = A.mean(axis=0), B.mean(axis=0)
        # an exact 3-point fit: build orthonormal frames of both triangles
        def frame(T):
            e1 = T[1] - T[0]
            e1 = e1 / np.linalg.norm(e1)
            n = np.cross(e1, T[2] - T[0])
            n = n / np.linalg.norm(n)
            return np.stack([e1, np.cross(n, e1), n], axis=1)

        R = frame(B) @ frame(A).T
        P[:] = (P - ca) @ R.T + cb

    # ------------------------------------------------------------------ state

    @property
    def n_creases(self) -> int:
        return int(self.crease_constraint.is_crease.sum())

    @property
    def max_target(self) -> float:
        """Largest absolute full-fold angle among real creases (radians)."""
        t = self.crease_constraint.target_full[self.crease_constraint.is_crease]
        return float(np.max(np.abs(t))) if len(t) else 0.0

    def set_fraction(self, t: float) -> None:
        self.fraction = float(t)
        self.crease_constraint.set_fraction(t)

    def reset_tracking(self, P) -> None:
        self.crease_constraint.reset_tracking(P)

    # ------------------------------------------------------------------ physics

    def energy(self, P) -> float:
        return sum(c.energy(P) for c in self.constraints)

    def forces(self, P) -> np.ndarray:
        F = np.zeros_like(P)
        for c in self.constraints:
            c.add_forces(P, F)
        return F

    edge_passes = 4  # edge-length projections per sweep (more = stiffer, less stretch)

    def project(self, P) -> None:
        self.crease_constraint.project(P)
        for _ in range(self.edge_passes):
            self.edge_constraint.project(P)

    def residuals(self, P):
        """(max edge strain, max crease angle error [rad])"""
        return (
            self.edge_constraint.residual(P),
            self.crease_constraint.crease_residual(P),
        )

    def stiffness_bound(self) -> float:
        """Upper bound for the largest per-vertex stiffness (for a stable time step)."""
        K = np.zeros(self.n)
        e = self.edges
        if len(e):
            k = self.axial_stiffness / self.rest_lengths
            np.add.at(K, e[:, 0], k)
            np.add.at(K, e[:, 1], k)
        cc = self.crease_constraint
        if len(cc):
            _, g, valid = hinge_angles_and_gradients(
                self.rest, cc.hi, cc.hj, cc.hk, cc.hl
            )
            gg = np.einsum("hvc,hvc->hv", g, g) * cc.k[:, None]
            for col in range(4):
                np.add.at(K, cc.vertices[:, col], gg[:, col])
        return float(K.max()) if K.max() > 0 else 1.0
