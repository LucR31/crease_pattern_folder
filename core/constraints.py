"""
Constraints used by the folding solvers.

Each constraint object represents a whole *set* of identical constraints
(all edges, or all hinges) and is vectorised with numpy. It offers:

    project(P)        position-based projection (used by the PROJECTION solver)
    energy(P)         elastic energy (used by the ENERGY / PHYSICS solvers)
    add_forces(P, F)  accumulate -dE/dP into F

All solver math happens in a normalised space (the sheet fits in a unit box)
so the stiffness values do not depend on the size of the Blender object.
"""

from abc import ABC, abstractmethod

import numpy as np

from .edge_utils import hinge_angles_and_gradients, wrap_angle

EPS = 1e-12
MAX_ANGLE_STEP = (
    0.35  # rad: largest angle correction of one projection (keeps PBD from blowing up)
)


def color_batches(vertex_sets):
    """
    Split constraints into batches that do not share any vertex.

    Constraints inside one batch can be projected simultaneously with plain
    numpy fancy-indexing, while the batches themselves are processed one
    after the other (Gauss-Seidel), which converges much faster than a
    fully simultaneous (Jacobi) update.

    vertex_sets : (m, c) int array, the vertices touched by each constraint.
    Returns a list of index arrays.
    """
    vertex_sets = np.asarray(vertex_sets)
    m = len(vertex_sets)
    if m == 0:
        return []

    used = {}
    colors = np.empty(m, dtype=int)
    for ci in range(m):
        taken = set()
        for v in vertex_sets[ci]:
            taken |= used.get(int(v), set())
        c = 0
        while c in taken:
            c += 1
        colors[ci] = c
        for v in vertex_sets[ci]:
            used.setdefault(int(v), set()).add(c)

    return [np.nonzero(colors == c)[0] for c in range(colors.max() + 1)]


class Constraint(ABC):
    """Base class for all constraints."""

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = weight

    @abstractmethod
    def project(self, P: np.ndarray) -> None:
        """Move the vertices (in place) so the constraint is better satisfied."""

    @abstractmethod
    def energy(self, P: np.ndarray) -> float:
        """Elastic energy stored in the constraint."""

    @abstractmethod
    def add_forces(self, P: np.ndarray, F: np.ndarray) -> None:
        """Add the (negative gradient) forces of this constraint to F."""

    @abstractmethod
    def residual(self, P: np.ndarray) -> float:
        """Largest violation (strain for edges, radians for creases)."""


class EdgeLengthConstraint(Constraint):
    """Keeps every edge at its rest length (paper does not stretch)."""

    def __init__(
        self, edges, rest_lengths, stiffness: float = 20.0, weight: float = 1.0
    ):
        super().__init__(weight)
        self.edges = np.asarray(edges, dtype=int).reshape(-1, 2)
        self.rest = np.asarray(rest_lengths, dtype=float)
        self.stiffness = stiffness
        self.batches = color_batches(self.edges)

    def _lengths(self, P):
        d = P[self.edges[:, 1]] - P[self.edges[:, 0]]
        return d, np.linalg.norm(d, axis=1)

    def project(self, P: np.ndarray) -> None:
        for idx in self.batches:
            a = self.edges[idx, 0]
            b = self.edges[idx, 1]
            d = P[b] - P[a]
            L = np.linalg.norm(d, axis=1)
            ok = L > EPS
            L_safe = np.where(ok, L, 1.0)
            corr = np.where(ok, 0.5 * self.weight * (L - self.rest[idx]) / L_safe, 0.0)
            shift = d * corr[:, None]
            P[a] += shift
            P[b] -= shift

    def energy(self, P: np.ndarray) -> float:
        _, L = self._lengths(P)
        return float(0.5 * np.sum(self.stiffness / self.rest * (L - self.rest) ** 2))

    def add_forces(self, P: np.ndarray, F: np.ndarray) -> None:
        d, L = self._lengths(P)
        ok = L > EPS
        L_safe = np.where(ok, L, 1.0)
        mag = np.where(ok, self.stiffness / self.rest * (L - self.rest) / L_safe, 0.0)
        f = d * mag[:, None]  # force on vertex a (pulls it towards b when stretched)
        np.add.at(F, self.edges[:, 0], f)
        np.add.at(F, self.edges[:, 1], -f)

    def residual(self, P: np.ndarray) -> float:
        if len(self.edges) == 0:
            return 0.0
        _, L = self._lengths(P)
        return float(np.max(np.abs(L - self.rest) / self.rest))


class CreaseConstraint(Constraint):
    """
    Drives every hinge towards a target fold angle.

    Real creases get the user's signed angle times the current fold fraction.
    All other interior edges (flat edges and the solver's own triangulation
    diagonals) get a target of 0 so the faces stay flat.
    """

    def __init__(
        self,
        hinges,
        target_full,
        is_crease,
        hinge_weights,
        relax_crease: float = 1.0,
        relax_flat: float = 0.7,
        weight: float = 1.0,
    ):
        super().__init__(weight)
        hinges = np.asarray(hinges, dtype=int).reshape(-1, 4)
        self.hi, self.hj, self.hk, self.hl = (hinges[:, c] for c in range(4))
        self.vertices = hinges
        self.target_full = np.asarray(target_full, dtype=float)
        self.is_crease = np.asarray(is_crease, dtype=bool)
        self.k = np.asarray(hinge_weights, dtype=float)
        self.relax = np.where(self.is_crease, relax_crease, relax_flat)
        self.target = self.target_full.copy()
        self.theta = np.zeros(len(hinges))  # last measured fold angle of every hinge
        self.batches = color_batches(hinges)

    def __len__(self):
        return len(self.hi)

    # -- state ---------------------------------------------------------------

    def set_fraction(self, t: float) -> None:
        """Fold only a fraction `t` (0..1) of the way to the target angles."""
        self.target = self.target_full * t

    def reset_tracking(self, P: np.ndarray) -> None:
        """Remember the current fold angles (call when the solver is (re)started)."""
        if len(self):
            theta, _, _ = hinge_angles_and_gradients(
                P, self.hi, self.hj, self.hk, self.hl
            )
            self.theta = theta

    def _measure(self, P, idx=None):
        sl = slice(None) if idx is None else idx
        theta, grads, valid = hinge_angles_and_gradients(
            P, self.hi[sl], self.hj[sl], self.hk[sl], self.hl[sl]
        )
        self.theta[sl] = theta
        return theta, grads, valid

    def _error(self, theta, idx=None):
        """
        Shortest angular distance to the target. A fold of -180 deg and +180 deg
        is the same geometry for a sheet without thickness, so it must not
        count as a 360 deg error.
        """
        sl = slice(None) if idx is None else idx
        return wrap_angle(theta - self.target[sl])

    # -- Constraint API --------------------------------------------------------

    def angle_errors(self, P: np.ndarray) -> np.ndarray:
        if not len(self):
            return np.zeros(0)
        theta, _, valid = self._measure(P)
        return np.where(valid, self._error(theta), 0.0)

    def project(self, P: np.ndarray) -> None:
        for idx in self.batches:
            theta, grads, valid = self._measure(P, idx)
            err = np.clip(self._error(theta, idx), -MAX_ANGLE_STEP, MAX_ANGLE_STEP)
            denom = np.einsum("hvc,hvc->h", grads, grads)
            ok = valid & (denom > EPS)
            lam = np.where(
                ok, -self.relax[idx] * self.weight * err / np.where(ok, denom, 1.0), 0.0
            )
            dP = lam[:, None, None] * grads
            P[self.hi[idx]] += dP[:, 0]
            P[self.hj[idx]] += dP[:, 1]
            P[self.hk[idx]] += dP[:, 2]
            P[self.hl[idx]] += dP[:, 3]

    def energy(self, P: np.ndarray) -> float:
        if not len(self):
            return 0.0
        err = self.angle_errors(P)
        return float(0.5 * np.sum(self.k * err**2))

    def add_forces(self, P: np.ndarray, F: np.ndarray) -> None:
        if not len(self):
            return
        theta, grads, valid = self._measure(P)
        err = np.where(valid, self._error(theta), 0.0)
        f = -(self.k * err)[:, None, None] * grads  # (h, 4, 3)
        np.add.at(F, self.hi, f[:, 0])
        np.add.at(F, self.hj, f[:, 1])
        np.add.at(F, self.hk, f[:, 2])
        np.add.at(F, self.hl, f[:, 3])

    def residual(self, P: np.ndarray) -> float:
        if not len(self):
            return 0.0
        return float(np.max(np.abs(self.angle_errors(P))))

    def crease_residual(self, P: np.ndarray) -> float:
        """Largest angle error considering real creases only."""
        if not len(self) or not self.is_crease.any():
            return 0.0
        return float(np.max(np.abs(self.angle_errors(P)[self.is_crease])))
