# SPDX-License-Identifier: GPL-3.0-or-later
"""
Geometry helpers for the folding solver.

Everything here is plain numpy so it can be unit-tested outside Blender.

Sign convention (matches the FOLD spec):
    fold angle > 0  -> VALLEY  (both flaps move towards the front of the paper)
    fold angle < 0  -> MOUNTAIN
    fold angle = 0  -> flat

A "hinge" is an interior edge (i, j) shared by two triangles:

        k                     triangle A = (i, j, k)   (counter-clockwise)
       / \\                    triangle B = (j, i, l)   (counter-clockwise)
      i---j     edge i -> j
       \\ /
        l

so k lies on the left of i->j and l on the right (seen from the front).
"""

import numpy as np

EPS = 1e-12


def hinge_angles_and_gradients(P, hi, hj, hk, hl):
    """
    Signed dihedral (fold) angle of every hinge and its gradient.

    Parameters
    ----------
    P : (n, 3) vertex positions
    hi, hj, hk, hl : (h,) int arrays, see module docstring

    Returns
    -------
    theta : (h,) fold angle in (-pi, pi]
    grads : (h, 4, 3) d(theta)/d(p_i, p_j, p_k, p_l)
    valid : (h,) bool - False for degenerate (zero-area / zero-length) hinges.
            Their theta is 0 and their gradient is 0.
    """
    pi, pj, pk, pl = P[hi], P[hj], P[hk], P[hl]

    e = pj - pi
    elen = np.linalg.norm(e, axis=1)

    a1 = np.cross(e, pk - pi)  # normal of (i, j, k), |a1| = |e| * h_k
    a2 = np.cross(pi - pj, pl - pj)  # normal of (j, i, l), |a2| = |e| * h_l
    A1 = np.linalg.norm(a1, axis=1)
    A2 = np.linalg.norm(a2, axis=1)

    valid = (elen > EPS) & (A1 > EPS) & (A2 > EPS)

    safe_elen = np.where(valid, elen, 1.0)
    safe_A1 = np.where(valid, A1, 1.0)
    safe_A2 = np.where(valid, A2, 1.0)

    ehat = e / safe_elen[:, None]
    n1 = a1 / safe_A1[:, None]
    n2 = a2 / safe_A2[:, None]

    # Valley-positive signed angle between the two face normals.
    sin_t = np.einsum("ij,ij->i", ehat, np.cross(n2, n1))
    cos_t = np.einsum("ij,ij->i", n1, n2)
    theta = np.arctan2(sin_t, cos_t)

    # Heights of k and l above the hinge line, and where they project onto it.
    hk_ = safe_A1 / safe_elen
    hl_ = safe_A2 / safe_elen
    sk = np.einsum("ij,ij->i", pk - pi, ehat) / safe_elen
    sl = np.einsum("ij,ij->i", pl - pi, ehat) / safe_elen

    gk = n1 / hk_[:, None]
    gl = n2 / hl_[:, None]
    gi = -(1.0 - sk)[:, None] * gk - (1.0 - sl)[:, None] * gl
    gj = -sk[:, None] * gk - sl[:, None] * gl

    grads = np.stack([gi, gj, gk, gl], axis=1)
    grads[~valid] = 0.0
    theta = np.where(valid, theta, 0.0)
    return theta, grads, valid


def wrap_angle(a):
    """Wrap angles to (-pi, pi]."""
    return np.pi - np.mod(np.pi - a, 2.0 * np.pi)


def unwrap_angle(measured, reference):
    """
    Return `measured` shifted by a multiple of 2*pi so that it is the closest
    representative to `reference`. This lets a fold angle pass through +-180
    degrees without the solver seeing a sudden jump.
    """
    return measured + 2.0 * np.pi * np.round((reference - measured) / (2.0 * np.pi))


def polygon_normal(coords):
    """Newell normal of a polygon (not normalised; length = 2 * area)."""
    coords = np.asarray(coords, dtype=float)
    nxt = np.roll(coords, -1, axis=0)
    return np.array(
        [
            np.sum((coords[:, 1] - nxt[:, 1]) * (coords[:, 2] + nxt[:, 2])),
            np.sum((coords[:, 2] - nxt[:, 2]) * (coords[:, 0] + nxt[:, 0])),
            np.sum((coords[:, 0] - nxt[:, 0]) * (coords[:, 1] + nxt[:, 1])),
        ]
    )
