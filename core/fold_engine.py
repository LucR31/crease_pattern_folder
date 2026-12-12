"""
Solvers that fold a FoldModel.

Three modes, all working on the same constraints:

PROJECTION  Position based dynamics: every sweep projects the crease and
            edge-length constraints one batch at a time. Fast and very
            stable; the best default.

ENERGY      Projection sweeps steer every stage into the right basin, then
            dynamic relaxation with kinetic damping follows the forces of the
            elastic energy (edge stretching + crease torsion) down to
            equilibrium. Gives the smoothest result for patterns whose crease
            angles do not agree with each other perfectly.

PHYSICS     The same, but time stepping with viscous damping and (optionally)
            self collision. Looks like a real sheet settling into shape.

Folding is always done *incrementally* (a few degrees at a time, each stage
starting from the previous result). Jumping straight to a large angle from a
flat sheet is what makes naive solvers tangle up.
"""

from dataclasses import dataclass
from math import ceil, radians
from typing import List, Optional, Tuple

import numpy as np

from .collisions import SelfCollision
from .model import FoldModel

MODES = ("PROJECTION", "ENERGY", "PHYSICS")

MAX_STAGE_STEP = radians(10.0)  # largest change of target angle per stage
MAX_STAGES = 36
DYNAMICS_STEPS_PER_ITERATION = 20  # ENERGY/PHYSICS: steps per "iteration" of the UI


@dataclass
class SolveStats:
    mode: str = "PROJECTION"
    stages: int = 0
    iterations: int = 0
    max_strain: float = 0.0  # worst relative edge length error
    max_angle_error: float = 0.0  # worst crease angle error (radians)
    energy: float = 0.0
    converged: bool = False
    contacts: int = 0

    def summary(self) -> str:
        from math import degrees

        return (
            f"{self.mode.title()}: {self.stages} stage(s), {self.iterations} iterations, "
            f"edge strain {self.max_strain * 100:.3f}%, "
            f"crease error {degrees(self.max_angle_error):.2f} deg"
        )


# --------------------------------------------------------------------------- helpers


def plan_fractions(model: FoldModel, start: float, end: float) -> List[float]:
    """Intermediate fold fractions so no stage changes a target by > ~10 degrees."""
    span = abs(end - start) * model.max_target
    n = int(min(MAX_STAGES, max(1, ceil(span / MAX_STAGE_STEP))))
    return [start + (end - start) * (s + 1) / n for s in range(n)]


def _finish_stats(model, P, stats):
    stats.max_strain, stats.max_angle_error = model.residuals(P)
    stats.energy = model.energy(P)
    return stats


# --------------------------------------------------------------------------- PROJECTION


def _projection_stage(
    model: FoldModel, P: np.ndarray, iterations: int, final: bool
) -> Tuple[int, bool]:
    # Intermediate stages only need to be a decent starting point for the next one.
    tol_strain, tol_angle = (1e-5, 1e-4) if final else (1e-3, 2e-3)
    tol_move = 1e-10
    for it in range(1, iterations + 1):
        before = P.copy()
        model.project(P)
        if it % 4 == 0 or it == iterations:
            strain, angle = model.residuals(P)
            moved = float(np.max(np.abs(P - before))) if len(P) else 0.0
            if (strain < tol_strain and angle < tol_angle) or moved < tol_move:
                return it, True
    return iterations, False


def apply_all_folds(
    model: FoldModel, P: np.ndarray, fraction: float, iterations: int = 50
) -> SolveStats:
    """PROJECTION solver. Modifies P (solver space) in place."""
    stats = SolveStats(mode="PROJECTION")
    model.reset_tracking(P)
    fractions = plan_fractions(model, model.fraction, fraction)
    for n, f in enumerate(fractions):
        final = n == len(fractions) - 1
        model.set_fraction(f)
        # the last stage gets extra sweeps to tighten the result
        used, ok = _projection_stage(model, P, iterations * (4 if final else 1), final)
        stats.stages += 1
        stats.iterations += used
        stats.converged = ok
        model.align_to_anchor(P)

    # Final polish: make sure the paper really is inextensible.
    for _ in range(40):
        model.edge_constraint.project(P)
        if model.edge_constraint.residual(P) < 1e-5:
            break
    model.align_to_anchor(P)
    return _finish_stats(model, P, stats)


# --------------------------------------------------------------------------- dynamics


def _time_step(model: FoldModel, collision: Optional[SelfCollision]) -> float:
    K = model.stiffness_bound()
    if collision is not None:
        K += collision.stiffness * 8.0
    return 0.7 / np.sqrt(K)


def _dynamics_stage(
    model: FoldModel,
    P: np.ndarray,
    V: np.ndarray,
    steps: int,
    dt: float,
    kinetic: bool,
    viscosity: float,
    collision: Optional[SelfCollision],
    stats: SolveStats,
) -> Tuple[int, bool]:
    force_tol = 1e-5
    ke_prev = 0.0
    for s in range(1, steps + 1):
        F = model.forces(P)
        if collision is not None:
            stats.contacts = collision.add_forces(P, F)

        V += dt * F
        if kinetic:
            ke = 0.5 * float(np.sum(V * V))
            if ke < ke_prev:  # kinetic energy peaked -> we passed the minimum
                V[:] = 0.0
                ke = 0.0
            ke_prev = ke
        else:
            V *= max(0.0, 1.0 - viscosity * dt)
        P += dt * V

        if s % 10 == 0:
            if float(np.max(np.abs(F))) < force_tol:
                return s, True
    return steps, False


def _dynamics_fold(
    model: FoldModel,
    P: np.ndarray,
    fraction: float,
    iterations: int,
    kinetic: bool,
    collision: Optional[SelfCollision],
    mode: str,
    guide: bool = False,
) -> SolveStats:
    stats = SolveStats(mode=mode)
    model.reset_tracking(P)
    dt = _time_step(model, collision)
    # critical-ish damping for the slowest relevant vibration
    viscosity = 6.0 / (dt * DYNAMICS_STEPS_PER_ITERATION * 4)
    viscosity = min(viscosity, 0.6 / dt)
    V = np.zeros_like(P)
    steps = max(1, iterations) * DYNAMICS_STEPS_PER_ITERATION

    fractions = plan_fractions(model, model.fraction, fraction)
    for n, f in enumerate(fractions):
        model.set_fraction(f)
        V[:] = 0.0
        final = n == len(fractions) - 1
        if guide:
            _projection_stage(model, P, max(10, iterations // 2), False)
        # the last stage gets extra steps to settle (as in the PROJECTION solver)
        used, ok = _dynamics_stage(
            model,
            P,
            V,
            steps * (4 if final else 1),
            dt,
            kinetic,
            viscosity,
            collision,
            stats,
        )
        stats.stages += 1
        stats.iterations += used
        stats.converged = ok
        model.align_to_anchor(P)

    if guide:  # settle whatever the dynamics left in motion
        model.reset_tracking(P)
        _projection_stage(model, P, max(40, iterations * 4), True)
    for _ in range(10):
        model.edge_constraint.project(P)
    model.align_to_anchor(P)
    return _finish_stats(model, P, stats)


def solve(
    model: FoldModel, P: np.ndarray, fraction: float, iterations: int = 50
) -> SolveStats:
    """
    ENERGY solver: projection sweeps steer every stage into the right basin, then
    kinetic-damped dynamic relaxation minimises the elastic energy from there.

    (Dynamic relaxation alone is happy to settle in any local minimum of the
    energy, which for complicated patterns such as a crane is usually a
    crumpled, stretched sheet.)
    """
    return _dynamics_fold(
        model, P, fraction, iterations, True, None, "ENERGY", guide=True
    )


def solve_physics(
    model: FoldModel,
    P: np.ndarray,
    fraction: float,
    iterations: int = 50,
    collision: Optional[SelfCollision] = None,
) -> SolveStats:
    """PHYSICS solver (viscous damping, optional self collision), projection-guided like ENERGY."""
    return _dynamics_fold(
        model, P, fraction, iterations, False, collision, "PHYSICS", guide=True
    )


# --------------------------------------------------------------------------- public API


def _make_collision(model, use_collision, threshold, strength):
    if not use_collision:
        return None
    return SelfCollision(model.triangles, model.n, threshold / model.scale, strength)


def fold_sequence(
    model: FoldModel,
    fractions,
    mode: str = "PROJECTION",
    iterations: int = 50,
    use_collision: bool = False,
    collision_threshold: float = 0.01,
    collision_strength: float = 0.5,
) -> List[Tuple[np.ndarray, SolveStats]]:
    """
    Fold the flat sheet to each fraction in turn, every result starting from
    the previous one (used for animation). Returns [(world_coords, stats), ...].
    """
    P = model.rest.copy()
    model.set_fraction(0.0)
    collision = _make_collision(
        model,
        use_collision and mode == "PHYSICS",
        collision_threshold,
        collision_strength,
    )

    out = []
    for frac in fractions:
        if mode == "ENERGY":
            stats = solve(model, P, frac, iterations)
        elif mode == "PHYSICS":
            stats = solve_physics(model, P, frac, iterations, collision)
        else:
            stats = apply_all_folds(model, P, frac, iterations)
        out.append((model.to_world(P), stats))
    return out


def fold_mesh(
    model: FoldModel, fraction: float, **kwargs
) -> Tuple[np.ndarray, SolveStats]:
    """Fold the flat sheet to `fraction` (1.0 = full crease angles). Returns (world_coords, stats)."""
    return fold_sequence(model, [fraction], **kwargs)[0]
