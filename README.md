# Crease Pattern Folder

A Blender addon that imports origami crease patterns ([FOLD](https://github.com/edemaine/fold) files)
and folds them with a physically based solver. Mountain/valley creases, partial folding,
baked fold animations and self-collision are supported.

<img  src="img/Screenshot_ui.png" width="300"/>

## Installation

**Blender 4.2+ (extension):** `Edit → Preferences → Get Extensions → ▾ → Install from Disk...` and pick the
extension `.zip` (built with `blender --command extension build`, see below).

The panel is in the 3D viewport sidebar (`N`) → **Origami** tab.

## Use

1. **Import FOLD File**, or open a flat mesh, go to Edit Mode, select edges and click **Add Crease**.
2. Pick a **Solver** and press **Apply All Folds** (works in Object and Edit Mode).
3. Drag **Fold Amount** below 100% and apply again for partial folds.
   **Reset** restores the flat sheet.
4. Tick **Animate** to bake the folding process into shape keys, then scrub the timeline.

Try `examples/test.fold` 

### Solvers

| Solver | What it does | Use it for |
|--------|--------------|------------|
| **Projection** | Position-based constraint projection | Default. Fast and stable |
| **Energy** | Projection-guided energy minimisation (kinetic-damped dynamic relaxation) | Patterns whose crease angles don't perfectly agree: smoothest compromise |
| **Physics** | Projection-guided damped time stepping, optional self-collision | Sheets stacking on top of each other |

Folding is always done incrementally (≤10° per stage, each stage starting from the last), which is
what keeps large folds from tangling.

### Conventions

* `Angle` is how far a crease folds (180° = folded flat); `Type` says which way.
* **Valley** = the paper folds towards the **front** of the sheet (the face-normal side), **Mountain** = away from it.
* FOLD files: `edges_assignment` `M`/`V` define the type, `abs(edges_foldAngle)` the angle (degrees).
  An `M`/`V` edge without an angle folds 180°.
* Faces are never changed. n-gons are split into triangles only *inside* the solver.
* Creases are stored by mesh **edge index**: adding/removing geometry in Edit Mode can shift indices.
  Re-import or re-add creases after changing the topology.
* The flat sheet the folds start from is remembered on the object (`Set Current Shape as Flat` re-captures it).

## Acknowledgements

This add-on was **inspired by [Origami Simulator](https://github.com/amandaghassaei/OrigamiSimulator) by
Amanda Ghassaei** (MIT License) and the paper *Fast, Interactive Origami Simulation using GPU Computation*
(Ghassaei, Demaine, Gershenfeld, 7OSME 2018), which showed that origami can be simulated by combining
edge-length and crease-angle constraints. This is an independent implementation for Blender (Python/numpy). The FOLD file format is by Erik Demaine, Jason Ku and Robert Lang.

## For developers

### Folder structure

* [core/](core/): simulation engine (pure Python + numpy, no Blender needed)
    * [fold_format.py](core/fold_format.py): FOLD reader (tolerant JSON, face tracing)
    * [triangulate.py](core/triangulate.py): ear clipping
    * [edge_utils.py](core/edge_utils.py): signed dihedral angle + analytic gradient
    * [constraints.py](core/constraints.py): `EdgeLengthConstraint`, `CreaseConstraint`
    * [model.py](core/model.py): `FoldModel`, builds triangles/hinges/constraints
    * [fold_engine.py](core/fold_engine.py): the three solvers and fold staging
    * [collisions.py](core/collisions.py): self-collision
    * [crease.py](core/crease.py), [crease_manager.py](core/crease_manager.py), [utils.py](core/utils.py)
* [operators/](operators/): `add_crease`, `apply_folds`, `import_fold`, `reset_op`, `common`
* [properties/](properties/): `crease_props.py`
* [ui/](ui/): `panel.py`
* `blender_manifest.toml`: Blender extension manifest

### Building the extension (Blender 4.2+)

```
blender --command extension validate
blender --command extension build      # -> origami_blender-0.2.0.zip
```

### How it works

Every face is split into triangles; every interior edge becomes a *hinge* with a target fold angle
(the crease angle × Fold Amount for creases, 0 for everything else, so faces stay flat).
Edges keep their rest length. Fold angles use a continuous, signed dihedral angle with an analytic
gradient (verified against finite differences in the tests).

```mermaid
classDiagram

class Constraint {
    <<abstract>>
    +project(P)
    +energy(P)
    +add_forces(P, F)
    +residual(P)
}

class EdgeLengthConstraint {
    +edges
    +rest_lengths
}

class CreaseConstraint {
    +hinges
    +target_full
    +set_fraction(t)
}

class FoldModel {
    +triangles
    +edge_constraint
    +crease_constraint
    +set_fraction(t)
    +to_solver() / to_world()
}

Constraint <|-- EdgeLengthConstraint
Constraint <|-- CreaseConstraint
FoldModel o-- EdgeLengthConstraint
FoldModel o-- CreaseConstraint
```

### Performance

Roughly: 100 faces ≈ 3-9 s, 400 faces ≈ 4-18 s per fold (Projection is the fastest). Collisions are the most expensive
option (they check every vertex against every triangle), so leave them off for large sheets.

## License

The add-on code is licensed under the **GNU General Public License v3.0 or later**, see [LICENSE](LICENSE).
