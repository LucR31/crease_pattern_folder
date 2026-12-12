import bpy

from ..core.crease_manager import crease_targets, get_valid_creases
from ..core.fold_engine import fold_sequence
from ..core.model import FoldModel
from ..core.utils import (
    bake_shape_keys,
    clear_baked_keys,
    has_baked_keys,
    load_rest_positions,
    store_rest_positions,
)
from .common import (
    active_mesh_object,
    close_bmesh,
    open_bmesh,
    read_coords,
    topology,
    write_coords,
)


class ORIGAMI_OT_apply_folds(bpy.types.Operator):
    """Fold the sheet along its creases"""

    bl_idname = "mesh.origami_apply_folds"
    bl_label = "Apply All Folds"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = active_mesh_object(context)
        return obj is not None and len(obj.origami_creases) > 0

    def execute(self, context):
        obj = context.object
        scene = context.scene

        animate = scene.origami_animate
        # shape keys can only be edited in Object Mode
        return_to_edit = False
        if animate and obj.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
            return_to_edit = True

        if has_baked_keys(obj):
            if obj.mode == "EDIT":
                bpy.ops.object.mode_set(mode="OBJECT")
                return_to_edit = True
            clear_baked_keys(obj)

        bm, editing = open_bmesh(obj)
        try:
            faces, edge_vertices = topology(bm)
            rest = load_rest_positions(obj, len(bm.verts))
            if rest is None:
                rest = read_coords(bm)  # first fold: the mesh is the flat sheet
                store_rest_positions(obj, rest)

            creases = crease_targets(
                get_valid_creases(edge_vertices, obj.origami_creases)
            )
            if not creases:
                self.report(
                    {"ERROR"},
                    "No valid creases (edge indices no longer match the mesh?)",
                )
                close_bmesh(obj, bm, editing, write=False)
                return {"CANCELLED"}

            model = FoldModel(rest, faces, creases)
            if model.ignored_creases:
                self.report(
                    {"WARNING"},
                    f"{len(model.ignored_creases)} crease(s) are on boundary edges and were ignored",
                )

            amount = scene.origami_fold_amount
            if animate:
                steps = max(1, scene.origami_anim_steps)
                fractions = [amount * (k + 1) / steps for k in range(steps)]
            else:
                fractions = [amount]

            results = fold_sequence(
                model,
                fractions,
                mode=scene.origami_solver_mode,
                iterations=scene.origami_iterations,
                use_collision=scene.origami_use_collision,
                collision_threshold=scene.origami_collision_threshold,
                collision_strength=scene.origami_collision_strength,
            )
            stats = results[-1][1]

            if animate:
                write_coords(bm, rest)  # mesh itself stays flat
                close_bmesh(obj, bm, editing, write=True)
                start = scene.frame_current
                bake_shape_keys(
                    obj,
                    [coords for coords, _ in results],
                    start,
                    start + max(1, scene.origami_anim_frames),
                )
            else:
                write_coords(bm, results[-1][0])
                close_bmesh(obj, bm, editing, write=True)
        except Exception:
            # never leave a BMesh dangling
            try:
                close_bmesh(obj, bm, editing, write=False)
            except Exception:
                pass
            raise
        finally:
            if return_to_edit and obj.mode != "EDIT":
                bpy.ops.object.mode_set(mode="EDIT")

        level = {"INFO"}
        msg = stats.summary()
        if stats.max_angle_error > 0.05:
            msg += " - some creases cannot reach their angle together (best compromise shown)"
        self.report(level, msg)
        return {"FINISHED"}
