import bpy

from ..core.utils import has_baked_keys


class ORIGAMI_UL_creases(bpy.types.UIList):
    def draw_item(
        self, context, layout, data, item, icon, active_data, active_propname, index
    ):
        row = layout.row(align=True)
        row.label(text=f"Edge {item.edge_index}")
        row.prop(item, "crease_type", text="")
        row.prop(item, "angle", text="")


class ORIGAMI_PT_panel(bpy.types.Panel):
    bl_label = "Origami Editor"
    bl_idname = "ORIGAMI_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Origami"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        obj = context.object
        has_mesh = obj is not None and obj.type == "MESH"

        layout.operator("origami.import_fold", icon="IMPORT")

        # ---- creases
        box = layout.box()
        box.label(text="Creases", icon="MOD_EDGESPLIT")
        if has_mesh:
            row = box.row(align=True)
            row.operator("mesh.origami_add_crease", icon="ADD")
            row.operator("origami.remove_crease", text="", icon="REMOVE")
            box.template_list(
                "ORIGAMI_UL_creases",
                "",
                obj,
                "origami_creases",
                obj,
                "origami_crease_index",
                rows=4,
            )
            if len(obj.origami_creases) == 0:
                box.label(text="Edit Mode: select edges, Add Crease", icon="INFO")
        else:
            box.label(text="Select a mesh object", icon="INFO")

        # ---- folding
        box = layout.box()
        box.label(text="Folding", icon="MOD_SIMPLEDEFORM")
        box.prop(scene, "origami_solver_mode", text="")
        box.prop(scene, "origami_fold_amount", slider=True)
        box.prop(scene, "origami_iterations")
        row = box.row(align=True)
        row.scale_y = 1.4
        row.operator("mesh.origami_apply_folds", icon="PLAY")
        row.operator("origami.reset", text="Reset", icon="LOOP_BACK")
        if has_mesh and not obj.get("origami_rest_positions"):
            box.label(text="The current mesh is used as the flat sheet", icon="INFO")
        else:
            box.operator("origami.set_rest", icon="MESH_PLANE")

        # ---- animation
        box = layout.box()
        box.prop(scene, "origami_animate", text="Animate (bake shape keys)")
        col = box.column(align=True)
        col.enabled = scene.origami_animate
        col.prop(scene, "origami_anim_frames")
        col.prop(scene, "origami_anim_steps")
        if has_mesh and has_baked_keys(obj):
            box.label(text="Animation baked: scrub the timeline", icon="CHECKMARK")

        # ---- collision
        box = layout.box()
        solver_physics = scene.origami_solver_mode == "PHYSICS"
        col = box.column()
        col.enabled = solver_physics
        col.prop(scene, "origami_use_collision")
        sub = col.column()
        sub.enabled = solver_physics and scene.origami_use_collision
        sub.prop(scene, "origami_collision_strength")
        sub.prop(scene, "origami_collision_threshold")
        if not solver_physics:
            box.label(text="Collisions apply to the Physics solver", icon="INFO")
