import bpy

from .operators.add_crease import ORIGAMI_OT_add_crease, ORIGAMI_OT_remove_crease
from .operators.apply_folds import ORIGAMI_OT_apply_folds
from .operators.import_fold import ORIGAMI_OT_import_fold
from .operators.reset_op import ORIGAMI_OT_Reset, ORIGAMI_OT_set_rest
from .properties.crease_props import OrigamiCrease
from .ui.panel import ORIGAMI_PT_panel, ORIGAMI_UL_creases

classes = (
    OrigamiCrease,
    ORIGAMI_OT_add_crease,
    ORIGAMI_OT_remove_crease,
    ORIGAMI_OT_apply_folds,
    ORIGAMI_OT_Reset,
    ORIGAMI_OT_set_rest,
    ORIGAMI_OT_import_fold,
    ORIGAMI_UL_creases,
    ORIGAMI_PT_panel,
)

_scene_props = {
    "origami_iterations": lambda: bpy.props.IntProperty(
        name="Iterations",
        description="Solver effort per folding stage (raise it if the result is not settled)",
        default=50,
        min=1,
        max=500,
    ),
    "origami_solver_mode": lambda: bpy.props.EnumProperty(
        name="Solver",
        items=[
            ("PROJECTION", "Projection", "Fast and stable constraint projection"),
            (
                "ENERGY",
                "Energy",
                "Minimises the elastic energy; best for patterns that are not perfectly consistent",
            ),
            ("PHYSICS", "Physics", "Damped time stepping, supports self collision"),
        ],
        default="PROJECTION",
    ),
    "origami_fold_amount": lambda: bpy.props.FloatProperty(
        name="Fold Amount",
        description="How far to fold: 0 = flat, 1 = the full crease angles",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    ),
    "origami_animate": lambda: bpy.props.BoolProperty(
        name="Animate",
        description="Bake the folding process into shape keys instead of folding the mesh directly",
        default=False,
    ),
    "origami_anim_frames": lambda: bpy.props.IntProperty(
        name="Frames",
        description="Length of the animation",
        default=60,
        min=1,
        max=10000,
    ),
    "origami_anim_steps": lambda: bpy.props.IntProperty(
        name="Steps",
        description="Number of intermediate shapes to bake",
        default=12,
        min=1,
        max=100,
    ),
    "origami_use_collision": lambda: bpy.props.BoolProperty(
        name="Use Collision", description="Enable self-collision handling", default=True
    ),
    "origami_collision_strength": lambda: bpy.props.FloatProperty(
        name="Collision Strength",
        description="Repulsion force for collisions",
        default=0.5,
        min=0.0,
        max=10.0,
    ),
    "origami_collision_threshold": lambda: bpy.props.FloatProperty(
        name="Collision Distance",
        description="Minimum allowed distance between surfaces",
        default=0.01,
        min=0.0001,
        max=0.1,
    ),
}


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Object.origami_creases = bpy.props.CollectionProperty(type=OrigamiCrease)
    bpy.types.Object.origami_crease_index = bpy.props.IntProperty()
    for name, make in _scene_props.items():
        setattr(bpy.types.Scene, name, make())


def unregister():
    for name in _scene_props:
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    del bpy.types.Object.origami_crease_index
    del bpy.types.Object.origami_creases

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
