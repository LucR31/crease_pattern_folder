import bpy

from ..core.utils import clear_baked_keys, has_baked_keys, load_rest_positions
from .common import active_mesh_object, close_bmesh, open_bmesh, write_coords


class ORIGAMI_OT_Reset(bpy.types.Operator):
    """Unfold: restore the flat sheet and remove baked animation"""

    bl_idname = "origami.reset"
    bl_label = "Reset Origami"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_mesh_object(context) is not None

    def execute(self, context):
        obj = context.object

        if has_baked_keys(obj):
            was_edit = obj.mode == "EDIT"
            if was_edit:
                bpy.ops.object.mode_set(mode="OBJECT")
            clear_baked_keys(obj)
            if was_edit:
                bpy.ops.object.mode_set(mode="EDIT")

        bm, editing = open_bmesh(obj)
        rest = load_rest_positions(obj, len(bm.verts))
        if rest is None:
            close_bmesh(obj, bm, editing, write=False)
            self.report({"WARNING"}, "Nothing to reset: no flat shape stored yet")
            return {"CANCELLED"}

        write_coords(bm, rest)
        close_bmesh(obj, bm, editing, write=True)
        self.report({"INFO"}, "Origami reset to the flat sheet")
        return {"FINISHED"}


class ORIGAMI_OT_set_rest(bpy.types.Operator):
    """Use the current shape as the flat sheet that folds start from"""

    bl_idname = "origami.set_rest"
    bl_label = "Set Current Shape as Flat"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return active_mesh_object(context) is not None

    def execute(self, context):
        from ..core.utils import store_rest_positions
        from .common import read_coords

        obj = context.object
        bm, editing = open_bmesh(obj)
        store_rest_positions(obj, read_coords(bm))
        close_bmesh(obj, bm, editing, write=False)
        self.report({"INFO"}, "Current shape stored as the flat sheet")
        return {"FINISHED"}
