import math

import bpy

from .common import active_mesh_object, close_bmesh, open_bmesh


class ORIGAMI_OT_add_crease(bpy.types.Operator):
    """Turn the selected edges into creases (Edit Mode)"""

    bl_idname = "mesh.origami_add_crease"
    bl_label = "Add Crease"
    bl_options = {"REGISTER", "UNDO"}

    crease_type: bpy.props.EnumProperty(
        name="Type",
        items=[("MOUNTAIN", "Mountain", ""), ("VALLEY", "Valley", "")],
        default="VALLEY",
    )
    angle: bpy.props.FloatProperty(
        name="Angle", default=math.radians(90.0), min=0.0, max=math.pi, subtype="ANGLE"
    )

    @classmethod
    def poll(cls, context):
        obj = active_mesh_object(context)
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context):
        obj = context.object
        bm, editing = open_bmesh(obj)
        selected = [e for e in bm.edges if e.select]
        info = [(e.index, len(e.link_faces)) for e in selected]
        close_bmesh(obj, bm, editing, write=False)

        if not info:
            self.report({"ERROR"}, "Select at least one edge")
            return {"CANCELLED"}

        existing = {c.edge_index: c for c in obj.origami_creases}
        added = updated = skipped = 0
        for index, n_faces in info:
            if n_faces != 2:
                skipped += 1  # boundary edges have nothing to fold against
                continue
            crease = existing.get(index)
            if crease is None:
                crease = obj.origami_creases.add()
                crease.edge_index = index
                added += 1
            else:
                updated += 1
            crease.angle = self.angle
            crease.crease_type = self.crease_type

        obj.origami_crease_index = max(0, len(obj.origami_creases) - 1)
        msg = f"{added} added, {updated} updated"
        if skipped:
            msg += f", {skipped} boundary edge(s) skipped"
        self.report({"INFO"}, msg)
        return {"FINISHED"} if (added or updated) else {"CANCELLED"}


class ORIGAMI_OT_remove_crease(bpy.types.Operator):
    """Remove the active crease from the list"""

    bl_idname = "origami.remove_crease"
    bl_label = "Remove Crease"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = active_mesh_object(context)
        return obj is not None and len(obj.origami_creases) > 0

    def execute(self, context):
        obj = context.object
        idx = obj.origami_crease_index
        if 0 <= idx < len(obj.origami_creases):
            obj.origami_creases.remove(idx)
            obj.origami_crease_index = max(0, min(idx, len(obj.origami_creases) - 1))
        return {"FINISHED"}
