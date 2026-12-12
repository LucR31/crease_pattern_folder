import os

import bpy
from bpy_extras.io_utils import ImportHelper

from ..core.fold_format import read_fold
from ..core.utils import store_rest_positions


class ORIGAMI_OT_import_fold(bpy.types.Operator, ImportHelper):
    """Import a FOLD crease pattern as a flat, foldable sheet"""

    bl_idname = "origami.import_fold"
    bl_label = "Import FOLD File"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".fold"
    filter_glob: bpy.props.StringProperty(default="*.fold;*.json", options={"HIDDEN"})

    scale: bpy.props.FloatProperty(
        name="Scale", description="Multiply all coordinates", default=1.0, min=1e-6
    )
    center: bpy.props.BoolProperty(
        name="Center",
        description="Move the sheet so its centre is at the origin",
        default=True,
    )

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            pat = read_fold(self.filepath)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.report({"ERROR"}, f"Could not read FOLD file: {exc}")
            return {"CANCELLED"}

        if not pat.faces:
            self.report(
                {"ERROR"},
                "The file has no faces and none could be derived from its edges",
            )
            return {"CANCELLED"}

        xs = [v[0] for v in pat.vertices]
        ys = [v[1] for v in pat.vertices]
        cx = (min(xs) + max(xs)) / 2 if self.center else 0.0
        cy = (min(ys) + max(ys)) / 2 if self.center else 0.0
        s = self.scale
        verts = [((x - cx) * s, (y - cy) * s, z * s) for x, y, z in pat.vertices]

        name = os.path.splitext(os.path.basename(self.filepath))[0] or "Origami"
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [tuple(e) for e in pat.edges], pat.faces)
        mesh.update()

        obj = bpy.data.objects.new(name, mesh)
        context.collection.objects.link(obj)
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        # creases: look edges up by their vertex pair (Blender may reorder edges)
        lookup = {tuple(sorted(e.vertices)): e.index for e in mesh.edges}
        obj.origami_creases.clear()
        for key, (ctype, magnitude) in pat.creases.items():
            idx = lookup.get(key)
            if idx is None:
                continue
            c = obj.origami_creases.add()
            c.edge_index = idx
            c.angle = magnitude
            c.crease_type = ctype
        obj.origami_crease_index = 0

        store_rest_positions(obj, verts)

        if pat.folded_form:
            self.report(
                {"WARNING"},
                "This FOLD file is an already folded 3D model, not a flat crease pattern. "
                "Imported as a plain mesh without creases.",
            )

        msg = (
            f"Imported {len(mesh.vertices)} vertices, {len(mesh.polygons)} faces, "
            f"{len(obj.origami_creases)} creases"
        )
        if pat.warnings:
            msg += f" ({len(pat.warnings)} warning(s), see console)"
            for w in pat.warnings:
                print("FOLD import warning:", w)
        self.report({"INFO"}, msg)
        return {"FINISHED"}
