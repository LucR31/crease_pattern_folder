"""Shared helpers for the operators."""

import bmesh


def active_mesh_object(context):
    obj = context.object
    return obj if obj is not None and obj.type == "MESH" else None


def open_bmesh(obj):
    """
    BMesh for the object in its current mode.
    Returns (bm, in_edit_mode). Call `close_bmesh` when done.
    """
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(obj.data)
        editing = True
    else:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        editing = False
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    return bm, editing


def close_bmesh(obj, bm, editing, write=False):
    if editing:
        if write:
            bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)
    else:
        if write:
            bm.to_mesh(obj.data)
            obj.data.update()
        bm.free()


def write_coords(bm, coords):
    for v, c in zip(bm.verts, coords):
        v.co = (float(c[0]), float(c[1]), float(c[2]))


def read_coords(bm):
    return [(v.co.x, v.co.y, v.co.z) for v in bm.verts]


def topology(bm):
    faces = [[v.index for v in f.verts] for f in bm.faces]
    edge_vertices = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
    return faces, edge_vertices
