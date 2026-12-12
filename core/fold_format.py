"""
FOLD file reader (https://github.com/edemaine/fold) - pure Python, no Blender.

Handles what real-world files throw at us:
  * trailing commas / slightly invalid JSON
  * missing ``faces_vertices``  -> faces are traced from the planar edge graph
  * duplicate edges, null / missing fold angles
  * 2D or 3D vertex coordinates

Fold angle convention (FOLD spec): degrees, valley > 0, mountain < 0.
"""

import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

DEFAULT_FOLD_ANGLE = math.pi  # M/V edge without an angle: fold flat (180 deg)


@dataclass
class FoldPattern:
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    faces: List[List[int]] = field(default_factory=list)
    # {(v_min, v_max): ("MOUNTAIN" | "VALLEY", angle_magnitude_radians)}
    creases: Dict[Tuple[int, int], Tuple[str, float]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    # True for files that describe an already folded 3D model instead of a flat crease pattern
    folded_form: bool = False


# ----------------------------------------------------------------------------- loading


def loads_tolerant(text: str) -> dict:
    """json.loads that also accepts trailing commas."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([\]}])", r"\1", text)
        return json.loads(cleaned)


def load_fold(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig") as f:
        return loads_tolerant(f.read())


def _pick_frame(data: dict) -> dict:
    if "vertices_coords" in data:
        return data
    for frame in data.get("file_frames", []):
        if "vertices_coords" in frame:
            merged = dict(frame)
            return merged
    raise ValueError("FOLD file has no vertices_coords")


# ----------------------------------------------------------------------------- faces


def _signed_area(coords, loop):
    s = 0.0
    for k in range(len(loop)):
        x0, y0 = coords[loop[k]][:2]
        x1, y1 = coords[loop[(k + 1) % len(loop)]][:2]
        s += x0 * y1 - x1 * y0
    return s / 2.0


def trace_faces(coords, edges) -> List[List[int]]:
    """
    Faces (counter-clockwise vertex loops) of a planar straight-line graph.

    Dangling edges are pruned first; the unbounded outer face is dropped.
    """
    adj: Dict[int, set] = {}
    for a, b in edges:
        if a == b:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    # prune dangling vertices (degree <= 1), repeatedly
    stack = [v for v, n in adj.items() if len(n) <= 1]
    while stack:
        v = stack.pop()
        if v not in adj:
            continue
        for w in adj.pop(v):
            if w in adj:
                adj[w].discard(v)
                if len(adj[w]) <= 1:
                    stack.append(w)

    # neighbours sorted counter-clockwise
    order = {}
    for v, nbrs in adj.items():
        x, y = coords[v][:2]
        order[v] = sorted(
            nbrs, key=lambda w: math.atan2(coords[w][1] - y, coords[w][0] - x)
        )

    visited = set()
    faces = []
    for u in adj:
        for v in adj[u]:
            if (u, v) in visited:
                continue
            loop = []
            a, b = u, v
            while (a, b) not in visited:
                visited.add((a, b))
                loop.append(a)
                ring = order[b]
                # next edge: neighbour just before `a` in CCW order around b
                c = ring[(ring.index(a) - 1) % len(ring)]
                a, b = b, c
            if len(loop) >= 3 and len(set(loop)) == len(loop):
                if _signed_area(coords, loop) > 1e-12:  # CCW = bounded face
                    faces.append(loop)
    return faces


# ----------------------------------------------------------------------------- parsing


def parse_fold(data: dict) -> FoldPattern:
    frame = _pick_frame(data)
    pat = FoldPattern()

    coords = frame["vertices_coords"]
    pat.vertices = [
        (float(c[0]), float(c[1]), float(c[2]) if len(c) > 2 else 0.0) for c in coords
    ]
    n = len(pat.vertices)

    raw_edges = frame.get("edges_vertices", [])
    assignments = frame.get("edges_assignment", [])
    angles = frame.get("edges_foldAngle", [])

    # ---- edges (deduplicated; prefer the duplicate that carries M/V info)
    seen: Dict[Tuple[int, int], int] = {}
    info: Dict[Tuple[int, int], Tuple[str, object]] = {}
    for i, e in enumerate(raw_edges):
        a, b = int(e[0]), int(e[1])
        if a == b or not (0 <= a < n and 0 <= b < n):
            pat.warnings.append(f"edge {i} {list(e)} is invalid, skipped")
            continue
        key = (a, b) if a < b else (b, a)
        asg = (
            str(assignments[i]).upper()
            if i < len(assignments) and assignments[i]
            else "U"
        )
        ang = angles[i] if i < len(angles) else None
        if key in seen:
            pat.warnings.append(f"edge {i} duplicates edge {seen[key]}")
            if info[key][0] in ("M", "V"):
                continue
        else:
            seen[key] = i
            pat.edges.append(key)
        info[key] = (asg, ang)

    # ---- faces
    faces_in = frame.get("faces_vertices")
    if faces_in:
        pat.faces = [[int(v) for v in f] for f in faces_in if len(f) >= 3]
        # derive any edges the file forgot to list
        have = set(pat.edges)
        for f in pat.faces:
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                key = (a, b) if a < b else (b, a)
                if key not in have:
                    have.add(key)
                    pat.edges.append(key)
        # make sure every face is counter-clockwise (front side up)
        for f in pat.faces:
            if _signed_area(pat.vertices, f) < 0:
                f.reverse()
    else:
        pat.faces = trace_faces(pat.vertices, pat.edges)
        if not pat.faces:
            pat.warnings.append("no faces could be built from the edges")

    # ---- folded form (a finished 3D model) instead of a flat crease pattern?
    classes = list(frame.get("frame_classes", [])) + list(data.get("file_classes", []))
    zs = [v[2] for v in pat.vertices]
    xy_extent = max(
        max(v[0] for v in pat.vertices) - min(v[0] for v in pat.vertices),
        max(v[1] for v in pat.vertices) - min(v[1] for v in pat.vertices),
        1e-12,
    )
    is_3d = (max(zs) - min(zs)) > 1e-6 * xy_extent
    if ("foldedForm" in classes and "creasePattern" not in classes) or is_3d:
        pat.folded_form = True
        pat.warnings.append(
            "this file describes an already folded 3D model, not a flat crease pattern: "
            "it is imported as a plain mesh and its creases are ignored"
        )
        return pat

    # ---- creases
    for key, (asg, ang) in info.items():
        ang_rad = None if ang is None else math.radians(float(ang))
        if asg == "M":
            ctype = "MOUNTAIN"
        elif asg == "V":
            ctype = "VALLEY"
        elif (
            asg in ("F", "U") and ang_rad
        ):  # unassigned/flat but with an angle: trust its sign
            ctype = "VALLEY" if ang_rad > 0 else "MOUNTAIN"
        else:
            continue
        magnitude = (
            DEFAULT_FOLD_ANGLE if ang_rad is None else min(abs(ang_rad), math.pi)
        )
        pat.creases[key] = (ctype, magnitude)

    return pat


def read_fold(path: str) -> FoldPattern:
    return parse_fold(load_fold(path))
