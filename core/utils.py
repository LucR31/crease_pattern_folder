# SPDX-License-Identifier: GPL-3.0-or-later
"""
Helpers that talk to Blender objects (custom properties and shape keys).

They only use attributes/methods of the object passed in, so this module can
be imported without Blender.
"""

import json
from typing import List, Optional

import numpy as np

REST_KEY = "origami_rest_positions"
MADE_BASIS_KEY = "origami_made_basis"
BAKE_PREFIX = "Fold_"


# ----------------------------------------------------------------------------- rest shape


def store_rest_positions(obj, coords) -> None:
    """Remember the flat sheet so folds can always start from it."""
    flat = np.asarray(coords, dtype=float).reshape(-1).tolist()
    obj[REST_KEY] = json.dumps(flat)


def load_rest_positions(obj, n_vertices: int) -> Optional[np.ndarray]:
    """Stored flat sheet as an (n, 3) array, or None if missing / stale."""
    raw = obj.get(REST_KEY, "")
    if not raw:
        return None
    try:
        arr = np.asarray(json.loads(raw), dtype=float)
    except (ValueError, TypeError):
        return None
    if arr.size != n_vertices * 3:
        return None  # vertex count changed since it was stored
    return arr.reshape(-1, 3)


# ----------------------------------------------------------------------------- shape keys


def clear_baked_keys(obj) -> None:
    """Remove animation shape keys created by `bake_shape_keys`."""
    keys = obj.data.shape_keys
    if keys is None:
        return
    for kb in list(keys.key_blocks):
        if kb.name.startswith(BAKE_PREFIX):
            obj.shape_key_remove(kb)

    keys = obj.data.shape_keys
    if keys is not None and len(keys.key_blocks) == 1 and obj.get(MADE_BASIS_KEY):
        obj.shape_key_remove(keys.key_blocks[0])
    if obj.get(MADE_BASIS_KEY) and obj.data.shape_keys is None:
        del obj[MADE_BASIS_KEY]


def has_baked_keys(obj) -> bool:
    keys = obj.data.shape_keys
    return keys is not None and any(kb.name.startswith(BAKE_PREFIX) for kb in keys.key_blocks)


def bake_shape_keys(obj, coords_list: List[np.ndarray], frame_start: int, frame_end: int) -> None:
    """
    One shape key per folding step, cross-faded with keyframes so the mesh
    passes through every step in order. The mesh itself stays flat (Basis).
    """
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
        obj[MADE_BASIS_KEY] = True

    n = len(coords_list)
    span = max(1, frame_end - frame_start)
    frames = [frame_start + int(round((k + 1) * span / n)) for k in range(n)]

    blocks = []
    for k, X in enumerate(coords_list):
        kb = obj.shape_key_add(name=f"{BAKE_PREFIX}{k + 1:03d}", from_mix=False)
        kb.data.foreach_set("co", np.asarray(X, dtype=np.float32).ravel())
        kb.value = 0.0
        blocks.append(kb)

    for k, kb in enumerate(blocks):
        before = frame_start if k == 0 else frames[k - 1]
        kb.value = 0.0
        kb.keyframe_insert(data_path="value", frame=before)
        kb.value = 1.0
        kb.keyframe_insert(data_path="value", frame=frames[k])
        if k + 1 < n:
            kb.value = 0.0
            kb.keyframe_insert(data_path="value", frame=frames[k + 1])
        kb.value = 0.0
