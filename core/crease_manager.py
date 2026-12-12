# SPDX-License-Identifier: GPL-3.0-or-later
from typing import Dict, Iterable, List, Sequence, Tuple

from .crease import CreaseEdge


def get_valid_creases(
    edge_vertices: Sequence[Tuple[int, int]], crease_items: Iterable
) -> List[CreaseEdge]:
    """
    Turn the creases stored on a Blender object into `CreaseEdge`s.

    Parameters
    ----------
    edge_vertices : for every mesh edge (by index) the pair of vertex indices.
    crease_items  : anything with `.edge_index`, `.angle`, `.crease_type`
                    (i.e. `obj.origami_creases`).

    Creases that point at an edge which no longer exists are skipped.
    """
    creases: List[CreaseEdge] = []
    n_edges = len(edge_vertices)

    for c in crease_items:
        if c.edge_index < 0 or c.edge_index >= n_edges:
            continue
        v1, v2 = edge_vertices[c.edge_index]
        creases.append(
            CreaseEdge(v1=int(v1), v2=int(v2), angle=c.angle, crease_type=c.crease_type)
        )

    return creases


def crease_targets(creases: Iterable[CreaseEdge]) -> Dict[Tuple[int, int], float]:
    """{(v_min, v_max): signed target angle in radians}"""
    return {c.key: c.signed_angle() for c in creases}
