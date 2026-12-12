# SPDX-License-Identifier: GPL-3.0-or-later
from dataclasses import dataclass
from typing import Tuple


@dataclass
class CreaseEdge:
    """
    A user-defined crease between two mesh vertices.

    `angle` is the *magnitude* of the fold in radians (0 .. pi). Whether the
    crease is a mountain or a valley is given by `crease_type`.
    """

    v1: int
    v2: int
    angle: float
    crease_type: str  # "MOUNTAIN" or "VALLEY"

    @property
    def key(self) -> Tuple[int, int]:
        return (self.v1, self.v2) if self.v1 < self.v2 else (self.v2, self.v1)

    def signed_angle(self) -> float:
        """Fold angle with the FOLD convention: valley > 0, mountain < 0."""
        a = abs(self.angle)
        return -a if self.crease_type == "MOUNTAIN" else a
