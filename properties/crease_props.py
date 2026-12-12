import math
import bpy


class OrigamiCrease(bpy.types.PropertyGroup):
    """
    One crease. 
    `angle` is the fold magnitude in radians (0 = unfolded, pi = folded flat). 
    `crease_type` gives the direction.
    """

    edge_index: bpy.props.IntProperty(name="Edge", description="Index of the mesh edge")
    angle: bpy.props.FloatProperty(
        name="Angle",
        description="How far the crease folds (180 = folded flat)",
        default=math.radians(90.0),
        min=0.0,
        max=math.pi,
        subtype="ANGLE",
    )
    crease_type: bpy.props.EnumProperty(
        name="Type",
        items=[
            ("MOUNTAIN", "Mountain", "Folds away from the front of the paper"),
            ("VALLEY", "Valley", "Folds towards the front of the paper"),
        ],
        default="VALLEY",
    )
