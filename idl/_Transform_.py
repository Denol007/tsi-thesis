"""geometry_msgs/Transform — not shipped in unitree_sdk2py, needed for TF."""
from dataclasses import dataclass
import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate


@dataclass
@annotate.final
@annotate.autoid("sequential")
class Transform_(idl.IdlStruct, typename="geometry_msgs.msg.dds_.Transform_"):
    translation: 'unitree_sdk2py.idl.geometry_msgs.msg.dds_.Vector3_'
    rotation: 'unitree_sdk2py.idl.geometry_msgs.msg.dds_.Quaternion_'
