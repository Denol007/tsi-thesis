"""geometry_msgs/TransformStamped."""
from dataclasses import dataclass
import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate


@dataclass
@annotate.final
@annotate.autoid("sequential")
class TransformStamped_(idl.IdlStruct, typename="geometry_msgs.msg.dds_.TransformStamped_"):
    header: 'unitree_sdk2py.idl.std_msgs.msg.dds_.Header_'
    child_frame_id: str
    transform: 'unitree_sdk2py.idl.geometry_msgs.msg.dds_.Transform_'
