"""tf2_msgs/TFMessage — the ROS2 /tf topic (DDS name rt/tf)."""
from dataclasses import dataclass
import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types


@dataclass
@annotate.final
@annotate.autoid("sequential")
class TFMessage_(idl.IdlStruct, typename="tf2_msgs.msg.dds_.TFMessage_"):
    transforms: types.sequence['unitree_sdk2py.idl.geometry_msgs.msg.dds_.TransformStamped_']
