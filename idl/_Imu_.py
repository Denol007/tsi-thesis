"""sensor_msgs/Imu — not shipped in unitree_sdk2py, added to decode rt/utlidar/imu.
Field order and annotations follow the ROS2 IDL so the XTypes hash matches."""
from dataclasses import dataclass
import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types


@dataclass
@annotate.final
@annotate.autoid("sequential")
class Imu_(idl.IdlStruct, typename="sensor_msgs.msg.dds_.Imu_"):
    header: 'unitree_sdk2py.idl.std_msgs.msg.dds_.Header_'
    orientation: 'unitree_sdk2py.idl.geometry_msgs.msg.dds_.Quaternion_'
    orientation_covariance: types.array[types.float64, 9]
    angular_velocity: 'unitree_sdk2py.idl.geometry_msgs.msg.dds_.Vector3_'
    angular_velocity_covariance: types.array[types.float64, 9]
    linear_acceleration: 'unitree_sdk2py.idl.geometry_msgs.msg.dds_.Vector3_'
    linear_acceleration_covariance: types.array[types.float64, 9]
