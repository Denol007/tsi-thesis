"""rt/utlidar/cloud geometry, read back over DDS like any ROS 2 consumer would.

Regression for a frame bug: MuJoCo-LiDAR returns hits in the sensor frame, and
the bridge used to push them through the inverse sensor pose a second time,
which put the floor ~0.4 m too low and skewed the cloud once the robot moved.
"""
import time

import numpy as np
import pytest

from conftest import ChannelSubscriber
from test_sport_api import stand
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

LIDAR_ABOVE_BASE = 0.06     # lidar site z in the base frame (patch_model.py)
WALL_E_FACE = 5.9           # arena east wall inner face, x (go2_scene.xml)


def cloud_points(msg):
    """XYZ from the 32-byte-stride PointCloud2 the sim (and the real L1) publish."""
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
    return raw[:, 0:12].copy().view(np.float32).reshape(-1, 3)


@pytest.mark.sim(lidar=True)
def test_cloud_is_in_the_sensor_frame(sport, state):
    got = {}
    sub = ChannelSubscriber("rt/utlidar/cloud", PointCloud2_)
    sub.Init(lambda m: got.__setitem__("m", m), 1)
    m = stand(sport, state)
    got.clear()
    t0 = time.time()
    while "m" not in got and time.time() - t0 < 3:
        time.sleep(0.05)
    assert "m" in got, "no rt/utlidar/cloud received"
    assert got["m"].header.frame_id == "utlidar_lidar"
    pts = cloud_points(got["m"])
    assert len(pts) > 1000

    # The floor sits one sensor-height below the sensor. Only nearby floor
    # points: far ones drop several cm for every degree the body pitches.
    height = m.position[2] + LIDAR_ABOVE_BASE
    near = pts[(np.hypot(pts[:, 0], pts[:, 1]) < 1.5) & (pts[:, 2] < -0.15)]
    assert len(near) > 20, "no floor returns near the robot"
    floor_z = float(np.median(near[:, 2]))
    assert abs(floor_z + height) < 0.06, f"floor at z={floor_z:.2f}, sensor is {height:.2f} up"

    # Straight ahead, level: the east wall.
    ahead = pts[(np.abs(pts[:, 1]) < 0.15) & (np.abs(pts[:, 2]) < 0.05) & (pts[:, 0] > 0)]
    assert len(ahead), "no level points straight ahead"
    expect = WALL_E_FACE - (m.position[0] + 0.19)
    assert abs(ahead[:, 0].max() - expect) < 0.15, \
        f"wall ahead at x={ahead[:, 0].max():.2f}, expected {expect:.2f}"
