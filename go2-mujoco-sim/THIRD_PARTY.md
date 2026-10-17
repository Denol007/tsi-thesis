# Third-party components

Nothing here is vendored — `scripts/setup.sh` fetches each at setup time so the
upstream licence travels with the code.

| Component | Source | Licence | Used for |
|---|---|---|---|
| MuJoCo Menagerie (`unitree_go2`) | google-deepmind/mujoco_menagerie | Apache-2.0 | the Go2 MJCF model and meshes |
| MuJoCo | google-deepmind/mujoco (PyPI) | Apache-2.0 | physics and the native viewer |
| MuJoCo-LiDAR | TATP-233/MuJoCo-LiDAR | see upstream | ray-cast LiDAR (`mj_multiRay` CPU backend) |
| unitree_sdk2_python | unitreerobotics/unitree_sdk2_python | BSD-3-Clause | Unitree DDS message IDL |
| Google Scanned Objects (12 models) | kevinzakka/mujoco_scanned_objects | meshes/textures CC-BY 4.0 (Google), MJCF MIT | textured household objects in the apartment |
| Eclipse Cyclone DDS | eclipse-cyclonedds/cyclonedds | EPL-2.0 / EDL-1.0 | DDS transport |
| ROS 2 Humble / RViz2 | ros2 | Apache-2.0 | visualisation container |

`idl/` contains four message definitions written for this project because
`unitree_sdk2py` does not ship them: `sensor_msgs/Imu`, `geometry_msgs/Transform`,
`geometry_msgs/TransformStamped`, `tf2_msgs/TFMessage`. They follow the ROS 2
field order so the XTypes hashes match the real publishers.

**Not included and not redistributable:** the Go2 firmware, rootfs images and
recorded sensor captures. Those are specific to a physical robot and stay out of
the repository (see `.gitignore`).
