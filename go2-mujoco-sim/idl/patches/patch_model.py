#!/usr/bin/env python3
"""Copy the Menagerie Go2 model and add the sites the DDS bridge needs.

Menagerie's go2.xml has an `imu` site but no LiDAR mount and no foot sites, so
there is nothing for the L1 to be attached to and nothing for <touch> sensors to
reference. This patches a local copy; the upstream checkout is left alone.
"""
import re, shutil, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)

p = dst / "go2.xml"
s = p.read_text()

if 'name="lidar"' not in s:
    s = s.replace(
        '<site name="imu" pos="-0.02557 0 0.04232"/>',
        '<site name="imu" pos="-0.02557 0 0.04232"/>\n'
        '      <site name="lidar" pos="0.19 0 0.06" size="0.01" rgba="1 0 0 0.6"/>')

# Front camera, served as VideoClient.GetImageSample. The head's front surface
# is at x = 0.327 m in the base frame (ray-cast against the visual meshes), so
# the camera sits just ahead of it. xyaxes points the image's x to the robot's
# right and y up, so the camera looks along +x. FOV is a starting value --
# calibrate it against a frame from the real robot.
if 'name="front_camera"' not in s:
    s = s.replace(
        '<site name="lidar"',
        '<camera name="front_camera" pos="0.34 0 0.0" xyaxes="0 -1 0 0 0 1" fovy="58"/>\n'
        '      <site name="lidar"', 1)

n = 0
def foot(m):
    global n
    n += 1
    return (f'{m.group(0)}\n            '
            f'<site name="{m.group(1)}_foot_site" pos="0 0 -0.213" '
            f'size="0.022" rgba="0 1 0 0.35"/>')
if "_foot_site" not in s:
    s = re.sub(r'<geom name="(FR|FL|RR|RL)" class="foot"/>', foot, s)

p.write_text(s)

sim = Path(__file__).resolve().parents[2] / "sim"
for f in ("go2_scene.xml", "go2_sensors.xml"):
    shutil.copy(sim / f, dst / f)
print(f"[model] patched -> {dst}  (lidar site, front camera{', %d foot sites' % n if n else ''})")
