"""A stand-in for Jev in the simulator: answers from the ground-truth object file.

For tests and for evaluation runs in simulation that are explicitly labelled
"oracle perception" (config `vision: {judge: oracle, groundtruth: ...}`): the
planning is then compared with perception errors taken out. Never for the robot. It projects an object's position into the frame's camera, so
find_object, look_around and approach can be tested deterministically and
for free; one end-to-end test runs the real Jev.

Simplifications, fine for the scenes the tests use: an object is visible
only when the camera is inside its room (no seeing through doorways), every object is
a 24 cm wide, 12 cm high block, and nothing hides it.
"""
import json
import math

from go2agent.judge.vision import FindJudgement, SceneJudgement
from go2agent.perception.camera import CAM_X, HFOV, VFOV

WIDTH, HEIGHT = 0.24, 0.12


class OracleVision:
    name = "oracle"

    def __init__(self, gt_path, world):
        self.objects = json.loads(open(gt_path).read())["objects"]
        self.world = world
        self.calls = 0

    def match(self, target: str) -> str | None:
        words = set(target.lower().replace("-", " ").split())
        best = max(self.objects, key=lambda k: len(words & set(self.objects[k]["description"].split())))
        return best if words & set(self.objects[best]["description"].split()) else None

    def project(self, frame, name):
        o = self.objects[name]
        yaw = math.radians(frame.yaw_deg)
        cx, cy = frame.x + CAM_X * math.cos(yaw), frame.y + CAM_X * math.sin(yaw)
        dx, dy = o["x"] - cx, o["y"] - cy
        depth = dx * math.cos(yaw) + dy * math.sin(yaw)          # forward
        side = -dx * math.sin(yaw) + dy * math.cos(yaw)           # left
        # The camera's room, not the base's: standing in a doorway the base can be a
        # millimetre into the next room while the camera looks back into this one.
        if depth < 0.2 or self.world.room_of(cx, cy) != o["room"]:
            return None
        th, tv = 2 * math.tan(math.radians(HFOV / 2)), 2 * math.tan(math.radians(VFOV / 2))
        mid = 0.5 - (side / depth) / th
        half = (WIDTH / 2 / depth) / th
        near = depth - WIDTH / 2                                  # the front face stands on the floor
        bottom = 0.5 + ((frame.body_height - o["z"]) / near) / tv
        top = 0.5 + ((frame.body_height - o["z"] - HEIGHT) / depth) / tv
        if mid + half < 0 or mid - half > 1 or top > 1:
            return None
        clip = lambda v: min(max(v, 0.0), 1.0)
        return clip(mid - half), clip(top), clip(mid + half), clip(bottom)

    async def find(self, frame, target):
        self.calls += 1
        name = self.match(target)
        box = self.project(frame, name) if name else None
        return FindJudgement(target, 0.95 if box else 0.03, box or (0.4, 0.4, 0.6, 0.6),
                             "one" if box else "none", "oracle", 1.0, 0)

    async def describe(self, frame, ontology):
        self.calls += 1
        seen = {k for k in self.objects if self.project(frame, k)}
        objs = {}
        for kind, words in ontology.items():
            ws = set(words.lower().split())
            objs[kind] = 0.95 if any(ws & set(self.objects[k]["description"].split()) - {"a", "an", "or"}
                                     for k in seen) else 0.03
        return SceneJudgement(objs, 0.1, 0.02, "oracle", 1.0, 0)


def truth_distance(backend, gt, name):
    """From the camera (the front of the body) to the object's front face, now."""
    s = backend.state()
    yaw = math.radians(s.yaw_deg)
    cx, cy = s.x + CAM_X * math.cos(yaw), s.y + CAM_X * math.sin(yaw)
    o = gt[name]
    return math.hypot(o["x"] - cx, o["y"] - cy) - WIDTH / 2
