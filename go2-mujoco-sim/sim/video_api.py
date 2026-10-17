"""The `videohub` RPC service: what unitree_sdk2py's VideoClient calls.

  VideoClient.GetImageSample()  ->  (code, JPEG bytes)      api 1001, binary

On the robot this is the head's front camera. Here a frame is rendered from the
`front_camera` in the model at the moment of the request -- on demand, not as
a stream: an agent pulls frames when it needs them, and rendering every step
would cost the physics its realtime.

The handler runs inside RpcServer.pump(), i.e. on the physics thread, which is
also the thread that owns the GL context. One request pauses the physics for
the render + encode (~25 ms at 1280x720); the realtime pacing catches up.
"""
import io

import mujoco
from PIL import Image

SERVICE = "videohub"
VERSION = "1.0.0.1"
API_GET_IMAGE_SAMPLE = 1001

CAMERA = "front_camera"
JPEG_QUALITY = 85


class FrontCamera:
    def __init__(self, sim, width=1280, height=720):
        self.sim = sim
        self.width, self.height = width, height
        self.renderer = None            # created on first request, on this thread
        self.n_frames = 0

    def jpeg(self):
        m = self.sim.model
        if self.renderer is None:
            # The offscreen buffer must be at least the frame size; go2_scene.xml
            # sets offwidth/offheight, this keeps a larger --camera-size working.
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
            m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
            self.renderer = mujoco.Renderer(m, self.height, self.width)
        self.renderer.update_scene(self.sim.data, camera=CAMERA)
        buf = io.BytesIO()
        Image.fromarray(self.renderer.render()).save(buf, "JPEG", quality=JPEG_QUALITY)
        self.n_frames += 1
        return buf.getvalue()


def handlers(camera):
    def get_image_sample(p):
        return 0, camera.jpeg()
    return {API_GET_IMAGE_SAMPLE: get_image_sample}
