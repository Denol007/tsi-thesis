"""The `videohub` RPC service: what unitree_sdk2py's VideoClient calls.

  VideoClient.GetImageSample()  ->  (code, JPEG bytes)      api 1001, binary

On the robot this is the head's front camera. Here a frame is rendered from the
`front_camera` in the model at the moment of the request -- on demand, not as
a stream: an agent pulls frames when it needs them, and rendering every step
would cost the physics its realtime.

The physics must not wait for the camera: rendering and encoding a frame takes
25-130 ms, and while the physics thread did it, the state, LiDAR and every
other topic stopped -- at 10 frames a second the sim fell to 0.6x realtime and
clients saw their state go stale. So the handler only copies the pose of
everything (qpos) and returns a Deferred; a render thread with its own MjData
and GL context renders that snapshot, encodes it and sends the reply. The frame
still shows the instant of the request.
"""
import io
import queue
import threading

import mujoco
from PIL import Image

from rpc import RPC_ERR_SERVER_INTERNAL, Deferred

SERVICE = "videohub"
VERSION = "1.0.0.1"
API_GET_IMAGE_SAMPLE = 1001

CAMERA = "front_camera"
JPEG_QUALITY = 85


class FrontCamera:
    def __init__(self, sim, width=1280, height=720):
        self.sim = sim
        self.width, self.height = width, height
        self.n_frames = 0
        self._jobs = queue.Queue()
        self._thread = None

    def request(self) -> Deferred:
        """On the physics thread: snapshot the scene, hand it to the render thread."""
        d = Deferred()
        self._jobs.put((self.sim.data.qpos.copy(), d))
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="front-camera", daemon=True)
            self._thread.start()
        return d

    def _run(self):
        m = self.sim.model
        # The offscreen buffer must be at least the frame size; go2_scene.xml
        # sets offwidth/offheight, this keeps a larger --camera-size working.
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
        renderer = mujoco.Renderer(m, self.height, self.width)     # GL context of this thread
        data = mujoco.MjData(m)
        while True:
            qpos, d = self._jobs.get()
            try:
                data.qpos[:] = qpos
                mujoco.mj_kinematics(m, data)
                mujoco.mj_camlight(m, data)
                renderer.update_scene(data, camera=CAMERA)
                buf = io.BytesIO()
                Image.fromarray(renderer.render()).save(buf, "JPEG", quality=JPEG_QUALITY)
                self.n_frames += 1
                d.set(0, buf.getvalue())
            except Exception as e:
                print(f"[camera] render failed: {e!r}", flush=True)
                d.set(RPC_ERR_SERVER_INTERNAL, b"")


def handlers(camera):
    def get_image_sample(p):
        return camera.request()
    return {API_GET_IMAGE_SAMPLE: get_image_sample}
