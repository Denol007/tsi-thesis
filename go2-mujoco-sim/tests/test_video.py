"""VideoClient.GetImageSample against the simulator's front camera."""
import io, time

import numpy as np
from PIL import Image

from test_sport_api import stand, walk


def grab(video):
    code, data = video.GetImageSample()
    assert code == 0, f"GetImageSample -> {code}"
    img = Image.open(io.BytesIO(bytes(data)))
    assert img.format == "JPEG"
    return img


def test_frame_is_jpeg_1280x720(video):
    img = grab(video)
    assert img.size == (1280, 720)
    assert np.asarray(img).std() > 10, "frame is blank"


def test_frame_follows_the_robot(sport, video, state):
    """The frame is rendered at request time, so turning the robot changes it."""
    stand(sport, state)
    before = np.asarray(grab(video), dtype=np.int16)
    walk(sport, 0.0, 0.0, 0.8, 1.5)
    assert sport.StopMove() == 0
    after = np.asarray(grab(video), dtype=np.int16)
    assert np.abs(after - before).mean() > 10, "frame did not change after turning"


def sim_time(m):
    return m.stamp.sec + m.stamp.nanosec * 1e-9


def test_latency_and_realtime(video, state):
    grab(video)                                   # the first call creates the renderer
    t0, s0 = time.time(), sim_time(state.msg)
    lat = []
    for _ in range(30):
        t = time.time()
        grab(video)
        lat.append(time.time() - t)
    p50, p95 = np.percentile(np.array(lat) * 1e3, [50, 95])
    print(f"\nGetImageSample over DDS: p50 {p50:.0f} ms, p95 {p95:.0f} ms")
    # The median catches a real regression (e.g. a renderer built per frame,
    # ~230 ms); p95 swings 30-260 ms with whatever else the machine is doing.
    assert p50 < 80
    # Each frame pauses the physics while it renders; the realtime pacing has
    # to catch up afterwards rather than fall behind for good.
    time.sleep(1.0)
    lag = (time.time() - t0) - (sim_time(state.msg) - s0)
    assert lag < 0.2, f"sim fell {lag:.2f} s behind wall time"


def test_frames_do_not_stall_the_physics(video, state):
    """Rendering is off the physics thread: ten frames a second for five seconds
    must not slow the sim down or leave gaps in the state stream (it used to
    drop to ~0.6x realtime, and clients saw their state go stale)."""
    gaps, last = [], [time.time()]

    def on_state(_):
        t = time.time()
        gaps.append(t - last[0])
        last[0] = t

    state.listeners.append(on_state)
    try:
        grab(video)
        t0, s0 = time.time(), sim_time(state.msg)
        nxt = t0
        while time.time() - t0 < 5.0:
            grab(video)
            nxt += 0.1
            time.sleep(max(0.0, nxt - time.time()))
        wall, simt = time.time() - t0, sim_time(state.msg) - s0
    finally:
        state.listeners.remove(on_state)
    assert simt / wall > 0.95, f"sim ran at {simt / wall:.2f}x realtime while frames were taken"
    assert max(gaps[10:]) < 0.1, f"state stream stalled for {max(gaps[10:]) * 1e3:.0f} ms"
