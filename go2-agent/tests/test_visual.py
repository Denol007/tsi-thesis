"""The visual memory: frames in Qdrant, found again by words.

First the plumbing with a fake embedder and an in-process Qdrant; then the
real Qdrant in Docker if it is up (docker compose up -d qdrant); then the
simulator: the robot walks to the kitchen without being asked to find
anything, and recall_object answers where the dog bowl is from the frames it
took on the way -- with the oracle judge, and with the real Jev.
"""
import hashlib
import json
import math
import os
import urllib.request
import uuid

import numpy as np
import pytest
from mcp import Client

from conftest import SIM
from go2agent.backend.go2 import Frame
from go2agent.memory import SightingMemory
from go2agent.memory.visual import VisualMemory
from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server
from oracle_vision import OracleVision

GT = SIM / "sim" / "model" / "go2_apartment.groundtruth.json"
OBJ = json.loads(GT.read_text())["objects"]


class FakeEmbedder:
    """A vector per image from its bytes; a text is 'about' the image registered for it."""
    dim = 16

    def __init__(self):
        self.about: dict[str, bytes] = {}

    def image(self, jpeg: bytes) -> np.ndarray:
        v = np.frombuffer(hashlib.sha256(jpeg).digest()[:16], dtype=np.uint8).astype(np.float32) - 127.5
        return v / np.linalg.norm(v)

    def text(self, text: str) -> np.ndarray:
        return self.image(self.about.get(text, text.encode()))


def frame(i, x=0.0, y=0.0, yaw=0.0):
    return Frame(f"f{i}", f"jpeg-{i}".encode(), 1280, 720, 1000.0 + i, x, y, yaw, 0.32)


def qdrant_up():
    try:
        urllib.request.urlopen("http://localhost:6333", timeout=1)
        return True
    except OSError:
        return False


def test_index_and_search(tmp_path):
    from qdrant_client import QdrantClient
    emb = FakeEmbedder()
    vm = VisualMemory(tmp_path, emb, client=QdrantClient(":memory:"))
    obs = np.array([[1.0, 0.2, 0.1]], dtype=np.float32)
    assert vm.offer(frame(1, 0, 0, 0), "hallway", "find X", obs)
    assert not vm.offer(frame(2, 0.1, 0, 5), "hallway", None, obs)        # the same view again
    assert vm.offer(frame(3, 2.0, 0, 0), "living_room", None, obs)
    vm.flush()
    assert vm.count() == 2
    emb.about["a photo of a mug"] = b"jpeg-3"
    hits = vm.search("a photo of a mug", k=2)
    assert hits[0].id == "f3" and hits[0].room == "living_room" and hits[0].x == 2.0
    assert hits[0].jpeg == b"jpeg-3" and hits[0].obstacles.shape == (1, 3)
    assert hits[0].score > hits[1].score


@pytest.mark.skipif(not qdrant_up(), reason="Qdrant is not running (docker compose up -d qdrant)")
def test_the_docker_qdrant(tmp_path):
    name = f"test_{uuid.uuid4().hex[:8]}"
    vm = VisualMemory(tmp_path, FakeEmbedder(), url="http://localhost:6333", collection=name)
    try:
        vm.offer(frame(1), "hallway", None, np.zeros((0, 3), dtype=np.float32))
        vm.flush()
        assert vm.count() == 1 and vm.search("anything", k=1)[0].id == "f1"
    finally:
        vm.qdrant.delete_collection(name)


# -------------------------------------------------------------- simulator
pytest.importorskip("open_clip")


@pytest.fixture(scope="module")
def clip():
    from go2agent.memory.visual import ClipEmbedder
    return ClipEmbedder()


@pytest.fixture(scope="module")
def visual(clip, tmp_path_factory):
    from qdrant_client import QdrantClient
    return VisualMemory(tmp_path_factory.mktemp("frames"), clip, client=QdrantClient(":memory:"))


@pytest.fixture(scope="module")
def journal(tmp_path_factory):
    return Journal(tmp_path_factory.mktemp("journal") / "calls.jsonl")


async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content
    return r.structured_content


async def test_walk_past_then_recall(sim, backend, world, journal, visual):
    server = build_server(backend, world, SafetyGate(world), journal, vision=OracleVision(GT, world),
                          memory=SightingMemory(world), visual=visual)
    async with Client(server) as c:
        await call(c, "stand_up")
        assert (await call(c, "go_to", place="kitchen"))["status"] == "reached"
        visual.flush()
        bowl = await call(c, "recall_object", query="where is the dog bowl?")
        towel = await call(c, "recall_object", query="the blue towel")
    assert visual.indexed >= 4, visual.indexed                    # a photo per leg, at least
    assert bowl["found"] and bowl["method"] == "frames", bowl
    assert bowl["best"]["room"] == "kitchen"
    d = math.hypot(bowl["best"]["x"] - OBJ["dog_bowl"]["x"], bowl["best"]["y"] - OBJ["dog_bowl"]["y"])
    assert d < 0.8, (d, bowl["best"])
    assert not towel["found"] and towel["frames_checked"] > 0      # never in view: no answer


@pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="needs TYPESAFE_API_KEY")
async def test_jev_checks_the_frames(sim, backend, world, journal, visual):
    """The same frames, Jev as the judge: it finds the bowl in them and says no to a
    sofa cushion it never saw."""
    from go2agent.judge.vision import JevVision
    server = build_server(backend, world, SafetyGate(world), journal, vision=JevVision(),
                          memory=SightingMemory(world), visual=visual)
    async with Client(server) as c:
        bowl = await call(c, "recall_object", query="where is the dog bowl?")
        none = await call(c, "recall_object", query="a pink umbrella")
    seen = [r for r in journal.recent(10) if r["tool"] == "recall_object"][-2]
    assert bowl["found"] and bowl["method"] == "frames" and bowl["best"]["room"] == "kitchen", \
        (bowl, seen.get("judgements"))
    assert not none["found"]
