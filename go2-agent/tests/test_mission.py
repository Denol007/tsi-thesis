"""A whole mission through the MCP tools, the way the L3 agent will run it:
start_mission -> recall_object -> go_to -> look_around -> approach -> report,
then the memory answering about it afterwards, and after a restart.

Scripted (no LLM yet), with the oracle judge for vision; the recall with the
real Jev runs when TYPESAFE_API_KEY is set.
"""
import base64
import json
import os

import pytest
from mcp import Client

from conftest import SIM
from go2agent.memory import JevRecall, SightingMemory
from go2agent.safety import Journal, SafetyGate
from go2agent.server import build_server
from oracle_vision import OracleVision

GT = SIM / "sim" / "model" / "go2_apartment.groundtruth.json"
GOAL = "Find the red boot and tell me where it is."


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return tmp_path_factory.mktemp("memory") / "sightings.jsonl"


@pytest.fixture(scope="module")
def journal(tmp_path_factory):
    return Journal(tmp_path_factory.mktemp("journal") / "calls.jsonl")


@pytest.fixture(scope="module")
def server(sim, backend, world, journal, store):
    return build_server(backend, world, SafetyGate(world), journal, vision=OracleVision(GT, world),
                        memory=SightingMemory(world, store))


async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content
    return r


async def test_the_whole_mission(server):
    async with Client(server) as c:
        m = (await call(c, "start_mission", goal=GOAL)).structured_content
        assert m["goal"] == GOAL
        before = (await call(c, "recall_object", query="red boot")).structured_content
        assert not before["found"] and "not seen" in before["answer"]
        await call(c, "stand_up")
        assert (await call(c, "go_to", place="bedroom")).structured_content["status"] == "reached"
        look = (await call(c, "look_around", target="red boot")).structured_content
        assert look["status"] == "found"
        near = (await call(c, "approach", target="red boot", stop_at="near")).structured_content
        assert near["status"] == "reached" and near["frame_id"]
        r = await call(c, "report", message="The red boot is in the bedroom, on the floor next to the bed.",
                       outcome="success", frame_id=near["frame_id"])
        mission = json.loads((await c.read_resource("robot://mission")).contents[0].text)
        reports = json.loads((await c.read_resource("robot://reports")).contents[0].text)
        photo = await c.read_resource("robot://reports/1/photo")
    rep = r.structured_content
    assert rep["delivered"] and rep["outcome"] == "success" and rep["mission_goal"] == GOAL
    assert rep["duration_s"] > 5 and rep["frame_id"] == near["frame_id"]
    assert any(b.type == "image" for b in r.content)                  # the person gets the photo
    assert mission["goal"] is None                                     # the report ended the mission
    assert [x["outcome"] for x in reports] == ["success"]
    assert base64.b64decode(photo.contents[0].blob)[:2] == b"\xff\xd8"  # a JPEG


async def test_recall_after_the_mission(server):
    async with Client(server) as c:
        r = await call(c, "recall_object", query="Where did you see the red boots?")
        nothing = (await call(c, "recall_object", query="car keys")).structured_content
    out = r.structured_content
    assert out["found"] and out["method"] == "words"
    assert out["best"]["room"] == "bedroom" and "bedroom" in out["answer"]
    assert any(b.type == "image" for b in r.content)                  # with the photo it was seen in
    assert not nothing["found"]


async def test_memory_survives_a_restart(world, store):
    again = SightingMemory(world, store)
    seen = {s.what for s in again.all()}
    assert "red boot" in seen
    s = next(s for s in again.all() if s.what == "red boot")
    assert again.photo(s.frame_id)[:2] == b"\xff\xd8"


@pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="needs TYPESAFE_API_KEY")
async def test_jev_recall_understands_paraphrase(sim, backend, world, journal, store):
    """The restarted memory, asked in other words: Jev knows 'my boots' means the red boot,
    and that nothing seen so far is a set of keys."""
    server = build_server(backend, world, SafetyGate(world), journal, memory=SightingMemory(world, store),
                          recall=JevRecall())
    async with Client(server) as c:
        boots = (await call(c, "recall_object", query="have you seen my boots anywhere?")).structured_content
        keys = (await call(c, "recall_object", query="where are my keys?")).structured_content
    assert boots["method"] == "jev" and boots["found"] and boots["best"]["what"] == "red boot", boots
    assert not keys["found"] and keys["exists"] < 0.5
