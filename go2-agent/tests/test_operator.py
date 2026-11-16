"""The operator's desk: approvals on a channel of their own, not through the agent's client.

First the desk alone; then the simulator: the semantic check is unavailable (no Jev key),
so every motor call needs a person's yes. The MCP client here cannot answer elicitations
at all -- the yes or no comes only from a console attached to the desk.
"""
import json
import threading
import time

import pytest
from mcp import Client

from go2agent.l3.console import OperatorConsole
from go2agent.safety import Journal, JevScreen, SafetyGate
from go2agent.safety.operator import OperatorDesk
from go2agent.server import build_server


def answer_soon(desk, value, delay=0.1):
    def run():
        time.sleep(delay)
        for q in desk.pending():
            desk.answer(q["id"], value)
    threading.Thread(target=run, daemon=True).start()


def test_desk_answers_and_timeouts():
    desk = OperatorDesk(timeout_s=0.5, attach_s=0.3)
    assert not desk.attached()
    desk.pending()
    assert desk.attached()
    answer_soon(desk, True)
    assert desk.ask("approve", "may I?") == ("answered", True)
    answer_soon(desk, False)
    assert desk.ask("approve", "may I?") == ("answered", False)
    answer_soon(desk, "in the kitchen")
    assert desk.ask("answer", "where?") == ("answered", "in the kitchen")
    assert desk.ask("approve", "anyone?") == ("timeout", None)        # nobody answered
    assert desk.pending() == []                                       # and the question is gone
    assert not desk.answer("nope", True)
    time.sleep(0.4)
    assert not desk.attached()                                        # the console stopped polling


def test_desk_over_http():
    desk = OperatorDesk(timeout_s=3)
    port = desk.serve(0)
    seen = []
    console = OperatorConsole(f"http://127.0.0.1:{port}", lambda m, k: seen.append((k, m)) or (k == "approve" or "blue"))
    try:
        assert console.attached()
        console.start()
        assert desk.ask("approve", "turn left?") == ("answered", True)
        assert desk.ask("answer", "which one?") == ("answered", "blue")
        assert seen == [("approve", "turn left?"), ("answer", "which one?")]
        assert desk.attached()
    finally:
        console.stop()
        desk.close()


async def call(c, tool, **args):
    r = await c.call_tool(tool, args)
    return r


@pytest.fixture
def unsure(monkeypatch, sim, backend, world, tmp_path):
    """A server whose semantic check cannot be asked: every motor call needs a person."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    desk = OperatorDesk(timeout_s=1.5)
    port = desk.serve(0)
    journal = tmp_path / "j.jsonl"
    server = build_server(backend, world, SafetyGate(world), Journal(journal), screen=JevScreen(), desk=desk)
    yield server, desk, f"http://127.0.0.1:{port}", journal
    desk.close()


def interventions(journal):
    return [(e["tool"], e["intervention"]["answer"]) for e in map(json.loads, journal.read_text().splitlines())
            if e.get("intervention")]


async def test_yes_through_the_desk(unsure):
    server, desk, url, journal = unsure
    console = OperatorConsole(url, lambda m, k: True).start()
    try:
        assert console.attached()
        async with Client(server) as c:                    # no elicitation callback: it could not say yes
            r = await call(c, "stand_up")
            assert not r.is_error, r.content
            r = await call(c, "turn", direction="left", angle="slight")
            assert r.structured_content["status"] == "done", r.structured_content
    finally:
        console.stop()
    assert interventions(journal) == [("stand_up", "approved"), ("turn", "approved")]


async def test_no_and_silence_through_the_desk(unsure):
    server, desk, url, journal = unsure
    console = OperatorConsole(url, lambda m, k: False).start()
    try:
        assert console.attached()
        async with Client(server) as c:
            await call(c, "stand_up")                      # may already stand from the test before
            r = await call(c, "turn", direction="left", angle="slight")
            assert r.structured_content["status"] == "rejected"
            assert "did not allow" in r.structured_content["detail"]
            console.decide = lambda m, k: time.sleep(5) or True      # the person walked away
            r = await call(c, "turn", direction="right", angle="slight")
            assert r.structured_content["status"] == "rejected"
            assert "did not answer in time" in r.structured_content["detail"]
    finally:
        console.stop()
    assert ("turn", "declined") in interventions(journal) and ("turn", "timeout") in interventions(journal)


async def test_without_a_console_it_is_elicitation_as_before(unsure):
    server, desk, url, journal = unsure
    import mcp_types as mt

    async def yes(context, params):
        return mt.ElicitResult(action="accept", content={"approve": True})
    async with Client(server, elicitation_callback=yes) as c:
        r = await call(c, "stand_up")
        assert not r.is_error, r.content
    assert desk.pending() == [] and interventions(journal)[-1] == ("stand_up", "approved")
