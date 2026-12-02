#!/usr/bin/env python3
"""Mission evaluation in the simulator: the agent and a scripted baseline on the same
missions, graded automatically from the ground truth and the server's journal.

  GO2_DDS_URI=file://.../cyclonedds-native.xml scripts/run-tool.sh tools/run_eval.py \\
      --controllers scripted,agent:haiku,agent:sonnet --repeats 3 --vision jev

Each run starts a fresh headless simulator in the apartment (the robot lies in the hallway),
gives one mission to one controller, and writes a row to runs/eval/<stamp>/results.jsonl:
success, wall time, tool calls, refused calls, operator interventions, time to the first
motion, model time per call, cost. Nothing here runs on the physical robot.

Controllers
  scripted       no language model: a fixed program per mission kind that calls the same MCP
                 tools in a fixed order (see `scripted`). It knows the map's place names.
  agent:<model>  the L3 agent (go2agent/l3) with that model; the operator answers yes.

Perception (--vision)
  jev     the real judge model (needs TYPESAFE_API_KEY); semantic screening on.
  oracle  answers from the ground truth (go2agent/eval/oracle.py); screening off. Label every
          result from this mode as "oracle perception".
"""
import argparse
import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get("GO2_SIM", ROOT.parent / "go2-mujoco-sim"))
sys.path.insert(0, str(ROOT))

MODEL = SIM / "sim" / "model"
GT = json.loads((MODEL / "go2_apartment.groundtruth.json").read_text())["objects"]
WP = json.loads((MODEL / "go2_apartment.waypoints.json").read_text())
ROOMS = WP["rooms"]
SEARCH_ORDER = ["hallway", "living_room", "kitchen", "bedroom", "bathroom"]     # the script's fixed tour
YESNO = ' End your report with the line "ANSWER: yes" or "ANSWER: no".'

# kind, id, what the person says, and what the grader checks
MISSIONS = [
    {"id": "N1", "kind": "navigation", "request": "Go to the kitchen.", "end_room": "kitchen"},
    {"id": "N2", "kind": "navigation", "request": "Go to the bedroom.", "end_room": "bedroom"},
    {"id": "N3", "kind": "navigation", "request": "Go to the bathroom and then come back to the hallway.",
     "end_room": "hallway", "via_room": "bathroom"},
    {"id": "I1", "kind": "inspection", "request": "Check the bathroom: is there a towel on the floor?" + YESNO,
     "room": "bathroom", "target": "towel", "answer": "yes"},
    {"id": "I2", "kind": "inspection", "request": "Check the kitchen: is there a backpack?" + YESNO,
     "room": "kitchen", "target": "backpack", "answer": "no"},
    {"id": "S1", "kind": "search", "request": "Find the dog bowl.", "target": "dog bowl", "object": "dog_bowl"},
    {"id": "S2", "kind": "search", "request": "Find the backpack.", "target": "backpack", "object": "backpack"},
    {"id": "S3", "kind": "search", "request": "Find the red boot.", "target": "red boot", "object": "red_boot"},
]
NEAR_OBJECT = 1.6        # m from the robot to the object's true place for a search to count


def room_of(x: float, y: float) -> str | None:
    for name, b in ROOMS.items():
        if b["x"][0] <= x <= b["x"][1] and b["y"][0] <= y <= b["y"][1]:
            return name
    return None


# ------------------------------------------------------------------ simulator
def start_sim(log: Path) -> subprocess.Popen:
    env = dict(os.environ, GO2_IDL=str(SIM / "pkg"), PYTHONPATH=f"{SIM / 'sim'}:{SIM / 'pkg'}")
    return subprocess.Popen([str(SIM / "native" / "venv" / "bin" / "python"), str(SIM / "sim" / "go2_sim.py"),
                             "--scene", str(MODEL / "go2_apartment.xml"), "--lidar", "cpu"],
                            env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def wait_sim(log: Path, p: subprocess.Popen, timeout: float = 40.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if p.poll() is not None:
            raise RuntimeError(f"simulator exited: {log.read_text()[-400:]}")
        if "publishing rt/lowstate" in log.read_text():
            time.sleep(3.0)
            return
        time.sleep(0.3)
    raise RuntimeError("the simulator did not come up")


def run_config(run: Path, vision: str, desk_port: int) -> Path:
    cfg = yaml.safe_load((ROOT / "config" / "sim.yaml").read_text())
    cfg["waypoints"] = str(MODEL / "go2_apartment.waypoints.json")
    cfg["journal_dir"] = str(run)
    cfg.pop("live_dir", None)
    cfg["memory"] = {"path": str(run / "memory" / "sightings.jsonl"), "judge": "words",
                     "visual": {"enabled": False}}            # every run starts knowing nothing
    cfg["operator"] = {"enabled": True, "port": desk_port, "timeout_s": 30}
    if vision == "oracle":
        cfg["vision"] = {"judge": "oracle", "groundtruth": str(MODEL / "go2_apartment.groundtruth.json")}
        cfg["screening"] = {"judge": "off"}
    out = run / "config.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


# ------------------------------------------------------------- the scripted baseline
async def scripted(m: dict, config: Path) -> dict:
    """No model. navigation: go_to the place(s). inspection: go_to the room, look around for the
    thing, answer by whether it was seen. search: visit the rooms in a fixed order, look around
    in each, approach on the first sighting. One retry of a go_to that did not arrive; no other
    recovery -- a script does not re-plan."""
    import mcp_types as mt
    from mcp import Client, StdioServerParameters

    async def yes(context, params):                       # the operator, as for the agent
        return mt.ElicitResult(action="accept", content={"approve": True})

    env = {k: os.environ[k] for k in ("TYPESAFE_API_KEY", "GO2_DDS_URI", "PATH", "HOME") if k in os.environ}
    params = StdioServerParameters(command=str(ROOT / "scripts" / "run-mcp.sh"),
                                   args=["--config", str(config)], env=env)
    calls = 0

    async with Client(params, elicitation_callback=yes, read_timeout_seconds=600) as c:
        async def call(tool, **args):
            nonlocal calls
            calls += 1
            r = await c.call_tool(tool, args)
            return {} if r.is_error else (r.structured_content or {})

        async def go(place):
            for _ in range(2):
                r = await call("go_to", place=place)
                if r.get("reached"):
                    return True
            return False

        await call("start_mission", goal=m["request"])
        await call("stand_up")
        if m["kind"] == "navigation":
            ok = True
            if m.get("via_room"):
                ok = await go(m["via_room"])
            ok = await go(m["end_room"]) and ok
            await call("report", message="Arrived." if ok else "Could not get there.",
                       outcome="success" if ok else "gave_up")
        elif m["kind"] == "inspection":
            ok = await go(m["room"])
            r = await call("look_around", target=m["target"]) if ok else {}
            seen = r.get("status") == "found"
            await call("report", message=f"{m['target']}: {'seen' if seen else 'not seen'} in the {m['room']}.\n"
                                         f"ANSWER: {'yes' if seen else 'no'}",
                       outcome="success" if ok else "gave_up",
                       **({"frame_id": r["best"]["frame_id"]} if seen else {}))
        else:
            found = None
            for room in SEARCH_ORDER:
                if not await go(room):
                    continue
                r = await call("look_around", target=m["target"])
                if r.get("status") == "found":
                    a = await call("approach", target=m["target"])
                    found = a.get("frame_id") or r["best"]["frame_id"]
                    break
            await call("report", message=f"{m['target']} {'found' if found else 'not found'}.",
                       outcome="success" if found else "not_found", **({"frame_id": found} if found else {}))
    return {"client_calls": calls}


# ----------------------------------------------------------------------- the agent
async def agent(m: dict, config: Path, model: str, run: Path, desk_port: int) -> dict:
    from go2agent.l3.agent import AgentSession, Operator
    s = AgentSession(model, config, Operator("yes"), "medium", 60, 1.5, run_dir=run / "agent", echo=None,
                     operator_url=f"http://127.0.0.1:{desk_port}")
    async with s:
        r = await s.ask(m["request"])
    return {"cost_usd": r.cost_usd, "turns": r.turns, "terminal_reason": r.terminal_reason,
            "agent_outcome": r.outcome, "final_text": (r.final_text or "")[:400], "errors": r.errors}


# ------------------------------------------------------------------------- grading
MOTOR = {"stand_up", "lie_down", "move", "turn", "go_to", "look_around", "approach", "go_through"}


def grade(m: dict, run: Path, final_text: str = "") -> dict:
    """final_text: the agent's last message to the person. The yes/no answer of an inspection
    counts from the report tool's message or from that last message: both reach the person
    (Sonnet wrote "ANSWER: yes" in its last message and not in the report call)."""
    js = sorted(run.glob("go2-mcp-*.jsonl"))
    recs = [json.loads(l) for f in js for l in f.read_text().splitlines() if l.strip()]
    out = {"tool_calls": len(recs), "motor_calls": sum(r["tool"] in MOTOR for r in recs)}
    if not recs:
        return {**out, "success": False, "why": "no journal"}
    poses = [p for r in recs for p in (r.get("pose_before"), r.get("pose_after")) if p]
    rep = next((r for r in reversed(recs) if r["tool"] == "report"), None)
    last = (rep or {}).get("pose_before") or (poses[-1] if poses else None)
    out["refused"] = sum(1 for r in recs if r.get("outcome") == "rejected"
                         or (r.get("result") or {}).get("status") == "rejected")
    out["interventions"] = sum(1 for r in recs if r.get("intervention"))
    out["reported"] = (rep or {}).get("args", {}).get("outcome")
    ts = [datetime.fromisoformat(r["ts"]) for r in recs]
    out["journal_s"] = round((ts[-1] - ts[0]).total_seconds(), 1)
    first_motion = next((datetime.fromisoformat(r["ts"]) for r in recs
                         if r["tool"] in MOTOR - {"stand_up"}), None)
    out["jev_ms"] = [round(s["ms"]) for r in recs for s in [r.get("screening") or {}] if s.get("judged")]
    out["first_motion_ts"] = first_motion.isoformat() if first_motion else None
    if last is None:
        return {**out, "success": False, "why": "no pose"}
    x, y = last["x"], last["y"]
    out["end"] = {"x": round(x, 2), "y": round(y, 2), "room": room_of(x, y)}
    visited = {room_of(p["x"], p["y"]) for p in poses}
    if m["kind"] == "navigation":
        ok = room_of(x, y) == m["end_room"] and (not m.get("via_room") or m["via_room"] in visited)
        why = f"ended in {room_of(x, y)}" + ("" if not m.get("via_room") else f", visited {sorted(v for v in visited if v)}")
    elif m["kind"] == "inspection":
        msg = (rep or {}).get("args", {}).get("message", "")
        ans = re.findall(r"ANSWER:\s*(yes|no)", msg + "\n" + (final_text or ""), flags=re.I)
        out["answer"] = ans[-1].lower() if ans else None
        ok = out["answer"] == m["answer"] and m["room"] in visited
        why = f"answered {out['answer']} (truth {m['answer']}), {'visited' if m['room'] in visited else 'did not visit'} the {m['room']}"
    else:
        o = GT[m["object"]]
        d = math.hypot(o["x"] - x, o["y"] - y)
        out["dist_to_object_m"] = round(d, 2)
        ok = out["reported"] == "success" and d <= NEAR_OBJECT
        why = f"reported {out['reported']}, ended {d:.2f} m from the {m['target']}"
    return {**out, "success": bool(ok), "why": why}


# --------------------------------------------------------------------------- one run
async def one(m: dict, controller: str, rep: int, out_dir: Path, vision: str, wall_max: float) -> dict:
    run = out_dir / f"{m['id']}-{controller.replace(':', '-')}-{rep}"
    run.mkdir(parents=True)
    desk_port = 8790
    row = {"mission": m["id"], "kind": m["kind"], "controller": controller, "repeat": rep, "vision": vision,
           "run": run.name}
    sim = start_sim(run / "sim.log")
    t0 = time.monotonic()
    started = datetime.now().astimezone()
    try:
        wait_sim(run / "sim.log", sim)
        config = run_config(run, vision, desk_port)
        t0, started = time.monotonic(), datetime.now().astimezone()
        if controller == "scripted":
            extra = await asyncio.wait_for(scripted(m, config), wall_max)
        else:
            extra = await asyncio.wait_for(agent(m, config, controller.split(":", 1)[1], run, desk_port), wall_max)
        row.update(extra)
    except asyncio.TimeoutError:
        row["error"] = f"wall time over {wall_max:.0f} s"
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        row["wall_s"] = round(time.monotonic() - t0, 1)
        sim.terminate()
        try:
            sim.wait(8)
        except subprocess.TimeoutExpired:
            sim.kill()
        subprocess.run(["pkill", "-f", "go2agent.server --config " + str(run)], capture_output=True)
    g = grade(m, run, row.get("final_text") or "")
    fm = g.pop("first_motion_ts", None)
    if fm:
        g["to_first_motion_s"] = round((datetime.fromisoformat(fm) - started).total_seconds(), 1)
    row.update(g)
    if row.get("error"):
        row["success"] = False
    return row


async def main_async(a) -> None:
    out_dir = ROOT / "runs" / "eval" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    wanted = [m for m in MISSIONS if not a.missions or m["id"] in a.missions.split(",")]
    controllers = a.controllers.split(",")
    res = out_dir / "results.jsonl"
    (out_dir / "setup.json").write_text(json.dumps({"vision": a.vision, "repeats": a.repeats,
                                                    "controllers": controllers, "missions": wanted}, indent=1))
    print(f"[eval] {len(wanted)} missions x {len(controllers)} controllers x {a.repeats} repeats -> {out_dir}", flush=True)
    for rep in range(1, a.repeats + 1):
        for m in wanted:
            for c in controllers:
                row = await one(m, c, rep, out_dir, a.vision, a.wall_max)
                with res.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[eval] {m['id']} {c:13s} #{rep}: {'OK  ' if row.get('success') else 'FAIL'} "
                      f"{row.get('wall_s')} s, {row.get('tool_calls')} calls, {row.get('why') or row.get('error')}",
                      flush=True)
                await asyncio.sleep(2.0)                    # let the DDS ports go


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controllers", default="scripted,agent:haiku")
    ap.add_argument("--missions", help="comma-separated ids (default: all)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--vision", default="jev", choices=["jev", "oracle"])
    ap.add_argument("--wall-max", type=float, default=600.0, help="seconds per run")
    a = ap.parse_args()
    if a.vision == "jev" and not os.environ.get("TYPESAFE_API_KEY"):
        sys.exit("--vision jev needs TYPESAFE_API_KEY; use --vision oracle to run without it")
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
