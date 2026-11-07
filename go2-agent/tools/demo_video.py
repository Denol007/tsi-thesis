#!/usr/bin/env python3
"""A demo video: the robot's own camera on a tour of the apartment, with what
Jev sees in each frame, next to a top-down view of the map, the LiDAR
obstacles and the path.

Three steps, each re-runnable on its own:

  record   start a headless simulator (the apartment plus a few things lying
           on the routes), drive a go_to tour through the MCP server, and
           save camera frames (10 Hz), the pose, the obstacle map and the
           go_to progress
  jev      one Jev request per frame: Noul "is X in `frame`?" and Box "X in
           `frame`" for each of the 12 objects (jev-1.14.0, pinned)
  render   camera with Jev boxes | map, as an MP4 (ffmpeg)

  scripts/run-tool.sh tools/demo_video.py record runs/demo
  scripts/run-tool.sh tools/demo_video.py record runs/search --mission search   # needs the Jev key
  TYPESAFE_API_KEY=... scripts/run-tool.sh tools/demo_video.py jev runs/demo
  scripts/run-tool.sh tools/demo_video.py render runs/demo

The ground-truth object file is not read anywhere here: the boxes are Jev's.
"""
import argparse
import asyncio
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parent / "go2-mujoco-sim"
APARTMENT = SIM / "sim" / "model" / "go2_apartment.xml"
WAYPOINTS = SIM / "sim" / "model" / "go2_apartment.waypoints.json"
TOUR = ["shoe_rack", "bedroom", "kitchen", "sofa", "tv", "bathroom", "front_door"]
# A search mission: look around for a thing, walk up to it, go on to the next room.
SEARCH = [("look_around", {"target": "white sneaker"}),
          ("approach", {"target": "white sneaker", "stop_at": "close"}),
          ("go_to", {"place": "bedroom"}),
          ("look_around", {"target": "red boot"}),
          ("approach", {"target": "red boot", "stop_at": "near"}),
          ("go_to", {"place": "sofa"}),
          ("look_around", {"target": "blue backpack"}),
          ("approach", {"target": "blue backpack", "stop_at": "near"}),
          ("go_to", {"place": "kitchen"}),
          ("look_around", {"target": "dog bowl"}),
          ("approach", {"target": "dog bowl", "stop_at": "near"})]
# Two missions with the whole stack (Jev for vision, screening and recall; Qdrant in Docker):
# the first searches for one thing, the second asks for a thing the robot only saw on the way.
RECALL = [("say", {"text": "Person: Find my blue backpack."}),
          ("start_mission", {"goal": "Find my blue backpack."}),
          ("recall_object", {"query": "blue backpack"}),
          ("go_to", {"place": "sofa"}),
          ("look_around", {"target": "blue backpack"}),
          ("approach", {"target": "blue backpack", "stop_at": "near"}),
          ("report", {"message": "Your blue backpack is in the living room, in the corner past the sofa.",
                      "outcome": "success", "frame_id": "@approach.frame_id"}),
          ("go_to", {"place": "hallway"}),
          ("say", {"text": "Person: Where is the toy dinosaur? Take me to it."}),
          ("start_mission", {"goal": "Find the toy dinosaur."}),
          ("recall_object", {"query": "toy dinosaur"}),
          ("go_to", {"place": "@recall.place"}),
          ("look_around", {"target": "toy dinosaur"}),
          ("approach", {"target": "toy dinosaur", "stop_at": "near"}),
          ("report", {"message": "The toy dinosaur is here, on the living room floor.", "outcome": "success",
                      "frame_id": "@approach.frame_id"})]
CLUTTER = [(-0.65, 0.0, 0.15, 0.15, 0.20), (3.75, -0.40, 0.12, 0.06, 0.04)]   # x y, half sizes
FPS = 10
HFOV = 2 * math.degrees(math.atan(math.tan(math.radians(29)) * 16 / 9))     # fovy 58, 16:9

WHAT = {   # the same phrasing as jev-bench/vision.py
    "sneakers": "a white sneaker (shoe)", "red_boot": "a red boot", "backpack": "a blue backpack",
    "teddy_bear": "a teddy bear", "mug": "a mug or cup", "laptop": "a laptop computer",
    "alarm_clock": "an alarm clock", "toy_dino": "a small toy dinosaur", "dog_bowl": "a dog bowl",
    "towel": "a folded towel", "basket": "a woven basket", "plant_pot": "a flower pot",
}
MODEL = "jev-1.14.0"
SHOW_P = 0.5


# ----------------------------------------------------------------- record
def clutter_scene() -> Path:
    out = APARTMENT.with_name("go2_apartment_demo.xml")
    geoms = "".join(f'<geom name="demo_clutter_{k}" type="box" size="{hx} {hy} {hz}" '
                    f'pos="{x} {y} {hz}" rgba="0.55 0.35 0.2 1"/>\n'
                    for k, (x, y, hx, hy, hz) in enumerate(CLUTTER))
    xml = APARTMENT.read_text()
    i = xml.rindex("</worldbody>")
    out.write_text(xml[:i] + geoms + xml[i:])
    return out


def record(out: Path, steps: list[tuple[str, dict]], clutter: bool = True, full: bool = False) -> None:
    """full: the whole stack -- Jev screening every motion (an operator who says yes when
    asked), Jev recall, and the visual memory in the Docker Qdrant (a fresh collection)."""
    import anyio
    from mcp import Client

    from go2agent.backend.go2 import Go2Backend
    from go2agent.nav.grid import ObstacleGrid
    from go2agent.server import build_server
    from go2agent.world import World

    (out / "frames").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GO2_IDL=str(SIM / "pkg"), PYTHONPATH=f"{SIM / 'sim'}:{SIM / 'pkg'}")
    sim = subprocess.Popen([str(SIM / "native" / "venv" / "bin" / "python"), str(SIM / "sim" / "go2_sim.py"),
                            "--scene", str(clutter_scene() if clutter else APARTMENT), "--lidar", "cpu"],
                           env=env, stdout=open(out / "sim.log", "w"), stderr=subprocess.STDOUT)
    meta = open(out / "frames.jsonl", "w")
    events = open(out / "events.jsonl", "w")
    t0 = time.monotonic()

    def event(**kw):
        events.write(json.dumps({"t": round(time.monotonic() - t0, 3), **kw}) + "\n")
        events.flush()

    try:
        backend = Go2Backend("lo0").start()
        backend.wait_connected(20)
        world = World.load(WAYPOINTS)
        grid = ObstacleGrid(world)                       # our own copy, for the map panel
        backend.cloud_listeners.append(grid.integrate)
        visual = None
        if full:
            from go2agent.memory import JevRecall, SightingMemory
            from go2agent.memory.visual import ClipEmbedder, VisualMemory
            from go2agent.safety import JevScreen
            visual = VisualMemory(out / "memory" / "frames", ClipEmbedder(), url="http://localhost:6333",
                                  collection=f"demo_{int(time.time())}")
            server = build_server(backend, world, screen=JevScreen(), recall=JevRecall(), visual=visual,
                                  memory=SightingMemory(world, out / "memory" / "sightings.jsonl"))
        else:
            server = build_server(backend, world)
        stop = threading.Event()
        occ_snaps = {}

        def camera():
            n = 0
            nxt = time.monotonic()
            while not stop.is_set():
                code, data = backend.video.GetImageSample()
                s = backend.state()
                t = time.monotonic() - t0
                if code == 0:
                    name = f"{n:05d}.jpg"
                    (out / "frames" / name).write_bytes(bytes(data))
                    meta.write(json.dumps({"i": n, "t": round(t, 3), "frame": name, "x": s.x, "y": s.y,
                                           "yaw": s.yaw_deg, "speed": s.speed, "mode": s.mode,
                                           "qdrant": visual.indexed if visual else None}) + "\n")
                    if n % 5 == 0:                       # the obstacle map at 2 Hz
                        tall, low = grid.occupied()
                        occ_snaps[f"tall_{n}"] = np.packbits(tall)
                        occ_snaps[f"low_{n}"] = np.packbits(low)
                    n += 1
                nxt += 1.0 / FPS
                time.sleep(max(0.0, nxt - time.monotonic()))

        async def operator(context, params):
            """The person behind the client: says yes when the safety check asks."""
            import mcp_types as mt
            event(kind="operator", message=params.message)
            return mt.ElicitResult(action="accept", content={"approve": True})

        last: dict = {}

        def resolve(args: dict) -> dict:
            out = {}
            for k, v in args.items():
                if v == "@approach.frame_id":
                    v = (last.get("approach") or {}).get("frame_id")
                elif v == "@recall.place":
                    best = (last.get("recall_object") or {}).get("best") or {}
                    v = best.get("near") or best.get("room") or "hallway"
                out[k] = v
            return out

        async def tour_run():
            async with Client(server, elicitation_callback=operator) as c:
                event(kind="tool", name="stand_up", args={})
                await c.call_tool("stand_up", {})
                await anyio.sleep(1.0)
                for name, args in steps:
                    if name == "say":
                        event(kind="say", text=args["text"])
                        print(args["text"], flush=True)
                        await anyio.sleep(2.0)
                        continue
                    args = resolve(args)
                    event(kind="tool", name=name, args=args)

                    async def progress(p, total, message):
                        event(kind="progress", message=message)

                    t = time.monotonic()
                    res = await c.call_tool(name, args, progress_callback=progress)
                    if res.is_error:
                        event(kind="done", name=name, status="error", detail=res.content[0].text[:120], mark=None)
                        print(f"{name} {args}: ERROR {res.content[0].text[:200]}", flush=True)
                        continue
                    r = res.structured_content
                    last[name] = r
                    mark = None
                    if name == "look_around" and r.get("best"):
                        b = r["best"]
                        mark = {"target": b["target"], "x": b["x"], "y": b["y"], "p": b["visible"]}
                    elif name == "approach":
                        seen = [x for x in r["sightings"] if x["seen"] and x["x"] is not None]
                        if seen:
                            mark = {"target": args["target"], "x": seen[-1]["x"], "y": seen[-1]["y"],
                                    "p": seen[-1]["visible"]}
                    detail = r.get("detail") or r.get("answer") or r.get("message") or r.get("goal") or ""
                    status = r.get("status") or ("found" if r.get("found") else
                                                 "not found" if "found" in r else "ok")
                    if name == "approach" and r.get("final_distance_m") is not None:
                        detail = f"{r['final_distance_m']:.2f} m from {args['target']}"
                    extra = {}
                    if name == "recall_object":
                        extra = {"method": r["method"], "frames_checked": r["frames_checked"],
                                 "photo": (r.get("best") or {}).get("frame_id")}
                        b = r.get("best")
                        if b:
                            mark = {"target": args["query"], "x": b["x"], "y": b["y"], "p": b["p"]}
                    event(kind="done", name=name, status=status, detail=detail, mark=mark, **extra)
                    print(f"{name} {args}: {status} ({time.monotonic() - t:.1f} s) {detail}", flush=True)
                    await anyio.sleep(1.5)               # a moment to look

        th = threading.Thread(target=camera, daemon=True)
        th.start()
        try:
            anyio.run(tour_run)
        finally:
            stop.set()
            th.join()
            if visual is not None:
                visual.flush()
            np.savez_compressed(out / "occupancy.npz", shape=np.array(grid.last.shape),
                                origin=np.array([grid.x0, grid.y0]), **occ_snaps)
            (out / "world.json").write_text(json.dumps(world.to_json()))
    finally:
        meta.close()
        events.close()
        sim.terminate()
        sim.wait(5)


# -------------------------------------------------------------------- jev
async def jev(out: Path, every: int, concurrency: int) -> None:
    from typesafe_sdk import AsyncTypeSafeClient, Box, Image as JImage, Noul

    rows = [json.loads(l) for l in open(out / "frames.jsonl")][::every]
    done = {}
    path = out / "jev.jsonl"
    if path.exists():
        done = {json.loads(l)["frame"] for l in open(path)}
    todo = [r for r in rows if r["frame"] not in done]
    print(f"{len(todo)} frames to ask ({len(done)} done already)", flush=True)
    q = {f"see_{k}": Noul(instructions=f"Is there {w} in `frame`?") for k, w in WHAT.items()}
    q.update({f"box_{k}": Box(instructions=f"{w} in `frame`") for k, w in WHAT.items()})
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    tokens = [0]

    async def ask(client, row, f):
        async with sem:
            jpeg = (out / "frames" / row["frame"]).read_bytes()
            for attempt in range(3):
                try:
                    r = await client.system_one(state={"frame": JImage(jpeg)}, questions=q, model=MODEL,
                                                extra_headers={"TypeSafe-Danger-Zone-Images": "true"})
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"{row['frame']}: {e!r}", flush=True)
                        return
                    await asyncio.sleep(2 * (attempt + 1))
        ans = {}
        for k, a in r.answers.items():
            if a.type == "noul":
                ans[k] = a.noul
            elif a.type == "box":
                b = a.box
                ans[k] = [b.left, b.top, b.right, b.bottom]
        async with lock:
            tokens[0] += r.usage.input_tokens
            f.write(json.dumps({"frame": row["frame"], "model": r.model, "answers": ans}) + "\n")
            f.flush()

    t = time.time()
    with open(path, "a") as f:
        async with AsyncTypeSafeClient() as client:
            await asyncio.gather(*(ask(client, r, f) for r in todo))
    print(f"done in {time.time() - t:.0f} s, {tokens[0]} input tokens "
          f"(~${tokens[0] * 0.042 / 1e6:.2f})", flush=True)


# ----------------------------------------------------------------- render
def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


class MapPanel:
    def __init__(self, out: Path, size=720):
        self.size = size
        self.world = json.loads((out / "world.json").read_text())
        occ = np.load(out / "occupancy.npz")
        self.occ = occ
        self.shape = tuple(occ["shape"])
        self.ox, self.oy = occ["origin"]
        xs = [v for r in self.world["rooms"].values() for v in r["x"]]
        ys = [v for r in self.world["rooms"].values() for v in r["y"]]
        self.x0, self.x1, self.y0, self.y1 = min(xs) - 0.3, max(xs) + 0.3, min(ys) - 0.3, max(ys) + 0.3
        self.s = min((size - 40) / (self.x1 - self.x0), (size - 120) / (self.y1 - self.y0))
        self.top = 70
        self.f, self.fs = font(18), font(13)

    def px(self, x, y):
        return (20 + (x - self.x0) * self.s, self.top + (self.y1 - y) * self.s)

    def occupancy(self, i):
        k = (i // 5) * 5
        while k >= 0 and f"tall_{k}" not in self.occ:
            k -= 5
        if k < 0:
            return None, None
        n = self.shape[0] * self.shape[1]
        unpack = lambda a: np.unpackbits(a)[:n].reshape(self.shape).astype(bool)
        return unpack(self.occ[f"tall_{k}"]), unpack(self.occ[f"low_{k}"])

    def draw(self, row, trail, title, sub, target=None, marks=(), qdrant=None):
        im = Image.new("RGB", (self.size, self.size), (24, 26, 30))
        d = ImageDraw.Draw(im)
        for name, r in self.world["rooms"].items():
            a, b = self.px(r["x"][0], r["y"][1]), self.px(r["x"][1], r["y"][0])
            d.rectangle([a, b], fill=(38, 41, 47), outline=(70, 74, 82))
            d.text((a[0] + 5, a[1] + 4), name.replace("_", " "), font=self.fs, fill=(120, 126, 136))
        tall, low = self.occupancy(row["i"])
        if tall is not None:
            c = max(1, int(round(0.05 * self.s)))
            for grid, col in ((tall, (210, 210, 215)), (low, (240, 170, 60))):
                for i, j in zip(*np.nonzero(grid)):
                    x, y = self.ox + (i + 0.5) * 0.05, self.oy + (j + 0.5) * 0.05
                    p = self.px(x, y)
                    d.rectangle([p[0] - c / 2, p[1] - c / 2, p[0] + c / 2, p[1] + c / 2], fill=col)
        for p in self.world["places"]:
            q = self.px(p["x"], p["y"])
            if p["name"] == target:
                d.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], outline=(255, 210, 0), width=3)
                d.text((q[0] + 10, q[1] - 8), p["name"].replace("_", " "), font=self.fs, fill=(255, 210, 0))
            d.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=(90, 140, 220))
        if len(trail) > 1:
            d.line([self.px(x, y) for x, y in trail], fill=(80, 200, 120), width=2)
        for m in marks:                                  # where Jev + geometry put what was found
            q = self.px(m["x"], m["y"])
            d.line([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=(255, 90, 200), width=3)
            d.line([q[0] - 7, q[1] + 7, q[0] + 7, q[1] - 7], fill=(255, 90, 200), width=3)
            d.text((q[0] + 10, q[1] - 8), m["target"], font=self.fs, fill=(255, 90, 200))
        x, y, yaw = row["x"], row["y"], math.radians(row["yaw"])
        c = self.px(x, y)
        reach = 2.0 * self.s
        a0, a1 = yaw - math.radians(HFOV / 2), yaw + math.radians(HFOV / 2)
        wedge = [c, (c[0] + reach * math.cos(a0), c[1] - reach * math.sin(a0)),
                 (c[0] + reach * math.cos(a1), c[1] - reach * math.sin(a1))]
        glass = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(glass).polygon(wedge, fill=(80, 200, 120, 55), outline=(80, 200, 120, 200))
        im = Image.alpha_composite(im.convert("RGBA"), glass).convert("RGB")
        d = ImageDraw.Draw(im)
        r = 0.2 * self.s
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(80, 200, 120))
        d.line([c, (c[0] + r * 1.6 * math.cos(yaw), c[1] - r * 1.6 * math.sin(yaw))], fill=(20, 20, 20), width=3)
        d.text((20, 14), title, font=self.f, fill=(235, 235, 240))
        d.text((20, 40), sub, font=self.fs, fill=(160, 166, 176))
        if qdrant is not None:
            d.text((20, self.size - 50), f"visual memory: {qdrant} frames in Qdrant (CLIP, Docker)",
                   font=self.fs, fill=(120, 200, 255))
        d.text((20, self.size - 26), "LiDAR: white = tall obstacle, orange = low (feet only)",
               font=self.fs, fill=(140, 146, 156))
        return im


def render(out: Path, speed: float, preview: int | None = None) -> Path:
    """The MP4; with `preview`, only that frame as a PNG."""
    rows = [json.loads(l) for l in open(out / "frames.jsonl")]
    events = [json.loads(l) for l in open(out / "events.jsonl")]
    jev = {}
    if (out / "jev.jsonl").exists():
        for l in open(out / "jev.jsonl"):
            r = json.loads(l)
            jev[r["frame"]] = r["answers"]
    panel = MapPanel(out)
    f_big, f_lab = font(22), font(20)
    video = out / f"{out.name}.mp4"
    # The camera thread aims at FPS but falls behind when the machine is busy (CLIP, Jev):
    # play the frames at the rate they were really taken, times `speed`.
    real_fps = (len(rows) - 1) / max(rows[-1]["t"] - rows[0]["t"], 1e-3) if len(rows) > 1 else FPS
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "2000x720", "-r", f"{real_fps * speed:.3f}", "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(video)],
                          stdin=subprocess.PIPE) if preview is None else None
    trail, ev_i, last_jev = [], 0, None
    title, sub, target, looking_for, marks = "standing up", "", None, None, {}
    banner, banner_until, inset, inset_until, inset_caption = None, -1.0, None, -1.0, ""
    photos = [out / "memory" / "frames", out / "memory" / "photos"]
    stop_words = {"a", "an", "or", "the", "(shoe)"}

    def is_target(k):
        if not looking_for:
            return False
        return bool(set(looking_for.lower().split()) & (set(WHAT[k].lower().split()) - stop_words))
    for row in rows:
        while ev_i < len(events) and events[ev_i]["t"] <= row["t"]:
            e = events[ev_i]
            if e["kind"] == "go_to":                       # recordings before the search mission
                title, sub, target = f"go_to {e['place']}", "planning", e["place"]
            elif e["kind"] == "tool":
                args = e.get("args") or {}
                title = e["name"] + (" " + " ".join(str(v) for v in args.values()) if args else "")
                sub = ""
                if e["name"] == "go_to":
                    target, looking_for = args["place"], None
                elif "target" in args:
                    target, looking_for = None, args["target"]
            elif e["kind"] == "progress":
                sub = e["message"]
            elif e["kind"] == "say":
                banner, banner_until = e["text"], e["t"] + 8.0
            elif e["kind"] == "operator":
                banner, banner_until = "Operator asked, said yes: " + e["message"][:90], e["t"] + 5.0
            elif e["kind"] == "done":
                sub = f"{e['status']}: {e['detail'][:70]}"
                if e.get("name") == "recall_object":
                    how = {"frames": "Qdrant -> Jev on the frames", "jev": "Jev over what it found before",
                           "words": "matching words"}.get(e.get("method"), "")
                    banner, banner_until = f"Memory ({how}): {e['detail'][:110]}", e["t"] + 8.0
                    ph = next((d / f"{e['photo']}.jpg" for d in photos if e.get("photo") and (d / f"{e['photo']}.jpg").exists()), None)
                    if ph is not None:
                        inset, inset_until = Image.open(ph).convert("RGB").resize((448, 252)), e["t"] + 8.0
                        inset_caption = f"from memory ({e.get('frames_checked', 0)} frames checked)"
                if e.get("mark"):
                    marks[e["mark"]["target"]] = e["mark"]
            ev_i += 1
        trail.append((row["x"], row["y"]))
        cam = Image.open(out / "frames" / row["frame"]).convert("RGB")
        d = ImageDraw.Draw(cam)
        ans = jev.get(row["frame"], last_jev)
        if row["frame"] in jev:
            last_jev = ans
        seen = []
        if ans:
            for k in WHAT:
                p = ans.get(f"see_{k}")
                b = ans.get(f"box_{k}")
                if p is None or p < SHOW_P or not b:
                    continue
                l, t, r, bt = b
                if max(l, t, r, bt) <= 1.0:                     # normalised -> pixels
                    l, r, t, bt = l * cam.width, r * cam.width, t * cam.height, bt * cam.height
                hit = is_target(k)
                col = (80, 230, 120) if hit else (255, 210, 0)
                d.rectangle([l, t, r, bt], outline=col, width=7 if hit else 4)
                label = ("TARGET  " if hit else "") + f"{k.replace('_', ' ')}  p={p:.2f}"
                tw = d.textlength(label, font=f_lab)
                lx, ly = min(l, cam.width - tw - 12), max(40, t - 28)      # keep the label in frame
                d.rectangle([lx, ly, lx + tw + 12, ly + 28], fill=col)
                d.text((lx + 6, ly + 3), label, font=f_lab, fill=(0, 0, 0))
                seen.append(f"{k.replace('_', ' ')} {p:.2f}")
        d.rectangle([0, 0, cam.width, 40], fill=(0, 0, 0))
        d.text((12, 8), f"front camera  t={row['t']:.1f}s  {speed:g}x   Jev {MODEL}: "
               + (", ".join(seen) if seen else "nothing it is sure of"), font=f_big, fill=(255, 255, 255))
        if banner and row["t"] <= banner_until:
            w = d.textlength(banner, font=f_lab) + 24
            d.rectangle([0, cam.height - 52, min(cam.width, w), cam.height], fill=(20, 60, 140))
            d.text((12, cam.height - 42), banner, font=f_lab, fill=(255, 255, 255))
        if inset is not None and row["t"] <= inset_until:
            x0, y0 = cam.width - inset.width - 16, 56
            d.rectangle([x0 - 4, y0 - 30, x0 + inset.width + 4, y0 + inset.height + 4], fill=(255, 90, 200))
            cam.paste(inset, (x0, y0))
            d.text((x0 + 6, y0 - 27), inset_caption, font=f_lab, fill=(0, 0, 0))
        mp = panel.draw(row, trail, title, sub, target, list(marks.values()), row.get("qdrant"))
        frame = Image.new("RGB", (2000, 720))
        frame.paste(cam.resize((1280, 720)), (0, 0))
        frame.paste(mp, (1280, 0))
        if preview is not None:
            if row["i"] == preview:
                frame.save(out / "preview.png")
                return out / "preview.png"
            continue
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()
    return video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["record", "jev", "render", "all"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--mission", choices=["tour", "search", "recall"], default="tour",
                    help="tour: go_to the places; search: look_around + approach things, room by room; "
                         "recall: two missions with the whole stack, the second answered from memory")
    ap.add_argument("--tour", nargs="+", default=TOUR, help="places for the tour mission")
    ap.add_argument("--every", type=int, default=1, help="ask Jev about every n-th frame")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed of the video")
    ap.add_argument("--preview", type=int, help="render only this frame, to preview.png")
    a = ap.parse_args()
    if a.step in ("record", "all"):
        if a.mission == "search":
            record(a.out, SEARCH, clutter=False)
        elif a.mission == "recall":
            record(a.out, RECALL, clutter=False, full=True)
        else:
            record(a.out, [("go_to", {"place": p}) for p in a.tour])
    if a.step in ("jev", "all"):
        asyncio.run(jev(a.out, a.every, a.concurrency))
    if a.step in ("render", "all"):
        print(render(a.out, a.speed, a.preview))


if __name__ == "__main__":
    sys.exit(main())
