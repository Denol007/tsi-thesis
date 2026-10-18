#!/usr/bin/env python3
"""Jev on camera frames: can it see what is there, and where?

Runs against the labelled apartment frames from vision_dataset.py. One request
per frame (speculative fan-out): a Noul "is <object> in `frame`?" for each of
the 12 objects, a Box for up to two objects that really are in view, and a
Choice for the room.

  python vision.py run       # calls the API, writes results/vision_<config>.jsonl
  python vision.py report    # metrics from those files -> stdout + results/vision_summary.json

Configs (pinned model versions, not aliases):
  A  jev-1.14.0, 1280x720, all frames
  B  jev-1.14.0,  640x360, first 80 frames   (does a smaller frame lose much?)
  C  jev-1.13.0, 1280x720, first 80 frames   (no Box: 1.14 only)
plus a sequential latency pass, 20 requests at each resolution.
"""
import asyncio, io, json, math, sys, time
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from typesafe_sdk import AsyncTypeSafeClient, Box, Choice, Image, Noul

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "vision"
RES = HERE / "results"
HEADERS = {"TypeSafe-Danger-Zone-Images": "true"}
POS_PX, NEG_PX = 600, 0          # >= 600 px at 1280x720 counts as visible; 0 as absent
CONCURRENCY = 4

# Pre-registered phrasing, written once and not tuned on the results.
WHAT = {
    "sneakers":    "a white sneaker (shoe)",
    "red_boot":    "a red boot",
    "backpack":    "a blue backpack",
    "teddy_bear":  "a teddy bear",
    "mug":         "a mug or cup",
    "laptop":      "a laptop computer",
    "alarm_clock": "an alarm clock",
    "toy_dino":    "a small toy dinosaur",
    "dog_bowl":    "a dog bowl",
    "towel":       "a folded towel",
    "basket":      "a woven basket",
    "plant_pot":   "a flower pot",
}
ROOMS = {
    "hallway": "An entrance hall or corridor.",
    "living_room": "A living room with a sofa, TV or coffee table.",
    "kitchen": "A kitchen.",
    "bedroom": "A bedroom.",
    "bathroom": "A bathroom.",
}
CONFIGS = {
    "A": {"model": "jev-1.14.0", "size": (1280, 720), "frames": None, "box": True},
    "B": {"model": "jev-1.14.0", "size": (640, 360), "frames": 80, "box": True},
    "C": {"model": "jev-1.13.0", "size": (1280, 720), "frames": 80, "box": False},
}


def load():
    return [json.loads(line) for line in open(DATA / "labels.jsonl")]


def image(row, size):
    im = PILImage.open(DATA / row["frame"])
    if im.size != size:
        im = im.resize(size, PILImage.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return Image(buf.getvalue())


def box_targets(row):
    seen = sorted(((o["px"], k) for k, o in row["objects"].items() if o["px"] >= POS_PX), reverse=True)
    return [k for _, k in seen[:2]]


def questions(row, with_box):
    q = {f"see_{k}": Noul(instructions=f"Is there {w} in `frame`?") for k, w in WHAT.items()}
    q["room"] = Choice(instructions="Which room of a home is shown in `frame`?", criteria=ROOMS)
    if with_box:
        for k in box_targets(row):
            q[f"box_{k}"] = Box(instructions=f"{WHAT[k]} in `frame`")
    return q


async def ask(client, row, cfg, sem):
    async with sem:
        t = time.perf_counter()
        r = await client.system_one(state={"frame": image(row, cfg["size"])},
                                    questions=questions(row, cfg["box"]),
                                    model=cfg["model"], extra_headers=HEADERS)
        ms = (time.perf_counter() - t) * 1000
    out = {"frame": row["frame"], "model": r.model, "ms": round(ms, 1),
           "input_tokens": r.usage.input_tokens, "answers": {}}
    for k, a in r.answers.items():
        if a.type == "noul":
            out["answers"][k] = {"p": a.noul}
        elif a.type == "box":
            b = a.box
            out["answers"][k] = {"box": {"left": b.left, "right": b.right, "top": b.top, "bottom": b.bottom},
                                 "confidence": a.confidence}
        elif a.type == "choice":
            out["answers"][k] = {"choice": a.choice, "confidence": a.confidence}
    return out


async def run():
    rows = load()
    RES.mkdir(exist_ok=True)
    async with AsyncTypeSafeClient() as client:
        for name, cfg in CONFIGS.items():
            sel = rows[: cfg["frames"]] if cfg["frames"] else rows
            sem = asyncio.Semaphore(CONCURRENCY)
            t = time.time()
            res = await asyncio.gather(*(ask(client, r, cfg, sem) for r in sel), return_exceptions=True)
            ok = [x for x in res if not isinstance(x, Exception)]
            errs = [repr(x) for x in res if isinstance(x, Exception)]
            with open(RES / f"vision_{name}.jsonl", "w") as f:
                for x in ok:
                    f.write(json.dumps(x) + "\n")
            print(f"[{name}] {len(ok)}/{len(sel)} ok in {time.time() - t:.0f}s"
                  + (f"; first error: {errs[0]}" if errs else ""), flush=True)
        # latency without concurrency
        lat = {}
        for size in ((1280, 720), (640, 360)):
            cfg = {"model": "jev-1.14.0", "size": size, "box": True}
            sem = asyncio.Semaphore(1)
            ms = [(await ask(client, r, cfg, sem))["ms"] for r in rows[:20]]
            lat[f"{size[0]}x{size[1]}"] = ms
            print(f"[latency {size[0]}x{size[1]}] p50 {np.median(ms):.0f} ms", flush=True)
        (RES / "vision_latency.json").write_text(json.dumps(lat, indent=1))


# ------------------------------------------------------------------ report
def auroc(pos, neg):
    """Probability that a random positive scores above a random negative."""
    if not pos or not neg:
        return float("nan")
    p, n = np.array(pos), np.array(neg)
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def ece(probs, labels, bins=10):
    probs, labels = np.array(probs), np.array(labels, dtype=float)
    e = 0.0
    for i in range(bins):
        m = (probs >= i / bins) & (probs < (i + 1) / bins if i < bins - 1 else probs <= 1)
        if m.any():
            e += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(e)


def iou(a, b):
    ix = max(0.0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
    iy = max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
    inter = ix * iy
    ua = (a["right"] - a["left"]) * (a["bottom"] - a["top"]) + (b["right"] - b["left"]) * (b["bottom"] - b["top"]) - inter
    return inter / ua if ua > 0 else 0.0


def size_bucket(px):
    return "small (600-3k px)" if px < 3000 else "medium (3k-20k px)" if px < 20000 else "large (20k+ px)"


def report():
    rows = {r["frame"]: r for r in load()}
    summary = {}
    for name in CONFIGS:
        f = RES / f"vision_{name}.jsonl"
        if not f.exists():
            continue
        res = [json.loads(line) for line in open(f)]
        pos, neg, probs, labels = [], [], [], []
        per_obj = {k: ([], []) for k in WHAT}
        recall_by_size = {}
        for r in res:
            lab = rows[r["frame"]]["objects"]
            for k in WHAT:
                p = r["answers"][f"see_{k}"]["p"]
                px = lab[k]["px"]
                if px >= POS_PX:
                    pos.append(p); per_obj[k][0].append(p); probs.append(p); labels.append(1)
                    recall_by_size.setdefault(size_bucket(px), []).append(p >= 0.5)
                elif px == NEG_PX:
                    neg.append(p); per_obj[k][1].append(p); probs.append(p); labels.append(0)
        tp = sum(p >= 0.5 for p in pos); fp = sum(p >= 0.5 for p in neg)
        ious, confs, iou_by_size = [], [], {}
        for r in res:
            lab = rows[r["frame"]]["objects"]
            for key, a in r["answers"].items():
                if key.startswith("box_"):
                    k = key[4:]
                    v = iou(a["box"], lab[k]["box"])
                    ious.append(v); confs.append(a["confidence"])
                    iou_by_size.setdefault(size_bucket(lab[k]["px"]), []).append(v)
        room_ok = [r["answers"]["room"]["choice"] == rows[r["frame"]]["room"] for r in res]
        s = {
            "frames": len(res), "model": res[0]["model"] if res else None,
            "positives": len(pos), "negatives": len(neg),
            "auroc": auroc(pos, neg), "ece": ece(probs, labels),
            "recall@0.5": tp / len(pos) if pos else None,
            "precision@0.5": tp / (tp + fp) if tp + fp else None,
            "false_positive_rate@0.5": fp / len(neg) if neg else None,
            "recall_by_size": {b: float(np.mean(v)) for b, v in sorted(recall_by_size.items())},
            "auroc_by_object": {k: auroc(*per_obj[k]) for k in WHAT},
            "room_accuracy": float(np.mean(room_ok)) if room_ok else None,
            "input_tokens_mean": float(np.mean([r["input_tokens"] for r in res])),
            "ms_p50_concurrent": float(np.median([r["ms"] for r in res])),
        }
        if ious:
            s.update({"boxes": len(ious), "iou_mean": float(np.mean(ious)),
                      "iou>=0.5": float(np.mean(np.array(ious) >= 0.5)),
                      "iou_by_size": {b: float(np.mean(v)) for b, v in sorted(iou_by_size.items())},
                      "box_conf_iou_corr": float(np.corrcoef(confs, ious)[0, 1]) if len(ious) > 2 else None})
        summary[name] = s
    lf = RES / "vision_latency.json"
    if lf.exists():
        lat = json.loads(lf.read_text())
        summary["latency_sequential_ms"] = {k: {"p50": float(np.median(v)), "p95": float(np.percentile(v, 95))}
                                            for k, v in lat.items()}
    (RES / "vision_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"run": lambda: asyncio.run(run()), "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
