#!/usr/bin/env python3
"""Replay a recorded Go2 DDS capture onto a live DDS bus.

This is the sensor/actuator layer the QEMU and container emulations otherwise
lack: the RK3588S has no LiDAR, IMU, cameras or motor CAN bus under emulation,
so the real Unitree modules see nothing. Replaying the captured DDS streams at
their original timing gives them a plausible world to react to.

  --speed    1.0 = original wall-clock timing
  --loop     restart from the top when the capture ends
  --only     comma-separated substrings; publish only matching topics
  --exclude  comma-separated substrings to drop (e.g. the 225 MB cloud stream)
"""
import sys, os, json, struct, time, argparse, importlib, pkgutil

sys.path.insert(0, os.environ.get("GO2_IDL", "/opt/go2/pkg"))

import cyclonedds.idl as _cidl
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import DataWriter
from cyclonedds.core import Qos, Policy
from cyclonedds.util import duration
import unitree_sdk2py.idl as idlroot


def registry():
    reg, prefix = {}, "unitree_sdk2py.idl."
    for mi in pkgutil.walk_packages(idlroot.__path__, prefix):
        try:
            mod = importlib.import_module(mi.name)
        except Exception:
            continue
        pp = mi.name[len(prefix):]
        if "." not in pp:
            continue
        idlmod = pp.rsplit(".", 1)[0]
        for nm in dir(mod):
            o = getattr(mod, nm)
            if (isinstance(o, type) and issubclass(o, _cidl.IdlStruct)
                    and o is not _cidl.IdlStruct and o.__module__ == mi.name):
                reg[f"{idlmod.replace('.', '::')}::{nm}"] = o
    return reg


def load_index(d, summary, want, drop):
    """Build one merged, time-ordered timeline across all topics."""
    events = []
    for tn, meta in summary["topics"].items():
        if not meta["count"]:
            continue
        if want and not any(w in tn for w in want):
            continue
        if drop and any(x in tn for x in drop):
            continue
        path = os.path.join(d, meta["slug"] + ".cdr")
        if not os.path.exists(path):
            continue
        off = 0
        with open(path, "rb") as f:
            while True:
                h = f.read(12)
                if len(h) < 12:
                    break
                t, n = struct.unpack("<dI", h)
                events.append((t, tn, path, off + 12, n))
                f.seek(n, 1)
                off += 12 + n
    events.sort(key=lambda e: e[0])
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/opt/go2/capture")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--stats-every", type=float, default=5.0)
    a = ap.parse_args()

    summary = json.load(open(os.path.join(a.dir, "summary.json")))
    reg = registry()
    want = [s for s in a.only.split(",") if s]
    drop = [s for s in a.exclude.split(",") if s]

    events = load_index(a.dir, summary, want, drop)
    if not events:
        print("nothing to replay", flush=True)
        return
    t_start = events[0][0]
    span = events[-1][0] - t_start

    writers, handles = {}, {}
    dp = DomainParticipant()
    for tn, meta in summary["topics"].items():
        if not meta["count"]:
            continue
        if want and not any(w in tn for w in want):
            continue
        if drop and any(x in tn for x in drop):
            continue
        cls = reg.get(meta["type"])
        if cls is None:
            continue
        try:
            tp = Topic(dp, tn, cls)
            writers[tn] = (DataWriter(dp, tp, qos=Qos(
                Policy.Reliability.Reliable(duration(seconds=0.1)),
                Policy.History.KeepLast(1))), cls)
        except Exception as e:
            print(f"  writer failed {tn}: {e}", flush=True)

    print(f"replaying {len(events)} samples over {span:.1f}s on {len(writers)} topics "
          f"(speed {a.speed}x, loop={a.loop})", flush=True)

    files = {}
    def payload(path, off, n):
        f = files.get(path)
        if f is None:
            f = files[path] = open(path, "rb")
        f.seek(off)
        return f.read(n)

    epoch = 0
    while True:
        wall0 = time.time()
        sent = dropped = 0
        last_stat = wall0
        for (t, tn, path, off, n) in events:
            w = writers.get(tn)
            if w is None:
                continue
            due = wall0 + (t - t_start) / a.speed
            slp = due - time.time()
            if slp > 0:
                time.sleep(slp)
            try:
                w[0].write(w[1].deserialize(payload(path, off, n)))
                sent += 1
            except Exception:
                dropped += 1
            now = time.time()
            if now - last_stat >= a.stats_every:
                el = now - wall0
                print(f"  t={el:6.1f}s  sent={sent:7d}  dropped={dropped:5d}  "
                      f"{sent/el:7.1f} msg/s", flush=True)
                last_stat = now
        epoch += 1
        print(f"=== pass {epoch} complete: {sent} sent, {dropped} dropped ===", flush=True)
        if not a.loop:
            break


if __name__ == "__main__":
    main()
