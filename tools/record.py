#!/usr/bin/env python3
"""Record every DDS topic on the Go2 whose type we can resolve.

Storage per topic:  <slug>.cdr  =  repeated [f64 t][u32 len][CDR payload]
CDR is what the wire carries, so the capture is exact and directly replayable.
"""
import sys, os, time, struct, json, importlib, pkgutil, argparse, threading
sys.path.insert(0, "/tmp/go2sensors")

from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.core import Qos, Policy
from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication

import unitree_sdk2py.idl as idlroot


def build_type_registry():
    """typename (e.g. 'unitree_go::msg::dds_::LowState_') -> python class

    __idl_typename__ is an instance property, so it cannot be read off the class.
    The package layout mirrors the IDL module path exactly, so derive it:
      unitree_sdk2py.idl.unitree_go.msg.dds_._LowState_ / LowState_
        -> unitree_go::msg::dds_::LowState_
    """
    import cyclonedds.idl as _cidl
    reg = {}
    prefix = "unitree_sdk2py.idl."
    for modinfo in pkgutil.walk_packages(idlroot.__path__, prefix):
        name = modinfo.name
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        pkgpath = name[len(prefix):]
        if "." not in pkgpath:
            continue
        idlmod = pkgpath.rsplit(".", 1)[0]          # drop the _X_.py file part
        for nm in dir(mod):
            obj = getattr(mod, nm)
            if (isinstance(obj, type) and issubclass(obj, _cidl.IdlStruct)
                    and obj is not _cidl.IdlStruct and obj.__module__ == name):
                reg[f"{idlmod.replace('.', '::')}::{nm}"] = obj
    return reg


def discover(dp, secs=6.0):
    """topic_name -> type_name, from the builtin publication reader"""
    rd = BuiltinDataReader(dp, BuiltinTopicDcpsPublication)
    found = {}
    t0 = time.time()
    while time.time() - t0 < secs:
        for s in rd.take(N=200):
            if s.topic_name and s.type_name:
                found[s.topic_name] = s.type_name
        time.sleep(0.05)
    return found


class Sink:
    __slots__ = ("f", "n", "bytes")
    def __init__(self, path):
        self.f = open(path, "wb", buffering=1 << 20)
        self.n = 0
        self.bytes = 0
    def write(self, t, payload):
        self.f.write(struct.pack("<dI", t, len(payload)))
        self.f.write(payload)
        self.n += 1
        self.bytes += len(payload)
    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=45.0)
    ap.add_argument("--out", default="/root/go2rec")
    ap.add_argument("--max-mb", type=float, default=3000.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dp = DomainParticipant()
    reg = build_type_registry()
    print(f"type registry: {len(reg)} types", flush=True)

    topics = discover(dp)
    print(f"discovered {len(topics)} published topics", flush=True)

    readers, sinks, meta = [], {}, {}
    skipped = {}
    for tname, tyname in sorted(topics.items()):
        cls = reg.get(tyname)
        if cls is None:
            skipped[tname] = tyname
            continue
        slug = tname.strip("/").replace("/", "__")
        try:
            tp = Topic(dp, tname, cls)
            rd = DataReader(dp, tp, qos=Qos(Policy.Reliability.BestEffort,
                                            Policy.History.KeepLast(20)))
        except Exception as e:
            skipped[tname] = f"{tyname} (reader failed: {e})"
            continue
        readers.append((tname, rd))
        sinks[tname] = Sink(os.path.join(args.out, slug + ".cdr"))
        meta[tname] = {"type": tyname, "slug": slug}

    print(f"recording {len(readers)} topics, skipping {len(skipped)}", flush=True)
    for k, v in sorted(skipped.items()):
        print(f"  SKIP {k}  ({v})", flush=True)

    t0 = time.time()
    total = 0
    cap = args.max_mb * 1e6
    try:
        while time.time() - t0 < args.secs:
            for tname, rd in readers:
                try:
                    for s in rd.take(N=100):
                        payload = s.serialize()
                        sinks[tname].write(time.time(), payload)
                        total += len(payload)
                except Exception:
                    pass
            if total > cap:
                print("size cap hit, stopping", flush=True)
                break
            time.sleep(0.001)
    finally:
        dur = time.time() - t0
        for s in sinks.values():
            s.close()
        summary = {
            "duration_s": dur,
            "topics": {
                tn: {**meta[tn], "count": sinks[tn].n, "bytes": sinks[tn].bytes,
                     "hz": sinks[tn].n / dur if dur else 0}
                for tn in sinks
            },
            "skipped": skipped,
        }
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n=== recorded {dur:.1f}s, {total/1e6:.1f} MB ===", flush=True)
        for tn, d in sorted(summary["topics"].items(), key=lambda kv: -kv[1]["bytes"]):
            if d["count"]:
                print(f"  {tn:42s} {d['count']:7d} msgs  {d['hz']:8.1f} Hz  {d['bytes']/1e6:9.2f} MB", flush=True)
        empty = [tn for tn, d in summary["topics"].items() if not d["count"]]
        print(f"  (no data on {len(empty)} topics)", flush=True)


if __name__ == "__main__":
    main()
