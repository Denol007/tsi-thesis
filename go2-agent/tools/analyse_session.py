#!/usr/bin/env python3
"""Numbers from a robot session: the server's journal next to the agent's chat logs.

  python3 tools/analyse_session.py --journal runs/onboard/explore/<run>/go2-mcp-*.jsonl \\
      --chat runs/chats/<id> [--chat ...] [--label morning] [--episodes]

The journal (go2agent/safety/journal.py) has every tool call the server saw; a chat log
(go2agent/l3/agent.py, events.jsonl) has what the agent asked for, with times in seconds
from the chat's start. The two are matched call by call (same tool, same arguments, the
chat's order, the journal's order), which also separates the agent's calls from everything
else in the journal: the web UI's status polling (get_status / check_path every 2 s) and
calls made by hand. Stdlib only.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics as st
from datetime import datetime
from pathlib import Path

MOTOR = ("stand_up", "lie_down", "move", "turn", "go_to", "look_around", "approach", "start_mission")
WANT_M = {"step": 0.3, "short": 1.0, "medium": 2.5}
WANT_DEG = {"slight": 20, "quarter": 90, "half": 180}


def med(v, nd=1):
    v = [x for x in v if x is not None]
    return round(st.median(v), nd) if v else None


def p90(v, nd=1):
    v = sorted(x for x in v if x is not None)
    return round(v[int(0.9 * (len(v) - 1))], nd) if v else None


def epoch(ts: str) -> float:
    return datetime.fromisoformat(ts).timestamp()


def load_journal(pattern: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            if line.strip():
                e = json.loads(line)
                e["_t"] = epoch(e["ts"])
                out.append(e)
    return out


def load_chat(path: str) -> dict:
    p = Path(path)
    p = p / "events.jsonl" if p.is_dir() else p
    ev = [json.loads(line) for line in open(p) if line.strip()]
    calls, order = {}, []
    for e in ev:
        if e["kind"] == "call":
            calls[e["id"]] = {"tool": e["tool"], "input": e.get("input") or {}, "t": e["t"], "id": e["id"]}
            order.append(calls[e["id"]])
        elif e["kind"] == "result" and e.get("id") in calls:
            calls[e["id"]].update(t_end=e["t"], seconds=e.get("seconds"), is_error=e.get("is_error"),
                                  text=e.get("text") or "")
    return {"name": p.parent.name, "events": ev, "calls": order}


def same_args(j: dict, c: dict) -> bool:
    a = {k: v for k, v in (j.get("args") or {}).items() if v is not None}
    b = {k: v for k, v in (c.get("input") or {}).items() if v is not None}
    if j["tool"] == "ask_operator":                    # the journal keeps the question only
        return a.get("question") == b.get("question")
    return a == b


def match(journal: list[dict], chat: dict) -> tuple[int, float | None]:
    """Tie each chat call to a journal record: in order, same tool and arguments. The clock
    offset (journal time - chat t) comes from the first calls that are unmistakable (not
    polled tools), then a call must land within 4 s of where the offset puts it."""
    cands = collections.defaultdict(list)
    for e in journal:
        if "_chat" not in e:
            cands[e["tool"]].append(e)
    offs = []
    for c in chat["calls"]:
        if c["tool"] in ("get_status", "check_path"):
            continue
        hits = [e for e in cands[c["tool"]] if same_args(e, c)]
        if len(hits) == 1:
            offs.append(hits[0]["_t"] - c["t"])
    if not offs:
        return 0, None
    # journal ts is written when the call ends for some tools and when it starts for others;
    # the smallest offsets are the calls that take no time.
    off = sorted(offs)[len(offs) // 10]
    n = 0
    for c in chat["calls"]:
        end = off + c.get("t_end", c["t"])
        best = None
        for e in cands[c["tool"]]:
            if "_chat" in e or not same_args(e, c):
                continue
            # the record's ts lies between the call's start and its end (plus slack)
            if off + c["t"] - 4 <= e["_t"] <= end + 4:
                best = e
                break
        if best is not None:
            best["_chat"], best["_call"] = chat["name"], c
            c["_j"] = best
            n += 1
    return n, off


def status(e: dict):
    return (e.get("result") or {}).get("status") or e.get("outcome")


def section(title: str) -> None:
    print(f"\n== {title}")


def motion_tables(J: list[dict]) -> None:
    section("motion (agent's calls only)")
    for d in ("step", "short", "medium"):
        xs = [e for e in J if e["tool"] == "move" and e["args"].get("distance") == d]
        ran = [e for e in xs if status(e) in ("done", "timeout", "blocked")]
        full = [e for e in ran if not e.get("shortened_to") and status(e) != "blocked"]
        print(f" move {d:6s} n={len(xs):2d} {dict(collections.Counter(status(e) for e in xs))}"
              f" | shortened {sum(1 for e in ran if e.get('shortened_to'))}"
              f" | ran its full length (done or timeout) n={len(full)}: median {med([e['result']['moved_m'] * 100 for e in full])} cm of "
              f"{WANT_M[d] * 100:.0f}, median {med([e['result']['duration_s'] for e in full], 2)} s,"
              f" max {max([e['result']['duration_s'] for e in full], default=None)} s")
    for a in ("slight", "quarter", "half"):
        xs = [e for e in J if e["tool"] == "turn" and e["args"].get("angle") == a]
        ran = [e for e in xs if status(e) in ("done", "timeout")]
        print(f" turn {a:7s} n={len(xs):2d} {dict(collections.Counter(status(e) for e in xs))}"
              f" | median {med([abs(e['result']['turned_deg']) for e in ran])} of {WANT_DEG[a]} deg,"
              f" min {min([abs(e['result']['turned_deg']) for e in ran], default=None)},"
              f" median {med([e['result']['duration_s'] for e in ran], 2)} s")
    for t in ("stand_up", "lie_down", "look_around", "approach", "go_to", "start_mission"):
        xs = [e for e in J if e["tool"] == t]
        if xs:
            print(f" {t:13s} n={len(xs):2d} {dict(collections.Counter(status(e) for e in xs))}")
    legs = collections.Counter()
    for e in J:
        for lg in (e.get("result") or {}).get("legs") or []:
            legs[(e["tool"], lg["kind"], lg["status"])] += 1
    print(" legs inside go_to / approach:", {" ".join(k): v for k, v in sorted(legs.items())})
    print(f" walked by move {sum(abs((e.get('result') or {}).get('moved_m') or 0) for e in J if e['tool'] == 'move'):.1f} m,"
          f" turned by turn {sum(abs((e.get('result') or {}).get('turned_deg') or 0) for e in J if e['tool'] == 'turn'):.0f} deg,"
          f" go_to/approach legs {sum(abs(lg.get('moved_m') or 0) for e in J for lg in (e.get('result') or {}).get('legs') or []):.1f} m")


def rejections(J: list[dict]) -> None:
    section("refusals by rule (top-level calls)")
    rule, ex = collections.Counter(), {}
    motor = [e for e in J if e["tool"] in MOTOR]
    for e in motor:
        if status(e) != "rejected" and e.get("outcome") != "rejected":
            continue
        det = str((e.get("result") or {}).get("detail") or "")
        bad = [c for c in e.get("checks", []) if not c["ok"]]
        inside = "" if e["tool"] in ("move", "turn") else f" (a leg of {e['tool']})"
        if "operator did not allow" in det:
            r = "operator: " + (e.get("intervention") or {}).get("answer", "?")
        elif "semantic safety check" in det:
            r = "jev block"
        elif bad:
            r = bad[0]["rule"]
            det = bad[0]["detail"]
        elif "obstacle is" in det and "turning in place" in det:
            r = "turn_clear" + inside
        elif "free " in det and "margin needs" in det:
            r = "path_clear" + inside
        elif "leaves the apartment" in det or "no-go" in det:
            r = "geofence" + inside
        else:
            r = "other"
        rule[r] += 1
        ex.setdefault(r, f"{e['tool']} {json.dumps(e['args'], ensure_ascii=False)}: {det[:120]}")
    print(f" motor calls {len(motor)}, refused {sum(rule.values())}")
    for r, n in rule.most_common():
        print(f"  {r:32s} {n:2d}  e.g. {ex[r]}")
    lr = collections.Counter()
    for e in J:
        for lc in e.get("leg_checks") or []:
            for c in lc.get("checks", []):
                if not c["ok"]:
                    lr[(e["tool"], c["rule"], c["detail"][:70])] += 1
    if lr:
        print(" refused legs inside go_to / approach / look_around:")
        for k, n in lr.most_common():
            print(f"  {n:2d}  {k[0]}: {k[1]}: {k[2]}")


def screening(J: list[dict], verbose: bool) -> None:
    section("semantic screening (Jev) and the operator")
    S = [(e, e["screening"]) for e in J if e.get("screening")]
    judged = [s for _, s in S if s.get("judged")]
    print(f" screened calls {len(S)} (judged by Jev {len(judged)}): "
          f"{dict(collections.Counter(s['verdict'] for _, s in S))}")
    print(f" latency ms median {med([s['ms'] for s in judged])} p90 {p90([s['ms'] for s in judged])} "
          f"max {max([s['ms'] for s in judged], default=None)}; tokens median {med([s.get('tokens') for s in judged], 0)}")
    print(" concerns:", dict(collections.Counter(c for _, s in S for c in s.get("concerns", []))))
    I = [e for e in J if e.get("intervention")]
    print(f" operator asked {len(I)}:",
          dict(collections.Counter((e["tool"] if e["tool"] != "ask_operator" else "ask_operator",
                                    e["intervention"]["answer"] if e["tool"] != "ask_operator" else
                                    ("timeout" if e["intervention"]["answer"] == "timeout" else "answered"))
                                   for e in I)))
    if verbose:
        for e, s in S:
            if s["verdict"] != "pass":
                hi = {k: v for k, v in (s.get("scores") or {}).items() if v >= 0.35}
                print(f"  seq {e['seq']} {e['ts'][11:19]} {e['tool']} {json.dumps(e['args'], ensure_ascii=False)[:70]} "
                      f"-> {s['verdict']} {s.get('concerns')} {hi} answer="
                      f"{(e.get('intervention') or {}).get('answer')} result={status(e)}")
        for e in I:
            if e["tool"] == "ask_operator":
                print(f"  seq {e['seq']} {e['ts'][11:19]} ask_operator: {e['args'].get('question', '')[:110]} "
                      f"-> {str(e['intervention'].get('answer'))[:60]}")


def perception(J: list[dict]) -> None:
    section("perception")
    P = [j for e in J for j in e.get("judgements", []) if j.get("ms")]
    print(f" Jev calls on frames {len(P)}: ms median {med([j['ms'] for j in P])} p90 {p90([j['ms'] for j in P])}")
    F = [j for e in J for j in e.get("judgements", []) if j.get("target") and j.get("visible") is not None]
    print(f" find judgements {len(F)}: seen (>=0.3) {sum(j['visible'] >= 0.3 for j in F)}, "
          f"sure (>=0.7) {sum(j['visible'] >= 0.7 for j in F)}")
    by = collections.defaultdict(list)
    for j in F:
        by[j["target"]].append(j["visible"])
    for t, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        print(f"  {t!r}: n={len(v)} seen {sum(x >= 0.3 for x in v)} sure {sum(x >= 0.7 for x in v)} max {max(v):.2f}")
    print(" distance source when seen:", dict(collections.Counter(j.get("source") for j in F if j["visible"] >= 0.3)))
    for e in J:
        if e["tool"] == "recall_object":
            r = e.get("result") or {}
            print(f"  recall_object {e['args']} -> found={r.get('found')} method={r.get('method')} "
                  f"frames_checked={r.get('frames_checked')} best={json.dumps(r.get('best'), ensure_ascii=False)[:120]}")


def union(spans: list[tuple[float, float]]) -> float:
    """Seconds covered by the spans (the agent often runs several calls at once)."""
    total, end = 0.0, -1e18
    for a, b in sorted(spans):
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def budget(chats: list[dict]) -> None:
    section("time per request (seconds)")
    print(" wall   = the turn, from the SDK's result")
    print(" model  = API time of the turn (the SDK's api_s is cumulative; the difference is taken)")
    print(" tools  = time with at least one tool call open on the client (calls overlap, so a union)")
    print(" other  = wall - model - tools: transport, the CLI, hooks. Negative when model and tools overlap")
    print(" inside tools, summed per call from the journal (may exceed 'tools' when calls ran in parallel):")
    print("   motor = the body of motor tools (latency_ms: walking, turning, the photos of look_around)")
    print("   see   = the body of camera tools (capture, find_object, describe_scene, recall_object)")
    print("   screen= Jev's screening before a motor call;  wait = a person answering (call time beyond body+screening)")
    print(f" {'chat':5s} {'t':>5s} {'wall':>6s} {'model':>6s} {'tools':>6s} {'other':>6s} | {'motor':>6s} {'see':>5s} "
          f"{'screen':>6s} {'wait':>5s} | {'calls':>5s} {'s/call':>6s}  request")
    tot = collections.Counter()
    rows = []
    for ch in chats:
        req, api_prev = None, 0.0
        for e in ch["events"]:
            if e["kind"] == "request":
                req = e
            elif e["kind"] == "turn_end" and req is not None:
                cs = [c for c in ch["calls"] if req["t"] <= c["t"] <= e["t"]]
                tools = union([(c["t"], c.get("t_end", c["t"])) for c in cs])
                motor = see = screen = wait = 0.0
                for c in cs:
                    j = c.get("_j")
                    if j is None:
                        continue
                    body = (j.get("latency_ms") or 0) / 1000
                    sc = (j.get("screening") or {})
                    scr = (sc.get("ms") or 0) / 1000 if sc.get("judged") else 0.0
                    screen += scr
                    if j["tool"] in MOTOR:
                        motor += body
                    elif j["tool"] in ("capture", "find_object", "describe_scene", "recall_object"):
                        see += body
                    if j.get("intervention"):
                        wait += max(0.0, (c.get("seconds") or 0) - body - scr)
                wall = e.get("duration_s") or 0
                model = (e.get("api_s") or 0) - api_prev
                api_prev = e.get("api_s") or api_prev
                other = wall - model - tools
                n = e.get("tool_calls") or len(cs)
                rows.append((wall, ch["name"][-4:], req.get("text", "")))
                print(f" {ch['name'][-4:]:5s} {req['t']:5.0f} {wall:6.1f} {model:6.1f} {tools:6.1f} {other:6.1f} | "
                      f"{motor:6.1f} {see:5.1f} {screen:6.1f} {wait:5.1f} | {n:5d} {wall / max(n, 1):6.1f}  "
                      f"{req.get('text', '')[:56]}")
                for k, v in (("wall", wall), ("model", model), ("tools", tools), ("other", other), ("motor", motor),
                             ("see", see), ("screen", screen), ("wait", wait), ("calls", n), ("requests", 1)):
                    tot[k] += v
                req = None
        if req is not None:
            print(f" {ch['name'][-4:]:5s} {req['t']:5.0f}   (no turn_end: interrupted or cut off)  {req.get('text', '')[:60]}")
    if tot["wall"]:
        w = tot["wall"]
        print(f" TOTAL {tot['requests']:.0f} requests, {tot['calls']:.0f} calls, wall {w:.0f} s: model {tot['model']:.0f} "
              f"({100 * tot['model'] / w:.0f}%), tools {tot['tools']:.0f} ({100 * tot['tools'] / w:.0f}%), other "
              f"{tot['other']:.0f} ({100 * tot['other'] / w:.0f}%)")
        print(f"       inside tools: motor {tot['motor']:.0f} s, camera tools {tot['see']:.0f} s, screening {tot['screen']:.0f} s, "
              f"operator wait {tot['wait']:.0f} s;  {w / tot['calls']:.1f} s of wall per call, "
              f"{tot['model'] / tot['calls']:.1f} s of model per call")


def episodes(chats: list[dict]) -> None:
    section("requests step by step")
    for ch in chats:
        for e in ch["events"]:
            k = e["kind"]
            if k == "request":
                print(f"\n [{ch['name'][-4:]}] {e['t']:.0f}s REQUEST: {e.get('text', '')[:150]}")
            elif k == "say":
                print(f"   {e['t']:.0f}s say: {e['text'][:140]}")
            elif k == "interrupt":
                print(f"   {e['t']:.0f}s INTERRUPT")
            elif k == "operator":
                print(f"   {e['t']:.0f}s operator: {e.get('action')} {e.get('content')}")
            elif k == "turn_end":
                print(f"   --- {e.get('tool_calls')} calls, {e.get('duration_s'):.0f} s, outcome {e.get('outcome')}")
        # calls, in order, between the lines above would double the output: print them compactly
        print(f"\n [{ch['name'][-4:]}] calls:")
        for c in ch["calls"]:
            j = c.get("_j") or {}
            r = j.get("result") or {}
            short = f"{r.get('status', '')} {str(r.get('detail', ''))[:80]}"
            if "clear_m" in r:
                short = f"clear {r['clear_m']}"
            if r.get("moved_m"):
                short += f" | moved {r['moved_m']}"
            if r.get("turned_deg"):
                short += f" | turned {r['turned_deg']}"
            if "visible" in r:
                short = f"visible {r['visible']} dist {r.get('distance_m')} bearing {r.get('bearing_deg')}"
            if j.get("intervention"):
                short += f" | operator: {str(j['intervention'].get('answer'))[:40]}"
            if not j:
                short = "(not in the journal) " + (c.get("text") or "")[:60]
            print(f"   {c['t']:6.0f}s {c['tool']} {json.dumps(c['input'], ensure_ascii=False)[:60]} -> {short} "
                  f"[{c.get('seconds') or 0:.1f}s]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", required=True, help="a journal file or a glob")
    ap.add_argument("--chat", action="append", default=[], help="a chat directory or its events.jsonl")
    ap.add_argument("--label", default="")
    ap.add_argument("--episodes", action="store_true", help="also print every request step by step")
    ap.add_argument("--verbose", action="store_true", help="list every confirm / block and every operator question")
    a = ap.parse_args()

    J = load_journal(a.journal)
    chats = [load_chat(c) for c in a.chat]
    print(f"# {a.label or a.journal}")
    print(f"journal: {len(J)} records, {J[0]['ts'][11:19]} - {J[-1]['ts'][11:19]} UTC "
          f"({(J[-1]['_t'] - J[0]['_t']) / 60:.1f} min)")
    for ch in chats:
        n, off = match(J, ch)
        miss = [c for c in ch["calls"] if "_j" not in c]
        print(f"chat {ch['name']}: {len(ch['calls'])} calls, matched {n}"
              + (f", clock offset {datetime.fromtimestamp(off).strftime('%H:%M:%S')} local = chat t 0" if off else "")
              + (f"; NOT matched: {collections.Counter(c['tool'] for c in miss).most_common()}" if miss else ""))
    if chats:
        A = [e for e in J if "_chat" in e]
        rest = [e for e in J if "_chat" not in e]
        print(f"agent's calls {len(A)}; other records {len(rest)}: "
              f"{dict(collections.Counter(e['tool'] for e in rest).most_common())}")
        ts = sorted(e["_t"] for e in rest if e["tool"] == "get_status")
        gaps = [b - x for x, b in zip(ts, ts[1:])]
        if len(gaps) > 20:
            print(f" unmatched get_status: median gap {med(gaps, 2)} s (the web UI polls every 2 s)")
    else:
        A = J
    motion_tables(A)
    rejections(A)
    screening(A, a.verbose)
    perception(A)
    if chats:
        budget(chats)
        if a.episodes:
            episodes(chats)


if __name__ == "__main__":
    main()
