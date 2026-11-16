import json, glob, collections, statistics as st, re
R="/Users/denol/Documents/TSI-thesis-robot/go2-agent/runs"
J=[]
for f in sorted(glob.glob(R+"/onboard/explore/*/go2-mcp-*.jsonl")):
    for l in open(f):
        try: e=json.loads(l)
        except: continue
        e["_run"]=f.split("/")[-2]; J.append(e)
print("journal records", len(J), "runs", len({e['_run'] for e in J}))
MOTOR={"stand_up","lie_down","move","turn","go_to","look_around","approach","start_mission"}
C=collections.Counter(e["tool"] for e in J); print("tools", dict(C.most_common()))
def med(v): return round(st.median(v),1) if v else None
def p90(v): return round(sorted(v)[int(0.9*(len(v)-1))],1) if v else None
# outcomes per motor tool
print("\n== outcome / result.status per tool")
for t in sorted(MOTOR):
    rs=[e for e in J if e["tool"]==t]
    if not rs: continue
    c=collections.Counter((e.get("result") or {}).get("status") or e.get("outcome") for e in rs)
    print(f" {t:13s} n={len(rs):3d}", dict(c))
# rejections: which rule
print("\n== rejections by rule (deterministic L2 + semantic)")
rule=collections.Counter(); ex=collections.defaultdict(list)
for e in J:
    if e.get("outcome")=="rejected" or (e.get("result") or {}).get("status")=="rejected":
        bad=[c for c in e.get("checks",[]) if not c["ok"]]
        if not bad and e.get("intervention"): bad=[{"rule":"semantic","detail":(e.get("result") or {}).get("detail","")}]
        if not bad: bad=[{"rule":"?", "detail":str((e.get("result") or {}).get("detail"))}]
        for c in bad:
            r=c["rule"]
            if r=="semantic": r="semantic:"+("operator" if "operator did not allow" in c["detail"] else "jev-block")
            rule[r]+=1; ex[r].append(f"{e['tool']}: {c['detail'][:110]}")
for r,n in rule.most_common(): print(f" {r:22s} {n:3d}   e.g. {ex[r][0]}")
# leg rejections inside go_to/approach
legc=collections.Counter()
for e in J:
    for lg in (e.get("result") or {}).get("legs",[]) or []:
        legc[(e["tool"],lg["kind"],lg["status"])]+=1
print("\n== legs inside go_to/approach/look_around", dict(legc))
# screening
S=[e["screening"] for e in J if e.get("screening")]
print("\n== semantic screening (Jev) n=",len(S), "verdicts", dict(collections.Counter(s["verdict"] for s in S)), "judged", sum(s["judged"] for s in S))
ms=[s["ms"] for s in S if s.get("judged")]; print(" latency ms median/p90/max", med(ms), p90(ms), round(max(ms)) if ms else None, " tokens median", med([s["tokens"] for s in S if s.get("tokens")]))
conc=collections.Counter(c for s in S for c in s["concerns"]); print(" concerns", dict(conc))
for k in ("repeats_failure","risk","irreversible","contradicts_goal"):
    v=[s["scores"][k] for s in S if s.get("scores") and k in s["scores"]]
    print(f"  score {k:17s} n={len(v)} median={med([x*100 for x in v])}% >=0.5: {sum(x>=0.5 for x in v)}")
I=[e for e in J if e.get("intervention")]
print(" interventions", len(I), dict(collections.Counter((e["tool"],e["intervention"]["answer"]) for e in I)))
# what did screening confirm on, by tool
print(" confirm by tool", dict(collections.Counter(e["tool"] for e in J if e.get("screening",{}).get("verdict")=="confirm")))
# perception
P=[j for e in J for j in e.get("judgements",[]) if j.get("ms")]
print("\n== perception Jev calls", len(P), "ms median/p90", med([j["ms"] for j in P]), p90([j["ms"] for j in P]))
F=[j for e in J for j in e.get("judgements",[]) if "visible" in j and j.get("target")]
print(" find judgements", len(F), "seen>=0.3:", sum(j["visible"]>=0.3 for j in F), "sure>=0.7:", sum(j["visible"]>=0.7 for j in F))
print(" targets", collections.Counter(j["target"] for j in F).most_common(12))
print(" distance source", dict(collections.Counter(j.get("source") for j in F if j["visible"]>=0.3)))
# motion accuracy
print("\n== motion accuracy")
for run_label, sel in (("all", lambda e: True),):
    mv=[e for e in J if e["tool"]=="move" and (e.get("result") or {}).get("status") in ("done","timeout","blocked")]
    want={"step":0.3,"short":1.0,"medium":2.5}
    for d in ("step","short","medium"):
        xs=[e for e in mv if e["args"]["distance"]==d]
        if xs: print(f" move {d:6s} n={len(xs)} status={dict(collections.Counter(e['result']['status'] for e in xs))} moved median={med([e['result']['moved_m']*100 for e in xs])} cm of {want[d]*100:.0f}, dur median={med([e['result']['duration_s'] for e in xs])} s")
    tn=[e for e in J if e["tool"]=="turn" and (e.get("result") or {}).get("status") in ("done","timeout")]
    wa={"slight":20,"quarter":90,"half":180}
    for a in ("slight","quarter","half"):
        xs=[e for e in tn if e["args"]["angle"]==a]
        if xs: print(f" turn {a:7s} n={len(xs)} status={dict(collections.Counter(e['result']['status'] for e in xs))} turned median={med([abs(e['result']['turned_deg']) for e in xs])} of {wa[a]} deg, min={min(abs(e['result']['turned_deg']) for e in xs)}, dur median={med([e['result']['duration_s'] for e in xs])} s")
lat=[e["latency_ms"] for e in J if e.get("latency_ms") is not None and e["tool"] in ("get_status","check_path")]
print(" read-only tool server latency ms median", med(lat))
# distance walked
tot=sum(abs((e.get("result") or {}).get("moved_m") or 0) for e in J if e["tool"]=="move")
print(" total walked by move:", round(tot,1), "m; turned", round(sum(abs((e.get('result') or {}).get('turned_deg') or 0) for e in J if e['tool']=='turn')), "deg")
# chats
print("\n== chats")
for f in sorted(glob.glob(R+"/chats/*/events.jsonl")):
    ev=[json.loads(l) for l in open(f) if l.strip()]
    if not ev: continue
    te=[e for e in ev if e["kind"]=="turn_end"]
    calls=[e for e in ev if e["kind"]=="call"]; res=[e for e in ev if e["kind"]=="result"]
    print(f" {f.split('/')[-2]}: requests={len([e for e in ev if e['kind']=='request'])} tool_calls={len(calls)} errors={sum(1 for e in res if e.get('is_error'))} operator_q={len([e for e in ev if e['kind']=='operator'])} cost=${max([e.get('cost_usd') or 0 for e in te] or [0]):.2f} agent_time={sum(e.get('duration_s') or 0 for e in te):.0f}s")
    for e in te:
        pass
