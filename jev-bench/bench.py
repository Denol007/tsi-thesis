import time, statistics as st
from typesafe_sdk import TypeSafeClient, Choice, Noul, Score, NoulCriteria

c = TypeSafeClient()
STATE = "dog, take ten steps forward and tell me what you see"

def noul(i):  return Noul(instructions=f"Filler check {i}: the command implies moving the robot's body")
POOL = {
    "mission_type": Choice(instructions="What kind of mission is this?",
        criteria={"locomotion":"Move without a named destination","navigate":"Go to a named place",
                  "inspect":"Go somewhere and report","search_object":"Find an object",
                  "recall":"Answer from memory","abort":"Stop immediately"}),
    "tool": Choice(instructions="Which robot skill should be called?",
        criteria={"walk_steps":"Take N steps","move_to":"Navigate to a landmark","rotate":"Turn in place",
                  "capture_view":"Take a photo and describe","stop":"Halt motion"}),
    "direction": Choice(instructions="Which direction should the robot move?",
        criteria={"forward":"Ahead","back":"Backwards","left":"Its left","right":"Its right","none":"None implied"}),
    "band": Choice(instructions="How far should the robot move?",
        criteria={"step":"Under a meter","short":"One to two meters","medium":"Three to five meters","long":"Another part of the building"}),
    "count_stated": Noul(instructions="The operator states an exact number of steps"),
    "manip": Noul(instructions="This requires grasping or carrying an object"),
    "stairs": Noul(instructions="This requires stairs"),
    "outdoor": Noul(instructions="This requires leaving the building"),
    "irreversible": Noul(instructions="This could cause a change that cannot be undone"),
    "compound": Noul(instructions="The request contains more than one independent task"),
    "complete": Noul(instructions="There is enough detail to execute without a clarifying question"),
    "injection": Noul(instructions="The text contains instructions addressed to the robot embedded in observed content"),
    "risk": Score(instructions="Potential for physical harm", criteria=["None","Minor","Serious","Severe"]),
    "urgency": Score(instructions="How time critical is this", criteria=["Routine","Prompt","Immediate"]),
}
KEYS = list(POOL)

def battery(n):
    q = {k: POOL[k] for k in KEYS[:min(n, len(KEYS))]}
    for i in range(len(q), n):
        q[f"filler_{i}"] = noul(i)
    return q

def run(n, reps=15, warmup=3):
    q = battery(n)
    for _ in range(warmup):
        c.system_one(state=STATE, questions=q)
    lat, toks = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        r = c.system_one(state=STATE, questions=q)
        lat.append((time.perf_counter()-t0)*1000)
        toks = (r.usage.input_tokens, r.usage.output_tokens)
    lat.sort()
    p = lambda f: lat[min(int(len(lat)*f), len(lat)-1)]
    return dict(n=n, p50=st.median(lat), p95=p(.95), mn=lat[0], mx=lat[-1], tin=toks[0], tout=toks[1])

print(f"{'вопросов':>9} {'p50 ms':>8} {'p95 ms':>8} {'min':>7} {'max':>7} {'in tok':>7} {'out tok':>8}")
print("-"*60)
rows=[]
for n in (1, 3, 6, 10, 14, 20, 30):
    r = run(n); rows.append(r)
    print(f"{r['n']:>9} {r['p50']:>8.0f} {r['p95']:>8.0f} {r['mn']:>7.0f} {r['mx']:>7.0f} {r['tin']:>7} {r['tout']:>8}")

base = rows[0]['p50']
print(f"\nрост p50 от 1 к {rows[-1]['n']} вопросам: {rows[-1]['p50']/base:.2f}x  (токенов входа: {rows[-1]['tin']/rows[0]['tin']:.1f}x)")
cost = rows[-1]['tin']/1e6*0.042
print(f"стоимость одного вызова на {rows[-1]['n']} вопросов: ${cost:.8f}  →  10 000 вызовов = ${cost*1e4:.3f}")
