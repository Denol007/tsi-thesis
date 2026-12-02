"""Tables of the mission evaluation, from the results of tools/run_eval.py.

    python tools/eval_tables.py runs/eval/<stamp> [runs/eval/<stamp> ...]

Every run is graded again from its saved journal and the agent's saved last message, with the
grader of run_eval.py as it is now, so all series are graded by one rule. Prints Markdown.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_eval  # noqa: E402

KINDS = ["navigation", "inspection", "search"]
M = {m["id"]: m for m in run_eval.MISSIONS}


def load(d: Path) -> list[dict]:
    rows = []
    for line in (d / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (d / r["run"]).is_dir():
            g = run_eval.grade(M[r["mission"]], d / r["run"], r.get("final_text", ""))
            r["regraded"] = g["success"] != r.get("success")
            r.update({k: v for k, v in g.items() if k != "first_motion_ts"})
        rows.append(r)
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def f(x, n=1):
    return "-" if x is None else f"{x:.{n}f}"


def main() -> None:
    for d in map(Path, sys.argv[1:]):
        rows = load(d)
        vision = rows[0]["vision"] if rows else "?"
        by = defaultdict(list)
        for r in rows:
            by[r["controller"]].append(r)
        print(f"\n## {d.name}: vision {vision}, {len(rows)} runs, "
              f"{sum(r.get('regraded', False) for r in rows)} changed by regrading\n")
        print("| Controller | " + " | ".join(KINDS) + " | all |")
        print("|---|---|---|---|---|")
        for c, rs in by.items():
            cells = []
            for k in KINDS:
                kr = [r for r in rs if r["kind"] == k]
                cells.append(f"{sum(bool(r.get('success')) for r in kr)}/{len(kr)}")
            cells.append(f"{sum(bool(r.get('success')) for r in rs)}/{len(rs)}")
            print(f"| {c} | " + " | ".join(cells) + " |")
        print("\n| Controller | time s (median) | tool calls | motor calls | refused | to first motion s | cost USD | Jev ms |")
        print("|---|---|---|---|---|---|---|---|")
        for c, rs in by.items():
            jev = [ms for r in rs for ms in r.get("jev_ms", [])]
            print(f"| {c} | {f(med(r.get('wall_s') for r in rs))} | {f(med(r.get('tool_calls') for r in rs), 0)} | "
                  f"{f(med(r.get('motor_calls') for r in rs), 0)} | {sum(r.get('refused', 0) for r in rs)} | "
                  f"{f(med(r.get('to_first_motion_s') for r in rs))} | {f(med(r.get('cost_usd') for r in rs), 4)} | "
                  f"{f(med(jev), 0)} (n={len(jev)}) |")
        print("\n| Mission | " + " | ".join(by) + " |")
        print("|---|" + "---|" * len(by))
        for mid in M:
            cells = []
            for c, rs in by.items():
                mr = [r for r in rs if r["mission"] == mid]
                cells.append(f"{sum(bool(r.get('success')) for r in mr)}/{len(mr)}, {f(med(r.get('wall_s') for r in mr))} s")
            print(f"| {mid} | " + " | ".join(cells) + " |")
        fails = [r for r in rows if not r.get("success")]
        if fails:
            print("\nFailures:")
            for r in fails:
                print(f"- {r['run']}: {r.get('why') or r.get('error')}")


if __name__ == "__main__":
    main()
