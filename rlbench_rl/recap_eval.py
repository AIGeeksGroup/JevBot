"""Re-score an eval run at smaller round caps.

An episode that succeeded at round r would have succeeded identically under any cap >= r (greedy policy,
same seed), so one long-cap eval also gives every shorter cap.
usage: python recap_eval.py RUN_DIR ROUNDS_JSON [CAP_MULT ...] [--max-rounds N]
"""
import json
import sys

args = sys.argv[1:]
max_rounds = 400
if "--max-rounds" in args:
    i = args.index("--max-rounds")
    max_rounds = int(args[i + 1])
    del args[i:i + 2]
run, rounds_json, mults = args[0], args[1], [float(x) for x in args[2:]] or [1.5]
expert = json.load(open(rounds_json))["tasks"]
eps = [json.loads(line) for line in open(f"{run}/eval_episodes.jsonl")]
tasks = sorted({e["task"] for e in eps})
for m in mults:
    rates = {}
    for t in tasks:
        cap = min(max_rounds, int(m * expert[t]["mean_rounds"]) + 10)
        te = [e for e in eps if e["task"] == t]
        rates[t] = sum(bool(e["success"]) and e["rounds"] <= cap for e in te) / len(te)
    print(f"cap_mult {m}: mean {100 * sum(rates.values()) / len(rates):.1f} | "
          + " ".join(f"{t}={100 * r:.0f}" for t, r in rates.items()), flush=True)
