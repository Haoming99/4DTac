#!/usr/bin/env python3
"""Resumable seed-chunk queue + tally for the standard UniVTac closed-loop eval.

The standard protocol, per task: the first 100 seeds from 1000000 upward that do
not raise. UniVTac's eval_policy.py makes that the definition -- an exception
does `test_num -= 1` and moves on, so an erroring seed is skipped, not scored.

Ground truth is UniVTac's own per-run logs,
    <univtac>/eval_result/<policy>/<task>/<deploy>/<stamp>/log.log
filtered to stamps >= the run's `since`. Nothing here keeps its own record of
what finished, so a crash, a reboot or a killed worker can never make the tally
disagree with the evidence -- `requeue` simply re-derives the missing seeds.

  init    : create <run_dir>/queue.txt from what is still missing
  claim   : atomically pop one chunk (prints "task first last", rc=1 if empty)
  requeue : rebuild the queue from the tally (only when no worker is running)
  tally   : per-task results -> summary.json / summary.md (and stdout)

Chunks are small (5 seeds) and interleaved round-robin across tasks, so interim
results cover all eight tasks instead of finishing one task at a time. Each
chunk is run with --start_seed first --max_seed last, so an erroring seed can
never spill into a neighbouring chunk; the gap is refilled by `requeue`.
"""
import argparse
import fcntl
import os
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

UNIVTAC = Path(os.environ.get("UNIVTAC_ROOT", "UniVTAC"))
TASKS = ["lift_bottle", "lift_can", "put_bottle_in_shelf", "grasp_classify",
         "insert_hole", "insert_tube", "insert_HDMI", "pull_out_key"]
SEED0 = 1000000

DONE = re.compile(r"\] Seed (\d+) (success|failed) after ([\d.]+) s\.\s*\n"
                  r"steps:\s*(\d+)\s*, actions:\s*(\d+)")
ERR = re.compile(r"\] Seed (\d+) occurred exception")


def load_meta(run_dir):
    return json.loads((run_dir / "meta.json").read_text())


def scan(meta):
    """task -> seed -> dict(ok, sec, steps, actions); first record wins."""
    root = UNIVTAC / "eval_result" / meta["policy"]
    done, err = defaultdict(dict), defaultdict(set)
    for t in meta["tasks"]:
        for d in sorted((root / t / meta["deploy"]).glob("*")):
            log = d / "log.log"
            if d.name < meta["since"] or not log.exists():
                continue
            txt = log.read_text(errors="ignore")
            for s, st, sec, steps, acts in DONE.findall(txt):
                done[t].setdefault(int(s), dict(ok=st == "success", sec=float(sec),
                                                steps=int(steps), actions=int(acts)))
            for s in ERR.findall(txt):
                err[t].add(int(s))
    return done, err


def counted(meta, done_t):
    """The scored set: the first `total` finished seeds in seed order."""
    return dict(sorted(done_t.items())[: meta["total"]])


def todo_for(meta, t, done, err):
    need = meta["total"] - min(meta["total"], len(done[t]))
    out, s = [], SEED0
    while len(out) < need:
        if s not in done[t] and s not in err[t]:
            out.append(s)
        s += 1
    return out


def build_queue(meta, done, err):
    per_task = []
    for t in meta["tasks"]:
        seeds, chunks = todo_for(meta, t, done, err), []
        for s in seeds:
            if chunks and s == chunks[-1][2] + 1 and chunks[-1][2] - chunks[-1][1] + 1 < meta["chunk"]:
                chunks[-1][2] = s
            else:
                chunks.append([t, s, s])
        per_task.append(chunks)
    out = []                                    # round-robin across tasks
    while any(per_task):
        for c in per_task:
            if c:
                out.append(c.pop(0))
    return out


def write_queue(run_dir, chunks):
    tmp = run_dir / "queue.txt.tmp"
    tmp.write_text("".join(f"{t} {a} {b}\n" for t, a, b in chunks))
    tmp.replace(run_dir / "queue.txt")


def cmd_init(a):
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(policy=a.policy, deploy=a.deploy, tasks=a.tasks, total=a.total,
                chunk=a.chunk, since=a.since or time.strftime("%Y-%m-%d_%H:%M:%S"))
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    chunks = build_queue(meta, *scan(meta))
    write_queue(run_dir, chunks)
    print(f"queued {len(chunks)} chunks / {sum(b - a + 1 for _, a, b in chunks)} episodes "
          f"(since {meta['since']})")


def cmd_requeue(a):
    run_dir = Path(a.run_dir)
    meta = load_meta(run_dir)
    chunks = build_queue(meta, *scan(meta))
    with open(run_dir / "queue.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        write_queue(run_dir, chunks)
    print(f"requeued {len(chunks)} chunks / {sum(b - a + 1 for _, a, b in chunks)} episodes")


def cmd_claim(a):
    run_dir = Path(a.run_dir)
    with open(run_dir / "queue.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        q = run_dir / "queue.txt"
        lines = q.read_text().splitlines() if q.exists() else []
        if not lines:
            raise SystemExit(1)
        q.write_text("".join(l + "\n" for l in lines[1:]))
        with open(run_dir / "claimed.txt", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d_%H:%M:%S')} {a.worker} {lines[0]}\n")
    print(lines[0])


def cmd_tally(a):
    run_dir = Path(a.run_dir)
    meta = load_meta(run_dir)
    done, err = scan(meta)
    rows, S, N = {}, 0, 0
    for t in meta["tasks"]:
        c = counted(meta, done[t])
        n, s = len(c), sum(v["ok"] for v in c.values())
        secs = [v["sec"] for v in c.values()]
        sps = [v["steps"] / v["sec"] for v in c.values() if v["sec"] > 0]
        rows[t] = dict(done=n, succ=s, rate=(100 * s / n if n else None),
                       errored_seeds=sorted(err[t]),
                       mean_sec_per_ep=(statistics.mean(secs) if secs else None),
                       mean_sim_steps_per_sec=(statistics.mean(sps) if sps else None))
        S, N = S + s, N + n
    total = meta["total"] * len(meta["tasks"])
    summary = dict(meta=meta, updated=time.strftime("%Y-%m-%d %H:%M:%S"), tasks=rows,
                   overall=dict(done=N, of=total, succ=S, rate=(100 * S / N if N else None)))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    md = [f"| task | done | success | rate | mean s/episode | sim steps/s | errored seeds |",
          "|---|---|---|---|---|---|---|"]
    for t, r in rows.items():
        md.append(f"| {t} | {r['done']}/{meta['total']} | {r['succ']} | "
                  + (f"{r['rate']:.1f}%" if r["rate"] is not None else "-") + " | "
                  + (f"{r['mean_sec_per_ep']:.0f}" if r["mean_sec_per_ep"] else "-") + " | "
                  + (f"{r['mean_sim_steps_per_sec']:.2f}" if r["mean_sim_steps_per_sec"] else "-")
                  + f" | {len(r['errored_seeds'])} |")
    md.append(f"| **overall** | {N}/{total} | {S} | "
              + (f"**{100 * S / N:.1f}%**" if N else "-") + " | | | |")
    text = f"_updated {summary['updated']}_\n\n" + "\n".join(md) + "\n"
    (run_dir / "summary.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--policy", default="FlexPiTactile")
    p.add_argument("--deploy", default="deploy")
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--total", type=int, default=100)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--since", default=None,
                   help="count UniVTac logs stamped at/after this (default: now)")
    p.set_defaults(fn=cmd_init)
    for name, fn in [("claim", cmd_claim), ("requeue", cmd_requeue), ("tally", cmd_tally)]:
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        if name == "claim":
            p.add_argument("--worker", default="w?")
        p.set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
