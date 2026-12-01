#!/usr/bin/env python3
"""Seed plan, per-host queues and tally for a UniVTac eval spread over several
hosts that share one file system (one GPU per host).

Why not eval_queue.py as-is: its queue is one file claimed under flock, and
a network file system may not honour flock across machines. Its tally also counts
every `deploy/` log newer than `since`, i.e. any other run's episodes too.

Here every (task, seed) is assigned centrally, once, to one host. A host's
queue is only ever claimed by that host's own workers (same kernel, so flock is
fine). Every worker passes its own deploy config, <run>/hosts/<alias>/deploy/
<tag>_<alias>_w<k>.yml, so UniVTac writes to
    UniVTAC/eval_result/FlexPiTactile/<task>/<tag>_<alias>_w<k>/<stamp>/
-- a directory no other worker, host or run can touch. The tally reads only
<tag>_* directories.

Protocol is UniVTac's standard one: per task `total` (100) seeds from 1000000,
8 tasks = 800 episodes. An episode that raises (typically Isaac's 120 s reset
timeout) is not scored; `topup` re-queues its seed ONCE, and a seed that raises
twice is replaced by the next unused seed, allocated here so two hosts never
pick the same one. Seeds that left no record at all (crash) are re-run as is.

Queues: blocks of `block` consecutive seeds of one task, rotated over hosts so
every host sees every task early (partial tallies are unbiased) and a
task-scoped server (N0-TWAM) restarts once per block, not per episode.

  plan    : write meta.json, plan.json, hosts/<alias>/queue.txt
  claim   : pop one item from a host's queue ("task seed"), rc=1 if empty
  tally   : summary.md / summary.json (whole run, or --host)
  topup   : re-queue errored seeds (once), replace twice-errored ones, re-run
            seeds that left no record; spread over idle hosts
"""
import argparse
import fcntl
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_queue import DONE, ERR, SEED0, TASKS, UNIVTAC  # noqa: E402

# s/episode at demo pace (ticks_per_slot=2), incl. ~200 s Isaac start-up per item
# (one item = one seed = one process): wsd5k-tick2-800 means + 200. Only used for
# load balancing and estimates.
EST = {"lift_bottle": 510, "grasp_classify": 300, "lift_can": 410,
       "insert_HDMI": 610, "pull_out_key": 350, "insert_tube": 350,
       "put_bottle_in_shelf": 570, "insert_hole": 350}


def lpt(items, loads):
    """Longest-processing-time-first onto the least-loaded bin."""
    out = defaultdict(list)
    for it in sorted(items, key=lambda x: -EST[x[0]]):
        h = min(loads, key=lambda k: (loads[k], k))
        out[h].append(it)
        loads[h] += EST[it[0]]
    return out


def write_queue(hd, items, keep_order=False):
    hd.mkdir(parents=True, exist_ok=True)
    if not keep_order:
        items = sorted(items, key=lambda x: (-EST[x[0]], x[0], x[1]))
    tmp = hd / "queue.txt.tmp"
    tmp.write_text("".join(f"{t} {s}\n" for t, s in items))
    tmp.replace(hd / "queue.txt")


def _meta_value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def cmd_plan(a):
    run = Path(a.run_dir)
    hosts = a.hosts
    tag = a.tag or run.name.replace("-", "_")
    # Blocks of `block` consecutive seeds of one task; block j -> host (j + j//H) % H.
    # The shift matters when #tasks is a multiple of #hosts: plain j % H would hand
    # every host a single task for the whole run.
    blocks = [[(t, SEED0 + i) for i in range(b0, min(b0 + a.block, a.total))]
              for b0 in range(0, a.total, a.block) for t in a.tasks]
    H = len(hosts)
    assign = {h: [] for h in hosts}
    for j, blk in enumerate(blocks):
        assign[hosts[(j + j // H) % H]] += blk

    flat = [(t, s) for h in hosts for t, s in assign[h]]
    assert len(flat) == len(set(flat)) == a.total * len(a.tasks), "duplicate seed"
    for t in a.tasks:
        assert sorted(s for tt, s in flat if tt == t) == list(range(SEED0, SEED0 + a.total))

    print(f"tag {tag}  |  {len(flat)} episodes on {H} hosts x {a.workers} workers"
          f"  |  policy {a.policy}, ticks_per_slot {a.ticks_per_slot}")
    for h in hosts:
        est = sum(EST[t] for t, _ in assign[h]) / a.workers / 3600
        per_task = defaultdict(int)
        for t, _ in assign[h]:
            per_task[t] += 1
        print(f"  {h:8s} {len(assign[h]):3d} eps  ~{est:.1f} h  " + " ".join(f"{t}:{n}" for t, n in sorted(per_task.items())))
    if a.dry_run:
        return
    if (run / "meta.json").exists():
        raise SystemExit(f"{run} already planned; refusing to overwrite")
    run.mkdir(parents=True, exist_ok=True)
    meta = dict(tag=tag, ckpt=a.ckpt, hosts=hosts, workers=a.workers,
                tasks=a.tasks, total=a.total, policy=a.policy,
                ticks_per_slot=a.ticks_per_slot,
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    for kv in a.set:                       # e.g. arm=tactile_vis stats=/path pool=/path note="..."
        k, _, v = kv.partition("=")
        meta[k] = _meta_value(v)
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    (run / "plan.json").write_text(json.dumps(
        {h: [[t, s] for t, s in assign[h]] for h in hosts}, indent=1))
    for h in hosts:
        write_queue(run / "hosts" / h, assign[h], keep_order=True)
    print(f"written {run}")


def cmd_claim(a):
    hd = Path(a.host_dir)
    with open(hd / "queue.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        q = hd / "queue.txt"
        lines = q.read_text().splitlines() if q.exists() else []
        if not lines:
            raise SystemExit(1)
        q.write_text("".join(l + "\n" for l in lines[1:]))
        with open(hd / "claimed.txt", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d_%H:%M:%S')} {a.worker} {lines[0]}\n")
    print(lines[0])


def scan(meta, host=None):
    """task -> seed -> record, from this run's UniVTac logs only."""
    root = UNIVTAC / "eval_result" / meta["policy"]
    # Run dirs are <tag>_<host>_...; anchoring on the host keeps a tag
    # from matching another tag it prefixes (moge3s_1k vs moge3s_1k_rep2).
    pat = f"{meta['tag']}_{host}_*" if host else f"{meta['tag']}_*"
    done, err, where = defaultdict(dict), defaultdict(set), {}
    for t in meta["tasks"]:
        for log in sorted((root / t).glob(f"{pat}/*/log.log")):
            txt = log.read_text(errors="ignore")
            for s, st, sec, steps, acts in DONE.findall(txt):
                s = int(s)
                if s in done[t]:
                    print(f"WARNING: {t} seed {s} finished twice ({where[t, s]} and {log})",
                          file=sys.stderr)
                    continue
                done[t][s] = dict(ok=st == "success", sec=float(sec),
                                  steps=int(steps), actions=int(acts))
                where[t, s] = str(log.parent.relative_to(root))
            for s in ERR.findall(txt):
                err[t].add(int(s))
    return done, err


def error_counts(meta):
    """task -> seed -> number of attempts that raised, over this run's logs."""
    root = UNIVTAC / "eval_result" / meta["policy"]
    cnt = defaultdict(lambda: defaultdict(int))
    for t in meta["tasks"]:
        for log in (root / t).glob(f"{meta['tag']}_*/*/log.log"):
            for s in ERR.findall(log.read_text(errors="ignore")):
                cnt[t][int(s)] += 1
    return cnt


def cmd_tally(a):
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    done, err = scan(meta, a.host)
    total = meta["total"]
    rows, S, N = {}, 0, 0
    for t in meta["tasks"]:
        c = dict(sorted(done[t].items())[:total]) if not a.host else done[t]
        n, s = len(c), sum(v["ok"] for v in c.values())
        secs = [v["sec"] for v in c.values()]
        rows[t] = dict(done=n, succ=s, rate=(100 * s / n if n else None),
                       seeds={k: v["ok"] for k, v in c.items()},
                       errored_seeds=sorted(err[t] - set(done[t])),
                       mean_sec_per_ep=(statistics.mean(secs) if secs else None))
        S, N = S + s, N + n
    summary = dict(meta=meta, host=a.host, updated=time.strftime("%Y-%m-%d %H:%M:%S"),
                   tasks=rows, overall=dict(done=N, succ=S, rate=(100 * S / N if N else None)))
    md = ["| task | done | success | rate | mean s/episode | errored seeds |",
          "|---|---|---|---|---|---|"]
    for t, r in rows.items():
        md.append(f"| {t} | {r['done']}" + ("" if a.host else f"/{total}")
                  + f" | {r['succ']} | " + (f"{r['rate']:.1f}%" if r["rate"] is not None else "-")
                  + " | " + (f"{r['mean_sec_per_ep']:.0f}" if r["mean_sec_per_ep"] else "-")
                  + f" | {' '.join(str(s - SEED0) for s in r['errored_seeds']) or '-'} |")
    md.append(f"| **overall** | {N}" + ("" if a.host else f"/{total * len(meta['tasks'])}")
              + f" | {S} | " + (f"**{100 * S / N:.1f}%**" if N else "-") + " | | |")
    head = f"_{meta['tag']}{' / ' + a.host if a.host else ''} -- updated {summary['updated']}_\n\n"
    text = head + "\n".join(md) + "\n"
    out = run / "hosts" / a.host if a.host else run
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(text)
    print(text)


def cmd_topup(a):
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    plan = json.loads((run / "plan.json").read_text())
    done, err = scan(meta)
    nerr = error_counts(meta)
    tried = defaultdict(set)                 # every seed ever queued
    for items in plan.values():
        for t, s in items:
            tried[t].add(s)
    for f in run.glob("topup_*.json"):
        for h, items in json.loads(f.read_text()).items():
            if h.startswith("_"):            # bookkeeping entries, not queues
                continue
            for t, s in items:
                tried[t].add(s)
    todo, why = [], defaultdict(dict)
    for t in meta["tasks"]:
        need = meta["total"] - min(meta["total"], len(done[t]))
        # no record at all (crash) -> same seed; raised once -> same seed again;
        # raised twice -> give up on it and use the next unused seed
        lost = sorted(s for s in tried[t] if s not in done[t] and s not in err[t])
        retry = sorted(s for s in err[t] if s not in done[t] and nerr[t][s] < 2)
        again = (lost + retry)[:need]
        todo += [(t, s) for s in again]
        need -= len(again)
        why[t] = dict(lost=lost, retry_once=retry,
                      abandoned=sorted(s for s in err[t] if s not in done[t] and nerr[t][s] >= 2))
        s = max(tried[t]) + 1
        fresh = []
        while need > 0:
            todo.append((t, s)); fresh.append(s); s += 1; need -= 1
        why[t]["fresh"] = fresh
    if not todo:
        print("nothing to top up"); return
    hosts = a.hosts or meta["hosts"]
    assign = lpt(todo, {h: 0 for h in hosts})
    print(f"top-up: {len(todo)} items")
    for h in hosts:
        if assign.get(h):
            print(f"  {h:8s} " + " ".join(f"{t}:{s - SEED0}" for t, s in assign[h]))
    if a.dry_run:
        return
    for h in hosts:
        hd = run / "hosts" / h
        if (hd / "queue.txt").exists() and (hd / "queue.txt").read_text().strip():
            raise SystemExit(f"{h} still has a non-empty queue; refusing")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = {h: [[t, s] for t, s in v] for h, v in assign.items()}
    out["_why"] = {t: w for t, w in why.items() if any(w.values())}
    (run / f"topup_{stamp}.json").write_text(json.dumps(out, indent=1))
    for h, items in assign.items():
        write_queue(run / "hosts" / h, items)
    print("queues written; relaunch those hosts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--hosts", nargs="+", default=["localhost"])
    p.add_argument("--workers", type=int, default=2,
                   help="Isaac workers per host (2 fit next to one flex-pi server on a 48 GB GPU)")
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--total", type=int, default=100, help="seeds per task (100 = standard, 800 episodes)")
    p.add_argument("--block", type=int, default=5, help="consecutive seeds of one task per queue block")
    p.add_argument("--policy", default="FlexPiTactile", choices=["FlexPiTactile"])
    p.add_argument("--ticks-per-slot", type=int, default=2, help="physics ticks per action (2 = demo pace)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="extra meta.json field (JSON-parsed if possible), repeatable")
    p.add_argument("--tag", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("claim")
    p.add_argument("--host-dir", required=True)
    p.add_argument("--worker", default="w?")
    p.set_defaults(fn=cmd_claim)
    p = sub.add_parser("tally")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--host", default=None)
    p.set_defaults(fn=cmd_tally)
    p = sub.add_parser("topup")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--hosts", nargs="+", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_topup)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
