#!/usr/bin/env python3
"""Success rate per model and task from the result.json files written by run_robot.py.

    python real/summarize_trials.py logs/real
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding the trial folders")
    a = ap.parse_args()
    cells = defaultdict(lambda: [0, 0])
    for f in sorted(Path(a.root).glob("*/result.json")):
        r = json.loads(f.read_text())
        cell = cells[(r["model"], r["task"])]
        cell[0] += int(bool(r.get("success")))
        cell[1] += 1
    models = sorted({m for m, _ in cells})
    tasks = sorted({t for _, t in cells})
    print("model".ljust(28) + "".join(t.rjust(14) for t in tasks) + "avg".rjust(10))
    for m in models:
        rates = []
        line = m.ljust(28)
        for t in tasks:
            s, n = cells.get((m, t), (0, 0))
            line += (f"{s}/{n} ({100 * s / n:.0f}%)" if n else "-").rjust(14)
            if n:
                rates.append(s / n)
        line += (f"{100 * sum(rates) / len(rates):.1f}%" if rates else "-").rjust(10)
        print(line)


if __name__ == "__main__":
    main()
