#!/usr/bin/env python3
"""Upload the 4DTac checkpoints to the Hugging Face Hub.

Expected local layout (``--src``), mirroring ``flexpi/checkpoints/4dtac/``:

    univtac_renderer/renderer_final.pt
    univtac_4dtac/{config.yaml,dataset_stats.json,checkpoints/weights/step_005000.pt}
    univtac_flexpi/{config.yaml,dataset_stats.json,checkpoints/weights/step_005000.pt}
    libero_renderer/renderer_final.pt
    libero_4dtac/{config.yaml,dataset_stats.json,checkpoints/weights/step_005000.pt}
    data/univtac_moge_scale.json

Only these files are uploaded (optimizer/DeepSpeed state, logs and anything
else in the run directories are skipped). The token is read from ``HF_TOKEN``;
nothing is hard-coded. The repository is created **private** unless
``--public`` is passed.

    HF_TOKEN=... python tools/upload_to_hf.py --repo <org>/4DTac --src <dir> --dry-run
    HF_TOKEN=... python tools/upload_to_hf.py --repo <org>/4DTac --src <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

EXPECTED = [
    "univtac_renderer/renderer_final.pt",
    "univtac_4dtac/config.yaml",
    "univtac_4dtac/dataset_stats.json",
    "univtac_4dtac/checkpoints/weights/step_005000.pt",
    "univtac_flexpi/config.yaml",
    "univtac_flexpi/dataset_stats.json",
    "univtac_flexpi/checkpoints/weights/step_005000.pt",
    "libero_renderer/renderer_final.pt",
    "libero_4dtac/config.yaml",
    "libero_4dtac/dataset_stats.json",
    "libero_4dtac/checkpoints/weights/step_005000.pt",
    "data/univtac_moge_scale.json",
]
OPTIONAL = ["univtac_renderer/stage1_metrics.json", "libero_renderer/stage1_metrics.json"]
# Strings that must not appear in uploaded text files (configs carry absolute paths
# of the training machines). Extend with --forbid.
DEFAULT_FORBID = ["/mnt/", "/workspace/", "/home/", "/root/", "/Users/"]


def sha256(p: Path, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="<org>/<name> on the Hub")
    ap.add_argument("--src", required=True, type=Path, help="local release directory")
    ap.add_argument("--card", type=Path, default=Path(__file__).with_name("model_card.md"),
                    help="model card uploaded as README.md")
    ap.add_argument("--public", action="store_true", help="create the repository as public (default: private)")
    ap.add_argument("--allow-missing", action="store_true", help="upload whatever expected files exist")
    ap.add_argument("--forbid", action="append", default=[], help="extra string that must not occur in text files")
    ap.add_argument("--dry-run", action="store_true", help="check and list files, upload nothing")
    a = ap.parse_args()

    files = [f for f in EXPECTED + OPTIONAL if (a.src / f).is_file()]
    missing = [f for f in EXPECTED if f not in files]
    if missing:
        print("missing:\n  " + "\n  ".join(missing), file=sys.stderr)
        if not a.allow_missing:
            return 1

    forbid = DEFAULT_FORBID + a.forbid
    bad = []
    for f in files:
        if f.endswith((".yaml", ".json")):
            text = (a.src / f).read_text(errors="replace")
            bad += [f"{f}: contains {s!r}" for s in forbid if s in text]
    if bad:
        print("refusing to upload, scrub these first:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1

    manifest = {f: {"bytes": (a.src / f).stat().st_size, "sha256": sha256(a.src / f)} for f in files}
    for f, m in manifest.items():
        print(f"{m['bytes'] / 2**30:8.2f} GiB  {m['sha256'][:12]}  {f}")
    if a.dry_run:
        print(f"[dry-run] would upload {len(files)} files + README.md + SHA256SUMS.json "
              f"to {a.repo} ({'public' if a.public else 'private'})")
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("set HF_TOKEN", file=sys.stderr)
        return 1
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(a.src / f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(a.card)))
    ops.append(CommitOperationAdd(path_in_repo="SHA256SUMS.json",
                                  path_or_fileobj=json.dumps(manifest, indent=1).encode()))
    api.create_commit(a.repo, repo_type="model", operations=ops, commit_message="4DTac checkpoints")
    print(f"uploaded {len(files)} files to https://huggingface.co/{a.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
