#!/usr/bin/env bash
# Assemble <dataset>_moge3 from the original dataset: everything linked except the two
# depth feature directories, which hold the MoGe-3 depth written by scripts/build_moge3_depth.py. Verifies that every
# depth mkv exists and decodes to the RGB frame count, then writes meta/depth_provenance.json.
set -euo pipefail
SRC=${SRC:?SRC=<twin dataset root>}
OUT=${OUT:-${SRC}_moge3}
PY=${PY:-python}
mkdir -p "$OUT/meta" "$OUT/videos"
# parquet tables: link the directory
[[ -e $OUT/data ]] || ln -s "$SRC/data" "$OUT/data"
# meta: copy files (small) so the new dir is self-contained
for f in info.json tasks.jsonl episodes.jsonl episodes_stats.jsonl camera_intrinsics.json state_convention.json; do cp -f "$SRC/meta/$f" "$OUT/meta/$f"; done
[[ -e $OUT/meta/episodes_sidecar ]] || ln -s "$SRC/meta/episodes_sidecar" "$OUT/meta/episodes_sidecar"
# videos: link the RGB feature dirs per chunk; depth dirs are real (written by the builder)
for ch in "$SRC"/videos/chunk-*; do
  c=$(basename "$ch"); mkdir -p "$OUT/videos/$c"
  for cam in cam_high cam_left_wrist; do
    [[ -e $OUT/videos/$c/observation.images.$cam ]] || ln -s "$ch/observation.images.$cam" "$OUT/videos/$c/observation.images.$cam"
    mkdir -p "$OUT/videos/$c/observation.depth_ffv1.$cam"
  done
done
echo "verifying depth files against RGB frame counts (this decodes every mkv)..."
$PY - "$SRC" "$OUT" <<'EOF'
import sys, json, av, os
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.load(open(src/"meta"/"info.json")); chunks = int(info["chunks_size"])
eps = [json.loads(l) for l in open(src/"meta"/"episodes.jsonl")]
def nframes(p):
    c = av.open(str(p)); n = sum(1 for _ in c.decode(video=0)); c.close(); return n
missing, bad = [], []
for e in eps:
    ep = e["episode_index"]; ch = f"chunk-{ep//chunks:03d}"
    for cam in ("cam_high", "cam_left_wrist"):
        d = out/"videos"/ch/f"observation.depth_ffv1.{cam}"/f"episode_{ep:06d}.mkv"
        if not d.exists(): missing.append(str(d)); continue
        n = nframes(d)
        if n != e["length"]: bad.append((str(d), n, e["length"]))
print("episodes", len(eps), "missing depth files", len(missing), "frame-count mismatches", len(bad))
if missing[:3]: print("first missing:", missing[:3])
if bad[:3]: print("first bad:", bad[:3])
assert not missing and not bad, "depth incomplete"
json.dump({"depth_source": "MoGe-3 ViT-G (Ruicheng/moge-3-vitg) metric depth predicted from the stored 512x512 RGB with the dataset fov_x; uint16 mm, 0 = masked/invalid",
           "rgb_parquet_meta": f"linked from {src}", "built_by": "twingen/scripts/build_moge3_depth.py + assemble_moge3_dataset.sh"},
          open(out/"meta"/"depth_provenance.json", "w"), indent=1)
print("provenance written")
EOF
echo "assembled $OUT"; du -sh "$OUT/videos" 2>/dev/null | cut -f1
