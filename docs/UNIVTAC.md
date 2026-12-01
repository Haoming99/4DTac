# UniVTAC

flex-π + 4DTac vs. flex-π on the 8 UniVTAC tasks (no tactile sensor is read
by either policy). Paper: 82.8 % vs. 78.8 % average success.

All commands run from the repository root unless noted. `$UNIVTAC_ROOT` is a
UniVTAC checkout (needed for object meshes and evaluation).

## 1. Data

Download the official demonstrations (`isaac45/`, 8 tasks × 100 episodes,
~111 GB) from [`byml/UniVTAC`](https://huggingface.co/datasets/byml/UniVTAC)
into `data/univtac_raw/`, then convert each task to LeRobot v2.1 in flex-π's
key layout (also writes the FK gel poses `gel_pose/`):

```bash
for t in lift_can lift_bottle insert_HDMI insert_hole insert_tube pull_out_key put_bottle_in_shelf grasp_classify; do
  python scripts/tactile/convert_univtac_to_lerobot.py \
      --src data/univtac_raw/isaac45/$t --out flexpi/data/univtac_lerobot/univtac_${t}_lerobot
done
```

MoGe-3 pseudo-depth for the pointmap stream (run in the `moge` env; the scale
correction is measured once, or use the released
`data/univtac_moge_scale.json`):

```bash
python scripts/tactile/calibrate_moge_scale.py          # -> flexpi/data/univtac_lerobot/moge_scale.json
for t in ...; do
  python scripts/tactile/label_moge_geometry.py --src data/univtac_raw/isaac45/$t \
      --out flexpi/data/univtac_lerobot/univtac_${t}_lerobot \
      --scale-json flexpi/data/univtac_lerobot/moge_scale.json
done
```

T5 text embeddings:

```bash
cd flexpi && bash scripts/run_precompute_text_embeds.sh univtac && cd ..
```

## 2. Stage 0 – pseudo-tactile targets (CPU)

Rasterise the simulator meshes through each virtual gel camera, then build the
`(d, sx, sy)` canvas. `build_gt_gel_geometry.py` needs `pxr` (usd-core) and
reads object meshes from `$UNIVTAC_ROOT/assets/objects`.

```bash
python scripts/tactile/build_gt_gel_geometry.py --raw-root data/univtac_raw \
    --out-dir gel_geom_gt                                 # -> <task>/gel_geom_gt/
python scripts/tactile/build_pseudo_tactile.py --geom-dir gel_geom_gt --exact \
    --out-dir pseudo_tactile_gt                           # -> <task>/pseudo_tactile_gt/
```

About 35 min for all 800 episodes on 8 processes.

## 3. Stage 1 – renderer

Pad-frame MoGe-3 geometry tokens for both views (`moge` env, one shard per GPU):

```bash
python scripts/tactile/build_moge_cache.py --shard $i --num-shards 8 --device cuda:$i   # -> <task>/moge_tac/
```

Train the renderer (single GPU, ~2.3 h; 20k steps, batch 48, lr 3e-4; the last
10 episodes of each task are held out):

```bash
python scripts/tactile/train_renderer.py --vis-dir moge_tac --cond-keep geom \
    --out flexpi/checkpoints/4dtac/univtac_renderer
```

## 4. Stage 2 – policy

Both arms warm-start from flex-π's released LIBERO checkpoint and train for
5,000 steps (WSD schedule, peak lr 5e-5, effective batch 384 on 8 GPUs):

```bash
cd flexpi
TASK_CONFIG=univtac_4dtac  OUTPUT_DIR=runs/univtac_4dtac  bash scripts/train.sh   # flex-π + 4DTac
TASK_CONFIG=univtac_flexpi OUTPUT_DIR=runs/univtac_flexpi bash scripts/train.sh   # flex-π baseline
```

`univtac_4dtac` loads the renderer from
`checkpoints/4dtac/univtac_renderer/renderer_final.pt` (frozen) and initialises
the tactile expert from `checkpoints/n0-twam-base`.

## 5. Evaluation

Closed loop in UniVTAC, 8 tasks × 100 seeds, with the policy in a separate
server process. See [scripts/eval/univtac/README.md](../scripts/eval/univtac/README.md)
for setup (UniVTAC patch, plug-in install) and the exact launch commands.
