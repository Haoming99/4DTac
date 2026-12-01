# Real robot: digital twin, training, deployment

The real-robot policies are trained only on demonstrations generated in a MuJoCo
digital twin of a UR5 cell and are deployed on the real robot without further
training. No tactile sensor is used: 4DTac renders touch from live MoGe-3
geometry and the robot's kinematics.

| Task | Prompt (byte-exact) | Twin demonstrations |
|---|---|---:|
| Block Stacking | `pick up one cube and place it on the other cube` | 500 |
| Paper Cup Stacking | `stack the white paper cups together` | 1,000 |
| Socket Plugging | `pick up the charger and plug it into the power strip` | 1,000 |

| Method | Block | Cup | Socket | Avg. |
|---|---:|---:|---:|---:|
| flex-π (twin data only) | 95 | 75 | 20 | 63.3 |
| flex-π + 4DTac (twin data only) | **100** | **85** | **35** | **73.3** |

Success rate (%) over 20 real-robot trials per task. Checkpoints:
`real_4dtac`, `real_flexpi` and `real_renderer` ([CHECKPOINTS.md](CHECKPOINTS.md)).

```text
twin/
├── scene/                 # the MuJoCo scene (UR5 + Robotiq 2F-85 + two D435 cameras + task objects)
│   ├── scene_socket.xml, scene_paper_cups.xml, scene_blocks.xml
│   ├── tasks/{socket,cups,blocks}/
│   └── assets/
└── twingen/               # demonstration generator (scripted experts, layouts, rendering, LeRobot writer)
    ├── twingen/           # package: tasks socket_d, cups_d, blocks_d
    ├── assets/blocks_d/   # two identical 48.26 mm cubes for Block Stacking
    └── scripts/           # MoGe-3 depth, Stage 0, MoGe tokens, Stage-1 roots, online tactile builder
flexpi/configs/task/twin_4dtac.yaml, twin_flexpi.yaml    # Stage 2
real/                      # reference deployment (policy server + robot runner)
```

## 1. Environments

* **Twin** (data generation, Stage 0, tokens): Python 3.11, `mujoco==3.17.0`,
  `numpy scipy pyarrow av imageio-ffmpeg opencv-python-headless`. Rendering uses
  EGL (`MUJOCO_GL=egl`) on a GPU machine.
* **MoGe-3**: Python 3.11, `moge` 3.0.0, triton 3.4.0 (training depth was built
  with torch 2.7.1 cu128); the frozen pip list of the deployment depth worker is
  [`real/envs/moge_worker.txt`](../real/envs/moge_worker.txt). The weights are
  `Ruicheng/moge-3-vitg` (`model.pt`) from Hugging Face.
* **flex-π** (Stage 1, Stage 2, policy server): the environment of
  [INSTALL.md](INSTALL.md); [`real/envs/server_flexpi_libero.txt`](../real/envs/server_flexpi_libero.txt)
  is the frozen pip list of the server.
* **Robot client**: [`real/envs/robot.txt`](../real/envs/robot.txt)
  (`ur_rtde`, `pyrealsense2`, `pyzmq`, `msgpack`, OpenCV) plus the MoGe-3
  environment above for depth.

All commands below run from the repository root unless stated otherwise.

## 2. Demonstrations

`twingen` generates each task in two phases (A: expert rollouts and success
filtering; B: rendering) and writes a LeRobot v2.1 dataset (20 fps, 512×512
`cam_high` / `cam_left_wrist`, simulator depth, 8-D state, 7-D actions).
Output locations are set with `TWINGEN_OUT_ROOT` (dataset) and
`TWINGEN_RUNS_ROOT` (logs, traces).

```bash
cd twin/twingen
export MUJOCO_GL=egl TWINGEN_RUNS_ROOT=../../data/twin/runs

# Socket Plugging + Paper Cup Stacking (1,000 each)
export TWINGEN_OUT_ROOT=../../data/twin/SocketCups2000_D TWINGEN_DATASET_TASKS=socket_d,cups_d
python -m twingen.orchestrate --task socket_d full --target 1000
python -m twingen.orchestrate --task cups_d full --target 1000
python -m twingen.orchestrate finalize_all

# Block Stacking (500)
export TWINGEN_OUT_ROOT=../../data/twin/Blocks500_D TWINGEN_DATASET_TASKS=blocks_d
python -m twingen.orchestrate --task blocks_d full --target 500
python -m twingen.orchestrate finalize_all

# 2,500-episode dataset (blocks renumbered to 2000-2499)
python scripts/compose_task_dataset.py compose --base ../../data/twin/SocketCups2000_D \
    --add ../../data/twin/Blocks500_D --add-task blocks_d --out ../../data/twin/SocketCupsBlocks2500_D
python scripts/audit_dataset.py --root ../../data/twin/SocketCupsBlocks2500_D
```

`--task X preview --preview-n 20` renders a small preview first. Worker counts
are set with `TWINGEN_PHASE_A_WORKERS` / `TWINGEN_PHASE_B_WORKERS`.

## 3. MoGe-3 depth

The policies never see simulator depth. The depth stream is replaced by MoGe-3
ViT-G predicted from the same 512×512 RGB crops (resolution level 6, one
refinement step, fp16, the cameras' horizontal field of view), stored as uint16
millimetres. One process per GPU:

```bash
cd twin/twingen
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g python scripts/build_moge3_depth.py --src ../../data/twin/SocketCupsBlocks2500_D \
      --out ../../data/twin/SocketCupsBlocks2500_D_moge3 --ckpt <moge-3-vitg/model.pt> \
      --shard $g --nshards 8 --batch 16 &
done; wait
SRC=../../data/twin/SocketCupsBlocks2500_D OUT=../../data/twin/SocketCupsBlocks2500_D_moge3 \
    bash scripts/assemble_moge3_dataset.sh
```

`SocketCupsBlocks2500_D_moge3` is the training dataset of both policies.

## 4. Stage 0 and Stage 1

Stage 0 places a virtual gel camera behind each Robotiq pad and renders the
`(d, sx, sy)` canvas from the twin's exact geometry; the renderer's inputs are
the MoGe-3 depth of both views back-projected into each pad's camera frame.

```bash
cd twin/twingen
D=../../data/twin/SocketCupsBlocks2500_D; DM=${D}_moge3; T=../../data/twin/tactile
python scripts/twin_stage0.py --tasks socket_d,cups_d,blocks_d --dataset $D --out $T/stage0
python scripts/twin_moge_tac.py scale --sim $D --moge $DM --out $T/moge_scale.json   # per-task head-depth scale
python scripts/twin_moge_tac.py build --moge $DM --stage0 $T/stage0 --scale $T/moge_scale.json --out $T/moge_tac
ln -s $(realpath $T/stage0/gel_pose) $DM/gel_pose; ln -s $(realpath $T/moge_tac) $DM/moge_tac
python scripts/twin_stage1_roots.py --tasks socket_d,cups_d,blocks_d --counts 1000,1000,500 \
    --stage0 $T/stage0 --moge-tac $T/moge_tac --out $T/stage1
cd ../..
python scripts/tactile/train_renderer.py --data-root data/twin/tactile/stage1 --vis-dir moge_tac --cond-keep geom \
    --holdout-per-task 50 --num-workers 32 --out flexpi/checkpoints/4dtac/real_renderer
python twin/twingen/scripts/twin_renderer_eval.py --data-root data/twin/tactile/stage1 \
    --ckpt flexpi/checkpoints/4dtac/real_renderer/renderer_final.pt --holdout 50 --out heldout_eval.json
```

The renderer uses the default settings of `train_renderer.py` (20,000 steps,
batch 48, lr 3e-4). `twin_tactile_kin.py` writes the gripper-linkage table used
by the online builder (`tactile/tactile_kin.npz` of the `real_4dtac`
checkpoint).

## 5. Stage 2

Both policies warm-start from flex-π's released LIBERO checkpoint with its
normalisation statistics; 5,000 steps, batch 384. Precompute the three prompt
encodings first (`flexpi/scripts/precompute_text_embeds.py`, as for LIBERO).

```bash
cd flexpi
ln -s ../../data/twin data/twin
TASK_CONFIG=twin_4dtac  OUTPUT_DIR=runs/twin_4dtac  bash scripts/train.sh   # flex-π + 4DTac
TASK_CONFIG=twin_flexpi OUTPUT_DIR=runs/twin_flexpi bash scripts/train.sh   # flex-π baseline
```

## 6. Deployment

`real/` is a reference implementation of the deployment interface the
checkpoints were trained for. It is written for a UR5 (CB3) with a Robotiq
2F-85 (URCap socket), a fixed and a wrist-mounted Intel RealSense D435, and one
GPU machine for the policy (about 15 GB of GPU memory) plus MoGe-3 on the robot
side. It implements the observation and action conventions exactly, but it is
not the full supervision stack of our cell: watch the robot at all times and
keep the emergency stop at hand.

**Inputs.** Each camera's 1280×720 colour frame is cropped to the 720×720
square centred on its principal point (missing bottom rows replicate the last
row) and resized to 512×512 (`real/robot/camera.py`). Depth for the point-map
stream and for the renderer is MoGe-3 on those crops — never sensor depth, never
rescaled (`real/robot/moge_depth.py`). The 8-D state is the twin's pinch-point
convention with the measured gripper opening (`real/robot/convention.py`). For
4DTac, the pseudo-tactile inputs are built on the robot side from the state at
every executed 20 Hz tick and the MoGe-3 depth of each capture
(`real/robot/tactile.py`, which uses `twin/twingen/scripts/twin_tactile_online.py`).

**Outputs.** 32 actions per call at 20 Hz: pinch-target deltas (0.05 m, 0.5 rad
per unit, rotation left-multiplied) and the commanded open fraction, sent to the
gripper as `round(255 (1 − g))`. The runner keeps the arm moving: each new
chunk is spliced into the executing plan at its frontier with a short cosine
blend (`real/robot/executor.py`).

**Setup.** Copy `real/config/robot.example.json` to `real/config/robot.json`
and fill in the controller address, the camera serials and a workspace box for
your table. Set the controller TCP to the flange (all zero). The register-to-gap
table under `gripper.count_to_gap` is for a Robotiq 2F-85; replace it if your
gripper differs. The crop assumes 1280×720 colour streams with a field of view
close to the training cameras' (`camera_intrinsics.json` of the checkpoint).

```bash
# GPU machine: policy server (loopback by default; --bind tcp://0.0.0.0 to expose it)
python real/policy_server.py --run-dir flexpi/checkpoints/4dtac/real_4dtac --tactile on  --port 5565
python real/policy_server.py --run-dir flexpi/checkpoints/4dtac/real_flexpi              --port 5566

# robot machine: one trial per call; the operator records success at the end
python real/run_robot.py --config real/config/robot.json --run-dir flexpi/checkpoints/4dtac/real_4dtac \
    --server tcp://127.0.0.1:5565 --task blocks --tactile on --moge-ckpt <moge-3-vitg/model.pt> --move-to-start
python real/summarize_trials.py logs/real
```

The server needs the Wan2.2-TI2V-5B VAE and DINOv3 weights of the flex-π
setup ([INSTALL.md](INSTALL.md)); the prompt encodings are read from
`<run>/text_cache`, so the umT5 encoder is not loaded.
