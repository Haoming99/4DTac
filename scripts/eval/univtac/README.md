# UniVTAC closed-loop evaluation

Closed-loop evaluation of flex-π and flex-π + 4DTac checkpoints on the
[UniVTAC](https://github.com/univtac/UniVTAC) benchmark (8 tasks).

## Protocol

* 8 tasks × 100 seeds (`1000000`–`1000099`) = 800 episodes, stock
  `task_config/clean.yml`, UniVTAC's own step limits, `check_success` and
  `check_early_stop`.
* Every predicted action is executed at demo pace: IK to the target pose, then
  2 physics ticks (one HDF5 frame). UniVTAC's full-plan `delta_ee` executor is
  not supported.
* The policy re-plans every 4 actions (`chunk_exec=4`).
* Grasp threshold 27.9 mm on `insert_hole`, `insert_tube`, `insert_HDMI` and
  `pull_out_key` (requires the patch below).
* Input frames go through the same JPEG round-trip as the training recorder,
  and MoGe-3 sees frames in the same channel order as the training caches
  (`jpeg_roundtrip=1`, `moge_swap_rb=1`).

**The policy never reads UniVTAC's simulated gel signals.** The client
(`univtac_policy/FlexPiTactile/deploy_policy.py`) sends only the two RGB views
and proprioception; the server synthesises the pseudo-tactile canvas from them
with MoGe-3 + the Stage-1 renderer.

## Architecture

Isaac Lab and flex-π pin incompatible torch / transformers versions, so the
evaluation is split into two processes:

* `univtac_policy/FlexPiTactile/deploy_policy.py` – a thin numpy/stdlib-only
  client that runs inside UniVTAC's Isaac Lab interpreter;
* `univtac_policy/FlexPiTactile/flexpi_server.py` – a FastAPI server running in
  the flex-π environment, holding the policy, MoGe-3 and the tactile renderer.

## Setup

```bash
# 1. UniVTAC checkout (tested at upstream commit 0dafa10) + our env-gated patch
git clone https://github.com/univtac/UniVTAC.git $UNIVTAC_ROOT
git -C $UNIVTAC_ROOT checkout 0dafa10
git -C $UNIVTAC_ROOT apply $PWD/scripts/eval/univtac/univtac_patches/univtac_eval.patch

# 2. Install the policy plug-in (the launcher refuses to start if the copy differs)
mkdir -p $UNIVTAC_ROOT/policy/FlexPiTactile
cp univtac_policy/FlexPiTactile/* $UNIVTAC_ROOT/policy/FlexPiTactile/

# 3. Interpreters
export UNIVTAC_ROOT=/path/to/UniVTAC
export UNIVTAC_PY=/path/to/univtac-env/bin/python   # Isaac Lab env from UniVTAC's install guide
export SERVER_PY=/path/to/flexpi-env/bin/python     # flex-π env (see docs/INSTALL.md)
```

The patch only adds two opt-in environment hooks (`UNIVTAC_TACTILE_DATA_TYPES`
and `UNIVTAC_GRASP_THR`); with neither variable set UniVTAC behaves exactly as
upstream.

## Running

Plan a run (writes `meta.json`, `plan.json` and per-host seed queues), then
launch it. Hosts default to `localhost`; with several GPU hosts that share a
file system, pass `--hosts h1 h2 ...` (non-local hosts are reached over ssh).

```bash
cd scripts/eval/univtac

# flex-π + 4DTac
python3 cluster_plan.py plan --run-dir ../../../results/univtac/4dtac \
    --ckpt ../../../flexpi/checkpoints/4dtac/univtac_4dtac/checkpoints/weights/step_005000.pt \
    --set arm=tactile_vis --set task_config=univtac_4dtac \
    --set stats=../../../flexpi/checkpoints/4dtac/univtac_4dtac/dataset_stats.json \
    --set jpeg_roundtrip=1 --set pointmap=1 --set moge_swap_rb=1 --set chunk_exec=4 \
    --set 'grasp_thr={"insert_hole":27.9,"insert_tube":27.9,"insert_HDMI":27.9,"pull_out_key":27.9}'

# flex-π baseline: same command with
#   --set arm=baseline --set task_config=univtac_flexpi  and the baseline checkpoint / stats

bash cluster_eval.sh preflight <run_dir>   # stale processes / GPU / port / lock
bash cluster_eval.sh launch    <run_dir>
bash cluster_eval.sh status    <run_dir>   # progress + live tally
python3 cluster_plan.py tally --run-dir <run_dir>
```

Each host runs one policy server plus `--workers` (default 2) Isaac workers on
one GPU. An 800-episode run takes roughly 7–9 h on 8 × L40S.

`meta.json` fields read by `run_eval_host.sh`: `arm` (`tactile_vis` |
`baseline`), `task_config`, `stats`, `chunk_exec`, `pointmap`,
`jpeg_roundtrip`, `moge_swap_rb`, `grasp_thr`, `ticks_per_slot`, and
optionally `flexpi_repo` (the flex-π tree whose `src/` and configs the server
loads; defaults to this repository's `flexpi/`).
