# flex-π (vendored) + 4DTac

This directory is a copy of [flex-π](https://github.com/geyan21/flex-pi)
(upstream commit `20c1b2b`, see `VENDORED_FROM.txt`, MIT license in
`LICENSE`), trimmed to what the 4DTac experiments use and extended with:

* the pseudo-tactile stream (`tt_patch_embedding`, `tt_head`) and its
  flex-joint present/joint sampling (`src/flexpi/models/flexpi.py`);
* the tactile expert in the Mixture-of-Transformers, initialised from
  N0-TWAM-base (`src/flexpi/tactile/`, `tactile_expert` in the model config);
* the Stage-1 renderer `VisualTactileRenderer`
  (`src/flexpi/models/visual_tactile_encoder.py`);
* tactile keys in the LeRobot dataset (`src/flexpi/datasets/lerobot/`);
* per-group learning rates (`lr_groups` in the task config) in `src/flexpi/trainer.py`;
* online pseudo-tactile for LIBERO evaluation (`experiments/libero/`).

See the [top-level README](../README.md) and `docs/` for how to run the 4DTac
experiments. For flex-π itself (installation details, weights, the original
benchmarks), refer to the upstream repository.
