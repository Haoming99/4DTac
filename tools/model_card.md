---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: robotics
tags:
  - robotics
  - tactile
  - world-action-model
  - manipulation
  - libero
  - univtac
  - real-robot
  - arxiv:2612.36281
---

# 4DTac checkpoints

Checkpoints for **4DTac: Imagining Touch from Visual Geometry for Contact-Rich
Manipulation**. 4DTac renders a pseudo-tactile canvas (contact depth + shear on
two virtual gel pads) from camera views and forward kinematics, and adds it to
the flex-π world action model as a stream that is both input and forecast
target. No tactile sensor is used at test time.

Paper: [arXiv:2612.36281](https://arxiv.org/abs/2612.36281). Code, installation and
evaluation instructions: [github.com/Haoming99/4DTac](https://github.com/Haoming99/4DTac).
Project page: [haoming99.github.io/4DTac](https://haoming99.github.io/4DTac/).

## Contents

| Path | Model | Result (paper) |
|---|---|---|
| `univtac_renderer/renderer_final.pt` | Stage-1 renderer for UniVTAC (1.9M params) | – |
| `univtac_4dtac/` | flex-π + 4DTac, UniVTAC (8 tasks), step 5000 | 82.8 % avg. success |
| `univtac_flexpi/` | flex-π baseline, same recipe without the tactile stream | 78.8 % |
| `libero_renderer/renderer_final.pt` | Stage-1 renderer for LIBERO | – |
| `libero_4dtac/` | flex-π + 4DTac, LIBERO 4 suites, step 5000 | 98.7 % LIBERO, 92.3 % LIBERO-Plus (zero-shot) |
| `real_renderer/renderer_final.pt` | Stage-1 renderer for the real UR5 tasks (trained in the MuJoCo twin) | – |
| `real_4dtac/` | flex-π + 4DTac, real UR5 (3 tasks, twin-trained), step 5000 | 73.3 % avg. success |
| `real_flexpi/` | flex-π baseline, same recipe without the tactile stream | 63.3 % |
| `data/univtac_moge_scale.json` | MoGe-3 metric-scale correction for UniVTAC renders | – |
| `SHA256SUMS.json` | checksums of every file | – |

Each policy directory contains `config.yaml` (training config),
`dataset_stats.json` (normalisation statistics) and
`checkpoints/weights/step_005000.pt`. Policy checkpoints include their frozen
renderer. The `real_*` directories also hold `camera_intrinsics.json`,
`state_convention.json` and the text-embedding cache used by the policy
server; `real_4dtac/tactile/` holds the twin kinematics and MoGe-3 scale used
to build the online tactile canvas.

## Usage

```bash
huggingface-cli download Haoming99/4DTac --local-dir flexpi/checkpoints/4dtac
```

then follow `docs/UNIVTAC.md`, `docs/LIBERO.md` or `docs/REAL_ROBOT.md` in the
code repository.

## Inputs at test time

Two RGB views (third-person + wrist) and proprioception. MoGe-3 and the frozen
renderer run inside the policy to produce the tactile canvas. The real-robot
policies also take MoGe-3 depth for both views and the online pseudo-tactile
canvas computed from forward kinematics.

## License

CC BY-NC-SA 4.0. The tactile expert is initialised from
[N0-TWAM-base](https://huggingface.co/NeoteAI/n0-twam-base) (CC BY-NC-SA 4.0);
the model also builds on flex-π (MIT), Wan2.2 and MoGe, which keep their own
licenses.

## Limitations

The UniVTAC and LIBERO policies are trained and evaluated in simulation
(UniVTAC on Isaac Lab, LIBERO on MuJoCo). The `real_*` policies are trained
only on demonstrations from a MuJoCo digital twin of one UR5 + Robotiq 2F-85
cell and expect that camera placement, crop and state convention; they are not
expected to transfer to a different setup without new demonstrations.
The pseudo-tactile canvas is a learned estimate of contact, not a measurement.

## Citation

```bibtex
@article{li20264dtac,
  title   = {4DTac: Imagining Touch from Visual Geometry for Contact-Rich Manipulation},
  author  = {Li, Haoming and Yang, Yezhou and Shaheen, Taha and Zhang, Xuechao and Zhang, Tingyu and Ben Amor, Heni and Zhang, Yu and Xie, Xu},
  journal = {arXiv preprint arXiv:2612.36281},
  year    = {2026}
}
```
