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
---

# 4DTac checkpoints

Checkpoints for **4DTac: Imagining Touch from Visual Geometry for Contact-Rich
Manipulation**. 4DTac renders a pseudo-tactile canvas (contact depth + shear on
two virtual gel pads) from camera views and forward kinematics, and adds it to
the flex-π world action model as a stream that is both input and forecast
target. No tactile sensor is used at test time.

Code, installation and evaluation instructions:
[github.com/Haoming99/4DTac](https://github.com/Haoming99/4DTac).

## Contents

| Path | Model | Result (paper) |
|---|---|---|
| `univtac_renderer/renderer_final.pt` | Stage-1 renderer for UniVTAC (1.9M params) | – |
| `univtac_4dtac/` | flex-π + 4DTac, UniVTAC (8 tasks), step 5000 | 82.8 % avg. success |
| `univtac_flexpi/` | flex-π baseline, same recipe without the tactile stream | 78.8 % |
| `libero_renderer/renderer_final.pt` | Stage-1 renderer for LIBERO | – |
| `libero_4dtac/` | flex-π + 4DTac, LIBERO 4 suites, step 5000 | 98.7 % LIBERO, 92.3 % LIBERO-Plus (zero-shot) |
| `data/univtac_moge_scale.json` | MoGe-3 metric-scale correction for UniVTAC renders | – |
| `SHA256SUMS.json` | checksums of every file | – |

Each policy directory contains `config.yaml` (training config),
`dataset_stats.json` (normalisation statistics) and
`checkpoints/weights/step_005000.pt`. Policy checkpoints include their frozen
renderer.

## Usage

```bash
huggingface-cli download <this repo> --local-dir flexpi/checkpoints/4dtac
```

then follow `docs/UNIVTAC.md` or `docs/LIBERO.md` in the code repository.

## Inputs at test time

Two RGB views (third-person + wrist) and proprioception. MoGe-3 and the frozen
renderer run inside the policy to produce the tactile canvas.

## License

CC BY-NC-SA 4.0. The tactile expert is initialised from
[N0-TWAM-base](https://huggingface.co/NeoteAI/n0-twam-base) (CC BY-NC-SA 4.0);
the model also builds on flex-π (MIT), Wan2.2 and MoGe, which keep their own
licenses.

## Limitations

The policies are trained and evaluated in simulation (UniVTAC on Isaac Lab,
LIBERO on MuJoCo); they are not intended to be deployed on real robots as-is.
The pseudo-tactile canvas is a learned estimate of contact, not a measurement.
