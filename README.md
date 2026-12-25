# 4DTac: Imagining Touch from Visual Geometry for Contact-Rich Manipulation

Official code for **4DTac**. 4DTac lets a robot policy
perceive and predict touch **without a tactile sensor**: it renders a
pseudo-tactile canvas (contact depth + shear on two virtual gel pads) from the
camera views and the robot's forward kinematics, and feeds that canvas to a
world action model as an extra stream that is both an input and a forecast
target.

> [Paper (arXiv:2612.36281)](https://arxiv.org/abs/2612.36281) ·
> [Project page](https://haoming99.github.io/4DTac/) ·
> Model weights: [Haoming99/4DTac on Hugging Face](https://huggingface.co/Haoming99/4DTac)
> (layout and usage in [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md)).

## Method in three stages

| Stage | What | Code |
|---|---|---|
| 0 – teacher (offline, privileged) | Simulator meshes + object poses + gel poses are rasterised through each gel camera into a canvas `(d, sx, sy)`: contact depth from the pad-relative height field and normals, shear from a Poisson solve. | `scripts/tactile/build_gt_gel_geometry.py`, `build_pseudo_tactile.py`, `libero_stage0.py` |
| 1 – renderer (student) | A 1.9M-parameter renderer maps MoGe-3 geometry tokens (two views, expressed in each pad's frame) + FK gel state to the Stage-0 canvas. Only deploy-time inputs are used. | `scripts/tactile/build_moge_cache.py`, `libero_moge_cache.py`, `train_renderer.py` |
| 2 – policy | flex-π with an added tactile expert in its Mixture-of-Transformers (initialised from N0-TWAM-base). The frozen renderer produces the canvas, which is VAE-encoded and co-denoised with video, DINO, pointmap and action streams. | `flexpi/` (configs `univtac_4dtac`, `libero_4dtac`, `twin_4dtac`) |

At test time the policy needs only RGB cameras and proprioception: MoGe-3 and
the frozen renderer run online inside the policy server.

## Results

| Benchmark | flex-π¹ | flex-π + 4DTac |
|---|---:|---:|
| UniVTAC (8 tasks, avg. success %) | 78.8 | **82.8** |
| LIBERO (4 suites, avg. success %) | 98.5 | **98.7** |
| LIBERO-Plus (10,030 tasks, total success %) | 88.6 | **92.3** |
| Real UR5, trained only in a digital twin (3 tasks, avg. success %) | 63.3 | **73.3** |

¹ UniVTAC and real robot: our runs of the same recipe without the tactile
stream (checkpoints released). LIBERO / LIBERO-Plus: numbers for flex-π's released LIBERO
checkpoint.

## Repository layout

```text
4DTac/
├── flexpi/                         # flex-π (vendored, MIT) + 4DTac additions
│   ├── configs/task/
│   │   ├── univtac_4dtac.yaml      # UniVTAC, flex-π + 4DTac
│   │   ├── univtac_flexpi.yaml     # UniVTAC, flex-π baseline
│   │   ├── libero_4dtac.yaml       # LIBERO, flex-π + 4DTac
│   │   ├── twin_4dtac.yaml         # UR5 digital twin, flex-π + 4DTac
│   │   ├── twin_flexpi.yaml        # UR5 digital twin, flex-π baseline
│   │   └── libero_unified_flex_2cam224_32d_rotvec_1e-4.yaml  # LIBERO eval base config
│   ├── src/flexpi/models/
│   │   ├── visual_tactile_encoder.py   # Stage-1 renderer (VisualTactileRenderer)
│   │   └── ...                         # tactile stream + tactile expert in flexpi.py / mot.py
│   ├── scripts/train.sh            # generic multi-GPU launcher
│   └── experiments/libero/         # LIBERO / LIBERO-Plus evaluation (online pseudo-tactile)
├── scripts/
│   ├── tactile/                    # Stage 0 + Stage 1 (data, caches, renderer training)
│   └── eval/
│       ├── univtac/                # UniVTAC closed-loop evaluation launchers + patch
│       └── libero/                 # LIBERO / LIBERO-Plus launcher, env pins, calibration
├── univtac_policy/FlexPiTactile/   # UniVTAC policy plug-in (client) + policy server
├── twin/                           # UR5 digital twin: MuJoCo scene + demonstration generator (twingen)
├── real/                           # real-robot policy server + reference UR5 runner
├── tools/upload_to_hf.py           # checkpoint upload helper
└── docs/
```

## Getting started

1. [Installation](docs/INSTALL.md)
2. [Checkpoints](docs/CHECKPOINTS.md)
3. [UniVTAC: data, Stage 0/1/2, evaluation](docs/UNIVTAC.md)
4. [LIBERO and LIBERO-Plus: data, Stage 0/1/2, evaluation](docs/LIBERO.md)
5. [Real robot: digital twin, Stage 0/1/2, deployment](docs/REAL_ROBOT.md)

## License

Code is released under the MIT License (see [LICENSE](LICENSE)); the vendored
flex-π code keeps its own MIT license (`flexpi/LICENSE`). The released policy
checkpoints contain a tactile expert initialised from N0-TWAM-base and are
therefore distributed under **CC BY-NC-SA 4.0** (non-commercial). Third-party
models and datasets (Wan2.2, DINOv3, MoGe, N0-TWAM, UniVTAC, LIBERO,
LIBERO-Plus) are subject to their own licenses.

## Acknowledgements

4DTac builds on [flex-π](https://github.com/geyan21/flex-pi),
[MoGe](https://github.com/microsoft/MoGe),
[N0-TWAM](https://github.com/neoteai/N0-TWAM),
[UniVTAC](https://github.com/univtac/UniVTAC),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus). We thank the authors
for releasing their work.

## Citation

```bibtex
@article{li20264dtac,
  title   = {4DTac: Imagining Touch from Visual Geometry for Contact-Rich Manipulation},
  author  = {Li, Haoming and Yang, Yezhou and Shaheen, Taha and Zhang, Xuechao and Zhang, Tingyu and Ben Amor, Heni and Zhang, Yu and Xie, Xu},
  journal = {arXiv preprint arXiv:2612.36281},
  year    = {2026}
}
```
