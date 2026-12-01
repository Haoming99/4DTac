# Installation

Linux x86_64, CUDA 12.8. Training uses 8 × 80 GB GPUs (A100/H100/H200);
evaluation fits on a single 48 GB GPU (e.g. L40S).

4DTac needs up to four Python environments, because the pinned dependency
stacks cannot share one interpreter:

| Env | Used for | Key pins |
|---|---|---|
| `flexpi` | Stage-2 training, UniVTAC policy server, LIBERO evaluation, Stage-0/1 scripts | torch 2.7.1+cu128, numpy 1.26.4, mujoco 3.3.2 (LIBERO) |
| `moge` | MoGe-3 caches (offline) and the online MoGe worker (LIBERO eval) | numpy ≥ 2, torch 2.8 |
| `univtac` | UniVTAC simulator (Isaac Lab) | per UniVTAC's install guide |
| (optional) LIBERO-Plus | LIBERO-Plus evaluation | LIBERO-Plus checkout + assets |

## 1. Clone

```bash
git clone https://github.com/Haoming99/4DTac.git
cd 4DTac
```

## 2. `flexpi` environment

```bash
conda create -n flexpi python=3.11 -y && conda activate flexpi
pip install -e flexpi                    # flex-π + 4DTac (see flexpi/pyproject.toml)
# exact versions of the environment used for the paper's LIBERO evaluation:
#   scripts/eval/libero/envs/flexpi_libero_env.txt
```

For LIBERO, also install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
(commit `8f1084e`) and put it on `PYTHONPATH`; the same environment
(mujoco 3.3.2, robosuite 1.4.x) runs the LIBERO Stage-0 / gel-pose scripts.

## 3. `moge` environment

```bash
python3.11 -m venv envs/moge && source envs/moge/bin/activate
pip install -r scripts/eval/libero/envs/moge_env.txt   # pinned, includes MoGe @ 74fbce0
```

## 4. UniVTAC (only for UniVTAC experiments)

Install [UniVTAC](https://github.com/univtac/UniVTAC) following its README
(Isaac Lab environment), check out commit `0dafa10`, and apply our env-gated
evaluation patch, see [UNIVTAC.md](UNIVTAC.md#evaluation).

## 5. Pretrained weights

All model paths in the configs are relative to `flexpi/` and live under
`flexpi/checkpoints/` (git-ignored).

| Weights | Source | Location |
|---|---|---|
| Wan2.2-TI2V-5B, resampled ActionDiT backbone, DINOv3, T5 | as described in flex-π's [docs/INSTALL.md §2](https://github.com/geyan21/flex-pi/blob/main/docs/INSTALL.md#2-weights) | `flexpi/checkpoints/` |
| flex-π LIBERO checkpoint (Stage-2 initialisation) | [`flex-pi/flexpi-libero`](https://huggingface.co/flex-pi/flexpi-libero) | `flexpi/checkpoints/flexpi-libero/` |
| N0-TWAM-base (tactile-expert initialisation) | [`NeoteAI/n0-twam-base`](https://huggingface.co/NeoteAI/n0-twam-base) | `flexpi/checkpoints/n0-twam-base/` |
| MoGe-3 ViT-L | [microsoft/MoGe](https://github.com/microsoft/MoGe) | `flexpi/checkpoints/moge-3-vitl/model.pt` |
| 4DTac renderers + policies | see [CHECKPOINTS.md](CHECKPOINTS.md) | `flexpi/checkpoints/4dtac/` |

```bash
cd flexpi
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
huggingface-cli download flex-pi/flexpi-libero --local-dir checkpoints/flexpi-libero
huggingface-cli download NeoteAI/n0-twam-base   --local-dir checkpoints/n0-twam-base
```

## 6. Sanity check

```bash
cd flexpi && python -m pytest tests/tactile -q     # tiny tactile-expert test, CPU
```
