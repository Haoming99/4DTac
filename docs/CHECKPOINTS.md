# Checkpoints

4DTac weights are hosted on Hugging Face at
**[`Haoming99/4DTac`](https://huggingface.co/Haoming99/4DTac)**. Download them into
`flexpi/checkpoints/4dtac/`, which is where the task configs and evaluation
launchers look:

```bash
huggingface-cli download Haoming99/4DTac --local-dir flexpi/checkpoints/4dtac
```

| Path in the repo | What | Paper result |
|---|---|---|
| `univtac_renderer/renderer_final.pt` | Stage-1 renderer, UniVTAC (MoGe-3 tokens + 18-D gel-state condition) | – |
| `univtac_4dtac/` | flex-π + 4DTac, UniVTAC, step 5000 | 82.8 % (UniVTAC avg.) |
| `univtac_flexpi/` | flex-π baseline, UniVTAC, step 5000 (same recipe, no tactile stream) | 78.8 % |
| `libero_renderer/renderer_final.pt` | Stage-1 renderer, LIBERO | – |
| `libero_4dtac/` | flex-π + 4DTac, LIBERO 4-suite, step 5000 | 99.1 % LIBERO, 96.4 % LIBERO-Plus |
| `real_renderer/renderer_final.pt` | Stage-1 renderer, UR5 digital twin (three tasks) | – |
| `real_4dtac/` | flex-π + 4DTac, digital-twin data, step 5000 (also holds `tactile/` for the robot-side builder) | 73.3 % (real UR5 avg.) |
| `real_flexpi/` | flex-π baseline, digital-twin data, step 5000 (same recipe, no tactile stream) | 63.3 % |
| `data/univtac_moge_scale.json` | MoGe-3 metric-scale correction measured on UniVTAC renders | – |

Available now: `real_renderer`, `real_4dtac` and `real_flexpi`. The UniVTAC
and LIBERO entries above (and `data/univtac_moge_scale.json`) will be added to
the same repository.

Each policy directory is a training-run layout, which the evaluation launchers
read as-is:

```text
<run>/
├── config.yaml                      # the resolved training config
├── dataset_stats.json               # action/state normalisation used in training
└── checkpoints/weights/step_005000.pt
```

The real-robot directories additionally hold what the deployment reads
([REAL_ROBOT.md](REAL_ROBOT.md)): `camera_intrinsics.json` (the 512×512 crops),
`state_convention.json` (state / action convention), `text_cache/` (the umT5
encodings of the three prompts) and, for `real_4dtac`, `tactile/`
(`tactile_kin.npz`, `moge_scale.json`). MoGe-3 (`Ruicheng/moge-3-vitg`) is not
redistributed; download it from its Hugging Face page.

The policy checkpoints embed their frozen renderer, so evaluation does not need
the separate `*_renderer` files; those are released for Stage-2 retraining.

## License

The policy checkpoints contain a tactile expert initialised from
[N0-TWAM-base](https://huggingface.co/NeoteAI/n0-twam-base) and are released
under **CC BY-NC-SA 4.0**. The renderers are released under the same license
for simplicity.

## Uploading (maintainers)

`tools/upload_to_hf.py` uploads a local directory with this layout and its model
card. It reads the token from `HF_TOKEN` and creates the repository as
**private** unless `--public` is given:

```bash
HF_TOKEN=... python tools/upload_to_hf.py --repo Haoming99/4DTac \
    --src /path/to/release_dir --card tools/model_card.md --dry-run
```
