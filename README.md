# Summ3R

**Summarizing Spatial Context for Token-Efficient 3D Reconstruction**

Rohan Aanegola, Wenzhao Zheng, Kurt Keutzer · [Paper](https://openreview.net/pdf?id=D4bMVr4CJ8)

How many tokens need to communicate across views to reconstruct a scene?

At 518 × 518 resolution, a 14 × 14 patch encoder produces 1,369 patches per image. This implementation adds one camera token and 64 learned register tokens. All 1,434 tokens participate in attention within a frame. Only the 65 camera and register tokens per frame participate in attention across frames.

| Input views | Tokens in a dense global block | Tokens in a Summ3R global block |
| ---: | ---: | ---: |
| 2 | 2,868 | 130 |
| 16 | 22,944 | 1,040 |
| 200 | 286,800 | 13,000 |

The table counts sequence lengths. Wall time also depends on the image encoder, projections, local attention and prediction heads.

## Follow one block

1. [The aggregator](vggt/models/aggregator.py) runs attention within each image, then gathers the positions of its camera and register tokens.
2. [The global block](vggt/layers/block.py) projects the sequence and selects those positions for queries, keys and values. Only the selected rows receive attention and MLP updates.
3. Each patch keeps its local representation through this block. At the next local block it can read information that arrived from other views.

The [model](vggt/models/vggt.py) accepts `global_attn_special_only=True` for this path. The default is dense attention so the same class can run the comparison.

## Check the mechanism on CPU

With Python 3.12 and PyTorch 2.11, from the repository root:

```bash
python -m pip install torch==2.11.0 numpy
python -m unittest -v test_attention
```

The first test compares selected rows against dense attention on the same short sequence and checks that patch rows stay unchanged. The second runs a two-view forward and backward pass with a small convolutional patch encoder. Both use random inputs and weights.

## ScanNet fine-tuning

This is a research code release. We include the model and training configurations. You supply the processed data and a compatible checkpoint. The CPU checks cover the attention mechanism. They do not reproduce the paper's accuracy or throughput measurements.

Use a CUDA environment with matching PyTorch and torchvision builds. Install the remaining dependencies with `python -m pip install -r requirements.txt`. The [ScanNet loader](training_lite/data/datasets/scannet.py) expects five-digit frame IDs, depth in millimeters and camera-to-world poses:

```text
scene0000_00/
  color/00000.jpg
  depth/00000.png
  cam/00000.npz       # intrinsics and pose
```

The loader makes a seeded 80/10/10 split of the available scenes. Check that split before comparing to results from another pipeline. The aggregator expects 64 registers. A checkpoint with a different register count needs conversion, even with non-strict loading.

```bash
export SCANNET_ROOT=/absolute/path/to/processed_scannet
export VGGT_CHECKPOINT=/absolute/path/to/model.safetensors
export WANDB_MODE=disabled
bash training_lite/run_special_global.sh
```

For the dense run, use `bash training_lite/run_baseline_global.sh`. Both launchers assume eight GPUs. The [dense config](training_lite/config/scannet_finetune_compose_8gpu_baseline.yaml) inherits the [same schedule and losses](training_lite/config/scannet_finetune_compose_8gpu.yaml) and changes only the attention flag and output locations. A dense run may require a smaller image budget.

The optional evaluation and tracking utilities under `vggt/utils` and `vggt/dependency` also use packages such as Open3D, evo, pycolmap and LightGlue. The training requirements exclude those extras.

## Acknowledgments and terms

This implementation builds on [VGGT](https://github.com/facebookresearch/vggt) by Wang et al. It modifies the aggregator, transformer blocks, data loaders and training code. VGGT materials and derivatives are distributed under the [VGGT License](LICENSE.txt), including its acceptable use policy. Files with Apache notices retain their [Apache 2.0 terms](LICENSE-Apache-2.0.txt). Datasets and checkpoints have separate terms.
