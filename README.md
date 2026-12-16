# RigidPE

- 📖 [Arxiv](https://arxiv.org/abs/2612.23668)
- 📓 [Blog](https://about-the-tao.vercel.app/AI/AIGC/RigidPE)

RigidPE assigns an SE(3) pose to each image patch and uses matrix representations of these poses to encode geometry in attention. This repository contains the models, data preparation, and experiment configurations for novel-view synthesis, camera estimation, stereo depth estimation, and spatial cognition.

## Environment

Use Linux, Miniconda, and an NVIDIA GPU supported by CUDA 12.8. The experiments use H200 GPUs.

```bash
conda create -n rigidpe python=3.10 -y
conda activate rigidpe
pip install uv==0.9.14
uv pip install --index-strategy unsafe-best-match -r requirements.txt
uv pip install -e .
python scripts/download_weights.py
```

The pinned environment uses PyTorch 2.11, torchvision 0.26, xFormers 0.0.35, and e3nn 0.5.8. DeMoN preparation additionally uses the included h5py and lz4 dependencies. Objaverse rendering requires [Blender 3.2.2](https://download.blender.org/release/Blender3.2/).

Run the commands below from the repository root. Configuration paths are relative to this root. To keep data elsewhere, link the dataset directories into `data/` or override their paths in YAML.

## Directory layout

```text
configs/                 Experiment presets; _base_ inherits another YAML
  nvs/                   Decoder-only and encoder-decoder NVS
  ablations/             Representation, VO-PE, and local-ray ablations
  camera/                Camera estimation
  depth/                 Stereo depth estimation
  spatial/               Spatial cognition
manifests/               Frozen scene splits, frame selections, and focal statistics
rigidpe/
  models/                RigidPE, camera estimation, and NVS models
  backbones/dinov2/      DINOv2 backbone components
  data/                  Dataset loaders and preparation entry points
  depth/                 UniMatch-based stereo depth model
  spatial/               Spatial cognition model and sampling
  utils/                 Configuration, checkpoints, schedules, and metrics
scripts/                 Training launcher and weight download
third_party/             Third-party license notices
weights/                 Downloaded pretrained weights (not tracked)
data/                    Prepared datasets (not tracked)
train/                   Checkpoints, resolved configurations, and logs (not tracked)
```

## Data

Use the supplied manifests to reproduce the scene splits and evaluation views. Image resizing and camera conversion happen in the loaders; do not pre-crop the source datasets.

### DL3DV

Download the `images_8` images and Nerfstudio `transforms.json` files from [DL3DV-ALL-480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P). Arrange them as:

```text
data/dl3dv/DL3DV-10K-480P/<batch>K/<scene_hash>/
  transforms.json
  images_8/
```

Create the fixed evaluation dataset using the supplied frame selections and camera metadata:

```bash
python -m rigidpe.data.prepare_dl3dv
```

This links the selected images into `data/dl3dv/dl3dv_benchmark_distorted_8x4/`. It uses 134 evaluation scenes, with eight source and four target views. NVS training excludes all 140 scenes of the RayZer benchmark. Camera estimation and spatial cognition use their own supplied splits. The spatial manifest already includes the evaluation groups for 5, 9, and 17 views.

### RealEstate10K

Download and convert the pixelSplat-format shards:

```bash
python -m rigidpe.data.prepare_re10k --download --workers 8
```

If the shards are already downloaded, omit `--download` and set `--raw-root` if needed. Conversion preserves the encoded source image bytes and writes portable camera metadata:

```text
data/re10k/original/{train,test}/
  metadata/<scene>.json
  images/<scene>/<frame>.jpg
```

The provided manifests fix both the training catalog and the evaluation source/target views.

### Objaverse

Download the frozen object selection, then render it with Blender 3.2.2:

```bash
python -m rigidpe.data.prepare_objaverse download --workers 8
python -m rigidpe.data.prepare_objaverse render \
  --blender /path/to/blender --device cpu --workers 32 --threads 4
```

This runs 32 Blender processes with four CPU threads each (128 threads total). Adjust `--workers` and `--threads` to the CPU resources allocated to the job.

The renderer uses the frozen per-object camera parameters and random seeds: 70 views, 252 × 252 RGB images, a white background, and Cycles with 32 samples. Rendered data goes to `data/objaverse/renders/<uid>/`. The dataset contains 48,347 objects; the supplied manifests determine the train/test split. These experiments use ground-truth cameras, with translations divided by eight.

### DeMoN

Download and extract the RGB-D, SUN3D, and Scenes11 training/test archives from the [DeMoN data page](https://lmb.informatik.uni-freiburg.de/resources/datasets/DeMoN.en.html) into `data/demon/raw/traindata/` and `data/demon/raw/testdata/`. Then run:

```bash
python -m rigidpe.data.prepare_demon
```

The output layout is `data/demon/{train,test}/<sequence>/`, containing RGB images, depth arrays, `cam.txt`, and `poses.txt`. Preprocessing follows UniMatch, including a factor of 0.4 for Scenes11 depths and translations. All three datasets are trained jointly; the depth range is 0.5–10 in the resulting coordinates.

## Weights

`python scripts/download_weights.py` prepares:

| File | Use |
| --- | --- |
| `weights/dinov2_vitb14_reg4_pretrain.pth` | DINOv2 initialization for NVS |
| `weights/imagenet-vgg-verydeep-19.mat` | NVS perceptual training loss |
| `weights/gmflow-scale1-things-e9887eda.pth` | UniMatch depth initialization |
| `weights/torch/hub/checkpoints/vgg16-397923af.pth` | LPIPS evaluation backbone |

Camera estimation and spatial cognition are trained from scratch. The Sinusoidal and 2D RoPE encoder-decoder baselines also use random initialization. No model weights are downloaded during training when these files are present.

## Training

Each YAML is a complete experiment after resolving `_base_`. The launcher selects the task and the paper's GPU count:

```bash
bash scripts/train.sh configs/nvs/rigidpe_do_rec_dl3dv.yaml
```

This is equivalent to:

```bash
OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=8 \
  -m rigidpe.train_rec --config configs/nvs/rigidpe_do_rec_dl3dv.yaml
```

Override individual settings after the configuration path:

```bash
bash scripts/train.sh configs/nvs/rigidpe_do_rec_dl3dv.yaml \
  experiment.name=my_run checkpoint.resume=auto
```

| Task | GPUs | Batch per GPU | Global batch | Steps |
| --- | ---: | ---: | ---: | ---: |
| Decoder-only NVS | 8 | 32 | 256 | 30k; RayRoPE/URoPE 20k |
| Encoder-decoder NVS | 8 | 32 | 256 | 20k |
| Camera estimation | 4 | 64 | 256 | 40k |
| Stereo depth | 4 | 20 | 80 | 100k |
| Spatial cognition | 8 | 32 | 256 | 20k; RayRoPE/URoPE 12k |

NVS uses 252 × 252 images, eight source views, and four target views. Attention heads have 64 channels. Decoder-only NVS uses 24 layers; encoder-decoder NVS uses 12 encoder and 12 decoder layers with 1,500 scene latents. Camera estimation alternates local and global attention. Exact optimizer, initialization, sampling-window, and schedule settings are in each configuration.

RigidPE uses dense representation matrices. The main decoder-only models use `higher_order`; encoder-decoder models use `low_order`. Spatial cognition uses `low_order_rope2d`, combining 32 SE(3) channels with 32 image-coordinate rotary channels. RE10K enables `model.rigidpe.source_d_cam` by default; DL3DV and Objaverse main recipes omit it. `model.rigidpe.vo_pe=false` disables value/output positional transformations for the corresponding ablation.

To view training curves and metrics, use `tensorboard --logdir train --port 6006`.

### Experiment configurations

Replace the YAML in `bash scripts/train.sh <config>` with any entry below.

#### Novel-view synthesis

| Experiment | Configuration |
| --- | --- |
| `rigidpe_do_rec_dl3dv` | [configs/nvs/rigidpe_do_rec_dl3dv.yaml](configs/nvs/rigidpe_do_rec_dl3dv.yaml) |
| `rayrope_do_rec_dl3dv_20k` | [configs/nvs/rayrope_do_rec_dl3dv_20k.yaml](configs/nvs/rayrope_do_rec_dl3dv_20k.yaml) |
| `urope_do_rec_dl3dv_20k` | [configs/nvs/urope_do_rec_dl3dv_20k.yaml](configs/nvs/urope_do_rec_dl3dv_20k.yaml) |
| `prope_do_rec_dl3dv` | [configs/nvs/prope_do_rec_dl3dv.yaml](configs/nvs/prope_do_rec_dl3dv.yaml) |
| `scope_do_rec_dl3dv` | [configs/nvs/scope_do_rec_dl3dv.yaml](configs/nvs/scope_do_rec_dl3dv.yaml) |
| `plucker_do_rec_dl3dv` | [configs/nvs/plucker_do_rec_dl3dv.yaml](configs/nvs/plucker_do_rec_dl3dv.yaml) |
| `ucpe_do_rec_dl3dv` | [configs/nvs/ucpe_do_rec_dl3dv.yaml](configs/nvs/ucpe_do_rec_dl3dv.yaml) |
| `rigidpe_do_rec_re10k` | [configs/nvs/rigidpe_do_rec_re10k.yaml](configs/nvs/rigidpe_do_rec_re10k.yaml) |
| `rayrope_do_rec_re10k_20k` | [configs/nvs/rayrope_do_rec_re10k_20k.yaml](configs/nvs/rayrope_do_rec_re10k_20k.yaml) |
| `urope_do_rec_re10k_20k` | [configs/nvs/urope_do_rec_re10k_20k.yaml](configs/nvs/urope_do_rec_re10k_20k.yaml) |
| `prope_do_rec_re10k` | [configs/nvs/prope_do_rec_re10k.yaml](configs/nvs/prope_do_rec_re10k.yaml) |
| `scope_do_rec_re10k` | [configs/nvs/scope_do_rec_re10k.yaml](configs/nvs/scope_do_rec_re10k.yaml) |
| `plucker_do_rec_re10k` | [configs/nvs/plucker_do_rec_re10k.yaml](configs/nvs/plucker_do_rec_re10k.yaml) |
| `ucpe_do_rec_re10k` | [configs/nvs/ucpe_do_rec_re10k.yaml](configs/nvs/ucpe_do_rec_re10k.yaml) |
| `rigidpe_do_rec_objv` | [configs/nvs/rigidpe_do_rec_objv.yaml](configs/nvs/rigidpe_do_rec_objv.yaml) |
| `rayrope_do_rec_objv_20k` | [configs/nvs/rayrope_do_rec_objv_20k.yaml](configs/nvs/rayrope_do_rec_objv_20k.yaml) |
| `urope_do_rec_objv_20k` | [configs/nvs/urope_do_rec_objv_20k.yaml](configs/nvs/urope_do_rec_objv_20k.yaml) |
| `prope_do_rec_objv` | [configs/nvs/prope_do_rec_objv.yaml](configs/nvs/prope_do_rec_objv.yaml) |
| `scope_do_rec_objv` | [configs/nvs/scope_do_rec_objv.yaml](configs/nvs/scope_do_rec_objv.yaml) |
| `plucker_do_rec_objv` | [configs/nvs/plucker_do_rec_objv.yaml](configs/nvs/plucker_do_rec_objv.yaml) |
| `rigidpe_rec_dl3dv` | [configs/nvs/rigidpe_rec_dl3dv.yaml](configs/nvs/rigidpe_rec_dl3dv.yaml) |
| `plucker_rec_dl3dv_independent` | [configs/nvs/plucker_rec_dl3dv_independent.yaml](configs/nvs/plucker_rec_dl3dv_independent.yaml) |
| `sinusoidal_rec_dl3dv` | [configs/nvs/sinusoidal_rec_dl3dv.yaml](configs/nvs/sinusoidal_rec_dl3dv.yaml) |
| `rope2d_rec_dl3dv` | [configs/nvs/rope2d_rec_dl3dv.yaml](configs/nvs/rope2d_rec_dl3dv.yaml) |
| `rigidpe_rec_objv` | [configs/nvs/rigidpe_rec_objv.yaml](configs/nvs/rigidpe_rec_objv.yaml) |
| `plucker_rec_objv_independent` | [configs/nvs/plucker_rec_objv_independent.yaml](configs/nvs/plucker_rec_objv_independent.yaml) |
| `sinusoidal_rec_objv` | [configs/nvs/sinusoidal_rec_objv.yaml](configs/nvs/sinusoidal_rec_objv.yaml) |
| `rope2d_rec_objv` | [configs/nvs/rope2d_rec_objv.yaml](configs/nvs/rope2d_rec_objv.yaml) |

#### Ablations

| Experiment | Configuration |
| --- | --- |
| `rigidpe_do_rec_dl3dv_low_order` | [configs/ablations/rigidpe_do_rec_dl3dv_low_order.yaml](configs/ablations/rigidpe_do_rec_dl3dv_low_order.yaml) |
| `rigidpe_do_rec_dl3dv_homogeneous` | [configs/ablations/rigidpe_do_rec_dl3dv_homogeneous.yaml](configs/ablations/rigidpe_do_rec_dl3dv_homogeneous.yaml) |
| `rigidpe_do_rec_dl3dv_qk_only` | [configs/ablations/rigidpe_do_rec_dl3dv_qk_only.yaml](configs/ablations/rigidpe_do_rec_dl3dv_qk_only.yaml) |
| `rigidpe_do_rec_dl3dv_d_cam` | [configs/ablations/rigidpe_do_rec_dl3dv_d_cam.yaml](configs/ablations/rigidpe_do_rec_dl3dv_d_cam.yaml) |

#### Camera estimation

| Experiment | Configuration |
| --- | --- |
| `rope2d_local_camera_dl3dv` | [configs/camera/rope2d_local_camera_dl3dv.yaml](configs/camera/rope2d_local_camera_dl3dv.yaml) |
| `none_camera_dl3dv` | [configs/camera/none_camera_dl3dv.yaml](configs/camera/none_camera_dl3dv.yaml) |
| `rigidpe_local_camera_dl3dv` | [configs/camera/rigidpe_local_camera_dl3dv.yaml](configs/camera/rigidpe_local_camera_dl3dv.yaml) |
| `sinusoidal_camera_dl3dv` | [configs/camera/sinusoidal_camera_dl3dv.yaml](configs/camera/sinusoidal_camera_dl3dv.yaml) |

#### Stereo depth

| Experiment | Configuration |
| --- | --- |
| `rigidpe_depth_demon` | [configs/depth/rigidpe_depth_demon.yaml](configs/depth/rigidpe_depth_demon.yaml) |
| `rayrope_depth_demon` | [configs/depth/rayrope_depth_demon.yaml](configs/depth/rayrope_depth_demon.yaml) |
| `prope_depth_demon` | [configs/depth/prope_depth_demon.yaml](configs/depth/prope_depth_demon.yaml) |
| `none_depth_demon` | [configs/depth/none_depth_demon.yaml](configs/depth/none_depth_demon.yaml) |

#### Spatial cognition

| Experiment | Configuration |
| --- | --- |
| `rigidpe_spatial_dl3dv` | [configs/spatial/rigidpe_spatial_dl3dv.yaml](configs/spatial/rigidpe_spatial_dl3dv.yaml) |
| `plucker_spatial_dl3dv` | [configs/spatial/plucker_spatial_dl3dv.yaml](configs/spatial/plucker_spatial_dl3dv.yaml) |
| `prope_spatial_dl3dv` | [configs/spatial/prope_spatial_dl3dv.yaml](configs/spatial/prope_spatial_dl3dv.yaml) |
| `rayrope_spatial_dl3dv_12k` | [configs/spatial/rayrope_spatial_dl3dv_12k.yaml](configs/spatial/rayrope_spatial_dl3dv_12k.yaml) |
| `urope_spatial_dl3dv_12k` | [configs/spatial/urope_spatial_dl3dv_12k.yaml](configs/spatial/urope_spatial_dl3dv_12k.yaml) |

## Evaluation and resuming

NVS reports PSNR, SSIM, and LPIPS on the fixed `even` evaluation split:

```bash
torchrun --standalone --nproc_per_node=8 -m rigidpe.evaluate_rec \
  --config configs/nvs/rigidpe_do_rec_dl3dv.yaml \
  --checkpoint train/rigidpe_do_rec_dl3dv/checkpoints/best_rec.pt
```

During NVS training, checkpoint selection uses the mean reconstruction loss over the two fixed evaluation draws (`even` and `random`). Standalone evaluation defaults to `even`; `--subset both` evaluates both draws.

Camera estimation:

```bash
torchrun --standalone --nproc_per_node=4 -m rigidpe.evaluate_c \
  --config configs/camera/rigidpe_local_camera_dl3dv.yaml \
  --checkpoint train/rigidpe_local_camera_dl3dv/checkpoints/best.pt
```

Stereo depth:

```bash
torchrun --standalone --nproc_per_node=4 -m rigidpe.train_depth \
  --config configs/depth/rigidpe_depth_demon.yaml --eval \
  --checkpoint train/rigidpe_depth_demon/checkpoints/step_100000.pth
```

Spatial cognition:

```bash
torchrun --standalone --nproc_per_node=8 -m rigidpe.train_spatial \
  --config configs/spatial/rigidpe_spatial_dl3dv.yaml --eval --subset test \
  --checkpoint train/rigidpe_spatial_dl3dv/checkpoints/best.pt
```

NVS and camera training resume with `--set checkpoint.resume=auto` (or a checkpoint path). Depth training accepts `--resume <checkpoint>`; spatial training accepts `--resume auto`. Resolved configurations, metrics, and console logs are saved under each experiment directory.

## Acknowledgments

The implementation builds on [DINOv2](https://github.com/facebookresearch/dinov2), [LVSM](https://github.com/haian-jin/LVSM), [RayZer](https://github.com/hwjiang1510/RayZer), and [UniMatch](https://github.com/autonomousvision/unimatch). The 2D RoPE encoder-decoder baseline follows [Open-Rayzer](https://github.com/ou524u/Open-Rayzer). Geometric baselines follow [PRoPE](https://github.com/liruilong940607/prope), [RayRoPE](https://github.com/Lucas-707/RayRoPE), [URoPE](https://github.com/Applied-Intuition-Open-Source/URoPE), [SCoPE](https://github.com/TencentARC/SCoPE), and the relative-ray encoding in [UCPE](https://github.com/chengzhag/UCPE). Third-party license notices are retained under `third_party/`.
