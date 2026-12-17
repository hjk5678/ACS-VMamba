# ACS-VMamba

**Adaptive Cross-Source Mamba and Hypergraph Enhancement Network for Remote Sensing Image Semantic Segmentation**

ACS-VMamba segments paired remote sensing images. Each encoder stage runs a Self VSSBlock followed by a Cross VSSBlock. The two streams exchange four directional scan sequences with learnable coefficients initialized to 0.5. Each SS2D applies Adaptor-S after Cross-Merge and before output normalization.

S1 and S2 use MLFM. S3 and S4 apply adaptive cross-incidence hypergraph enhancement (ACIH) before MLFM. The decoder uses RHDB in D1 and D2 and three residual CNN blocks per stage in D3 and D4. See [model.py](model.py) for the complete architecture.

## Datasets

| Dataset | Input pair | Classes | Data access |
| --- | --- | ---: | --- |
| Dongying | RGB + SAR | 5 | [DDHRNet dataset](https://github.com/XD-MG/DDHRNet#code) |
| RS-RGB-T | RGB + thermal | 9 | [Kust4K on Figshare](https://doi.org/10.6084/m9.figshare.29476610.v3) |
| BJRoad | RGB + GPS | 2 | [Augmented dataset from CMIPNet](https://github.com/lcy80366872/CMIPNet#2-datasets) |

## Installation

Use Linux, Python 3.10, PyTorch 2.6.0 with CUDA 12.6, a compatible CUDA toolkit with `nvcc`, and `g++`. Run these commands in an activated environment on a GPU machine.

```bash
git clone https://github.com/hjk5678/ACMMamba.git ACS-VMamba
cd ACS-VMamba
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
bash tools/install_vmamba.sh
python tools/check_selective_scan.py
```

The installer reuses `kernels/selective_scan` or fetches the [VMamba](https://github.com/MzeroMiko/VMamba) sources when missing. It builds and checks the oflex CUDA extension. For the configured Linux server, `bash tools/setup_server_env.sh` performs the full setup. In subsequent terminals run `source tools/activate_env.sh`.

## Data and configurations

The model in `model.py` can be imported independently. Training and evaluation require two local directories excluded from Git. Place the experiment YAML files in `configs/` and the dataset loader package (`__init__.py` and `dataset.py`) in `data/` at the repository root.

Set `ACMMAMBA_DATA_ROOT` to the parent directory of the datasets after activating your environment. Each split directory must contain `train.txt`, `val.txt` and `test.txt`. Retain the original splits when evaluating trained weights.

| Dataset | Paths relative to the data root | Split directory | Local config prefix |
| --- | --- | --- | --- |
| Dongying (Korea/no_cloud) | `no_cloud/{GF2,GF3,label}` | `no_cloud/splits_korea_no_cloud` | `train_korea_no_cloud_` |
| RS-RGB-T | `RS-RGB-T/{RGB,TIR,Seg_annos}` | `RS-RGB-T` | `train_kust4k_` |
| BJRoad | `BJRoad/{train_val,test}/{image,gps,mask}` | `BJRoad/splits_bjroad` | `train_bjroad_` |

The two Dongying configurations use separate run directories and checkpoint prefixes. Choose the configuration matching your checkpoint. BJRoad uses `{id}_sat.png`, `{id}_gps.jpg` and `{id}_mask.png` with a mask threshold of 128.

## Training

Run from the repository root. Set `CONFIG` to the required YAML path. The example uses RS-RGB-T.

```bash
CONFIG=configs/train_kust4k_soft4_self_cross_vss_adaptors_2222_cihg34_mlfm_rhdb2_100e.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash tools/start_train.sh "$CONFIG"
```

The launcher prints the PID, console log, training log and checkpoint directory. Training uses 100 epochs, validation every 10 epochs, AdamW, mixed precision and four accumulation steps. With two pairs per GPU on four GPUs the effective batch size is 32. Each epoch updates `*_last.pt` for resuming. A higher validation mIoU updates `*_best_miou.pt`.

## Evaluation and profiling

In the same shell, evaluate the best checkpoint or pass `--checkpoint` with a trusted checkpoint path. The evaluation writes raw masks, color masks, metrics and a confusion matrix under `outputs/images/<dataset>/`. Use `--max-comparisons 0` to skip comparison panels.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --config "$CONFIG" --split test --max-comparisons 0
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 tools/profile_model.py --config "$CONFIG" --batch-size 2 --amp
```

Profiling reports estimated FLOPs per pair, parameters per model, maximum peak memory per GPU and aggregate throughput. Run the CPU regression tests with `python -m unittest discover -s tests`.
