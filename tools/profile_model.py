"""Single/multi-GPU inference benchmark; fvcore + VMamba scan FLOPs estimate."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import DualModalMambaUNet
from project_paths import resolve_config_paths


def scan_module_count(model):
    from vmamba import SS2D
    return sum(isinstance(layer, SS2D) for layer in model.modules())


def count_flops(model, inputs):
    # Keep this measurement separate from memory/timing. JIT tracing is expensive.
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn.jit_handles import get_shape

    scan_calls = []

    def scan_handle(values, outputs):
        from vmamba import flops_selective_scan_fn
        batch, channels, length = get_shape(values[0])
        _, state = get_shape(values[2])
        scan_calls.append((batch, channels, length, state))
        return Counter(selective_scan=flops_selective_scan_fn(
            B=batch, D=channels, L=length, N=state, with_D=True, with_Z=False))

    analysis = FlopCountAnalysis(model, inputs)
    analysis.set_op_handle("prim::PythonOp.SelectiveScanCuda", scan_handle)
    # Cross-scan only rearranges data. Four-way cross-merge sums four aligned values.
    def merge_handle(values, outputs):
        from math import prod
        return Counter(cross_merge=3 * prod(get_shape(outputs[0])))

    for name in ("CrossScanF", "CrossScanTritonF"):
        analysis.set_op_handle("prim::PythonOp." + name, lambda values, outputs: Counter())
    for name in ("CrossMergeF", "CrossMergeTritonF"):
        analysis.set_op_handle("prim::PythonOp." + name, merge_handle)
    analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        total = analysis.total()
    unsupported = dict(analysis.unsupported_ops())
    # Each v2 SS2D batches its four directions into ONE CUDA scan call.
    expected_scans = scan_module_count(model)
    if len(scan_calls) != expected_scans or any("PythonOp" in op for op in unsupported):
        raise RuntimeError(f"Custom scan counting incomplete: calls={len(scan_calls)}, "
                           f"expected={expected_scans}, unsupported={unsupported}")
    return {
        "flops_g_estimate_per_pair": total / inputs[0].shape[0] / 1e9,
        "flops_convention": "fvcore (1 fused multiply-add = 1) + VMamba 9*B*L*D*N+B*D*L scan estimate",
        "flops_scope": "Supported traced operators only; not an exact count of every operation. "
                       "Top-k/comparisons, indexing and unsupported operations are not counted.",
        "flops_by_operator_per_batch": dict(analysis.by_operator()),
        "unsupported_operators": unsupported,
        "scan_calls": len(scan_calls),
    }


def summarize_replicas(replicas, batch_size, iterations):
    """Use the slowest replica to measure throughput for synchronized global batches."""
    if not replicas or batch_size < 1 or iterations < 1:
        raise ValueError("Replicas, batch size and iterations must be positive.")
    elapsed = max(replica["elapsed_seconds"] for replica in replicas)
    if elapsed <= 0:
        raise ValueError("Elapsed time must be positive.")
    peak_bytes = max(replica["peak_bytes"] for replica in replicas)
    total_bytes = sum(replica["peak_bytes"] for replica in replicas)
    global_batch_size = len(replicas) * batch_size
    return {
        "world_size": len(replicas), "batch_size": batch_size,
        "global_batch_size": global_batch_size,
        "elapsed_seconds_slowest_rank": elapsed,
        "fps": iterations * global_batch_size / elapsed,
        "ms_per_pair": elapsed * 1000 / (iterations * global_batch_size),
        "ms_per_global_batch": elapsed * 1000 / iterations,
        "memory_mb": peak_bytes / 1e6, "memory_mib": peak_bytes / 2**20,
        "memory_total_mb": total_bytes / 1e6,
        "forward_increment_mb": max(replica["peak_bytes"] - replica["base_bytes"]
                                    for replica in replicas) / 1e6,
        "reserved_mb": max(replica["reserved_bytes"] for replica in replicas) / 1e6,
        "per_gpu": replicas,
    }


def resolve_input_size(config, split, height=None, width=None):
    """Read only the first paired image headers, outside the timed region."""
    if (height is None) != (width is None):
        raise ValueError("Specify both --height and --width, or omit both to read the dataset.")
    if height is not None:
        if min(height, width) < 1:
            raise ValueError("Input dimensions must be positive.")
        return height, width, {"mode": "explicit"}
    from PIL import Image
    from data.dataset import read_manifest, resolve_sample

    data = config["data"]
    manifest = Path(data["split_dir"]) / f"{split}.txt"
    sample_id = read_manifest(manifest)[0]
    paths, sizes = [], []
    for directory, template in (("rgb_dir", "rgb_filename_template"),
                                ("sar_dir", "modality_b_filename_template")):
        path = resolve_sample(Path(data.get(f"{split}_{directory}", data[directory])), sample_id,
                              (".jpg", ".jpeg", ".png", ".tif", ".tiff"), data.get(template))
        with Image.open(path) as image:
            sizes.append(image.size)
        paths.append(str(path))
    if sizes[0] != sizes[1]:
        raise ValueError(f"Paired input sizes differ: {paths}, {sizes}")
    width, height = sizes[0]
    return height, width, {"mode": "first_dataset_pair", "split": split,
                           "sample_id": sample_id, "paths": paths}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_kust4k_soft4_self_cross_vss_adaptors_2222_cihg34_mlfm_rhdb2_100e.yaml")
    parser.add_argument("--checkpoint", help="Default: best_miou checkpoint from config. Load only trusted files.")
    parser.add_argument("--random-weights", action="store_true", help="Explicitly benchmark without a checkpoint.")
    parser.add_argument("--height", type=int, help="Omit both dimensions to read the first dataset pair's size.")
    parser.add_argument("--width", type=int)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=1, help="Paired samples per GPU.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", default="cuda:0", help="Single GPU only; torchrun uses LOCAL_RANK.")
    parser.add_argument("--amp", action="store_true", help="FP16 autocast; HG/scan retain their internal FP32 behavior.")
    parser.add_argument("--output", help="Optional JSON output (must not already exist).")
    args = parser.parse_args()
    if min(args.batch_size, args.warmup, args.iterations) < 1:
        parser.error("Sizes, warmup and iterations must be positive.")
    if (args.height is None) != (args.width is None):
        parser.error("Specify both --height and --width, or omit both.")
    if args.height is not None and min(args.height, args.width) < 1:
        parser.error("Input dimensions must be positive.")
    if args.random_weights and args.checkpoint:
        parser.error("Choose checkpoint or random weights, not both.")
    return args


def profile(args, device, rank, world_size):
    output_path = Path(args.output) if args.output else None
    if output_path and output_path.exists():
        raise FileExistsError(output_path)
    try:
        import fvcore  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install profiling dependency: python -m pip install fvcore") from exc
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config_path = Path(args.config).resolve()
    config = resolve_config_paths(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    height, width, input_source = resolve_input_size(config, args.split, args.height, args.width)
    model = DualModalMambaUNet(**config["model"])
    scan_backend = "none"
    if scan_module_count(model):
        from vmamba import _select_scan_backend
        scan_backend = _select_scan_backend(config["model"].get("scan_backend"), True)
        if scan_backend == "torch":
            raise RuntimeError("Compile kernels/selective_scan first; this CUDA benchmark requires a scan extension.")
    checkpoint_path = None
    if not args.random_weights:
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else (
            Path(config["checkpoint_dir"]) / (config["checkpoint_prefix"] + "_best_miou.pt"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint)
        if state and all(k.startswith("module.") for k in state):
            state = {k[7:]: v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        del checkpoint, state
    parameters = sum(p.numel() for p in model.parameters())
    model.to(device).eval()
    inputs = tuple(torch.randn(args.batch_size, config["model"][key],
                               height, width, device=device)
                   for key in ("in_channels_a", "in_channels_b"))
    if rank == 0:
        print(f"Profiling {world_size} GPU(s), batch/GPU={args.batch_size}, "
              f"global batch={world_size * args.batch_size}, input={height}x{width}, "
              f"scan={scan_backend}, precision={'AMP-FP16' if args.amp else 'FP32'}", flush=True)
    if world_size > 1:
        dist.barrier()

    def forward():
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            return model(*inputs)

    with torch.inference_mode():
        for _ in range(args.warmup):
            result = forward()
            del result
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        base_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        result = forward()
        torch.cuda.synchronize(device)
        peak_bytes = torch.cuda.max_memory_allocated(device)
        reserved_bytes = torch.cuda.max_memory_reserved(device)
        expected = (args.batch_size, config["model"]["num_classes"], height, width)
        if tuple(result.shape) != expected or not torch.isfinite(result).all().item():
            raise RuntimeError("Invalid logits shape or non-finite inference output.")
        del result
        # Synchronize both boundaries. Includes Python launch overhead, excludes IO/preprocessing.
        torch.cuda.synchronize(device)
        if world_size > 1:
            dist.barrier()
        start = time.perf_counter()
        for _ in range(args.iterations):
            result = forward()
            del result
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    local_report = {
        "rank": rank, "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "input_shapes": [list(x.shape) for x in inputs],
        "elapsed_seconds": elapsed, "fps": args.iterations * args.batch_size / elapsed,
        "base_bytes": base_bytes, "peak_bytes": peak_bytes, "reserved_bytes": reserved_bytes,
        "memory_mb": peak_bytes / 1e6,
    }
    replicas = [local_report]
    if world_size > 1:
        replicas = [None] * world_size
        dist.all_gather_object(replicas, local_report)
    if rank != 0:
        return
    report = {
        "config": str(config_path), "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "precision": "AMP-FP16" if args.amp else "FP32",
        "scan_backend": scan_backend, "input_source": input_source,
        "input_shapes": [list(x.shape) for x in inputs], "batch_size": args.batch_size,
        "warmup": args.warmup, "iterations": args.iterations,
        "parameters": parameters, "param_m": parameters / 1e6,
        "memory_scope": "Maximum per-GPU peak PyTorch allocated memory in one warmed inference forward. "
                        "Includes model, inputs, activations and logits; excludes CUDA context. "
                        "memory_total_mb is the sum of per-GPU peaks, not a simultaneous measured total.",
        "speed_scope": "Aggregate throughput = iterations * per-GPU batch * GPU count / slowest-rank elapsed. "
                       "One eval model replica per GPU, synthetic paired GPU inputs, inference_mode; "
                       "no disk IO, host transfer, preprocessing, argmax or visualization. One pair = one frame.",
    }
    report.update(summarize_replicas(replicas, args.batch_size, args.iterations))
    print(f"Timing complete: {report['fps']:.3f} FPS. Counting FLOPs now...", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    report.update(count_flops(model, inputs))
    print("\nFLOPs(G/pair, estimate) | Param.(M/model) | Memory(MB/GPU, max) | Speed(FPS, total)")
    print(f"{report['flops_g_estimate_per_pair']:.3f} | {report['param_m']:.3f} | "
          f"{report['memory_mb']:.2f} | {report['fps']:.3f}")
    print(f"Sum of per-GPU peak memory: {report['memory_total_mb']:.2f} MB")
    for replica in replicas:
        print(f"GPU {replica['rank']} ({replica['gpu']}): batch={args.batch_size}, "
              f"Memory={replica['memory_mb']:.2f} MB, Speed={replica['fps']:.3f} FPS")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
        print(f"Saved: {output_path.resolve()}")


def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world_size > 1 else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if world_size > 1 else args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA; run on the training server.")
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(minutes=30))
    try:
        profile(args, device, rank, world_size)
        # Other ranks wait while rank 0 traces FLOPs and writes the report.
        if world_size > 1:
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
