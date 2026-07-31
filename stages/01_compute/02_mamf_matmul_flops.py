#!/usr/bin/env python
"""
GPU Compute MAMF Test - Stage 01 / Test 2

Maximum Achievable Matmul FLOPS (MAMF) finder. Establishes the peak matmul
performance of a GPU by sweeping matrix dimensions, giving a per-GPU
practical ceiling to compare later training MFU against.

H100 SXM BF16 theoretical peak is ~989 TFLOPS. H200 shares the same compute
die/tensor cores as H100 SXM (it differs in memory capacity/bandwidth), so
the same ~989 TFLOPS BF16 figure is the right comparison for H200 too — the
theoretical_peaks table below only keys on an "H100"/"A100" substring match,
so it will not print an efficiency line for a GPU reporting as "NVIDIA H200"
specifically; this is a cosmetic limitation, not something that affects the
measured numbers.

To run:
python 02_mamf_matmul_flops.py --dtype bfloat16 --gpu 0

W&B Configuration (via environment variables, see env/paths.env):
- WANDB_API_KEY: Set to enable logging. Left unset -> logging is skipped
  (no crash). Never hardcode this in any script or committed env file.
- WANDB_PROJECT: Project name (default: "gpu-validation-suite")
- WANDB_RUN_NAME: Run name (default: auto-generated)
- WANDB_DISABLED: Set to "true" to disable W&B logging

Based on: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/benchmarks/mamf-finder.py
"""

import os
import sys
import argparse
import time
import socket
import numpy as np
import torch
from datetime import datetime

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

USE_WANDB = True

DEFAULT_CONFIGS = [
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
    (4096, 3072, 3072),
    (4096, 12288, 3072),
    (4096, 3072, 12288),
    (20480, 20480, 20480),
]


def get_torch_dtype(dtype_str):
    dtype_map = {
        'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16,
        'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16,
    }
    return dtype_map.get(dtype_str.lower(), torch.bfloat16)


def benchmark_matmul(M, N, K, dtype, device, num_iterations=100, num_warmup=50):
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, N, dtype=dtype, device=device)
    C = torch.empty(M, N, dtype=dtype, device=device)

    for _ in range(num_warmup):
        torch.mm(A, B, out=C)
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)]

    for i in range(num_iterations):
        start_events[i].record()
        torch.mm(A, B, out=C)
        end_events[i].record()

    torch.cuda.synchronize()

    times = np.array([s.elapsed_time(e) for s, e in zip(start_events, end_events)])
    flops = 2 * M * N * K

    mean_time_ms = np.mean(times)
    median_time_ms = np.median(times)
    min_time_ms = np.min(times)

    mean_tflops = flops / (mean_time_ms / 1000) / 1e12
    median_tflops = flops / (median_time_ms / 1000) / 1e12
    max_tflops = flops / (min_time_ms / 1000) / 1e12

    del A, B, C
    torch.cuda.empty_cache()

    return {
        'M': M, 'N': N, 'K': K, 'config': f"{M}x{N}x{K}",
        'mean_tflops': mean_tflops, 'median_tflops': median_tflops,
        'max_tflops': max_tflops, 'mean_time_ms': mean_time_ms,
    }


def init_wandb(gpu_name, dtype):
    if not WANDB_AVAILABLE or not USE_WANDB:
        return None
    if os.environ.get("WANDB_DISABLED", "").lower() == "true":
        return None
    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        print("W&B API key not set (WANDB_API_KEY empty/unset) -- W&B logging disabled, continuing without it.")
        return None
    try:
        project = os.environ.get("WANDB_PROJECT", "gpu-validation-suite")
        run_name = os.environ.get("WANDB_RUN_NAME", f"mamf-{gpu_name.replace(' ', '-')}-{dtype}")
        return wandb.init(
            project=project, name=run_name,
            config={"test": "gpu_compute_mamf", "gpu_name": gpu_name, "dtype": dtype,
                    "num_configs": len(DEFAULT_CONFIGS)},
            tags=["validation-suite", "mamf", "matmul", "tflops"],
        )
    except Exception as e:
        print(f"W&B initialization failed: {e}")
        return None


def run_mamf_test(args):
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)

    props = torch.cuda.get_device_properties(args.gpu)
    gpu_name = props.name
    dtype = get_torch_dtype(args.dtype)
    dtype_str = args.dtype
    hostname = socket.gethostname()

    print("=" * 80)
    print("GPU COMPUTE MAMF TEST - Stage 01 / Test 2")
    print("Maximum Achievable Matmul FLOPS Finder")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Host: {hostname}")
    print(f"GPU: {gpu_name} (GPU {args.gpu})")
    print(f"Memory: {props.total_memory / (1024**3):.1f} GB")
    print(f"Compute Capability: {props.major}.{props.minor}")
    print(f"Dtype: {dtype_str}")
    print(f"Iterations: {args.iterations} (warmup: {args.warmup})")
    print("=" * 80)

    # H100 SXM: BF16 = 989 TFLOPS, FP16 = 989 TFLOPS, FP32 = 67 TFLOPS
    # A100: BF16 = 312 TFLOPS, FP16 = 312 TFLOPS, FP32 = 19.5 TFLOPS
    # H200 uses the same compute die as H100 SXM (differs in HBM only), so
    # H100's peaks are the right comparison — see module docstring for why
    # the substring match below doesn't key on "H200" directly.
    theoretical_peaks = {
        'H100': {'bfloat16': 989, 'float16': 989, 'float32': 67},
        'A100': {'bfloat16': 312, 'float16': 312, 'float32': 19.5},
    }

    theoretical_peak = None
    for gpu_type, peaks in theoretical_peaks.items():
        if gpu_type in gpu_name:
            theoretical_peak = peaks.get(dtype_str, None)
            break

    if theoretical_peak:
        print(f"Theoretical peak for {gpu_name} @ {dtype_str}: {theoretical_peak} TFLOPS")
    print("=" * 80)

    wandb_run = init_wandb(gpu_name, dtype_str)
    if wandb_run:
        print(f"W&B run: {wandb_run.url}")

    print("\nWarming up GPU for 10 seconds...")
    warmup_end = time.monotonic() + 10
    while time.monotonic() < warmup_end:
        A = torch.randn(4096, 4096, dtype=dtype, device=device)
        B = torch.randn(4096, 4096, dtype=dtype, device=device)
        torch.mm(A, B)
    torch.cuda.synchronize()
    del A, B
    torch.cuda.empty_cache()
    print("Warmup complete.\n")

    results = []
    best_result = {'max_tflops': 0}

    print("-" * 80)
    print(f"{'Config':<20} | {'Mean TFLOPS':>12} | {'Median':>12} | {'Max':>12} | {'Time (ms)':>10}")
    print("-" * 80)

    for M, N, K in DEFAULT_CONFIGS:
        try:
            result = benchmark_matmul(M, N, K, dtype, device,
                                       num_iterations=args.iterations, num_warmup=args.warmup)
            results.append(result)
            if result['max_tflops'] > best_result['max_tflops']:
                best_result = result

            print(f"{result['config']:<20} | {result['mean_tflops']:>12.1f} | {result['median_tflops']:>12.1f} | {result['max_tflops']:>12.1f} | {result['mean_time_ms']:>10.2f}")

            if wandb_run:
                wandb.log({
                    "config": result['config'], "M": M, "N": N, "K": K,
                    "tflops/mean": result['mean_tflops'], "tflops/median": result['median_tflops'],
                    "tflops/max": result['max_tflops'], "time_ms": result['mean_time_ms'],
                })
        except torch.cuda.OutOfMemoryError:
            print(f"{M}x{N}x{K:<10} | SKIPPED (OOM)")
        except Exception as e:
            print(f"{M}x{N}x{K:<10} | ERROR: {e}")

    print("-" * 80)
    if not results:
        if wandb_run:
            wandb.run.summary.update({"status": "FAILED", "reason": "no successful configurations"})
            wandb.finish()
        raise RuntimeError(
            "All matmul configurations failed or ran out of memory; no performance result is valid."
        )

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"GPU: {gpu_name}")
    print(f"Best configuration: {best_result['config']}")
    print(f"Peak Mean TFLOPS: {best_result['mean_tflops']:.1f}")
    print(f"Peak Max TFLOPS: {best_result['max_tflops']:.1f}")

    efficiency = None
    if theoretical_peak:
        efficiency = (best_result['max_tflops'] / theoretical_peak) * 100
        print(f"Theoretical Peak: {theoretical_peak} TFLOPS")
        print(f"Achieved Efficiency: {efficiency:.1f}%")

    arithmetic_mean = geometric_mean = None
    if results:
        mean_tflops_list = [r['mean_tflops'] for r in results]
        arithmetic_mean = np.mean(mean_tflops_list)
        geometric_mean = np.exp(np.mean(np.log(mean_tflops_list)))
        print(f"\nAcross all {len(results)} configurations:")
        print(f"  Arithmetic mean: {arithmetic_mean:.1f} TFLOPS")
        print(f"  Geometric mean: {geometric_mean:.1f} TFLOPS")

    print("\n" + "=" * 80)
    print("GPU COMPUTE MAMF TEST: COMPLETED")
    print("=" * 80)
    print("\nUse these values to calculate your training MFU:")
    print(f"  MFU = (Your Training TFLOPS) / {best_result['max_tflops']:.1f}")
    print("=" * 80)

    if wandb_run:
        summary = {
            "status": "COMPLETED", "gpu_name": gpu_name, "dtype": dtype_str,
            "best_config": best_result['config'], "peak_mean_tflops": best_result['mean_tflops'],
            "peak_max_tflops": best_result['max_tflops'], "num_configs_tested": len(results),
        }
        if theoretical_peak:
            summary["theoretical_peak_tflops"] = theoretical_peak
            summary["efficiency_percent"] = efficiency
        if results:
            summary["arithmetic_mean_tflops"] = arithmetic_mean
            summary["geometric_mean_tflops"] = geometric_mean
        wandb.run.summary.update(summary)
        wandb.finish()

    return best_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU Compute MAMF Test")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=['float32', 'float16', 'bfloat16', 'fp32', 'fp16', 'bf16'],
                        help="Data type for matmul")
    parser.add_argument("--iterations", type=int, default=100, help="Benchmark iterations")
    parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available!")
        sys.exit(1)

    run_mamf_test(args)
