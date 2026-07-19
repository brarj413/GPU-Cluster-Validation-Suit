#!/usr/bin/env python
"""
GPU Connectivity Test - Stage 01 / Test 1

Verifies that all GPUs in the allocation can communicate via NCCL, allocate
memory, and prints diagnostic information (device properties, PyTorch/CUDA/
NCCL versions, key NCCL env vars).

Tests:
- NCCL initialization and communication
- All-reduce operation across all GPUs
- CUDA memory allocation
- Device properties and capabilities

To run on 8 GPUs (single node):
python -u -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_endpoint localhost:6000 --rdzv_backend c10d \
    01_gpu_connectivity.py

To run on multiple nodes, use the accompanying .slurm script.

W&B Configuration (via environment variables, see env/paths.env):
- WANDB_API_KEY: Set to enable logging. Left unset -> logging is skipped
  (no crash). Never hardcode this in any script or committed env file.
- WANDB_PROJECT: Project name (default: "gpu-validation-suite")
- WANDB_RUN_NAME: Run name (default: auto-generated)
- WANDB_DISABLED: Set to "true" to disable W&B logging
"""

import os
import sys
import socket
import builtins
import fcntl
import torch
import torch.distributed as dist
from datetime import datetime

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

USE_WANDB = True


def print(*args, **kwargs):
    """Serializes multi-process interleaved print via a flock on this file."""
    with open(__file__, "r") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            builtins.print(*args, **kwargs)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def init_wandb(world_size, num_nodes):
    """Initialize W&B logging (rank 0 only). No-ops cleanly if WANDB_API_KEY
    is not set in the environment."""
    if not WANDB_AVAILABLE or not USE_WANDB:
        return None

    if os.environ.get("WANDB_DISABLED", "").lower() == "true":
        print("W&B disabled via WANDB_DISABLED environment variable")
        return None

    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        print("W&B API key not set (WANDB_API_KEY empty/unset) -- W&B logging disabled, continuing without it.")
        return None

    try:
        project = os.environ.get("WANDB_PROJECT", "gpu-validation-suite")
        run_name = os.environ.get("WANDB_RUN_NAME", f"gpu-connectivity-{world_size}gpu")

        run = wandb.init(
            project=project,
            name=run_name,
            config={
                "test": "gpu_connectivity",
                "world_size": world_size,
                "num_nodes": num_nodes,
                "gpus_per_node": world_size // max(num_nodes, 1),
            },
            tags=["validation-suite", "gpu-connectivity", "nccl"],
        )
        return run
    except Exception as e:
        print(f"W&B initialization failed: {e}")
        return None


def run_connectivity_test():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    hostname = socket.gethostname()
    gpu_tag = f"[{hostname}:GPU{local_rank}]"

    try:
        dist.init_process_group("nccl")

        global_rank = dist.get_rank()
        world_size = dist.get_world_size()
        gpus_per_node = int(os.environ.get("GPUS_PER_NODE", 8))
        num_nodes = world_size // gpus_per_node
        is_main = global_rank == 0

        wandb_run = None
        if is_main:
            print("=" * 70)
            print("GPU CONNECTIVITY TEST - Stage 01 / Test 1")
            print("=" * 70)
            print(f"Timestamp: {datetime.now().isoformat()}")
            print(f"World size: {world_size} GPUs")
            print(f"Estimated nodes: {num_nodes}")
            print("=" * 70)

            wandb_run = init_wandb(world_size, num_nodes)
            if wandb_run:
                print(f"W&B run: {wandb_run.url}")

        # --- All-reduce ---
        t = torch.ones(1, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        dist.barrier()

        expected_sum = world_size
        if t.item() != expected_sum:
            raise RuntimeError(f"All-reduce mismatch: expected {expected_sum}, got {t.item()}")

        print(f"{gpu_tag} All-reduce result: {t.item()} (expected: {expected_sum})")

        # --- Memory allocation ---
        test_tensor = torch.ones(1000, 1000, device=device)
        del test_tensor
        torch.cuda.empty_cache()
        print(f"{gpu_tag} Memory allocation: OK")

        # --- Device info ---
        props = torch.cuda.get_device_properties(local_rank)
        print(f"{gpu_tag} GPU: {props.name}")
        print(f"{gpu_tag} Memory: {props.total_memory / (1024**3):.1f} GB")
        print(f"{gpu_tag} Compute Capability: {props.major}.{props.minor}")
        print(f"{gpu_tag} SMs: {props.multi_processor_count}")

        mem_allocated = torch.cuda.memory_allocated(local_rank) / (1024**3)
        mem_reserved = torch.cuda.memory_reserved(local_rank) / (1024**3)
        print(f"{gpu_tag} Memory Allocated: {mem_allocated:.3f} GB")
        print(f"{gpu_tag} Memory Reserved: {mem_reserved:.3f} GB")

        print(f"{gpu_tag} STATUS: OK (global rank: {global_rank}/{world_size})")

        dist.barrier()

        if is_main:
            print("\n" + "=" * 70)
            print("ENVIRONMENT INFORMATION")
            print("=" * 70)
            print(f"PyTorch version: {torch.__version__}")
            print(f"CUDA version: {torch.version.cuda}")
            print(f"NCCL version: {torch.cuda.nccl.version()}")
            print(f"Device compute capabilities: {torch.cuda.get_device_capability()}")
            print(f"PyTorch compute capabilities: {torch.cuda.get_arch_list()}")

            env_vars = [
                "NCCL_DEBUG", "NCCL_SOCKET_IFNAME", "NCCL_NET", "NCCL_IB_HCA",
                "CUDA_VISIBLE_DEVICES", "MASTER_ADDR", "MASTER_PORT"
            ]
            print("\nKey Environment Variables:")
            for var in env_vars:
                print(f"  {var}: {os.environ.get(var, 'not set')}")

            print("\n" + "=" * 70)
            print("GPU CONNECTIVITY TEST: PASSED")
            print("All GPUs can communicate via NCCL")
            print("=" * 70)

            if wandb_run:
                wandb.run.summary.update({
                    "status": "PASSED",
                    "world_size": world_size,
                    "num_nodes": num_nodes,
                    "pytorch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "nccl_version": str(torch.cuda.nccl.version()),
                    "gpu_name": props.name,
                    "gpu_memory_gb": props.total_memory / (1024**3),
                })
                wandb.finish()

        dist.destroy_process_group()

    except Exception as e:
        print(f"{gpu_tag} STATUS: FAILED")
        print(f"{gpu_tag} Error: {e}")
        raise


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA is not available!")
        sys.exit(1)
    run_connectivity_test()
