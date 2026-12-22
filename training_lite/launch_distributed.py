#!/usr/bin/env python3
"""
Distributed training launcher for VGGT that handles cuDNN conflicts.
"""

import os
import sys
import subprocess
import argparse

def setup_environment():
    """Setup environment to avoid cuDNN conflicts."""
    # Clear any conflicting library paths
    if 'LD_LIBRARY_PATH' in os.environ:
        ld_path = os.environ['LD_LIBRARY_PATH']
        # Remove any system CUDA paths that might conflict
        paths = [p for p in ld_path.split(':') if 'cuda-11' not in p.lower()]
        os.environ['LD_LIBRARY_PATH'] = ':'.join(paths) if paths else ''

    # Disable cuDNN v8 API to avoid symbol conflicts
    os.environ['TORCH_CUDNN_V8_API_DISABLED'] = '1'

    # Set other performance env vars
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['MKL_THREADING_LAYER'] = 'GNU'
    os.environ['HYDRA_FULL_ERROR'] = '1'
    os.environ['TORCH_NCCL_ASYNC_ERROR_HANDLING'] = '1'

def get_gpu_count():
    """Get number of available GPUs."""
    try:
        import torch
        return torch.cuda.device_count()
    except:
        return 1

def main():
    parser = argparse.ArgumentParser(description="Launch distributed VGGT training")
    parser.add_argument("--config", type=str, default="scannet_finetune_compose",
                       help="Config name")
    parser.add_argument("--nproc_per_node", type=int, default=None,
                       help="Number of processes per node (default: auto-detect GPUs)")
    parser.add_argument("--single-gpu", action="store_true",
                       help="Force single GPU training")
    args = parser.parse_args()

    # Setup environment
    setup_environment()

    # Determine number of processes
    if args.single_gpu:
        nproc = 1
    else:
        nproc = args.nproc_per_node or get_gpu_count()

    print(f"Starting training with {nproc} GPU(s)")

    if nproc == 1:
        # Single GPU training
        cmd = [
            sys.executable, "launch.py",
            "--config", args.config
        ]
    else:
        # Multi-GPU distributed training
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={nproc}",
            "launch.py",
            "--config", args.config
        ]

    print(f"Command: {' '.join(cmd)}")

    # Surface failures instead of silently changing the number of GPUs.
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
