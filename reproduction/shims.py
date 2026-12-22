"""Helpers around the authors' unmodified AnomalyDINO code.
  1. torch.hub.load('facebookresearch/dinov2', ...) downloads the DINOv2 code from GitHub. With DINOV2_CODE=<local copy of that repository>
     the same function is called with source='local', for machines without access to GitHub. Weights are read from TORCH_HOME as usual.
  2. The PCA of the background masking (sklearn, svd_solver='randomized') draws from NumPy's global random state, which the authors' code never
     seeds. seed_all() fixes it, so that two runs give identical numbers.
  3. GPU_MEM_GB=<n>: optional hard limit of the PyTorch memory of this process on shared GPUs.
"""
import os, random


def seed_all(seed):
    import numpy as np, torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def patch_hub():
    import torch
    official = torch.hub.load

    def load(repo, model, *args, **kw):
        if os.environ.get("GPU_MEM_GB"):  # here and not earlier: the authors' script chooses the GPU just before loading the model
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["GPU_MEM_GB"]) * 2**30 / total), 0)
        code = os.environ.get("DINOV2_CODE")
        if repo == "facebookresearch/dinov2" and code:
            return official(code, model, *args, source="local", **kw)
        return official(repo, model, *args, **kw)
    torch.hub.load = load
