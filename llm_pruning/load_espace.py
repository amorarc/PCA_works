"""
Reload a model that was compressed with ESPACE and saved by run_espace.py.

Usage:
    from load_espace import load_espace_model
    model = load_espace_model("./espace_output/espace_model.pt")

or from the command line (prints param count):
    python load_espace.py ./espace_output/espace_model.pt
"""

import sys
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

# Allow importing espace from the same directory
sys.path.insert(0, str(Path(__file__).parent))
from espace import ESPACELinear

logger = logging.getLogger(__name__)


def load_espace_model(
    checkpoint_path: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    dtype: torch.dtype = torch.float16,
) -> torch.nn.Module:
    """
    Reconstruct the ESPACE-compressed model from a .pt checkpoint.

    The checkpoint was produced by run_espace.py and contains:
        model_name       – original HuggingFace model id
        layer_stats      – dict of {name: {K, N, L, compression}}
        state_dict       – full state_dict (includes ESPACELinear P and W_proj buffers)
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_name = ckpt["model_name"]
    layer_stats = ckpt["layer_stats"]
    state_dict = ckpt["state_dict"]

    logger.info(f"Reconstructing '{model_name}' with {len(layer_stats)} compressed layers …")

    # 1. Load original architecture (we'll swap modules before loading weights)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    # 2. Replace compressed Linear layers with ESPACELinear placeholders
    for name, stat in layer_stats.items():
        K, N, L = stat["K"], stat["N"], stat["L"]

        # Navigate to parent module
        *path, attr = name.split(".")
        parent = model
        for p in path:
            parent = getattr(parent, p)

        original_module = getattr(parent, attr)
        has_bias = (
            original_module.bias is not None
            if hasattr(original_module, "bias")
            else False
        )

        # Build placeholder with zero-filled buffers (will be overwritten by state_dict)
        compressed = ESPACELinear(
            in_features=K,
            out_features=N,
            rank=L,
            P=torch.zeros(K, L, dtype=dtype),
            W_proj=torch.zeros(L, N, dtype=dtype),
            bias=torch.zeros(N, dtype=dtype) if has_bias else None,
        )
        setattr(parent, attr, compressed)

    # 3. Load state dict (populates P, W_proj buffers + bias parameters)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_bufs = sum(b.numel() for b in model.buffers())
    logger.info(
        f"Loaded. Parameters: {n_params:,}  |  Buffers (P, W_proj): {n_bufs:,}  "
        f"|  Total inference elements: {n_params + n_bufs:,}"
    )
    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "./espace_output/espace_model.pt"
    model = load_espace_model(ckpt)
    print(f"Model loaded successfully from {ckpt}")
